"""One CPU baseline, frozen inputs, no TEST evaluation or champion inference.

Run with .venv/Scripts/python.exe scripts/catboost_baseline.py.
An external watchdog monitors the entire worker process tree every second.
Each invocation creates new artifacts; existing runs are never overwritten.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

import psutil

ROOT = Path(__file__).resolve().parents[1]
LOCKED_SEED42 = ROOT / 'artifacts/catboost_benchmark/20261007T125535_830a52ef'
LOCKED_SEED43 = ROOT / 'artifacts/catboost_benchmark/20261007T131408_4fdc9f81'
CONFIG = dict(iterations=600, depth=6, learning_rate=0.05,
              loss_function='Logloss', eval_metric='AUC', l2_leaf_reg=3.0,
              random_seed=42, thread_count=2, task_type='CPU',
              boosting_type='Plain', bootstrap_type='Bayesian',
              bagging_temperature=1.0, random_strength=1.0, border_count=64,
              max_ctr_complexity=1, one_hot_max_size=2, nan_mode='Min',
              counter_calc_method='SkipTest', use_best_model=True,
              od_type='Iter', od_wait=50, used_ram_limit='2gb',
              auto_class_weights='None', allow_writing_files=True,
              save_snapshot=True, snapshot_interval=60, verbose=25)
MIN_AVAILABLE = 1.5 * 2**30
MAX_SYSTEM_PERCENT = 90.0
MAX_TREE_RSS = 4.5 * 2**30


def save(path, value):
    # Immutable publication: callers use a new name for each lifecycle artifact.
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 2**20), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def seed_configuration(reference, seed):
    """Validate sealed baseline; change exactly one model parameter."""
    lock = read(reference / 'baseline_lock.json')
    if lock['status'] != 'VALIDATED_BASELINE_LOCKED' or lock['seed'] != 42:
        raise ValueError('A locked seed-42 baseline is required')
    for name, expected in lock['artifact_sha256'].items():
        if digest(reference / name) != expected:
            raise ValueError('Seed-42 artifact changed: ' + name)
    audit = read(reference / 'preflight.json')
    if digest(ROOT / audit['model_directory'] / 'model.cbm') != lock['model_sha256']:
        raise ValueError('Seed-42 model changed')
    config = read(reference / 'config.json')['catboost']
    if config != CONFIG:
        raise ValueError('Locked seed-42 configuration differs from runner defaults')
    config['random_seed'] = seed
    return config


def verify_seed43():
    lock = read(LOCKED_SEED43 / 'baseline_lock.json')
    if lock['status'] != 'VALIDATED_SEED_STABILITY_LOCKED' or lock['seed'] != 43:
        raise ValueError('Locked seed 43 required')
    for name, expected in lock['artifact_sha256'].items():
        if digest(LOCKED_SEED43 / name) != expected:
            raise ValueError('Seed-43 artifact changed: ' + name)
    audit = read(LOCKED_SEED43 / 'preflight.json')
    if digest(ROOT / audit['model_directory'] / 'model.cbm') != lock['model_sha256']:
        raise ValueError('Seed-43 model changed')
    expected = CONFIG.copy()
    expected['random_seed'] = 43
    if read(LOCKED_SEED43 / 'config.json')['catboost'] != expected:
        raise ValueError('Seed-43 configuration mismatch')
    if digest(LOCKED_SEED43 / 'preprocessing.json') != digest(LOCKED_SEED42 / 'preprocessing.json'):
        raise ValueError('Preprocessing mismatch between seeds')


def categorical_sql(field, vocabulary):
    # Known tokens retain literal meaning. NULL and TRAIN-unseen collapse just
    # as negative native categorical codes do in the locked LightGBM model.
    q = '"' + field.replace('"', '""') + '"'
    values = ','.join("'" + v.replace("'", "''") + "'" for v in vocabulary)
    return f"CASE WHEN {q} IN ({values}) THEN 'v:' || {q} ELSE 'm:' END AS {q}"


def worker(run, evaluation_only=False):
    import gc
    import duckdb
    import numpy as np
    import pandas as pd
    from catboost import CatBoostClassifier, Pool
    sys.path.insert(0, str(ROOT / 'src'))
    from credit_risk.baseline import probability_metrics, calibration_audit, calibration_table

    audit = read(run / 'preflight.json')
    pre = read(ROOT / 'models/champion_a/preprocessing_manifest.json')
    features = pre['predictors']
    cats = pre['categorical_features']
    cat_indices = [features.index(n) for n in cats]
    con = duckdb.connect()
    con.execute("SET memory_limit='512MB'")
    con.execute('SET threads=2')
    con.execute('SET preserve_insertion_order=false')
    spill = run / ('evaluation_spill' if evaluation_only else 'projection_spill')
    spill.mkdir(exist_ok=False)
    con.execute('SET temp_directory=?', [str(spill)])
    projection = ','.join(categorical_sql(n, pre['categorical_vocabulary'][n])
                          if n in cats else f'CAST("{n}" AS FLOAT) AS "{n}"'
                          for n in features)

    def load(split):
        path = str(ROOT / audit['paths'][split])
        # Metadata and predictors are separately projected; only one feature
        # frame is live when constructing each native Pool.
        meta = con.execute('SELECT case_id,date_decision,target FROM read_parquet(?) ORDER BY case_id', [path]).df()
        x = con.execute(f'SELECT {projection} FROM read_parquet(?) ORDER BY case_id', [path]).df()
        assert x.columns.tolist() == features and len(meta) == audit['rows'][split]
        assert meta.case_id.is_unique and meta.target.isin([0, 1]).all()
        dates = pd.to_datetime(meta.date_decision)
        valid = dates.le('2019-12-31') if split == 'train' else dates.gt('2019-12-31') & dates.le('2020-04-09')
        assert valid.all()
        for n in features:
            if n not in cats and np.isinf(x[n].to_numpy()).any():
                raise ValueError('Numeric infinity/float32 overflow: ' + n)
        pool = Pool(x, label=meta.target.to_numpy(), cat_features=cat_indices, feature_names=features, thread_count=2)
        del x
        gc.collect()
        return pool, meta

    train_pool, train_meta = load('train')
    valid_pool, valid_meta = load('validation')
    assert not set(train_meta.case_id) & set(valid_meta.case_id)
    model_dir = ROOT / audit['model_directory']
    cfg = read(run / 'config.json')['catboost']
    # Native CatBoost Windows file I/O cannot reliably create Unicode absolute
    # paths. ASCII relative paths under the unchanged project cwd avoid that.
    cfg['train_dir'] = str(run.relative_to(ROOT) / 'training')
    cfg['snapshot_file'] = 'snapshot.cbsnapshot'
    model = CatBoostClassifier(**cfg)
    if evaluation_only:
        model.load_model(str((model_dir / 'model.cbm').relative_to(ROOT)))
        history = read(run / 'training_history.json')
        best_iteration = int(np.argmax(history['validation']['AUC']))
        assert model.tree_count_ == best_iteration + 1
        engine_log = read(run / 'training/catboost_training.json')
        training_seconds = engine_log['iterations'][-1]['passed_time']
        timing_source = 'CatBoost internal passed_time; original fit wall time was not published before export failure'
    else:
        (run / 'training').mkdir(exist_ok=False)
        save(run / 'training_started.json', dict(started_at=datetime.now(timezone.utc).isoformat(), pid=os.getpid()))
        started = time.monotonic()
        model.fit(train_pool, eval_set=valid_pool)
        training_seconds = time.monotonic() - started
        best_iteration = model.get_best_iteration()
        timing_source = 'model.fit wall time'
        model.save_model(str((model_dir / 'model.cbm').relative_to(ROOT)))
        save(run / 'resolved_parameters.json', model.get_all_params())
        save(run / 'training_history.json', model.get_evals_result())
        save(run / 'fit_summary.json', dict(training_seconds=training_seconds, best_iteration_zero_based=best_iteration))
    train_scores = model.predict_proba(train_pool, thread_count=2)[:, 1]
    train_metrics = probability_metrics(train_meta.target, train_scores)
    train_metrics['GINI'] = 2 * train_metrics['ROC_AUC'] - 1
    del train_scores, train_pool, train_meta
    gc.collect()
    scores = model.predict_proba(valid_pool, thread_count=2)[:, 1]
    valid_metrics = probability_metrics(valid_meta.target, scores)
    valid_metrics['GINI'] = 2 * valid_metrics['ROC_AUC'] - 1
    cat_cal = calibration_audit(valid_meta.target, scores)
    pred = valid_meta.rename(columns={'target': 'y_true'}).copy()
    pred['y_score'] = scores
    output = run / 'predictions_validation.parquet'
    assert not output.exists()
    con.register('challenger_predictions', pred)
    con.execute('COPY challenger_predictions TO ? (FORMAT PARQUET, COMPRESSION ZSTD)', [str(output)])
    con.unregister('challenger_predictions')
    calibration_table(valid_meta.target, scores).to_csv(run / 'calibration_catboost_validation.csv', index=False)
    fi = pd.DataFrame({'feature': features, 'importance': model.get_feature_importance(type='PredictionValuesChange')})
    fi.sort_values('importance', ascending=False).to_csv(run / 'feature_importance.csv', index=False)
    del valid_pool
    gc.collect()
    # Consume stored champion predictions only; never load/invoke its model.
    champion = con.execute("SELECT case_id,y_true,y_score FROM read_parquet(?) WHERE model='lightgbm' ORDER BY case_id", [str(ROOT / audit['champion_validation_predictions'])]).df()
    assert np.array_equal(champion.case_id, valid_meta.case_id)
    assert np.array_equal(champion.y_true, valid_meta.target)
    light = probability_metrics(champion.y_true, champion.y_score)
    light['GINI'] = 2 * light['ROC_AUC'] - 1
    stored = read(ROOT / 'models/champion_a/metrics.json')
    for key in ['ROC_AUC', 'PR_AUC', 'BRIER', 'LOG_LOSS']:
        assert abs(light[key] - stored['validation'][key]) < 1e-12, key
    light_cal = calibration_audit(champion.y_true, champion.y_score)
    delta = {key: valid_metrics[key] - light[key] for key in ['ROC_AUC', 'GINI', 'PR_AUC', 'BRIER', 'LOG_LOSS']}
    result = dict(status='VALIDATION_COMPLETE', seed=cfg['random_seed'], best_iteration_zero_based=best_iteration,
                  tree_count=model.tree_count_, training_seconds=training_seconds, training_time_source=timing_source,
                  train=train_metrics, validation=valid_metrics, lightgbm_validation=light,
                  delta=delta, catboost_calibration=cat_cal, lightgbm_calibration=light_cal,
                  train_validation_auc_gap=train_metrics['ROC_AUC'] - valid_metrics['ROC_AUC'],
                  lightgbm_train_validation_auc_gap=stored['train']['ROC_AUC'] - light['ROC_AUC'],
                  test_evaluated=False, tuning_performed=False, other_seeds_run=False,
                  scope='Single baseline; no stability/promotion conclusion',
                  model_sha256=digest(model_dir / 'model.cbm'))
    save(run / 'metrics.json', result)
    con.close()
    print(json.dumps(result), flush=True)


def protected_files():
    champion = ROOT / 'models/champion_a'
    split = read(champion / 'split_metadata.json')
    v2 = ROOT / 'data/processed/runs' / split['run_id']
    paths = list(champion.rglob('*'))
    for entry in (ROOT / 'artifacts').glob('nb1[5-8]*'):
        paths.extend(entry.rglob('*') if entry.is_dir() else [entry])
    paths += [v2 / split['artifacts'][n]['path'] for n in ['train', 'validation', 'test']]
    paths += [ROOT / 'data/processed/model_runs/20261005T185700_73caf4be66/predictions_validation.parquet']
    for previous in [LOCKED_SEED42, LOCKED_SEED43]:
        if previous.is_dir():
            paths.extend(previous.rglob('*'))
            audit = read(previous / 'preflight.json')
            paths.extend((ROOT / audit['model_directory']).rglob('*'))
    return {str(p.relative_to(ROOT)): digest(p) for p in paths if p.is_file()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', type=Path)
    parser.add_argument('--evaluation-only', action='store_true')
    parser.add_argument('--evaluate-run', type=Path)
    parser.add_argument('--resume-preflight', type=Path)
    parser.add_argument('--seed', type=int, choices=[42, 43, 44], default=42)
    parser.add_argument('--baseline-run', type=Path)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.evaluation_only)
        return
    config = CONFIG.copy()
    if args.seed in [43, 44]:
        if args.baseline_run is None or args.baseline_run.resolve() != LOCKED_SEED42.resolve():
            raise ValueError('Seed 43 requires the exact locked seed-42 baseline')
        config = seed_configuration(args.baseline_run.resolve(), args.seed)
        if args.seed == 44:
            verify_seed43()
    # Fail if another invocation is running, rather than training concurrently.
    for process in psutil.process_iter(['pid', 'name', 'cmdline']):
        try:
            if (process.pid not in [os.getpid(), os.getppid()]
                    and 'python' in (process.info['name'] or '').lower()
                    and any('catboost_baseline.py' in s for s in (process.info['cmdline'] or []))):
                raise RuntimeError('Another CatBoost baseline process is running')
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    before = protected_files()
    champion = ROOT / 'models/champion_a'
    manifest = read(champion / 'manifest.json')
    assert all(digest(champion / n) == d['sha256'] for n, d in manifest['artifacts'].items())
    split = read(champion / 'split_metadata.json')
    pre = read(champion / 'preprocessing_manifest.json')
    assert pre['predictors'] == read(champion / 'feature_list.json') and len(pre['predictors']) == 108
    assert split['boundaries'] == {'train_end_date': '2019-12-31', 'validation_end_date': '2020-04-09'}
    v2 = ROOT / 'data/processed/runs' / split['run_id']
    assert all(digest(v2 / split['artifacts'][n]['path']) == split['artifacts'][n]['sha256'] for n in ['train', 'validation', 'test'])
    assert importlib.metadata.version('catboost') == '1.2.8'
    vm = psutil.virtual_memory()
    if vm.available < 5 * 2**30:
        raise RuntimeError('RESOURCE_CONSTRAINT: require 5 GiB available before full population load')
    if args.evaluate_run:
        run = args.evaluate_run.resolve()
        assert run.parent == (ROOT / 'artifacts/catboost_benchmark').resolve()
        assert read(run / 'protected_before.json') == before
        assert (run / 'training_history.json').is_file() and not (run / 'metrics.json').exists()
        audit = read(run / 'preflight.json')
        model_path = ROOT / audit['model_directory'] / 'model.cbm'
        assert model_path.is_file()
        save(run / 'evaluation_checkpoint.json', dict(model_sha256=digest(model_path),fit_called=False,
             runner_sha256=digest(Path(__file__)), reason='Recover completed model; DuckDB Parquet export replaces unavailable pandas engine'))
    elif args.resume_preflight:
        run = args.resume_preflight.resolve()
        assert run.parent == (ROOT / 'artifacts/catboost_benchmark').resolve()
        assert not (run / 'training_started.json').exists() and not (run / 'worker.log').exists()
        assert read(run / 'protected_before.json') == before
        assert read(run / 'config.json')['catboost'] == CONFIG
        save(run / 'resume_preflight.json', dict(reason='Console encoding corrected before worker launch; no training had started', runner_sha256=digest(Path(__file__))))
    else:
        run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '_' + uuid.uuid4().hex[:8]
        run = ROOT / 'artifacts/catboost_benchmark' / run_id
        models = ROOT / 'models/challengers/catboost' / run_id
        run.mkdir(parents=True, exist_ok=False)
        models.mkdir(parents=True, exist_ok=False)
        audit = dict(run_id=run_id, status='PREFLIGHT_PASS',
                     paths={n: str((v2 / split['artifacts'][n]['path']).relative_to(ROOT)) for n in ['train', 'validation', 'test']},
                     rows={n: split['splits'][n]['rows'] for n in ['train', 'validation', 'test']},
                     target='target', metadata=['case_id', 'date_decision', 'target', 'WEEK_NUM', 'MONTH'],
                     predictors=108, numeric=98, boolean=3, categorical=7,
                     boundaries=split['boundaries'], test_content_read=False, test_hash_checked=True,
                     old_catboost_checkpoint=None, champion_rescored=False,
                     runner_sha256=digest(Path(__file__)),
                     model_directory=str(models.relative_to(ROOT)),
                     champion_validation_predictions='data/processed/model_runs/20261005T185700_73caf4be66/predictions_validation.parquet',
                     available_ram_gib=vm.available / 2**30,
                     environment={n: importlib.metadata.version(n) for n in ['catboost','numpy','pandas','lightgbm','duckdb','psutil','scikit-learn']})
        audit['seed'] = args.seed
        audit['seed42_reference'] = str(LOCKED_SEED42.relative_to(ROOT)) if args.seed in [43, 44] else None
        audit['configuration_changes_from_seed42'] = {'random_seed': [42, args.seed]} if args.seed in [43, 44] else {}
        if args.seed == 44:
            audit['seed43_reference'] = str(LOCKED_SEED43.relative_to(ROOT))
            audit['stability_criteria'] = dict(scope='Heuristic within-config reproducibility, not significance or promotion',
                max_auc_range=0.003, max_ap_range=0.003,
                max_brier_range=0.0005, max_logloss_range=0.003, max_ece_range=0.002,
                near_cap_iteration_one_based=570,
                rule='STABLE if all five metric ranges meet bounds; otherwise UNSTABLE. Criteria fixed before seed44 training.')
        save(run / 'preflight.json', audit)
        save(run / 'protected_before.json', before)
        save(run / 'config.json', dict(catboost=config, comparison='Stored frozen champion predictions only',
                                     imbalance_policy='Unweighted Logloss, same probability objective as champion; no resampling',
                                     resource=dict(min_available_gib=1.5,max_system_percent=90,max_tree_rss_gib=4.5,sample_seconds=1),
                                     validation_selection='AUC early stopping; no tuning or seed selection', test_enabled=False))
        save(run / 'feature_list.json', pre['predictors'])
        save(run / 'categorical_features.json', pre['categorical_features'])
        save(run / 'preprocessing.json', dict(fit_scope='Reuse immutable TRAIN vocabulary; no new fit',
             vocabulary=pre['categorical_vocabulary'], numeric='float32, NaN native Min, no scaling/imputation',
             known_categories='v: prefix + original literal', missing_and_unseen='m: single shared token',
             reason='Same known category partition and missing/unseen collapse as champion'))
    print('RUN_DIRECTORY', run, flush=True)
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', PYTHONIOENCODING='utf-8')
    started = time.monotonic()
    peak_rss, peak_system, minimum_available = 0, vm.percent, vm.available
    reason = None
    phase_prefix = 'evaluation_' if args.evaluate_run else ''
    with (run / (phase_prefix + 'worker.log')).open('x', encoding='utf-8') as log, (run / (phase_prefix + 'resources.jsonl')).open('x', encoding='utf-8') as resource:
        command = [sys.executable, '-u', str(Path(__file__).resolve()), '--worker', str(run)]
        if args.evaluate_run:
            command.append('--evaluation-only')
        child = subprocess.Popen(command,
                                 cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                 creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        proc = psutil.Process(child.pid)
        last_print = 0
        while child.poll() is None:
            vm = psutil.virtual_memory()
            tree = [proc]
            try:
                tree += proc.children(recursive=True)
            except psutil.NoSuchProcess:
                pass
            rss = 0
            for item in tree:
                try:
                    rss += item.memory_info().rss
                except psutil.NoSuchProcess:
                    pass
            peak_rss = max(peak_rss, rss)
            peak_system = max(peak_system, vm.percent)
            minimum_available = min(minimum_available, vm.available)
            elapsed = time.monotonic() - started
            resource.write(json.dumps(dict(seconds=elapsed,tree_rss=rss,system_percent=vm.percent,available=vm.available)) + '\n')
            resource.flush()
            if elapsed - last_print >= 25:
                print(f'MONITOR seconds={elapsed:.0f} RSS={rss/2**30:.2f}GiB system={vm.percent}% available={vm.available/2**30:.2f}GiB', flush=True)
                last_print = elapsed
            if vm.available < MIN_AVAILABLE or vm.percent >= MAX_SYSTEM_PERCENT or rss > MAX_TREE_RSS:
                reason = 'RESOURCE_CONSTRAINT'
                # Kill only this worker tree; preserve every partial artifact.
                for item in reversed(tree):
                    try:
                        item.terminate()
                    except psutil.NoSuchProcess:
                        pass
                child.wait()
                break
            time.sleep(1)
        code = child.wait()
    unchanged = protected_files() == before
    save(run / (phase_prefix + 'protected_after.json'), dict(unchanged=unchanged,sha256=protected_files()))
    if args.evaluate_run:
        unchanged = unchanged and digest(model_path) == read(run / 'evaluation_checkpoint.json')['model_sha256']
    completed = code == 0 and (run / 'metrics.json').is_file() and unchanged
    status = 'VALIDATION_COMPLETE' if completed else (reason or 'FAILED')
    save(run / (phase_prefix + 'completion.json'), dict(status=status,exit_code=code,protected_unchanged=unchanged,
         peak_worker_tree_rss_gib=peak_rss / 2**30,peak_system_memory_percent=peak_system,
         minimum_available_gib=minimum_available / 2**30,total_seconds=time.monotonic()-started,
         test_evaluated=False, other_seeds_run=False))
    print('STATUS', status, flush=True)
    if not completed:
        raise SystemExit(1)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
