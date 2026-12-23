"""Reproduce the pinned A baseline once; publish only after parity gates pass."""
import os
for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '2'

from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import uuid
import argparse

import duckdb
import lightgbm as lgb
import numpy as np

from credit_risk.artifacts import sha256
from credit_risk.baseline import load_matrix, probability_metrics, train_vocabularies
from credit_risk.replay.pipeline import read_json, write_json

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT/'data/processed/model_runs/20261005T185700_73caf4be66'
V2 = ROOT/'data/processed/runs/20261005T182032_dbf4896212'
PARAMS = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=200,
              random_state=42, n_jobs=2, deterministic=True, force_col_wise=True,
              verbosity=-1, class_weight=None)
# Fixed before fitting; numerical roundoff only, not permission for model changes.
PREDICTION_ATOL = 1e-12
METRIC_ATOL = 1e-12


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare_predictions(ids, targets, scores, cached):
    require(np.array_equal(ids, cached.case_id.to_numpy()), 'Cached case order/population mismatch')
    require(np.array_equal(targets, cached.y_true.to_numpy()), 'Cached target mismatch')
    expected = cached.y_score.to_numpy()
    difference = np.abs(scores-expected)
    require(np.isfinite(scores).all() and np.allclose(scores, expected, rtol=0, atol=PREDICTION_ATOL),
            f'Prediction parity failed: max_absolute_error={difference.max()}')
    return {'rows': len(scores), 'exact_equal': bool(np.array_equal(scores, expected)),
            'max_absolute_error': float(difference.max()), 'mean_absolute_error': float(difference.mean()),
            'atol': PREDICTION_ATOL, 'rtol': 0}


def main():
    champion = ROOT/'models/champion_a'
    require(not champion.exists(), 'Champion already exists; reproduction refuses to overwrite')
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:10]
    audit_dir = ROOT/'data/processed/champion_a_reproduction'/run_id
    audit_dir.mkdir(parents=True)
    report = {'status': 'RUNNING', 'run_id': run_id, 'started_at': datetime.now(timezone.utc).isoformat(),
              'baseline_run_id': BASELINE.name, 'v2_run_id': V2.name, 'parameters': PARAMS,
              'prediction_atol': PREDICTION_ATOL, 'metric_atol': METRIC_ATOL,
              'publication': None, 'parity': {}, 'metrics': {}, 'metric_differences': {}}
    write_json(audit_dir/'verification.json', report)
    try:
        manifest = read_json(BASELINE/'model_run_manifest.json')
        config = read_json(BASELINE/'model_config.json')
        pre = read_json(BASELINE/'preprocessing_manifest.json')
        selection = read_json(V2/'selection_manifest.json')
        splits_manifest = read_json(V2/'run_manifest.json')
        require(manifest['status'] == 'SUCCESS' and manifest['preferred_baseline'] == 'lightgbm', 'Baseline not locked A')
        require(manifest['input_v2_run_id'] == V2.name, 'Wrong V2 input')
        require(config['lightgbm'] == PARAMS and config['seed'] == 42 and config['best_iteration'] == 234,
                'Baseline configuration changed')
        require(pre['predictors'] == selection['selected_predictors'] and len(pre['predictors']) == 108,
                '108-feature order mismatch')
        require({p: version(p) for p in manifest['packages']} == manifest['packages'], 'Package versions changed')
        protected = {}
        for rel, expected in manifest['source_sha256'].items():
            path = ROOT/rel
            require(sha256(path) == expected, 'Input hash mismatch: '+rel)
            protected[str(path)] = expected
        for name in ('predictions_validation', 'predictions_test', 'metrics_summary', 'preprocessing_manifest', 'model_config', 'model_lock'):
            entry = manifest['artifacts'][name]
            path = BASELINE/entry['path']
            require(sha256(path) == entry['sha256'], 'Reference artifact hash mismatch: '+name)
            protected[str(path)] = entry['sha256']
        for path in [ROOT/'src/credit_risk/baseline.py', ROOT/'notebooks/13_baseline_ml_evaluation_v2.ipynb']:
            protected[str(path)] = sha256(path)
        report['packages'] = manifest['packages']
        report['protected_sha256'] = protected
        with duckdb.connect() as con:
            con.execute("SET memory_limit='1GB'")
            con.execute('SET threads=2')
            for split in ('train', 'validation', 'test'):
                con.read_parquet(str(V2/(split+'.parquet'))).create_view('input_'+split)
            vocabulary = train_vocabularies(con, 'input_train', pre['categorical_features'])
            require(vocabulary == pre['categorical_vocabulary'], 'TRAIN vocabulary mismatch')
            predictors = pre['predictors']
            cat_indices = [i for i, p in enumerate(predictors) if p in vocabulary]
            print('[INPUT VERIFIED] 108 locked features, unchanged splits/vocabulary/package versions', flush=True)
            x_train, meta_train = load_matrix(con, 'train', predictors, vocabulary)
            x_validation, meta_validation = load_matrix(con, 'validation', predictors, vocabulary)
            require(len(meta_train) == 1070762 and len(meta_validation) == 226794, 'Split row count changed')
            model = lgb.LGBMClassifier(**PARAMS)
            print('[REPRODUCE] original A fit, seed=42, early stopping patience=30', flush=True)
            model.fit(x_train, meta_train.target.to_numpy(dtype=np.int8), feature_name=predictors,
                      categorical_feature=cat_indices,
                      eval_set=[(x_validation, meta_validation.target.to_numpy(dtype=np.int8))],
                      eval_metric='average_precision',
                      callbacks=[lgb.early_stopping(30, first_metric_only=True, verbose=False)])
            report['best_iteration'] = int(model.best_iteration_)
            report['evaluation_metric_order'] = list(model.evals_result_['valid_0'])
            require(model.best_iteration_ == config['best_iteration'], 'Best iteration mismatch')
            require(report['evaluation_metric_order'] == config['evaluation_metric_order'], 'Evaluation setup mismatch')
            old_metrics = con.execute("SELECT * FROM read_parquet(?) WHERE model='lightgbm'", [str(BASELINE/'metrics_summary.parquet')]).df()
            serialized = model.booster_.model_to_string(num_iteration=model.best_iteration_)
            restored = lgb.Booster(model_str=serialized)
            for split in ('train', 'validation', 'test'):
                if split == 'train':
                    matrix, meta = x_train, meta_train
                elif split == 'validation':
                    matrix, meta = x_validation, meta_validation
                else:
                    matrix, meta = load_matrix(con, split, predictors, vocabulary)
                    require(len(meta) == 229103, 'TEST row count changed')
                scores = model.predict_proba(matrix)[:, 1]
                require(np.array_equal(scores, restored.predict(matrix, num_threads=2)), 'Serialized booster parity failed')
                if split != 'train':
                    cached = con.execute("SELECT case_id,y_true,y_score FROM read_parquet(?) WHERE model='lightgbm' ORDER BY case_id",
                                         [str(BASELINE/('predictions_'+split+'.parquet'))]).df()
                    report['parity'][split] = compare_predictions(meta.case_id.to_numpy(), meta.target.to_numpy(), scores, cached)
                metrics = probability_metrics(meta.target.to_numpy(), scores)
                reference = old_metrics[old_metrics.split == split].iloc[0]
                differences = {k: abs(float(value)-float(reference[k])) for k, value in metrics.items()}
                require(all(d <= METRIC_ATOL for d in differences.values()), 'Metric parity failed: '+split)
                report['metrics'][split] = metrics
                report['metric_differences'][split] = differences
                print(f'[PARITY PASS] {split} metrics={metrics}', flush=True)
            require(all(sha256(path) == expected for path, expected in protected.items()), 'Protected inputs changed')
            # No disk model weights are written before ALL comparison gates succeed.
            staging = ROOT/'models'/('.champion_a_'+run_id)
            staging.mkdir(parents=True, exist_ok=False)
            (staging/'model.txt').write_text(serialized, encoding='utf-8')
            require(np.array_equal(model.predict_proba(x_validation)[:, 1],
                                   lgb.Booster(model_str=(staging/'model.txt').read_text(encoding='utf-8')).predict(x_validation, num_threads=2)),
                    'Disk model roundtrip parity failed')
            for filename, value in [('feature_list.json', predictors), ('training_config.json', config),
                                    ('preprocessing_manifest.json', pre), ('split_metadata.json', splits_manifest),
                                    ('metrics.json', report['metrics'])]:
                write_json(staging/filename, value)
            model_hash = sha256(staging/'model.txt')
            model_version = 'champion_a_'+BASELINE.name+'_'+model_hash[:12]
            report.update(status='VERIFIED', finished_at=datetime.now(timezone.utc).isoformat(),
                          model_version=model_version, publication=str(champion))
            write_json(staging/'verification.json', report)
            write_json(staging/'manifest.json', {'status': 'VERIFIED', 'model_version': model_version,
                'baseline_run_id': BASELINE.name, 'reproduction_run_id': run_id,
                'artifacts': {p.name: {'sha256': sha256(p), 'size': p.stat().st_size} for p in staging.iterdir() if p.is_file()}})
            staging.rename(champion)
        write_json(audit_dir/'verification.json', report)
        print('[CHAMPION PUBLISHED] '+str(champion), flush=True)
    except Exception as exc:
        report.update(status='FAILED', error=str(exc), finished_at=datetime.now(timezone.utc).isoformat())
        write_json(audit_dir/'verification.json', report)
        raise


def resume_publication(run_id):
    """Recover only a verified fit interrupted by the Windows Unicode loader."""
    require(Path(run_id).name == run_id, 'Invalid run ID')
    audit = ROOT/'data/processed/champion_a_reproduction'/run_id/'verification.json'
    report = read_json(audit)
    require(report['status'] == 'FAILED' and 'Could not open' in report.get('error', ''), 'Not a Unicode publication failure')
    require(report['best_iteration'] == 234 and set(report['parity']) == {'validation', 'test'}, 'Fit was not verified')
    require(all(v['max_absolute_error'] <= PREDICTION_ATOL for v in report['parity'].values()), 'Parity failed')
    require(all(d <= METRIC_ATOL for v in report['metric_differences'].values() for d in v.values()), 'Metric parity failed')
    require(all(sha256(p) == h for p, h in report['protected_sha256'].items()), 'Protected inputs changed')
    require({p: version(p) for p in report['packages']} == report['packages'], 'Packages changed')
    champion = ROOT/'models/champion_a'
    require(not champion.exists(), 'Champion exists')
    staging = ROOT/'models'/('.champion_a_'+run_id)
    booster = lgb.Booster(model_str=(staging/'model.txt').read_text(encoding='utf-8'))
    pre = read_json(BASELINE/'preprocessing_manifest.json')
    require(booster.feature_name() == pre['predictors'] and booster.current_iteration() == 234, 'Staged model schema/iteration mismatch')
    with duckdb.connect() as con:
        con.execute('SET threads=2')
        for split in ('validation', 'test'):
            con.read_parquet(str(V2/(split+'.parquet'))).create_view('input_'+split)
            matrix, meta = load_matrix(con, split, pre['predictors'], pre['categorical_vocabulary'])
            scores = booster.predict(matrix, num_threads=2)
            cached = con.execute("SELECT case_id,y_true,y_score FROM read_parquet(?) WHERE model='lightgbm' ORDER BY case_id",
                                 [str(BASELINE/('predictions_'+split+'.parquet'))]).df()
            report['parity'][split] = compare_predictions(meta.case_id.to_numpy(), meta.target.to_numpy(), scores, cached)
    for filename, value in [('feature_list.json', pre['predictors']),
        ('training_config.json', read_json(BASELINE/'model_config.json')), ('preprocessing_manifest.json', pre),
        ('split_metadata.json', read_json(V2/'run_manifest.json')), ('metrics.json', report['metrics'])]:
        write_json(staging/filename, value)
    report['publication_recovery'] = report.pop('error')
    report.update(status='VERIFIED', finished_at=datetime.now(timezone.utc).isoformat(),
        model_version='champion_a_'+BASELINE.name+'_'+sha256(staging/'model.txt')[:12], publication=str(champion))
    write_json(staging/'verification.json', report)
    write_json(staging/'manifest.json', {'status': 'VERIFIED', 'model_version': report['model_version'],
        'baseline_run_id': BASELINE.name, 'reproduction_run_id': run_id,
        'artifacts': {p.name: {'sha256': sha256(p), 'size': p.stat().st_size} for p in staging.iterdir() if p.is_file()}})
    staging.rename(champion)
    write_json(audit, report)
    print('[CHAMPION PUBLISHED WITHOUT REFITTING] '+str(champion), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume-publication')
    args = parser.parse_args()
    resume_publication(args.resume_publication) if args.resume_publication else main()
