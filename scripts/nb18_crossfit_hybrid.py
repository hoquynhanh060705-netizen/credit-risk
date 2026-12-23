"""Fixed five-fold OOF experiment; resume safely, stop at VALIDATION."""
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import duckdb
import lightgbm as lgb
import numpy as np

from nb17_hybrid_experiment import read, write, digest, metrics, passes, RULES
from credit_risk.baseline import load_matrix
from credit_risk.experiments.previous_set_data import initialize_inputs, prepare_split, load_arrays
from credit_risk.experiments.previous_set_experiment import cached_baseline
from credit_risk.experiments.hybrid import check_ids, combine, extract_embeddings, require_development_split
from credit_risk.experiments.crossfit import make_folds, place_oof, finish_oof, fit_encoder, array_hash

OUT = ROOT / 'artifacts'
STAGE = ROOT / 'data/processed/nb18_crossfit_runs/20261006_crossfit_5fold'
OLD = ROOT / 'data/processed/nb17_hybrid_runs/20261006_honest_encoder'
NB15 = ROOT / 'data/processed/previous_set_runs/20261006_previous_set_v2_cpu'
MODEL = ROOT / 'data/processed/model_runs/20261005T185700_73caf4be66'
V2 = ROOT / 'data/processed/runs/20261005T182032_dbf4896212'
SEEDS = (42, 43, 44)


def atomic_json(path, value):
    temporary = path.with_suffix('.tmp')
    write(temporary, value)
    temporary.replace(path)


def load_cache(preprocessing):
    cache = STAGE / 'cache'
    cache.mkdir(exist_ok=True)
    marker = cache / 'complete.json'
    if not marker.exists():
        con = duckdb.connect()
        con.execute('SET threads=2')
        con.execute("SET memory_limit='2GB'")
        model_dir, v2, baseline, run = initialize_inputs(con, ROOT)
        meta = {}
        for split in ('train', 'validation'):
            require_development_split(split)
            meta[split] = prepare_split(con, v2/(split+'.parquet'), split, run)
            data = load_arrays(con, split, meta[split], preprocessing)
            for name in ('numeric', 'categorical', 'counts', 'offsets', 'y'):
                np.save(cache/f'{split}_{name}.npy', data[name])
            np.save(cache/f'{split}_ids.npy', meta[split].case_id.to_numpy())
            del data
        score_a = cached_baseline(con, model_dir, 'validation', meta['validation'], baseline)
        np.save(cache/'baseline_validation.npy', score_a)
        a_prep = read(MODEL/'preprocessing_manifest.json')
        for split in ('train', 'validation'):
            con.read_parquet(str(v2/(split+'.parquet'))).create_view('input_'+split, replace=True)
            matrix, matrix_meta = load_matrix(con, split, a_prep['predictors'], a_prep['categorical_vocabulary'])
            if not matrix_meta.equals(meta[split][['case_id', 'date_decision', 'target']]):
                raise ValueError('A/history row alignment failed')
            np.save(cache/f'{split}_a.npy', matrix)
        con.close()
        atomic_json(marker, {p.name: digest(p) for p in cache.glob('*.npy')})
    hashes = read(marker)
    if any(digest(cache/p) != value for p, value in hashes.items()):
        raise ValueError('Cached arrays changed')
    def arr(split, name):
        return np.load(cache/f'{split}_{name}.npy', mmap_mode='r')
    raw = {split: {name: arr(split, name) for name in ('numeric', 'categorical', 'counts', 'offsets')}
           for split in ('train', 'validation')}
    return raw, arr('train', 'y'), arr('validation', 'y'), arr('train', 'ids'), arr('validation', 'ids'), arr('train', 'a'), arr('validation', 'a'), arr('baseline', 'validation')


def choose_decision(decisions, rows, old_rows):
    if all(d['accepted'] for d in decisions):
        return 'CROSSFIT_HYBRID_VALIDATION_ACCEPTED'
    new_auc = [r['roc_auc'] for r in rows if r['segment']=='OVERALL' and r['model']=='NB18_Hybrid']
    old_auc = [r['roc_auc'] for r in old_rows if r['segment']=='OVERALL' and r['model']=='Hybrid']
    if np.mean(new_auc) <= np.mean(old_auc) and np.std(new_auc) >= np.std(old_auc):
        return 'CROSSFIT_DOES_NOT_RESOLVE_HYBRID_INSTABILITY'
    if all(d['overall_auc_gain'] > 0 for d in decisions):
        return 'CROSSFIT_HYBRID_SIGNAL_PRESENT_BUT_INSUFFICIENT'
    return 'CROSSFIT_HYBRID_NOT_BETTER_THAN_A'


def main():
    old_protocol = read(OLD/'protocol.json')
    if old_protocol['rules'] != RULES or old_protocol['seeds'] != list(SEEDS):
        raise ValueError('NB17 acceptance or seed policy differs')
    if read(OUT/'nb16_pit_audit.json')['decision'] != 'PROVIDER_AS_OF_SNAPSHOT_SUPPORTED':
        raise ValueError('NB16 snapshot gate failed')
    preprocessing = read(NB15/'preprocessing.json')
    a_prep = read(MODEL/'preprocessing_manifest.json')
    a_config = read(MODEL/'model_config.json')
    params = dict(a_config['lightgbm'], n_estimators=a_config['best_iteration'])
    protected_paths = [OUT/'nb16_pit_audit.json', OUT/'nb17_validation_metrics.json', OLD/'protocol.json',
        NB15/'preprocessing.json', NB15/'candidate_lock.json', NB15/'model.pt', MODEL/'preprocessing_manifest.json',
        MODEL/'model_config.json', MODEL/'model_run_manifest.json', V2/'train.parquet', V2/'validation.parquet',
        ROOT/'data/raw/train_base.parquet', ROOT/'data/raw/train_applprev_1_0.parquet', ROOT/'data/raw/train_applprev_1_1.parquet']
    protected = {str(p.relative_to(ROOT)): digest(p) for p in protected_paths}
    protocol = dict(seeds=list(SEEDS), folds=5, fold_strategy='StratifiedKFold shuffle=True random_state=seed',
        rules=old_protocol['rules'], encoder=old_protocol['architecture'], encoder_epochs=old_protocol['encoder_epochs'],
        preprocessing_sha256=digest(NB15/'preprocessing.json'), embedding_dimensions=66,
        feature_count=108, hybrid=params, same_initialization_within_seed=True,
        basis_alignment=False, target_isolation=True, test_access=False, protected_inputs=protected,
        source_sha256={p: digest(ROOT/p) for p in ['scripts/nb18_crossfit_hybrid.py',
            'src/credit_risk/experiments/crossfit.py', 'src/credit_risk/experiments/hybrid.py',
            'src/credit_risk/experiments/previous_set_model.py', 'scripts/nb17_hybrid_experiment.py']})
    STAGE.mkdir(parents=True, exist_ok=True)
    path = STAGE/'protocol.json'
    if path.exists() and read(path) != protocol:
        raise ValueError('Resume refused: code, inputs or protocol changed')
    if not path.exists():
        atomic_json(path, protocol)
    protocol_hash = digest(path)
    raw, y_train, y_val, train_ids, val_ids, x_train, x_val, score_a = load_cache(preprocessing)
    check_ids(train_ids); check_ids(val_ids)
    if np.intersect1d(train_ids, val_ids).size or len(train_ids) != 1070762 or len(val_ids) != 226794:
        raise ValueError('TRAIN/VALIDATION isolation or population mismatch')
    names = a_prep['predictors']
    if len(names) != 108:
        raise ValueError('Locked feature count differs')
    categorical = [names.index(x) for x in a_prep['categorical_features']]
    counts = raw['validation']['counts']
    masks = {'OVERALL': np.ones(len(y_val), dtype=bool), 'NO_HISTORY': counts==0,
             '1-2': (counts>=1)&(counts<=2), '3-4': (counts>=3)&(counts<=4),
             '5-7': (counts>=5)&(counts<=7), '8+': counts>=8}
    old_result = read(OUT/'nb17_validation_metrics.json')
    manifest_path = OUT/'nb18_fold_manifest.json'
    manifest = read(manifest_path) if manifest_path.exists() else dict(protocol_sha256=protocol_hash, seeds={},
        train_cases=len(train_ids), validation_cases=len(val_ids), encoder_fits_planned=18,
        embedding_dimension=66, fold_count=5, test_evaluated=False)
    if manifest['protocol_sha256'] != protocol_hash:
        raise ValueError('Fold manifest belongs to different protocol')
    rows, decisions = [], []
    for seed in SEEDS:
        directory = STAGE/f'seed_{seed}'
        directory.mkdir(exist_ok=True)
        assignment = make_folds(train_ids, y_train, seed)
        fold_path = directory/'folds.npy'
        if fold_path.exists():
            if not np.array_equal(np.load(fold_path), assignment):
                raise ValueError('Persisted fold assignment differs')
        else:
            np.save(fold_path, assignment)
        manifest['seeds'][str(seed)] = dict(fold_assignment=str(fold_path.relative_to(ROOT)),
            assignment_sha256=digest(fold_path), train_ids_sha256=array_hash(train_ids), folds=[])
        oof_path = directory/'oof.npy'
        oof = np.lib.format.open_memmap(oof_path, mode='r+' if oof_path.exists() else 'w+',
                                      dtype=np.float32, shape=(len(train_ids), 66))
        coverage = np.zeros(len(train_ids), dtype=np.uint8)
        for fold in range(5):
            holdout, fit = np.flatnonzero(assignment==fold), np.flatnonzero(assignment!=fold)
            if np.intersect1d(train_ids[fit], train_ids[holdout]).size:
                raise ValueError('Encoder fit and encoded holdout overlap')
            checkpoint = directory/f'fold_{fold}.pt'
            receipt = directory/f'fold_{fold}.json'
            scope = dict(fold=fold, encoder_train=len(fit), holdout=len(holdout),
                         fit_ids_sha256=array_hash(train_ids[fit]), holdout_ids_sha256=array_hash(train_ids[holdout]))
            if receipt.exists():
                complete = read(receipt)
                if complete['scope'] != scope or complete['checkpoint_sha256'] != digest(checkpoint) or complete['embedding_sha256'] != array_hash(oof[holdout]):
                    raise ValueError('Completed fold artifacts changed')
                coverage[holdout] = 1
                status = 'cached'
            else:
                model = fit_encoder(raw['train'], fit, y_train[fit], preprocessing, protocol['encoder'], seed,
                                    checkpoint, epochs=protocol['encoder_epochs'], protocol_hash=protocol_hash)
                embeddings = extract_embeddings(model, raw['train'], holdout)
                place_oof(oof, coverage, holdout, embeddings)
                oof.flush()
                complete = dict(scope=scope, checkpoint_sha256=digest(checkpoint), embedding_sha256=array_hash(embeddings), status='complete')
                atomic_json(receipt, complete)
                status = 'complete'
            manifest['seeds'][str(seed)]['folds'].append(complete)
            atomic_json(manifest_path, manifest)
            print(f'seed={seed} fold={fold+1}/5 encoder_train={len(fit)} holdout={len(holdout)} status={status}', flush=True)
        finish_oof(oof, coverage)
        full_path = directory/'full_train.pt'
        val_path = directory/'validation_embeddings.npy'
        val_receipt = directory/'validation_embeddings.json'
        if val_receipt.exists():
            saved = read(val_receipt)
            if saved['checkpoint_sha256'] != digest(full_path) or saved['embeddings_sha256'] != digest(val_path):
                raise ValueError('Full-TRAIN encoder/validation embedding changed')
        else:
            model = fit_encoder(raw['train'], np.arange(len(train_ids)), y_train, preprocessing, protocol['encoder'],
                                seed, full_path, epochs=protocol['encoder_epochs'], protocol_hash=protocol_hash)
            np.save(val_path, extract_embeddings(model, raw['validation'], np.arange(len(val_ids))))
            atomic_json(val_receipt, dict(checkpoint_sha256=digest(full_path), embeddings_sha256=digest(val_path)))
        emb_val = np.load(val_path, mmap_mode='r')
        prediction_path = directory/'validation_predictions.npy'
        head_receipt = directory/'head.json'
        head_path = directory/'hybrid.txt'
        if head_receipt.exists():
            saved = read(head_receipt)
            if saved['model_sha256'] != digest(head_path) or saved['predictions_sha256'] != digest(prediction_path):
                raise ValueError('Cached Hybrid head changed')
            score = np.load(prediction_path)
        else:
            joined = combine(x_train, train_ids, oof, train_ids)
            val_joined = combine(x_val, val_ids, emb_val, val_ids)
            head = lgb.LGBMClassifier(**dict(params, random_state=seed))
            head.fit(joined, y_train, feature_name=names+[f'ds_embedding_{i}' for i in range(66)], categorical_feature=categorical)
            score = head.predict_proba(val_joined)[:, 1]
            head_path.write_text(head.booster_.model_to_string(), encoding='utf-8')
            np.save(prediction_path, score)
            atomic_json(head_receipt, dict(model_sha256=digest(head_path), predictions_sha256=digest(prediction_path)))
            del joined, val_joined, head
        current = {}
        old = {(r['segment']): r for r in old_result['rows'] if r['seed']==seed and r['model']=='Hybrid'}
        for segment, mask in masks.items():
            for name, scores in [('A', score_a), ('NB18_Hybrid', score)]:
                value = metrics(y_val[mask], scores[mask])
                rows.append(dict(seed=seed, model=name, split='validation', segment=segment, n_cases=int(mask.sum()), **value))
                current[name, segment] = value
            rows.append(dict(seed=seed, model='NB17_Hybrid', split='validation', segment=segment,
                             n_cases=int(mask.sum()), **{k:old[segment][k] for k in ('roc_auc','ap','brier','log_loss')}))
        a, h, a8, h8 = [current[x] for x in [('A','OVERALL'),('NB18_Hybrid','OVERALL'),('A','8+'),('NB18_Hybrid','8+')]]
        decisions.append(dict(seed=seed, accepted=passes(a,h,a8,h8), overall_auc_gain=h['roc_auc']-a['roc_auc'],
             overall_ap_gain=h['ap']-a['ap'], brier_delta=h['brier']-a['brier'], log_loss_delta=h['log_loss']-a['log_loss'],
             depth8_auc_gain=h8['roc_auc']-a8['roc_auc'], depth8_ap_gain=h8['ap']-a8['ap']))
        manifest['seeds'][str(seed)]['status'] = 'complete'
        atomic_json(manifest_path, manifest)
        atomic_json(STAGE/'progress.json', dict(decisions=decisions))
        print(f'seed={seed} validation_auc_gain={decisions[-1]["overall_auc_gain"]:.6f} accepted={decisions[-1]["accepted"]}', flush=True)
    if any(digest(ROOT/p) != h for p,h in protected.items()):
        raise ValueError('Protected inputs or prior artifacts changed')
    decision = choose_decision(decisions, rows, old_result['rows'])
    means = [dict(model=model,segment=segment,**{k:float(np.mean([r[k] for r in rows if r['model']==model and r['segment']==segment])) for k in ('roc_auc','ap','brier','log_loss')})
             for segment in masks for model in ('A','NB17_Hybrid','NB18_Hybrid')]
    result = dict(decision=decision, rows=rows, mean_metrics=means, seed_decisions=decisions, test_evaluated=False,
                  candidate_locked=False, protocol_sha256=protocol_hash,
                  interpretation_limitation='Independent encoder bases are not guaranteed aligned; TRAIN utilization is not the sole possible explanation')
    with (OUT/'nb18_validation_metrics.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    atomic_json(OUT/'nb18_validation_metrics.json', result)
    lines=['# NB18 cross-fitted Hybrid', '', '**'+decision+'**', '',
           'Five stratified folds per seed; 18 encoder fits; all original TRAIN cases fit the Hybrid head. '
           '66D embedding + 108 A features. Fixed NB17 acceptance, no tuning, no TEST.', '',
           '| Seed | Overall AUC gain vs A | AP gain | Brier delta | Log-loss delta | 8+ AUC gain | 8+ AP gain | Pass |',
           '|---|---:|---:|---:|---:|---:|---:|---|']
    lines += [f'| {d["seed"]} | {d["overall_auc_gain"]:.6f} | {d["overall_ap_gain"]:.6f} | {d["brier_delta"]:.6f} | {d["log_loss_delta"]:.6f} | {d["depth8_auc_gain"]:.6f} | {d["depth8_ap_gain"]:.6f} | {d["accepted"]} |' for d in decisions]
    lines += ['', '## Arithmetic mean metrics (not an ensemble)', '', '| Segment | Model | AUC | AP | Brier | Log loss |', '|---|---|---:|---:|---:|---:|']
    lines += [f'| {m["segment"]} | {m["model"]} | {m["roc_auc"]:.6f} | {m["ap"]:.6f} | {m["brier"]:.6f} | {m["log_loss"]:.6f} |' for m in means]
    for model in ('NB17_Hybrid','NB18_Hybrid'):
        values=[r['roc_auc'] for r in rows if r['model']==model and r['segment']=='OVERALL']
        lines += ['', f'{model}: AUC population SD={np.std(values):.6f}; range={np.ptp(values):.6f}.']
    lines += ['', 'Leakage invariants and OOF coverage are asserted. The persisted fold assignments and receipts '
              'provide scope/embedding/checkpoint hashes. Equal initialization does not guarantee aligned '
              'neural coordinates; encoder basis variation and training-size shift can confound a TRAIN-utilization explanation.',
              'Candidate is eligible for a separate one-time TEST evaluation.' if decision=='CROSSFIT_HYBRID_VALIDATION_ACCEPTED' else 'No candidate lock or TEST evaluation is performed.', '']
    (OUT/'nb18_summary.md').write_text('\n'.join(lines),encoding='utf-8')
    atomic_json(STAGE/'result.json', result)
    print(decision,flush=True)


if __name__ == '__main__':
    main()
