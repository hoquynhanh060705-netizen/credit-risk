"""One fixed TRAIN/VALIDATION experiment; deliberately has no TEST evaluator."""
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import duckdb
import lightgbm as lgb
import numpy as np
import torch

from credit_risk.baseline import load_matrix
from credit_risk.experiments.previous_set_data import initialize_inputs, prepare_split, load_arrays
from credit_risk.experiments.previous_set_model import seed_everything, make_model, batch_logits
from credit_risk.experiments.previous_set_experiment import cached_baseline
from credit_risk.experiments.hybrid import check_isolation, combine, extract_embeddings, require_development_split
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss

OUT = ROOT / 'artifacts'
STAGE = ROOT / 'data/processed/nb17_hybrid_runs/20261006_honest_encoder'
NB15 = ROOT / 'data/processed/previous_set_runs/20261006_previous_set_v2_cpu'
SEEDS = (42, 43, 44)
RULES = dict(min_auc_gain=0.002, max_relative_ap_drop=0.01,
             max_relative_brier_increase=0.02, max_relative_log_loss_increase=0.02,
             min_8plus_auc_gain=0.0, policy='All three seeds must pass; no best-seed selection',
             interpretation='Research heuristics, not significance tests')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    path.write_text(json.dumps(value, indent=2)+'\n', encoding='utf-8')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(y, score):
    return dict(roc_auc=float(roc_auc_score(y, score)), ap=float(average_precision_score(y, score)),
                brier=float(brier_score_loss(y, score)), log_loss=float(log_loss(y, score, labels=[0, 1])))


def passes(a, h, a8, h8):
    return (h['roc_auc']-a['roc_auc'] >= RULES['min_auc_gain'] and
            h['ap'] >= a['ap']*(1-RULES['max_relative_ap_drop']) and
            h['brier'] <= a['brier']*(1+RULES['max_relative_brier_increase']) and
            h['log_loss'] <= a['log_loss']*(1+RULES['max_relative_log_loss_increase']) and
            h8['roc_auc']-a8['roc_auc'] > RULES['min_8plus_auc_gain'])


def main():
    audit = read(OUT / 'nb16_pit_audit.json')
    if audit['decision'] != 'PROVIDER_AS_OF_SNAPSHOT_SUPPORTED':
        raise ValueError('NB16 provider snapshot gate failed')
    if STAGE.exists() and (list(STAGE.glob('encoder_*.pt')) or (STAGE / 'result.json').exists()):
        raise ValueError('NB17 fitted run already exists; no automatic rerun or overwrite')
    lock = read(NB15 / 'candidate_lock.json')
    prep = read(NB15 / 'preprocessing.json')
    if digest(NB15 / 'preprocessing.json') != lock['preprocessing_sha256'] or prep != lock['preprocessing_config']:
        raise ValueError('NB15 preprocessing changed')
    primary = read(NB15 / 'candidate_results.json')['B']
    if isinstance(primary, dict):
        primary = list(primary.values())
    chosen = [x for x in primary if x['configuration'] == lock['architecture']['B']['configuration'] and x['seed'] == 42][0]
    epochs = chosen['best_epoch']
    STAGE.mkdir(parents=True, exist_ok=True)
    protocol = dict(seeds=list(SEEDS), rules=RULES, encoder_epochs=epochs,
          architecture=lock['architecture']['B']['configuration'], encoder_fraction=0.20,
          partition='Earliest whole TRAIN decision dates for encoder; remaining dates for hybrid head',
          preprocessing='Reuse immutable NB15 full-TRAIN covariate preprocessing; no VALIDATION fit',
          test_access=False, nb16_sha256=digest(OUT / 'nb16_pit_audit.json'))
    if (STAGE / 'protocol.json').exists() and read(STAGE / 'protocol.json') != protocol:
        raise ValueError('Refuse setup restart under a changed protocol')
    write(STAGE / 'protocol.json', protocol)
    con = duckdb.connect()
    con.execute("SET threads=2")
    con.execute("SET memory_limit='2GB'")
    model_dir, v2, baseline, run = initialize_inputs(con, ROOT)
    meta = {}
    for split in ('train', 'validation'):
        require_development_split(split)
        meta[split] = prepare_split(con, v2 / (split+'.parquet'), split, run)
    train, validation = [load_arrays(con, s, meta[s], prep) for s in ('train', 'validation')]
    dates = meta['train'].date_decision.to_numpy().astype('datetime64[D]')
    cutoff = np.sort(dates)[int(len(dates)*0.20)-1]
    encoder_idx, head_idx = np.flatnonzero(dates<=cutoff), np.flatnonzero(dates>cutoff)
    check_isolation(meta['train'].case_id.to_numpy()[encoder_idx],
                    meta['train'].case_id.to_numpy()[head_idx], meta['validation'].case_id.to_numpy())
    write(STAGE / 'partitions.json', dict(cutoff=str(cutoff), encoder_rows=len(encoder_idx),
          head_rows=len(head_idx), validation_rows=len(meta['validation']),
          encoder_label_ids_sha256=hashlib.sha256(meta['train'].case_id.to_numpy()[encoder_idx].tobytes()).hexdigest(),
          head_label_ids_sha256=hashlib.sha256(meta['train'].case_id.to_numpy()[head_idx].tobytes()).hexdigest()))
    np.savez(STAGE / 'partition_ids.npz', encoder=meta['train'].case_id.to_numpy()[encoder_idx],
             head=meta['train'].case_id.to_numpy()[head_idx], validation=meta['validation'].case_id.to_numpy())
    score_a = cached_baseline(con, model_dir, 'validation', meta['validation'], baseline)
    a_prep = read(model_dir / 'preprocessing_manifest.json')
    names = a_prep['predictors']
    categorical = [names.index(x) for x in a_prep['categorical_features']]
    for split in ('train', 'validation'):
        con.read_parquet(str(v2 / (split+'.parquet'))).create_view('input_'+split, replace=True)
    x_train, matrix_meta = load_matrix(con, 'train', names, a_prep['categorical_vocabulary'])
    x_val, matrix_val = load_matrix(con, 'validation', names, a_prep['categorical_vocabulary'])
    if not matrix_meta.equals(meta['train'][['case_id', 'date_decision', 'target']]) or not matrix_val.equals(meta['validation'][['case_id', 'date_decision', 'target']]):
        raise ValueError('A/history metadata alignment failed')
    x_head = x_train[head_idx]
    del x_train
    ids_head = meta['train'].case_id.to_numpy()[head_idx]
    ids_val = meta['validation'].case_id.to_numpy()
    y_head, y_val = train['y'][head_idx], validation['y']
    counts = validation['counts']
    masks = {'OVERALL': np.ones(len(y_val), dtype=bool), 'NO_HISTORY': counts==0,
             '1-2': (counts>=1)&(counts<=2), '3-4': (counts>=3)&(counts<=4),
             '5-7': (counts>=5)&(counts<=7), '8+': counts>=8}
    a_config = read(model_dir / 'model_config.json')
    params = dict(a_config['lightgbm'], n_estimators=a_config['best_iteration'])
    rows, decisions = [], []
    protected = {str(p): digest(p) for p in (NB15 / 'candidate_lock.json', NB15 / 'model.pt',
                  NB15 / 'preprocessing.json', model_dir / 'model_run_manifest.json')}
    write(STAGE / 'protected_sha256.json', protected)
    # A-feature-only head uses exactly the hybrid head cohort and fixed A recipe.
    control = lgb.LGBMClassifier(**params)
    control.fit(x_head, y_head, feature_name=names, categorical_feature=categorical)
    score_control = control.predict_proba(x_val)[:, 1]
    (STAGE / 'same_cohort_a_features.txt').write_text(control.booster_.model_to_string(), encoding='utf-8')
    for seed in SEEDS:
        seed_everything(seed, threads=2)
        encoder = make_model('B', lock['architecture']['B']['configuration'], prep)
        optimizer = torch.optim.Adam(encoder.parameters(), lr=0.001, weight_decay=0.0001)
        loss_fn = torch.nn.BCEWithLogitsLoss()
        rng = np.random.default_rng(seed)
        for epoch in range(epochs):
            encoder.train()
            shuffled = rng.permutation(encoder_idx)
            for start in range(0, len(shuffled), 512):
                batch = shuffled[start:start+512]
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(batch_logits(encoder, 'B', train, batch, 'cpu'), torch.from_numpy(train['y'][batch]))
                loss.backward()
                optimizer.step()
            print(f'NB17 seed={seed} encoder epoch={epoch+1}/{epochs}', flush=True)
        torch.save(encoder.state_dict(), STAGE / f'encoder_{seed}.pt')
        emb_train = extract_embeddings(encoder, train, head_idx)
        emb_val = extract_embeddings(encoder, validation, np.arange(len(y_val)))
        # Fixed checkpoint inference is deterministic; no target enters extraction.
        probe = extract_embeddings(encoder, validation, np.arange(min(32, len(y_val))))
        if not np.array_equal(probe, extract_embeddings(encoder, validation, np.arange(len(probe)))):
            raise ValueError('Nondeterministic frozen encoder inference')
        np.save(STAGE / f'validation_embeddings_{seed}.npy', emb_val)
        joined = combine(x_head, ids_head, emb_train, ids_head)
        val_joined = combine(x_val, ids_val, emb_val, ids_val)
        hybrid = lgb.LGBMClassifier(**dict(params, random_state=seed))
        hybrid.fit(joined, y_head, feature_name=names+[f'ds_embedding_{i}' for i in range(66)],
                   categorical_feature=categorical)
        score_h = hybrid.predict_proba(val_joined)[:, 1]
        (STAGE / f'hybrid_{seed}.txt').write_text(hybrid.booster_.model_to_string(), encoding='utf-8')
        np.savez(STAGE / f'validation_predictions_{seed}.npz', case_id=ids_val, hybrid=score_h, baseline=score_a)
        current = {}
        for segment, mask in masks.items():
            for name, score in [('A', score_a), ('Hybrid', score_h), ('A_FEATURES_SAME_COHORT', score_control)]:
                value = metrics(y_val[mask], score[mask])
                rows.append(dict(seed=seed, split='validation', segment=segment, model=name,
                                 n_cases=int(mask.sum()), **value))
                current[name, segment] = value
        ok = passes(current['A', 'OVERALL'], current['Hybrid', 'OVERALL'], current['A', '8+'], current['Hybrid', '8+'])
        decisions.append(dict(seed=seed, accepted=ok,
            overall_auc_gain=current['Hybrid', 'OVERALL']['roc_auc']-current['A', 'OVERALL']['roc_auc'],
            depth8_auc_gain=current['Hybrid', '8+']['roc_auc']-current['A', '8+']['roc_auc']))
        write(STAGE / 'progress.json', dict(completed_seeds=[d['seed'] for d in decisions], decisions=decisions))
        print(f'NB17 seed={seed} validation {decisions[-1]}', flush=True)
        del joined, val_joined, emb_train, emb_val, encoder, hybrid
    if all(d['accepted'] for d in decisions):
        decision = 'HYBRID_VALIDATION_ACCEPTED'
    elif any(d['overall_auc_gain']>0 or d['depth8_auc_gain']>0 for d in decisions):
        decision = 'HYBRID_SIGNAL_PRESENT_BUT_INSUFFICIENT'
    else:
        decision = 'HYBRID_NOT_BETTER_THAN_A'
    if any(digest(Path(p)) != h for p, h in protected.items()):
        raise ValueError('Protected NB15/A artifact modified')
    with (OUT / 'nb17_validation_metrics.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    write(OUT / 'nb17_validation_metrics.json', dict(decision=decision, rows=rows, seeds=decisions,
          protocol_sha256=digest(STAGE / 'protocol.json'), test_evaluated=False))
    summary = ['# NB17 validation', '', f'**{decision}**', '',
        'Locked A vs honest split-trained Hybrid. Snapshot assumption: PROVIDER_AS_OF_SNAPSHOT_SUPPORTED. '
        'No TEST evaluation. Three fixed seeds; no best-seed selection.', '',
        '| Seed | Segment | Model | ROC-AUC | AP | Brier | Log loss |',
        '|---|---|---|---:|---:|---:|---:|']
    summary += [f"| {r['seed']} | {r['segment']} | {r['model']} | {r['roc_auc']:.6f} | {r['ap']:.6f} | {r['brier']:.6f} | {r['log_loss']:.6f} |"
                for r in rows if r['segment'] in ('OVERALL', '8+')]
    summary += ['', f'Encoder cutoff: {cutoff}; encoder cases: {len(encoder_idx)}; head cases: {len(head_idx)}.',
        'This tests a data-efficient conservative hybrid variant, not an OOF or full-TRAIN hybrid. '
        'A uses all original TRAIN labels; the hybrid head uses only its disjoint subset. '
        'Same-cohort A features isolate representation contribution within that subset. '
        'Preprocessing is immutable NB15 covariate-only full-TRAIN preprocessing; validation never fits anything.',
        'New NB17 encoder weights are necessary for disjoint label training; original B/C checkpoints '
        'and standalone experiments are not retrained or overwritten.',
        'Acceptance thresholds were persisted before fitting. They are heuristics, not significance tests. '
        'No candidate is automatically locked and no TEST action is performed.', '']
    (OUT / 'nb17_summary.md').write_text('\n'.join(summary), encoding='utf-8')
    write(STAGE / 'result.json', dict(decision=decision, test_evaluated=False, candidate_locked=False))
    print(decision, flush=True)


if __name__ == '__main__':
    main()
