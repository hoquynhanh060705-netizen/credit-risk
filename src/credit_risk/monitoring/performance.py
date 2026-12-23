"""Stored predictions + explicitly released outcomes. Never scores or trains."""
import argparse
import hashlib
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from credit_risk.artifacts import sha256
from credit_risk.baseline import probability_metrics
from credit_risk.replay.pipeline import read_json, write_json, now

ROOT = Path(__file__).resolve().parents[3]

from credit_risk.common.storage import external_path, get_champion_artifact, get_champion_v2_split

BASE = external_path('data/processed/monitoring/performance')
CONFIG = ROOT / 'configs/performance.json'
HIGHER = {'roc_auc', 'average_precision', 'gini'}
NAMES = {'roc_auc': 'ROC_AUC', 'average_precision': 'PR_AUC', 'log_loss': 'LOG_LOSS', 'brier': 'BRIER'}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def config():
    # Accept Windows PowerShell UTF-8 BOM.
    return json.loads(CONFIG.read_text(encoding='utf-8-sig'))


def frame(path):
    with duckdb.connect() as con:
        return con.read_parquet(str(path)).df()


def parquet(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect() as con:
        con.register('output_frame', data)
        con.execute('COPY output_frame TO ? (FORMAT PARQUET, COMPRESSION ZSTD)', [str(path)])


def unique(data, label):
    if data.case_id.isna().any() or not data.case_id.is_unique:
        raise ValueError('Null/duplicate case_id in ' + label)


def align(predictions, outcomes, week, model):
    if 'target' in predictions or 'y_true' in predictions:
        raise ValueError('Label leakage in stored predictions')
    for data, label in [(predictions, 'predictions'), (outcomes, 'outcomes')]:
        unique(data, label)
        if data.week_num.isna().any() or not data.week_num.eq(week).all():
            raise ValueError('Week mismatch in ' + label)
    if not predictions.model_version.eq(model).all():
        raise ValueError('Model mismatch')
    if set(predictions.case_id) != set(outcomes.case_id):
        raise ValueError('Missing prediction/outcome or population mismatch')
    joined = predictions.merge(outcomes[['case_id', 'target']], on='case_id', validate='one_to_one')
    if joined.target.isna().any() or not joined.target.isin([0, 1]).all():
        raise ValueError('Missing/non-binary target')
    if not np.isfinite(joined.risk_score).all() or not joined.risk_score.between(0, 1).all():
        raise ValueError('Invalid probability')
    return joined


def calculate(joined, cfg):
    n = len(joined); pos = int(joined.target.sum()); neg = n-pos
    support = {'case_count': n, 'positive_count': pos, 'negative_count': neg,
               'event_rate': pos/n if n else None,
               'sample_support': 'LOW_SAMPLE_SUPPORT' if min(pos, neg) < cfg['low_support_class_count'] else 'SUFFICIENT_SAMPLE_SUPPORT'}
    if min(pos, neg) < cfg['minimum_class_count']:
        return support, {name: None for name in [*NAMES, 'gini']}, 'NOT_EVALUABLE: insufficient class support'
    raw = probability_metrics(joined.target.to_numpy(), joined.risk_score.to_numpy())
    values = {name: raw[key] for name, key in NAMES.items()}
    values['gini'] = 2*values['roc_auc']-1
    return support, values, None


def severity(name, value, reference):
    if value is None:
        return 'NOT_EVALUABLE', None
    delta = value-reference['metrics'][name]
    adverse = -delta if name in HIGHER else delta
    threshold = reference['thresholds'][name]
    status = 'CRITICAL' if adverse > threshold['critical'] else 'WARNING' if adverse > threshold['warning'] else 'OK'
    return status, delta


def import_stored():
    """Import existing champion scores only; no inference and no target projection."""
    champion = read_json(get_champion_artifact('manifest'))
    version = champion['model_version']
    verify = read_json(get_champion_artifact('verification'))

    legacy = external_path(f"data/processed/model_runs/{champion['baseline_run_id']}", must_exist=True)
    drift = external_path('data/processed/monitoring/drift/reference_train_v2', must_exist=True)

    drift_meta = read_json(drift/'metadata.json')
    train_scores = drift/'train_scores.parquet'
    if drift_meta['model_version'] != version or sha256(train_scores) != drift_meta['artifacts']['train_scores.parquet']:
        raise ValueError('TRAIN score provenance mismatch')

    def _lookup_protected_sha(verify_dict, path_obj, suffix):
        p_str = str(path_obj)
        if p_str in verify_dict['protected_sha256']:
            return verify_dict['protected_sha256'][p_str]
        norm_suffix = suffix.replace('\\', '/')
        for k, v in verify_dict['protected_sha256'].items():
            if k.replace('\\', '/').endswith(norm_suffix):
                return v
        raise KeyError(f"Protected sha256 not found for {suffix}")

    with duckdb.connect() as con:
        for split in ['train', 'validation', 'test']:
            source = train_scores if split == 'train' else legacy/f'predictions_{split}.parquet'
            split_path = get_champion_v2_split(split)

            if split != 'train':
                exp_source_hash = _lookup_protected_sha(verify, source, f"{champion['baseline_run_id']}/predictions_{split}.parquet")
                if sha256(source) != exp_source_hash:
                    raise ValueError('Verified baseline prediction checksum mismatch')

            exp_split_hash = _lookup_protected_sha(verify, split_path, f"20261005T182032_dbf4896212/{split}.parquet")
            if sha256(split_path) != exp_split_hash:
                raise ValueError('Frozen split checksum mismatch')
            con.read_parquet(str(split_path)).project('case_id, WEEK_NUM AS week_num').create_view('membership', replace=True)
            if split == 'train':
                scores = con.read_parquet(str(source)).df()
            else:
                scores = con.execute("SELECT p.case_id, m.week_num, p.y_score AS risk_score FROM read_parquet(?) p JOIN membership m USING(case_id) WHERE p.model='lightgbm'", [str(source)]).df()
            members = con.table('membership').df()
            unique(scores, 'import'); unique(members, 'split')
            if set(scores.case_id) != set(members.case_id):
                raise ValueError('Incomplete imported population')
            if not scores.set_index('case_id').week_num.sort_index().equals(members.set_index('case_id').week_num.sort_index()):
                raise ValueError('Imported week mismatch')
            scores['model_version'] = version
            for week, cohort in scores.groupby('week_num'):
                identity = {'source_sha256': sha256(source), 'split_sha256': sha256(split_path), 'model_version': version, 'split': split, 'week_num': int(week)}
                cohort_id = f'{split}_week_{week:03d}'
                directory = BASE/'stored_predictions'/cohort_id/digest(identity)[:16]
                if not (directory/'metadata.json').exists():
                    parquet(directory/'predictions.parquet', cohort)
                    write_json(directory/'metadata.json', {**identity, 'cohort_id': cohort_id, 'run_id': 'stored_'+digest(identity)[:16], 'path': str(directory/'predictions.parquet'), 'sha256': sha256(directory/'predictions.parquet'), 'state': 'PREDICTION_AVAILABLE', 'created_at': now()})
                write_json(BASE/'stored_predictions'/cohort_id/'current.json', read_json(directory/'metadata.json'))


def prediction(cohort):
    if cohort.startswith('replay_week_'):
        week = int(cohort.rsplit('_', 1)[1])
        replay = read_json(ROOT/'configs/replay_champion.json')
        record = read_json(Path(replay['output_root'])/'metadata'/f'week_{week:03d}'/'success.json')
        return {**record['outputs']['predictions'], 'week_num': week, 'model_version': replay['model']['version'], 'run_id': record['run_id'], 'cohort_id': cohort, 'split': 'REPLAY'}
    return read_json(BASE/'stored_predictions'/cohort/'current.json')


def release(cohort, source=None):
    pred = prediction(cohort)
    if sha256(pred['path']) != pred['sha256']:
        raise ValueError('Prediction integrity failure')
    source = Path(source) if source else external_path('data/raw/train_base.parquet', must_exist=True)
    predictions = frame(pred['path'])
    unique(predictions, 'predictions')
    with duckdb.connect() as con:
        con.register('prediction_ids', predictions[['case_id']])
        outcomes = con.execute('SELECT b.case_id, b.WEEK_NUM AS week_num, b.target FROM read_parquet(?) b SEMI JOIN prediction_ids USING(case_id)', [str(source)]).df()
    align(predictions, outcomes, pred['week_num'], pred['model_version'])
    identity = {'prediction_sha256': pred['sha256'], 'source_sha256': sha256(source), 'cohort_id': cohort}
    directory = BASE/'released_outcomes'/cohort/digest(identity)[:16]
    if not (directory/'metadata.json').exists():
        parquet(directory/'outcomes.parquet', outcomes)
        write_json(directory/'metadata.json', {**identity, 'path': str(directory/'outcomes.parquet'), 'sha256': sha256(directory/'outcomes.parquet'), 'state': 'OUTCOME_AVAILABLE', 'simulation': 'CONTROLLED_HISTORICAL_RELEASE_NO_ASSUMED_DELAY', 'released_at': now()})
    write_json(BASE/'released_outcomes'/cohort/'current.json', read_json(directory/'metadata.json'))
    return read_json(directory/'metadata.json')


def joined_cohort(cohort):
    pred = prediction(cohort)
    outcome = read_json(BASE/'released_outcomes'/cohort/'current.json')
    if outcome['prediction_sha256'] != pred['sha256']:
        raise ValueError('Outcome released for different prediction artifact')
    for entry in [pred, outcome]:
        if sha256(entry['path']) != entry['sha256']:
            raise ValueError('Artifact integrity failure')
    return pred, outcome, align(frame(pred['path']), frame(outcome['path']), pred['week_num'], pred['model_version'])


def build_reference():
    cfg = config(); destination = BASE/'reference'/cfg['reference_id']
    if destination.exists():
        raise FileExistsError('Reference exists; explicitly choose a new reference_id to update')
    cohorts = sorted(p.parent.name for p in (BASE/'stored_predictions').glob('validation_week_*/current.json'))
    if not cohorts:
        raise ValueError('No stored validation predictions')
    data = []; weekly = []; provenance = []
    for cohort in cohorts:
        pred, out, joined = joined_cohort(cohort)
        support, values, reason = calculate(joined, cfg)
        if reason:
            raise ValueError('Reference cohort not evaluable: '+cohort)
        data.append(joined); weekly.append({'week_num': pred['week_num'], **support, **values})
        provenance.append({'prediction_sha256': pred['sha256'], 'outcome_sha256': out['sha256']})
    support, values, _ = calculate(pd.concat(data), cfg)
    thresholds = {}
    for name in values:
        adverse = [max(0, values[name]-w[name] if name in HIGHER else w[name]-values[name]) for w in weekly]
        thresholds[name] = {'warning': float(np.quantile(adverse, cfg['warning_quantile'])), 'critical': float(np.quantile(adverse, cfg['critical_quantile']))}
    ref = {'reference_id': cfg['reference_id'], 'model_version': pred['model_version'], 'split': 'VALIDATION', 'period': [min(w['week_num'] for w in weekly), max(w['week_num'] for w in weekly)], **support, 'metrics': values, 'thresholds': thresholds, 'created_at': now(), 'config_hash': digest(cfg), 'config': cfg, 'calibration_weeks': weekly, 'provenance': provenance, 'policy': 'Empirical adverse delta envelope; descriptive heuristic, validation reuse; TEST excluded'}
    write_json(destination/'metadata.json', ref)
    return ref


def context(pred):
    replay_config = read_json(ROOT/'configs/replay_champion.json')
    replay_root = Path(replay_config['output_root'])/'metadata'/f'week_{pred["week_num"]:03d}'/'success.json'
    result = {'feature_drift': 'NOT_AVAILABLE', 'score_drift': 'NOT_AVAILABLE', 'data_quality': 'NOT_AVAILABLE'}
    if not replay_root.exists():
        return result
    record = read_json(replay_root)
    if pred['split'] == 'REPLAY' and record['run_id'] != pred['run_id']:
        return result
    drift_config = read_json(ROOT/'configs/drift.json')
    candidates = list((Path(drift_config['output_root'])/f'week_{pred["week_num"]:03d}'/record['run_id']).glob('*/summary.json'))
    if candidates:
        path = max(candidates, key=lambda p: read_json(p)['created_at'])
        summary = read_json(path)
        if summary['model_version'] != pred['model_version']:
            return result
        features = read_json(path.parent/'feature_drift.json')
        statuses = [f['severity'] for f in features if f['status'] == 'MONITORED']
        result.update(feature_drift=aggregate(statuses), score_drift=summary['score_status'], drift_report=str(path), drift_report_sha256=sha256(path), drift_monitoring_run_id=summary['monitoring_run_id'], context_scope='SAME_WEEK_REPLAY_POPULATION' if pred['split'] != 'REPLAY' else 'SAME_PREDICTION_RUN')
        dq = summary.get('data_quality_report')
        if dq:
            result.update(data_quality=dq['overall_status'], dq_report=dq['report_path'])
    return result


def aggregate(statuses):
    return next((s for s in ['NOT_EVALUABLE', 'CRITICAL', 'WARNING'] if s in statuses), 'OK')


def evaluate(cohort, report_root=None):
    pred = prediction(cohort); cfg = config()
    outcome_path = BASE/'released_outcomes'/cohort/'current.json'
    if not outcome_path.exists():
        pending = {'cohort_id': cohort, 'week_num': pred['week_num'], 'prediction_state': 'PREDICTION_AVAILABLE', 'state': 'OUTCOME_NOT_AVAILABLE', 'evaluation_status': 'NOT_EVALUABLE', 'reason': 'Outcome not released', 'prediction_artifact_hash': pred['sha256']}
        write_json(BASE/'evaluation_state'/cohort/'pending.json', pending)
        return pending
    pred, outcome, joined = joined_cohort(cohort)
    ref_path = BASE/'reference'/cfg['reference_id']/'metadata.json'
    reference = read_json(ref_path)
    if reference['config_hash'] != digest(cfg) or reference['model_version'] != pred['model_version']:
        raise ValueError('Reference config/model mismatch; explicitly build new reference')
    ctx = context(pred)
    identity = {'prediction_artifact_hash': pred['sha256'], 'outcome_artifact_hash': outcome['sha256'], 'reference_id': cfg['reference_id'], 'reference_sha256': sha256(ref_path), 'model_version': pred['model_version'], 'config_hash': digest(cfg), 'engine_sha256': sha256(__file__), 'context': ctx, 'cohort_id': cohort}
    run = digest(identity)[:24]
    directory = (Path(report_root) if report_root else BASE/'reports')/f'week_{pred["week_num"]:03d}'/cohort/run
    if (directory/'summary.json').exists():
        return {**read_json(directory/'summary.json'), 'action': 'SKIP'}
    support, values, reason = calculate(joined, cfg)
    created = now(); metrics = []; alerts = []
    for name, value in values.items():
        status, delta = severity(name, value, reference)
        metric = {'week_num': pred['week_num'], **support, 'metric_name': name, 'metric_value': value, 'status': status, 'reference_value': reference['metrics'][name], 'delta': delta, 'reason': reason}
        metrics.append(metric)
        if status in ['WARNING', 'CRITICAL']:
            alerts.append({**metric, 'severity': status, 'alert_id': digest([run, name])[:24], 'monitoring_run_id': run, 'run_id': pred['run_id'], 'created_at': created, 'message': f'Week {pred["week_num"]} {name} changed by {delta:+.6f} compared with frozen VALIDATION reference.'})
    summary = {**identity, **support, **values, 'week_num': pred['week_num'], 'split': pred['split'], 'run_id': pred['run_id'], 'monitoring_run_id': run, 'state': 'EVALUATED', 'evaluation_status': aggregate([m['status'] for m in metrics]), 'reason': reason, 'created_at': created, 'report_path': str(directory), 'action': 'EVALUATE'}
    for name, content in [('metrics.json', metrics), ('alerts.json', alerts), ('context.json', ctx), ('summary.json', summary)]:
        write_json(directory/name, content)
    return summary


def backtest():
    results = [evaluate(p.parent.name) for p in sorted((BASE/'stored_predictions').glob('*/current.json'))]
    distributions = {}
    for split in ['train', 'validation', 'test']:
        rows = [r for r in results if r['split'] == split]; valid = [r for r in rows if r['roc_auc'] is not None]
        distributions[split] = {'cohort_count': len(rows), 'not_evaluable': [r['week_num'] for r in rows if r['evaluation_status'] == 'NOT_EVALUABLE'], 'worst_auc_weeks': sorted([(r['week_num'], r['roc_auc']) for r in valid], key=lambda x:x[1])[:5], 'best_auc_weeks': sorted([(r['week_num'], r['roc_auc']) for r in valid], key=lambda x:x[1], reverse=True)[:5], 'metrics': {name: {'min': min(r[name] for r in valid), 'max': max(r[name] for r in valid), 'mean': float(np.mean([r[name] for r in valid])), 'std': float(np.std([r[name] for r in valid])), 'week_to_week_delta_std': float(np.std(np.diff([r[name] for r in sorted(valid, key=lambda r:r['week_num'])])))} for name in [*NAMES, 'gini']}}
    write_json(BASE/'backtest.json', {'cohorts': results, 'distributions': distributions, 'competition_stability': 'TODO: verified formula unavailable; no guessed aggregate score'})
    parquet(BASE/'weekly_trend.parquet', pd.DataFrame(results).drop(columns=['context']))
    return distributions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['import-stored', 'release-outcome', 'build-reference', 'evaluate', 'backtest', 'query'])
    parser.add_argument('--week', type=int); parser.add_argument('--start-week', type=int); parser.add_argument('--end-week', type=int)
    parser.add_argument('--split', choices=['train', 'validation', 'test', 'replay'], default='replay'); parser.add_argument('--source')
    args = parser.parse_args()
    if args.command == 'import-stored':
        import_stored(); return
    if args.command == 'build-reference':
        print(json.dumps(build_reference()['metrics'])); return
    if args.command == 'backtest':
        print(json.dumps(backtest(), indent=2)); return
    if args.command == 'query':
        rows = [read_json(p) for p in (BASE/'reports').glob('week_*/*/*/summary.json')]
        latest = {}
        for r in rows:
            if args.week is not None and r['week_num'] != args.week: continue
            if args.start_week is not None and r['week_num'] < args.start_week: continue
            if args.end_week is not None and r['week_num'] > args.end_week: continue
            key = (r['cohort_id'], r['reference_id'], r['config_hash'])
            if key not in latest or r['created_at'] > latest[key]['created_at']: latest[key] = r
        print(json.dumps(sorted(latest.values(), key=lambda r:(r['week_num'],r['cohort_id'])), indent=2)); return
    weeks = [args.week] if args.week is not None else range(args.start_week, args.end_week+1) if args.start_week is not None and args.end_week is not None else None
    if weeks is None: parser.error('Provide --week or --start-week and --end-week')
    for week in weeks:
        cohort = f'{args.split}_week_{week:03d}'
        result = release(cohort, args.source) if args.command == 'release-outcome' else evaluate(cohort)
        print(json.dumps(result, ensure_ascii=True))


if __name__ == '__main__':
    main()
