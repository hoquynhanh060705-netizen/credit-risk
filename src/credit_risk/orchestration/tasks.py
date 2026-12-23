"""Small task-runtime adapters and artifact checks; no pipeline business logic."""
from contextlib import contextmanager
import json
import logging
from pathlib import Path
import time

from credit_risk.orchestration.paths import ROOT, runtime
from credit_risk.common.storage import external_path

ORCHESTRATION_ROOT = external_path('data/processed/orchestration')

LOG = logging.getLogger(__name__)


class ContractFailure(ValueError):
    """Deterministic input/artifact failure; Airflow should fail without retry."""


def _modules():
    from credit_risk.replay import pipeline as replay
    from credit_risk.monitoring import performance
    return replay, performance


def champion(config):
    from credit_risk.artifacts import sha256
    replay, _ = _modules()
    model = config.get('model')
    if not model or not model.get('version'):
        raise ContractFailure('Pinned champion is required')
    for key, checksum in [('path', 'sha256'), ('preprocessing_path', 'preprocessing_sha256'), ('provenance_path', 'provenance_sha256')]:
        if not model.get(key) or sha256(model[key]) != model.get(checksum):
            raise ContractFailure('Champion checksum mismatch: '+key)
    manifest = replay.read_json(model['provenance_path'])
    if manifest['model_version'] != model['version'] or manifest['status'] != 'VERIFIED':
        raise ContractFailure('Champion version/provenance mismatch')
    for name, entry in manifest['artifacts'].items():
        path = (Path(model['path']).parent/name).resolve()
        if not path.is_relative_to(Path(model['path']).parent.resolve()) or sha256(path) != entry['sha256']:
            raise ContractFailure('Champion artifact mismatch: '+name)
    return {'model_version': model['version'], 'model_sha256': model['sha256']}


def configuration():
    replay, _ = _modules()
    return replay.load_config(ROOT/'configs/replay_champion.json')


def validate_parameters(params):
    import duckdb
    week = params.get('week_num')
    if type(week) is not int:
        raise ContractFailure('week_num must be an integer (boolean/string/null rejected)')
    release = params.get('release_outcome', False)
    if type(release) is not bool:
        raise ContractFailure('release_outcome must be a boolean')
    cfg = configuration()
    model = champion(cfg)
    with duckdb.connect() as con:
        exists = con.execute('SELECT COUNT(*) FROM read_parquet(?) WHERE WEEK_NUM = ?', [str(Path(cfg['raw_root'])/cfg['base_file']), week]).fetchone()[0]
    if not exists:
        raise ContractFailure('week_num not present in archive: '+str(week))
    return {'week_num': week, 'release_outcome': release, **model}


def committed(cfg, week):
    replay, _ = _modules()
    path = Path(cfg['output_root'])/'metadata'/f'week_{week:03d}'/'success.json'
    record = replay.read_json(path)
    if record['status'] != 'SUCCESS' or record['scoring_status'] != 'SUCCESS' or record['week_num'] != week or record['model_version'] != cfg['model']['version'] or record['config_sha256'] != cfg['_sha256']:
        raise ContractFailure('Invalid committed scoring metadata')
    return record, path


def run_replay_pipeline(metadata):
    replay, _ = _modules(); cfg = configuration()
    champion(cfg)
    attempt = replay.run_week(cfg, metadata['week_num'], force=False)
    record, path = committed(cfg, metadata['week_num'])
    # Skip attempts have no outputs. Keep original commit identity, and refreshed
    # monitoring pointer returned by the existing pipeline where present.
    drift = attempt.get('drift_monitoring') or record.get('drift_monitoring')
    dq = (drift or {}).get('data_quality_report') or record.get('data_quality_post')
    return {**metadata, 'pipeline_run_id': record['run_id'], 'attempt_run_id': attempt['run_id'], 'status': 'SKIP' if attempt.get('skipped') else 'SUCCESS', 'metadata_path': str(path), 'prediction_path': record['outputs']['predictions']['path'], 'drift_report_path': drift['report_path'] if drift else None, 'dq_report_path': dq['report_path'] if dq else None}


def checked_report(path, filenames):
    replay, _ = _modules()
    directory = Path(path)
    for name in filenames:
        if not (directory/name).is_file():
            raise ContractFailure('Missing report artifact: '+str(directory/name))
        replay.read_json(directory/name)
    return replay.read_json(directory/'summary.json')


def verify_outputs(metadata):
    from credit_risk.artifacts import sha256
    from credit_risk.monitoring.drift import aggregate
    import duckdb
    replay, _ = _modules(); cfg = configuration(); model = champion(cfg)
    record, path = committed(cfg, metadata['week_num'])
    if record['run_id'] != metadata['pipeline_run_id']:
        raise ContractFailure('Scoring commit changed between tasks')
    required = {'features', 'predictions', *('processed_'+name for name in cfg['sources'])}
    if not required <= set(record['outputs']):
        raise ContractFailure('Missing processed/features/predictions output')
    for entry in record['outputs'].values():
        if sha256(entry['path']) != entry['sha256']:
            raise ContractFailure('Output checksum mismatch: '+entry['path'])
    with duckdb.connect() as con:
        con.execute('SET threads=2')
        con.read_parquet(record['outputs']['features']['path']).create_view('features')
        con.read_parquet(record['outputs']['predictions']['path']).create_view('predictions')
        columns = {r[0] for r in con.execute('DESCRIBE features').fetchall()}
        pred_columns = {r[0] for r in con.execute('DESCRIBE predictions').fetchall()}
        if 'target' in columns or {'target', 'y_true'} & pred_columns or not set(cfg['model']['feature_names']) <= columns:
            raise ContractFailure('Feature schema/leakage mismatch')
        for relation, week_column in [('features', 'WEEK_NUM'), ('predictions', 'week_num')]:
            n, unique, bad = con.execute(f'SELECT COUNT(*), COUNT(DISTINCT case_id), COUNT(*) FILTER (WHERE case_id IS NULL OR {week_column} IS NULL OR {week_column} != ?) FROM {relation}', [metadata['week_num']]).fetchone()
            if n != record['records_valid'] or n != unique or bad:
                raise ContractFailure('Output count/week/key mismatch')
        missing = con.execute('SELECT COUNT(*) FROM features ANTI JOIN predictions USING(case_id)').fetchone()[0]
        bad_model = con.execute('SELECT COUNT(*) FROM predictions WHERE model_version IS NULL OR model_version != ? OR run_id IS NULL OR run_id != ? OR risk_score IS NULL OR NOT isfinite(risk_score) OR risk_score NOT BETWEEN 0 AND 1', [model['model_version'], record['run_id']]).fetchone()[0]
        if missing or bad_model:
            raise ContractFailure('Prediction alignment/model/probability mismatch')
    dq = record.get('data_quality_post')
    drift_path = metadata.get('drift_report_path')
    if not dq or not drift_path:
        raise ContractFailure('Required DQ/drift report absent')
    dq_summary = checked_report(metadata.get('dq_report_path') or dq['report_path'], ['summary.json', 'metrics.json', 'alerts.json'])
    drift_summary = checked_report(drift_path, ['summary.json', 'feature_drift.json', 'score_drift.json', 'alerts.json'])
    for summary in [dq_summary, drift_summary]:
        if summary['run_id'] != record['run_id'] or summary['week_num'] != metadata['week_num']:
            raise ContractFailure('Monitoring report run/week mismatch')
    if dq_summary['critical_count']:
        raise ContractFailure('Blocking critical DQ finding')
    if drift_summary['model_version'] != model['model_version']:
        raise ContractFailure('Drift/champion mismatch')
    features = replay.read_json(Path(drift_path)/'feature_drift.json')
    feature_status = aggregate([f['severity'] for f in features if f['status'] == 'MONITORED'], {'summary_rule': 'max_severity'})
    return {**metadata, **model, 'status': metadata['status'], 'case_count': record['records_valid'], 'data_quality': dq_summary['overall_status'], 'feature_drift': feature_status, 'score_drift': drift_summary['score_status'], 'dq_monitoring_run_id': dq_summary['monitoring_run_id'], 'drift_monitoring_run_id': drift_summary['monitoring_run_id'], 'dq_report_path': dq_summary['report_path'], 'drift_report_path': drift_summary['report_path']}


@contextmanager
def evaluation_lock(week):
    # Same primitive as replay, in a separate orchestration namespace. A single
    # Airflow pool serializes scoring/evaluation; lock also protects manual calls.
    replay, _ = _modules()
    # Lock belongs to the same state root as performance output; injectable with BASE.
    _, performance = _modules()
    orch_eval = performance.BASE / 'locks' / 'evaluation'
    with replay.batch_lock({'output_root': str(orch_eval)}, week):
        yield


def release_outcome(metadata):
    _, performance = _modules()
    cohort = f'replay_week_{metadata["week_num"]:03d}'
    # Require stored predictions, never invoke scoring or import prediction data.
    performance.prediction(cohort)
    with evaluation_lock(metadata['week_num']):
        if metadata['release_outcome']:
            released = performance.release(cohort)
            return {**metadata, 'cohort_id': cohort, 'outcome_state': released['state'], 'outcome_path': released['path']}
        pointer = performance.BASE/'released_outcomes'/cohort/'current.json'
        return {**metadata, 'cohort_id': cohort, 'outcome_state': 'OUTCOME_AVAILABLE' if pointer.exists() else 'OUTCOME_NOT_AVAILABLE'}


def validate_outcome(metadata):
    if metadata['outcome_state'] == 'OUTCOME_NOT_AVAILABLE':
        return metadata
    _, performance = _modules()
    pred, out, joined = performance.joined_cohort(metadata['cohort_id'])
    if pred['week_num'] != metadata['week_num'] or pred['model_version'] != metadata['model_version']:
        raise ContractFailure('Evaluation week/model mismatch')
    return {**metadata, 'pipeline_run_id': pred['run_id'], 'prediction_sha256': pred['sha256'], 'outcome_sha256': out['sha256'], 'case_count': len(joined)}


def evaluate_performance(metadata):
    _, performance = _modules()
    with evaluation_lock(metadata['week_num']):
        report = performance.evaluate(metadata['cohort_id'])
    if report['state'] != 'EVALUATED':
        raise ContractFailure('Outcome disappeared before evaluation')
    if report['prediction_artifact_hash'] != metadata['prediction_sha256'] or report['outcome_artifact_hash'] != metadata['outcome_sha256']:
        raise ContractFailure('Evaluation inputs changed between tasks')
    return {**metadata, 'status': report['action'], 'monitoring_run_id': report['monitoring_run_id'], 'performance_status': report['evaluation_status'], 'report_path': report['report_path']}


def verify_performance_report(metadata):
    from credit_risk.artifacts import sha256
    replay, performance = _modules()
    champion(configuration())
    pred, out, _ = performance.joined_cohort(metadata['cohort_id'])
    report = checked_report(metadata['report_path'], ['summary.json', 'metrics.json', 'alerts.json', 'context.json'])
    if report['week_num'] != metadata['week_num'] or report['model_version'] != metadata['model_version'] or report['monitoring_run_id'] != metadata['monitoring_run_id'] or report['run_id'] != metadata['pipeline_run_id']:
        raise ContractFailure('Performance report identity mismatch')
    if report['prediction_artifact_hash'] != pred['sha256'] or report['outcome_artifact_hash'] != out['sha256'] or report['reference_sha256'] != sha256(performance.BASE/'reference'/performance.config()['reference_id']/'metadata.json') or report['config_hash'] != performance.digest(performance.config()):
        raise ContractFailure('Performance report provenance mismatch')
    return metadata


def finalize(metadata, flow):
    replay, _ = _modules()
    from credit_risk.artifacts import sha256
    output = ORCHESTRATION_ROOT / flow / f'week_{metadata["week_num"]:03d}'
    identity = metadata.get('monitoring_run_id') or metadata['pipeline_run_id']
    path = output/(identity+'.json')
    result = {**metadata, 'flow': flow, 'final_status': 'SUCCESS'}
    if path.exists():
        fields = ['week_num', 'pipeline_run_id', 'model_version', 'model_sha256',
                  'dq_monitoring_run_id', 'drift_monitoring_run_id', 'monitoring_run_id',
                  'prediction_sha256', 'outcome_sha256']
        previous = replay.read_json(path)
        if any(previous.get(key) != metadata.get(key) for key in fields):
            import hashlib
            provenance = {key: metadata.get(key) for key in fields}
            suffix = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()[:12]
            path = output/(identity+'_'+suffix+'.json')
    # A rerun can change action SUCCESS->SKIP without new artifact provenance;
    # keep the first orchestration receipt instead of creating duplicates.
    if not path.exists():
        replay.write_json(path, result)
    return {**result, 'receipt_path': str(path), 'receipt_sha256': sha256(path)}


def ingest_bronze(metadata=None, **kwargs):
    from credit_risk.ingestion.pipeline import BronzeIngestionPipeline
    pipeline = BronzeIngestionPipeline()
    batch_id = kwargs.get('batch_id') or (metadata or {}).get('batch_id')
    table_filter = kwargs.get('table') or (metadata or {}).get('table')
    dry_run = kwargs.get('dry_run', False)
    res = pipeline.ingest_batch(batch_id=batch_id, table_filter=table_filter, dry_run=dry_run)
    return {
        'status': res.status,
        'batch_id': res.batch_id,
        'total_files': res.total_files,
        'ingested_count': res.ingested_count,
        'skipped_count': res.skipped_count,
        'failed_count': res.failed_count,
        'manifest_path': res.manifest_path,
        'success_marker': res.success_marker_path,
    }


def execute(action, metadata=None, **kwargs):
    started = time.monotonic(); result = None
    week = (metadata or kwargs.get('params') or {}).get('week_num')
    try:
        with runtime():
            fn = globals()[action]
            result = fn(**kwargs) if metadata is None else fn(metadata, **kwargs)
        LOG.info('credit_risk_task %s', json.dumps({'task_name': action, 'week_num': result.get('week_num'), 'pipeline_run_id': result.get('pipeline_run_id'), 'monitoring_run_id': result.get('monitoring_run_id'), 'status': result.get('status', result.get('outcome_state', 'SUCCESS')), 'elapsed_seconds': round(time.monotonic()-started, 3), 'output_path': result.get('receipt_path') or result.get('report_path') or result.get('metadata_path') or result.get('outcome_path'), 'monitoring': {k: result[k] for k in ['data_quality', 'feature_drift', 'score_drift', 'performance_status'] if k in result}}))
        return result
    except (ValueError, FileNotFoundError, KeyError, RuntimeError) as exc:
        LOG.error('task_name=%s week_num=%s status=BLOCKING_FAILURE elapsed_seconds=%.3f error=%s', action, week, time.monotonic()-started, exc)
        raise ContractFailure(str(exc)) from exc
    except Exception as exc:
        import duckdb
        if isinstance(exc, duckdb.Error) and not isinstance(exc, duckdb.IOException):
            LOG.error('task_name=%s week_num=%s status=BLOCKING_CONTRACT_FAILURE error=%s', action, week, exc)
            raise ContractFailure(str(exc)) from exc
        LOG.exception('task_name=%s week_num=%s status=EXECUTION_FAILURE elapsed_seconds=%.3f', action, week, time.monotonic()-started)
        raise
