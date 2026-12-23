"""Local Parquet/JSON historical replay. Archive remains read-only."""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import uuid

import duckdb
import lightgbm as lgb
import numpy as np

from credit_risk.common.storage import get_resolver, external_path, get_layer_path
from credit_risk.artifacts import sha256
from credit_risk.contracts import METADATA, qi, qs
from credit_risk.replay.features import build_features, recipes

LOG = logging.getLogger(__name__)
SOURCE_FILES = {
    'static': ['train_static_0_0.parquet', 'train_static_0_1.parquet'],
    'credit_bureau_a': [f'train_credit_bureau_a_1_{i}.parquet' for i in range(4)],
    'credit_bureau_b': ['train_credit_bureau_b_1.parquet'],
    'previous_application': ['train_applprev_1_0.parquet', 'train_applprev_1_1.parquet'],
    'person': ['train_person_1.parquet'],
}


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    temporary.write_text(json.dumps(get_resolver().portable_document(value), indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(temporary, path)


def read_json(path):
    return get_resolver().document(json.loads(Path(path).read_text(encoding='utf-8-sig')))


def describe(con, path):
    return [[n, t] for n, t, *_ in con.execute('DESCRIBE SELECT * FROM read_parquet(?)', [str(path)]).fetchall()]


def fingerprint(path):
    stat = Path(path).stat()
    return {'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}


def configure(root, destination, model=None, preprocessing=None, raw=None, output=None):
    root = Path(root).resolve()
    raw = Path(raw).resolve() if raw else get_layer_path('bronze')
    output = Path(output).resolve() if output else external_path('data/processed/historical_replay/storage_v1')

    source_paths = {name: [raw/f for f in files] for name, files in SOURCE_FILES.items()}
    feature_recipes = recipes(root)
    config = {'simulation': 'HISTORICAL_REPLAY', 'scope': 'DEPTH_0_1', 'raw_root': str(raw),
              'output_root': str(output), 'base_file': 'train_base.parquet',
              'sources': {}, 'recipes': feature_recipes, 'model': None}
    with duckdb.connect() as con:
        config['expected_features'] = []
        for source in SOURCE_FILES:
            feat_path = external_path(f'data/processed/features_{source}.parquet', must_exist=True)
            config['expected_features'].extend(describe(con, feat_path)[1:])
        config['base_schema'] = describe(con, raw/'train_base.parquet')
        config['base_fingerprint'] = fingerprint(raw/'train_base.parquet')
        for name, paths in source_paths.items():
            schemas = [describe(con, p) for p in paths]
            if any(s != schemas[0] for s in schemas):
                raise ValueError('Source shard schema mismatch: '+name)
            config['sources'][name] = {'files': [p.name for p in paths], 'schema': schemas[0],
                                      'fingerprints': {p.name: fingerprint(p) for p in paths}}
    if model or preprocessing:
        if not model or not preprocessing:
            raise ValueError('Both --model and --preprocessing are required')
        model, preprocessing = Path(model).resolve(), Path(preprocessing).resolve()
        pre = read_json(preprocessing)
        predictors = pre['predictors']
        booster = lgb.Booster(model_str=model.read_text(encoding='utf-8'))
        if set(predictors) & METADATA or not predictors or len(set(predictors)) != len(predictors):
            raise ValueError('Unsafe predictor list')
        names = booster.feature_name()
        # Original A fit explicitly supplies these names; positional-only research
        # models cannot establish the champion's feature identity.
        if names != predictors:
            raise ValueError('Model feature names/order do not match preprocessing')
        if booster.num_feature() != len(predictors) or booster.params.get('objective') != 'binary':
            raise ValueError('Expected a binary LightGBM model with the locked predictor count')
        config['model'] = {'path': str(model), 'sha256': sha256(model),
                           'preprocessing_path': str(preprocessing), 'preprocessing_sha256': sha256(preprocessing),
                           'version': model.stem+'_'+sha256(model)[:12], 'feature_names': names}
        champion_manifest = model.parent/'manifest.json'
        if champion_manifest.exists():
            provenance = read_json(champion_manifest)
            if provenance.get('status') != 'VERIFIED':
                raise ValueError('Champion provenance is not VERIFIED')
            for filename, entry in provenance['artifacts'].items():
                if sha256(model.parent/filename) != entry['sha256']:
                    raise ValueError('Champion artifact fingerprint mismatch: '+filename)
            config['model']['version'] = provenance['model_version']
            config['model']['provenance_path'] = str(champion_manifest)
            config['model']['provenance_sha256'] = sha256(champion_manifest)
    if Path(destination).exists():
        raise FileExistsError('Configuration already exists; use a new filename')
    write_json(destination, config)
    return config


def load_config(path):
    config = read_json(path)
    config['_sha256'] = sha256(path)
    if config['scope'] != 'DEPTH_0_1' or set(config['sources']) != set(SOURCE_FILES):
        raise ValueError('Unsupported source scope')
    if set(config['recipes']) != set(config['sources']):
        raise ValueError('Source/recipe mismatch')
    for name, info in config['sources'].items():
        if info['files'] != SOURCE_FILES[name]:
            raise ValueError('Only the audited depth 0/1 source files are allowed')

    return config


@contextmanager
def batch_lock(config, week):
    path = Path(config['output_root'])/'metadata'/f'week_{week:03d}.lock'
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError('Batch already running (or stale lock): '+str(path)) from None
    try:
        os.write(descriptor, f'pid={os.getpid()} started={now()}'.encode())
        os.close(descriptor)
        yield
    finally:
        path.unlink(missing_ok=True)


def connection():
    con = duckdb.connect()
    con.execute("SET memory_limit='1GB'")
    con.execute('SET threads=2')
    return con


def export(con, relation, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    con.execute(f'COPY (SELECT * FROM {qi(relation)} ORDER BY case_id) TO {qs(str(path))} '
                '(FORMAT PARQUET, COMPRESSION ZSTD)')


def validate_base(con, week):
    columns = {r[0] for r in con.execute('DESCRIBE base').fetchall()}
    if not {'case_id', 'WEEK_NUM', 'date_decision'} <= columns or 'target' in columns:
        raise ValueError('Invalid base schema or target leakage')
    rows, unique, missing, wrong, dates = con.execute('SELECT COUNT(*), COUNT(DISTINCT case_id), '
        'COUNT(*) FILTER (WHERE case_id IS NULL), '
        'COUNT(*) FILTER (WHERE WEEK_NUM IS NULL OR WEEK_NUM != ?), '
        'COUNT(*) FILTER (WHERE TRY_CAST(date_decision AS DATE) IS NULL) FROM base', [week]).fetchone()
    if rows == 0 or rows != unique or missing or wrong or dates:
        raise ValueError(f'Invalid/empty base batch: rows={rows}, unique={unique}, null_ids={missing}, wrong_week={wrong}, invalid_dates={dates}')
    return rows


def release_week(config, week, force=False):
    with batch_lock(config, week):
        return _release(config, week, force)


def _release(config, week, force=False):
    root, raw = Path(config['output_root']), Path(config['raw_root'])
    batch = f'week_{week:03d}'
    pointer = root/'incoming'/batch/'manifest.json'
    if pointer.exists() and not force:
        manifest = read_json(pointer)
        if manifest['config_sha256'] != config['_sha256']:
            raise ValueError('Batch belongs to another configuration; use a separate output root')
        LOG.info('[RELEASE SKIP] batch_id=%s already READY', batch)
        return manifest
    generation = root/'incoming'/batch/uuid.uuid4().hex
    generation.mkdir(parents=True)
    with connection() as con:
        base_path = raw/config['base_file']
        if fingerprint(base_path) != config['base_fingerprint'] or describe(con, base_path) != config['base_schema']:
            raise ValueError('Archive base changed since configuration')
        columns = [n for n, _ in config['base_schema'] if n != 'target']
        con.read_parquet(str(base_path)).filter(f'WEEK_NUM = {int(week)}').project(', '.join(map(qi, columns))).create_view('base')
        rows = validate_base(con, week)
        export(con, 'base', generation/'base.parquet')
        entries = {}
        for name, info in config['sources'].items():
            paths = [raw/f for f in info['files']]
            for p in paths:
                if fingerprint(p) != info['fingerprints'][p.name] or describe(con, p) != info['schema']:
                    raise ValueError('Archive source changed: '+str(p))
            rel = 'archive_'+name
            con.read_parquet([str(p) for p in paths]).create_view(rel)
            con.execute(f'CREATE TEMP TABLE {qi("raw_"+name)} AS SELECT s.* FROM {qi(rel)} s SEMI JOIN base USING(case_id)')
            count = con.execute('SELECT COUNT(*) FROM '+qi('raw_'+name)).fetchone()[0]
            export(con, 'raw_'+name, generation/(name+'.parquet'))
            entries[name] = {'path': str(generation/(name+'.parquet')), 'rows': count,
                             'sha256': sha256(generation/(name+'.parquet')), 'schema': info['schema'],
                             'availability': 'PRESENT' if count else 'NO_HISTORY_ROWS'}
        manifest = {'batch_id': batch, 'week_num': week, 'created_at': now(), 'status': 'READY',
                    'case_count': rows, 'config_sha256': config['_sha256'], 'sources': entries,
                    'base': {'path': str(generation/'base.parquet'), 'sha256': sha256(generation/'base.parquet'),
                             'schema': describe(con, generation/'base.parquet')}}
        write_json(pointer, manifest)
        LOG.info('[BATCH READY] week_num=%s cases=%s', week, rows)
        return manifest


def ingest(con, config, manifest):
    if manifest['status'] != 'READY' or manifest['config_sha256'] != config['_sha256']:
        raise ValueError('Manifest not READY or configuration mismatch')
    if set(manifest['sources']) != set(config['sources']):
        raise ValueError('Missing source in manifest')
    for name, entry in [('base', manifest['base']), *manifest['sources'].items()]:
        path = Path(entry['path'])
        if not path.resolve().is_relative_to((Path(config['output_root'])/'incoming'/manifest['batch_id']).resolve()):
            raise ValueError('Batch path outside incoming zone')
        if sha256(path) != entry['sha256'] or describe(con, path) != entry['schema']:
            raise ValueError('Incoming integrity/schema mismatch: '+name)
        if name != 'base' and entry['schema'] != config['sources'][name]['schema']:
            raise ValueError('Source schema mismatch: '+name)
        if name == 'base' and entry['schema'] != [r for r in config['base_schema'] if r[0] != 'target']:
            raise ValueError('Base schema mismatch')
        con.read_parquet(str(path)).create_view('base' if name == 'base' else 'raw_'+name)
    rows = validate_base(con, manifest['week_num'])
    if rows != manifest['case_count']:
        raise ValueError('Manifest case count mismatch')
    for name, info in manifest['sources'].items():
        rel = qi('raw_'+name)
        columns = {n for n, _ in info['schema']}
        if 'case_id' not in columns or 'target' in columns:
            raise ValueError('Invalid source key/target: '+name)
        count = con.execute('SELECT COUNT(*) FROM '+rel).fetchone()[0]
        invalid = con.execute(f'SELECT COUNT(*) FROM {rel} s ANTI JOIN base USING(case_id)').fetchone()[0]
        if count != info['rows'] or invalid:
            raise ValueError('Source row count/orphan mismatch: '+name)
        keys = ['case_id'] if name == 'static' else ['case_id', 'num_group1']
        if not set(keys) <= columns:
            raise ValueError('Missing natural keys: '+name)
        key_list = ', '.join(map(qi, keys))
        duplicates = con.execute(f'SELECT COUNT(*) FROM (SELECT {key_list} FROM {rel} GROUP BY {key_list} HAVING COUNT(*)>1)').fetchone()[0]
        missing = con.execute(f'SELECT COUNT(*) FROM {rel} WHERE '+' OR '.join(qi(k)+' IS NULL' for k in keys)).fetchone()[0]
        if duplicates or missing:
            raise ValueError('Duplicate/null source natural keys: '+name)
    return rows


def score(con, config):
    model = config['model']
    if model is None:
        raise ValueError('Champion weights missing. Configure an existing LightGBM model; training is prohibited.')
    if sha256(model['path']) != model['sha256'] or sha256(model['preprocessing_path']) != model['preprocessing_sha256']:
        raise ValueError('Model/preprocessing fingerprint mismatch')
    if 'provenance_path' in model and sha256(model['provenance_path']) != model['provenance_sha256']:
        raise ValueError('Champion provenance fingerprint mismatch')
    pre = read_json(model['preprocessing_path'])
    predictors, vocabulary = pre['predictors'], pre['categorical_vocabulary']
    columns = {r[0] for r in con.execute('DESCRIBE features').fetchall()}
    if set(predictors) & METADATA or 'target' in columns or not set(predictors) <= columns:
        raise ValueError('Scoring feature schema mismatch or label leakage')
    booster = lgb.Booster(model_str=Path(model['path']).read_text(encoding='utf-8'))
    if booster.feature_name() != model['feature_names'] or booster.num_feature() != len(predictors):
        raise ValueError('Model feature order mismatch')
    expressions = []
    # Same TRAIN-only vocabulary/codes and float32 conversion as baseline.load_matrix;
    # that helper itself requires target and therefore is not called during inference.
    for p in predictors:
        q = qi(p)
        if p in vocabulary:
            when = ' '.join(f'WHEN {q}={qs(v)} THEN {i}' for i, v in enumerate(vocabulary[p]))
            expressions.append(f'CAST(CASE WHEN {q} IS NULL THEN -1 {when} ELSE -2 END AS FLOAT) AS {q}')
        else:
            expressions.append(f'CAST({q} AS FLOAT) AS {q}')
    arrays = con.execute('SELECT '+', '.join(expressions)+' FROM features ORDER BY case_id').fetchnumpy()
    matrix = np.empty((len(next(iter(arrays.values()))), len(predictors)), dtype=np.float32)
    for i, p in enumerate(predictors):
        values = arrays[p]
        matrix[:, i] = values.filled(np.nan) if np.ma.isMaskedArray(values) else values
    if np.isinf(matrix).any():
        raise ValueError('Nonfinite/overflow features')
    scores = np.asarray(booster.predict(matrix, num_threads=2))
    if scores.shape != (len(matrix),) or not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError('Invalid binary risk scores')
    return scores


def data_quality_stage(config, record, phase, failure=None):
    from credit_risk.monitoring.data_quality import monitor
    summary = monitor(config, record, phase, failure=failure)
    if summary:
        record['data_quality_'+phase] = summary
        if summary['critical_count'] and failure is None:
            raise ValueError('CRITICAL data quality findings: '+summary['report_path'])


def drift_stage(config, record):
    from credit_risk.monitoring.drift import monitor
    summary = monitor(config, record)
    if summary:
        record['drift_monitoring'] = summary


def run_week(config, week, force=False, features_only=False):
    with batch_lock(config, week):
        root = Path(config['output_root'])
        batch = f'week_{week:03d}'
        success = root/'metadata'/batch/('features_success.json' if features_only else 'success.json')
        run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:12]
        metadata_path = root/'metadata'/batch/(run_id+'.json')
        record = dict(run_id=run_id, batch_id=batch, week_num=week, started_at=now(), finished_at=None,
                      status='PENDING', records_received=0, records_valid=0, records_failed=0,
                      feature_rows_created=0, prediction_rows_created=0,
                      model_version=config['model']['version'] if config['model'] else None,
                      error_message=None, config_sha256=config['_sha256'],
                      phase='FEATURES_ONLY' if features_only else 'SCORING', scoring_status='NOT_RUN')
        write_json(metadata_path, record)
        try:
            if success.exists() and not force:
                previous = read_json(success)
                if previous['config_sha256'] != config['_sha256']:
                    raise ValueError('Successful batch uses another config; choose another output root')
                for entry in previous['outputs'].values():
                    if sha256(entry['path']) != entry['sha256']:
                        raise ValueError('Successful output missing/corrupted; rerun with --force')
                data_quality_stage(config, previous, 'post')
                drift_stage(config, previous)
                record.update(status='SUCCESS', skipped=True, original_run_id=previous['run_id'], finished_at=now())
                if previous.get('drift_monitoring'):
                    record['drift_monitoring'] = previous['drift_monitoring']
                write_json(metadata_path, record)
                LOG.info('[RUN SKIP] batch_id=%s already SUCCESS', batch)
                return record
            LOG.info('[RUN START] run_id=%s week_num=%s', run_id, week)
            record['status'] = 'RUNNING'
            write_json(metadata_path, record)
            manifest = _release(config, week, force=force)
            record['records_received'] = manifest['case_count']
            data_quality_stage(config, record, 'pre')
            with connection() as con:
                rows = ingest(con, config, manifest)
                record['records_valid'] = rows
                LOG.info('[VALIDATION] success cases=%s', rows)
                build_features(con, config['recipes'])
                feature_schema = dict((n, t) for n, t, *_ in con.execute('DESCRIBE features').fetchall())
                if any(feature_schema.get(n) != t for n, t in config['expected_features']):
                    raise ValueError('Required feature names/types mismatch')
                result_rows, unique = con.execute('SELECT COUNT(*), COUNT(DISTINCT case_id) FROM features').fetchone()
                if result_rows != rows or unique != rows:
                    raise ValueError('Feature row explosion/population change')
                outputs = {}
                # Processed source tables reflect the exact cleaning used by FE.
                for name in config['sources']:
                    path = root/'processed'/batch/run_id/(name+'.parquet')
                    export(con, 'clean_'+name, path)
                    outputs['processed_'+name] = {'path': str(path), 'sha256': sha256(path)}
                features_path = root/'features'/batch/run_id/'features.parquet'
                export(con, 'features', features_path)
                record['feature_rows_created'] = rows
                LOG.info('[FEATURES] rows=%s', rows)
                outputs['features'] = {'path': str(features_path), 'sha256': sha256(features_path)}
                if features_only:
                    record.update(status='SUCCESS', finished_at=now(), outputs=outputs,
                                  scoring_status='DEFERRED')
                    data_quality_stage(config, record, 'post')
                    write_json(metadata_path, record)
                    write_json(success, record)
                    LOG.info('[FEATURE RUN SUCCESS] scoring deferred path=%s', features_path)
                    return record
                scores = score(con, config)
                frame = con.execute('SELECT case_id, WEEK_NUM AS week_num FROM features ORDER BY case_id').df()
                frame['risk_score'] = scores
                frame['model_version'] = record['model_version']
                frame['run_id'] = run_id
                frame['scored_at'] = now()
                con.register('predictions', frame)
                predictions_path = root/'predictions'/batch/run_id/'predictions.parquet'
                export(con, 'predictions', predictions_path)
                outputs.update(features={'path': str(features_path), 'sha256': sha256(features_path)},
                               predictions={'path': str(predictions_path), 'sha256': sha256(predictions_path)})
                record.update(status='SUCCESS', finished_at=now(), prediction_rows_created=rows, outputs=outputs,
                              scoring_status='SUCCESS')
                data_quality_stage(config, record, 'post')
                drift_stage(config, record)
                write_json(metadata_path, record)
                write_json(success, record)
                LOG.info('[RUN SUCCESS] predictions=%s path=%s', rows, predictions_path)
                return record
        except Exception as exc:
            record.update(status='FAILED', finished_at=now(), error_message=str(exc),
                          records_failed=record['records_received']-record['records_valid'])
            try:
                data_quality_stage(config, record, 'failure', failure=exc)
            except Exception as monitoring_exc:
                record['data_quality_error'] = str(monitoring_exc)
            write_json(metadata_path, record)
            LOG.error('[RUN FAILED] %s', exc)
            raise
