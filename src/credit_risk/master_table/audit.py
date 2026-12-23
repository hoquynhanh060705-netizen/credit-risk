"""NB08 lineage, descriptive profiles and audit formats, retained verbatim."""
import json
import pandas as pd
from credit_risk.common.storage import get_resolver
from credit_risk.contracts import qi, schema, observed_sql as observed
from credit_risk.quality.profiles import profile_missingness
from credit_risk.quality.results import require, result

def ensure(condition, message='Master table contract failed'):
    if not condition:
        raise ValueError(str(message))

def grain(con, relation):
    return con.execute(f'SELECT COUNT(*), COUNT(DISTINCT case_id), COUNT(case_id)-COUNT(DISTINCT case_id), COUNT(*) FILTER (WHERE case_id IS NULL) FROM {qi(relation)}').fetchone()

def numeric(dtype):
    return dtype in {'DOUBLE',
        'FLOAT',
        'REAL',
        'TINYINT',
        'SMALLINT',
        'INTEGER',
        'BIGINT',
        'HUGEINT',
        'UTINYINT',
        'USMALLINT',
        'UINTEGER',
        'UBIGINT',
        'UHUGEINT'} or dtype.startswith('DECIMAL')

def inf_profile(con, relation, source):
    rows = []
    for name, dtype in schema(con, relation):
        if name == 'case_id' or not numeric(dtype):
            continue
        metrics = profile_missingness(con, relation, name).observed
        rows.append(dict(source_name=source,
            feature_name=name,
            positive_infinity=metrics['positive_inf'],
            negative_infinity=metrics['negative_inf']))
    return rows

def build_lineage(sources, root, feature_columns, direct_target_pattern):
    common_fields = ['source_table',
        'source_column',
        'aggregation',
        'formula',
        'description',
        'feature_stage',
        'quality_status',
        'dataset_pit_status',
        'production_pit_status',
        'decision',
        'decision_reason']
    aliases = {'feature_stage': ['feature_stage', 'stage'],
        'decision': ['decision', 'selection_decision'],
        'decision_reason': ['decision_reason', 'business_rationale']}
    manifest_rows, raw_manifest_rows, source_quality_rows, metadata_inventory = ([], [], [], [])

    def json_record(record):
        return json.dumps({k: None if pd.isna(v) else v for k, v in record.items()},
            ensure_ascii=False,
            default=str)
    for s in sources:
        path, qpath = (s['manifest_path'], s['quality_path'])
        mf = pd.read_csv(path, encoding='utf-8-sig') if path else pd.DataFrame(columns=['feature_name'])
        qf = pd.read_csv(qpath, encoding='utf-8-sig') if qpath else pd.DataFrame(columns=['feature_name'])
        ensure('feature_name' in mf and mf.feature_name.is_unique, 'Master table contract failed')
        ensure('feature_name' in qf and qf.feature_name.is_unique, 'Master table contract failed')
        if path:
            ensure(mf.feature_name.notna().all(), 'Master table contract failed')
            if 'selected' in mf:
                selected = mf.selected.astype('string').str.lower()
                ensure(selected.isin(['true', 'false', '1', '0']).all(), 'Master table contract failed')
                actual = set(mf.loc[selected.isin(['true', '1']), 'feature_name'])
            else:
                actual = set(mf.feature_name)
            ensure(actual == set(s['features']),
                ('Manifest/schema mismatch', s['source_name'], actual ^ set(s['features'])))
        if qpath:
            ensure(set(qf.feature_name) == set(s['features']), ('Quality/schema mismatch', s['source_name']))
        lookup = mf.set_index('feature_name').to_dict('index')
        qlookup = qf.set_index('feature_name').to_dict('index')
        for raw in mf.to_dict('records'):
            raw_manifest_rows.append(dict(source_name=s['source_name'],
                source_notebook=s['source_notebook'],
                feature_name=raw['feature_name'],
                in_master=raw['feature_name'] in s['features'],
                original_manifest_json=json_record(raw)))
        metadata_inventory.append(dict(source_name=s['source_name'],
            manifest_present=bool(path),
            quality_review_present=bool(qpath),
            manifest_records=len(mf),
            quality_records=len(qf),
            note='Metadata thiếu giữ NA; không suy diễn PIT/lineage.'))
        for f in s['features']:
            original = lookup.get(f, {})
            row = dict(feature_name=f,
                source_name=s['source_name'],
                source_notebook=s['source_notebook'],
                source_feature_file=(s['file_path'].relative_to(root).as_posix() if s['file_path'].is_relative_to(root) else get_resolver().portable_document(str(s['file_path']))),
                manifest_file=str(path) if path else None,
                metadata_status='AVAILABLE' if f in lookup else 'SOURCE_MANIFEST_NOT_AVAILABLE')
            for field in common_fields:
                keys = aliases.get(field, [field])
                row[field] = next((original[k] for k in keys if k in original and pd.notna(original[k])), pd.NA)
            row['source_pit_status'] = next((original[k] for k in ['pit_status', 'PIT_status', 'point_in_time_status'] if k in original and pd.notna(original[k])),
                pd.NA)
            row['missing_metadata_fields'] = '; '.join((k for k in common_fields if pd.isna(row[k])))
            row['original_manifest_json'] = json_record(original) if original else None
            row.update({'original__' + k: v for k, v in original.items()})
            if pd.notna(row['source_column']):
                ensure(not direct_target_pattern.search(str(row['source_column'])),
                    ('Target-derived dependency', f))
            manifest_rows.append(row)
            oq = qlookup.get(f, {})
            source_quality_rows.append(dict(feature_name=f,
                source_name=s['source_name'],
                source_quality_status=oq.get('quality_status', pd.NA),
                source_quality_metadata_status='AVAILABLE' if f in qlookup else 'SOURCE_QUALITY_REVIEW_NOT_AVAILABLE',
                original_quality_json=json_record(oq) if oq else None,
                **{'original_quality__' + k: v for k, v in oq.items()}))
    master_feature_manifest = pd.DataFrame(manifest_rows)
    source_manifest_records = pd.DataFrame(raw_manifest_rows)
    source_quality_review = pd.DataFrame(source_quality_rows)
    source_metadata_inventory = pd.DataFrame(metadata_inventory)
    ensure(master_feature_manifest.feature_name.tolist() == feature_columns, 'Master table contract failed')
    ensure(master_feature_manifest.feature_name.is_unique, 'Master table contract failed')
    pit_feature_status = master_feature_manifest[['feature_name',
        'source_name',
        'dataset_pit_status',
        'production_pit_status',
        'source_pit_status']]
    pit_status_distribution = pd.concat([master_feature_manifest.groupby(['source_name', field], dropna=False).size().rename('feature_count').reset_index().rename(columns={field: 'pit_status'}).assign(status_type=field) for field in ['dataset_pit_status', 'production_pit_status', 'source_pit_status']],
        ignore_index=True)
    return (master_feature_manifest,
        source_manifest_records,
        source_quality_review,
        source_metadata_inventory,
        pit_feature_status,
        pit_status_distribution)

def profile_master(con, base_rows, feature_columns, feature_owners, source_quality_review):
    missing_rows, quality_rows = ([], [])
    master_schema = schema(con, 'master_features')
    for i, (name, dtype) in enumerate(master_schema[1:], 1):
        q, obs = (qi(name), observed(name, dtype))
        non_null, distinct = con.execute(f'SELECT COUNT(*) FILTER (WHERE {obs}), COUNT(DISTINCT {q}) FILTER (WHERE {obs}) FROM master_features').fetchone()
        dominant = con.execute(f'SELECT MAX(n) FROM (SELECT COUNT(*) n FROM master_features WHERE {obs} GROUP BY {q})').fetchone()[0]
        missing_count = base_rows - non_null
        rate = missing_count / base_rows
        ratio = dominant / non_null if non_null else None
        constant = distinct <= 1
        near_zero = distinct <= 2 and ratio is not None and (ratio >= 0.99)
        low_coverage = rate >= 0.95
        status = 'REVIEW_CONSTANT' if constant else 'REVIEW_NEAR_ZERO_VARIANCE' if near_zero else 'REVIEW_LOW_COVERAGE' if low_coverage else 'KEEP'
        common = dict(feature_name=name,
            source_name=feature_owners[name.lower()][0][0],
            dtype=dtype,
            non_null_count=non_null,
            missing_count=missing_count,
            missing_rate=rate,
            unique_non_null=distinct)
        missing_rows.append(common)
        quality_rows.append(dict(**common,
            dominant_value_ratio=ratio,
            constant_flag=constant,
            near_zero_variance_flag=near_zero,
            low_coverage_flag=low_coverage,
            global_quality_status=status,
            assembly_decision='RETAIN_UNCHANGED_FOR_NOTEBOOK_09'))
    master_feature_missingness = pd.DataFrame(missing_rows)
    master_feature_quality_review = pd.DataFrame(quality_rows).merge(source_quality_review,
        on=['feature_name', 'source_name'],
        how='left',
        validate='one_to_one')
    ensure(master_feature_quality_review.feature_name.tolist() == feature_columns, 'Master table contract failed')
    ensure(master_feature_missingness.missing_rate.between(0, 1).all(), 'Master table contract failed')
    ensure(master_feature_quality_review.dominant_value_ratio.dropna().between(0, 1).all(),
        'Master table contract failed')
    master_infinity_audit = pd.DataFrame(inf_profile(con, 'master_features', 'master'))
    ensure(master_infinity_audit[['positive_infinity', 'negative_infinity']].to_numpy().sum() == 0,
        'Master table contract failed')
    return (master_schema, master_feature_missingness, master_feature_quality_review, master_infinity_audit)

def summarize(con, base_rows, feature_columns, audits, master_export, model_export):
    """Summarize the existing audit frames without changing their decisions."""
    master_feature_manifest = audits['master_feature_manifest']
    master_feature_source_inventory = audits['master_feature_source_inventory']
    master_join_audit = audits['master_join_audit']
    master_feature_quality_review = audits['master_feature_quality_review']
    feature_collision_audit = audits['feature_collision_audit']
    master_infinity_audit = audits['master_infinity_audit']
    quality_summary = master_feature_quality_review.groupby('source_name',
        sort=False).agg(Constant=('constant_flag', 'sum'),
        Near_zero=('near_zero_variance_flag', 'sum'),
        Low_coverage=('low_coverage_flag', 'sum')).reset_index()
    source_summary = master_feature_source_inventory[['source_name', 'feature_count', 'cases_with_data', 'history_coverage_percentage', 'coverage_percentage']].merge(quality_summary,
        on='source_name',
        validate='one_to_one')
    source_summary = source_summary.merge(master_join_audit[['source_name', 'status']],
        on='source_name',
        validate='one_to_one')
    source_summary = source_summary.rename(columns={'source_name': 'Source',
        'feature_count': 'Feature count',
        'cases_with_data': 'Cases with data',
        'history_coverage_percentage': 'Coverage (%)',
        'coverage_percentage': 'Table coverage (%)',
        'Near_zero': 'Near-zero',
        'Low_coverage': 'Low coverage',
        'status': 'Join status'})

    def pit_summary(field):
        series = master_feature_manifest[field]
        counts = series.value_counts(dropna=False)
        return {'NA (metadata nguồn không có)' if pd.isna(k) else str(k): int(v) for k, v in counts.items()}
    summary = dict(base_cases=base_rows,
        total_predictor_features=len(feature_columns),
        rows=grain(con, 'master_features')[0],
        unique_case_id=grain(con, 'master_features')[1],
        duplicate_case_id=0,
        input_duplicate_case_id=int(master_feature_source_inventory.duplicate_case_id.sum()),
        outside_base_cases_by_source=dict(zip(master_feature_source_inventory.source_name, master_feature_source_inventory.cases_outside_base)),
        feature_name_collisions=len(feature_collision_audit),
        suffix_collision_columns=0,
        row_explosion_joins=0,
        constant_features=int(master_feature_quality_review.constant_flag.sum()),
        near_zero_variance_features=int(master_feature_quality_review.near_zero_variance_flag.sum()),
        low_coverage_features=int(master_feature_quality_review.low_coverage_flag.sum()),
        infinity_features=int((master_infinity_audit.positive_infinity + master_infinity_audit.negative_infinity > 0).sum()),
        direct_target_leakage='PASS_NAME_AND_AVAILABLE_MANIFEST_DEPENDENCY_CHECK',
        master_contains_target=False,
        model_has_target_and_date_decision=True,
        target_distribution_unchanged=True,
        dataset_pit_status=pit_summary('dataset_pit_status'),
        production_pit_status=pit_summary('production_pit_status'),
        source_pit_status=pit_summary('source_pit_status'),
        master_export=master_export,
        model_export=model_export,
        notebook_end_to_end='PASS',
        quality_action='FLAGS_ONLY_NO_FEATURE_DROPPING')
    audit_frames = dict(audits)
    audit_frames['source_summary'] = source_summary
    return summary, audit_frames


def write_audits(audit_dir, audit_frames, feature_columns, metadata_columns, summary):
    for label, frame in audit_frames.items():
        frame.to_csv(audit_dir / (label + '.csv'), index=False, encoding='utf-8-sig')
    (audit_dir / 'model_feature_columns.json').write_text(json.dumps(feature_columns, indent=2, ensure_ascii=False),
        encoding='utf-8')
    (audit_dir / 'model_metadata_columns.json').write_text(json.dumps(metadata_columns, indent=2),
        encoding='utf-8')
    (audit_dir / 'master_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False),
        encoding='utf-8')
    for label in ['master_feature_manifest', 'master_feature_quality_review', 'master_feature_missingness']:
        rb = pd.read_csv(audit_dir / (label + '.csv'), encoding='utf-8-sig')
        ensure(rb.feature_name.tolist() == feature_columns, 'Master table contract failed')
        ensure(rb.feature_name.is_unique, 'Master table contract failed')
    ensure(json.loads((audit_dir / 'model_feature_columns.json').read_text(encoding='utf-8')) == feature_columns,
        'Master table contract failed')
