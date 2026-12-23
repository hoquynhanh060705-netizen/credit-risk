"""Stable NB08 assembly; source features and output contracts are unchanged."""
from dataclasses import dataclass
from pathlib import Path
from collections import defaultdict
import ast
import hashlib
import json
import os
import re
import tempfile
import uuid
import duckdb
import pandas as pd
from credit_risk.artifacts import check_physical_schema, sha256, validate_parquet
from credit_risk.contracts import qi, qs, schema
from credit_risk.quality.keys import check_keys, check_required_columns
from credit_risk.quality.joins import guarded_left_join, check_join_output
from credit_risk.quality.results import require
from credit_risk.temporal.split import check_decision_dates
from credit_risk.temporal.policy import TemporalEvidence, capability_matrix, evidence_from_nb12
from credit_risk.master_table.audit import ensure, grain, inf_profile, build_lineage, profile_master, summarize, write_audits
from credit_risk.common.storage import external_path, get_resolver
from credit_risk.common.publication import publish_bundle

def path_expr(node, env):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name) and node.id in env:
        return env[node.id]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        return Path(path_expr(node.left, env)) / path_expr(node.right, env)
    raise ValueError('Biểu thức path không được hỗ trợ; cần review cấu hình notebook nguồn.')

def discover_config(root, path, *, resolve_storage=True):
    notebook = json.loads(path.read_text(encoding='utf-8'))
    env = {'ROOT': root}
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code':
            continue
        for stmt in ast.parse(''.join(cell['source'])).body:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                name = stmt.targets[0].id
                if name in {'RAW_DIR', 'BASE_PATH', 'OUTPUT_PATH', 'AUDIT_DIR'}:
                    env[name] = Path(path_expr(stmt.value, env)).resolve()
    ensure('OUTPUT_PATH' in env, path)
    if 'BASE_PATH' not in env:
        env['BASE_PATH'] = env['RAW_DIR'] / 'train_base.parquet'
    if resolve_storage:
        for name in ('RAW_DIR', 'BASE_PATH', 'OUTPUT_PATH', 'AUDIT_DIR'):
            if name in env:
                relative = env[name].relative_to(root).as_posix()
                env[name] = external_path(relative, must_exist=True)
    return env
SOURCE_SPECS = [('credit_bureau_a', '03', 'cba_', {'has_credit_bureau_a'}, 'has_credit_bureau_a'),
    ('credit_bureau_b', '04', 'cbb_', {'has_credit_bureau_b'}, 'has_credit_bureau_b'),
    ('static', '05', 'static_', set(), None),
    ('previous_application', '06', 'prev_', set(), 'prev_application_count'),
    ('person', '07', 'person_', set(), 'person_record_count')]

def discover_sources(root):
    sources = []
    for name, number, prefix, exceptions, presence in SOURCE_SPECS:
        candidates = sorted((root / 'notebooks').glob(number + '_*.ipynb'))
        ensure(len(candidates) == 1, (number, candidates))
        notebook_path = candidates[0]
        cfg = discover_config(root, notebook_path)
        ensure(cfg['OUTPUT_PATH'].is_file(), cfg['OUTPUT_PATH'])
        source_audit = cfg.get('AUDIT_DIR')
        manifests = sorted(source_audit.glob('*manifest.csv')) if source_audit else []
        quality = sorted(source_audit.glob('*feature_quality_review.csv')) if source_audit else []
        ensure(len(manifests) <= 1 and len(quality) <= 1, 'Metadata không rõ nguồn; dừng để review.')
        sources.append(dict(source_name=name,
            source_notebook=notebook_path.name,
            notebook_path=notebook_path,
            notebook_sha256=hashlib.sha256(notebook_path.read_bytes()).hexdigest(),
            file_path=cfg['OUTPUT_PATH'],
            base_path=cfg['BASE_PATH'],
            prefix=prefix,
            exceptions=exceptions,
            presence=presence,
            audit_dir=source_audit,
            manifest_path=manifests[0] if manifests else None,
            quality_path=quality[0] if quality else None))
    base_paths = {s['base_path'].resolve() for s in sources}
    ensure(len(base_paths) == 1, ('Base giữa NB03–07 không đồng nhất', base_paths))
    base_path = next(iter(base_paths))
    return (sources, base_path)

def prepare_base(con, base_path):
    base_schema = con.execute('DESCRIBE SELECT * FROM read_parquet(?)', [base_path.as_posix()]).fetchall()
    base_names = [r[0] for r in base_schema]
    con.read_parquet(base_path.as_posix()).create_view('train_base_input')
    require(check_required_columns(con, 'train_base_input', ['case_id', 'target', 'date_decision']))
    metadata_columns = ['case_id', 'date_decision', 'target'] + [n for n in ['WEEK_NUM', 'MONTH'] if n in base_names]
    con.read_parquet(base_path.as_posix()).project(', '.join(map(qi, metadata_columns))).create_view('train_base_raw')
    require(check_keys(con, 'train_base_raw'))
    require(check_decision_dates(con, 'train_base_raw'))
    base_grain = grain(con, 'train_base_raw')
    base_rows = base_grain[0]
    date_stats = con.execute('SELECT MIN(TRY_CAST(date_decision AS DATE)),\n    MAX(TRY_CAST(date_decision AS DATE)), COUNT(*) FILTER (WHERE\n    date_decision IS NULL OR TRY_CAST(date_decision AS DATE) IS NULL) FROM train_base_raw').fetchone()
    con.execute('CREATE TEMP TABLE train_base AS SELECT * FROM train_base_raw')
    base_target_counts = con.execute('SELECT target, COUNT(*) AS cases FROM train_base GROUP BY target ORDER BY target').df()
    base_target_counts['share'] = base_target_counts.cases / base_rows
    base_population_audit = pd.DataFrame([dict(rows=base_rows,
        unique_case_id=base_grain[1],
        duplicate_case_id=base_grain[2],
        missing_case_id=base_grain[3],
        date_decision_min=str(date_stats[0]),
        date_decision_max=str(date_stats[1]),
        metadata_columns='; '.join(metadata_columns))])
    return (metadata_columns, base_grain, base_rows, base_target_counts, base_population_audit)

def validate_sources(con, root, sources, base_rows, metadata_columns):
    inventory_rows, infinity_rows, collision_rows, feature_owners = ([], [], [], defaultdict(list))
    direct_target_pattern = re.compile('(^|_)(target|label|response)(_|$)', re.I)
    for s in sources:
        name, path = (s['source_name'], s['file_path'])
        require(check_physical_schema(con, path))
        rel = 'source_' + name
        con.read_parquet(path.as_posix()).create_view(rel)
        require(check_required_columns(con, rel, ['case_id']))
        require(check_keys(con, rel))
        sch = schema(con, rel)
        features = [n for n, _ in sch if n != 'case_id']
        ensure(not set(features) & {'target', 'date_decision', 'num_group1', 'num_group2'}, name)
        ensure(not [n for n in features if direct_target_pattern.search(n)], ('Direct target name', name))
        ensure(not [n for n in features if n.endswith(('_x', '_y'))], name)
        ensure(all((n.startswith(s['prefix']) or n in s['exceptions'] for n in features)), name)
        ensure(dict(sch)['case_id'] == dict(schema(con, 'train_base'))['case_id'], ('Key type', name))
        g = grain(con, rel)
        matched = con.execute(f'SELECT COUNT(*) FROM {qi(rel)} SEMI JOIN train_base USING(case_id)').fetchone()[0]
        outside = g[0] - matched
        min_id, max_id = con.execute(f'SELECT MIN(case_id),MAX(case_id) FROM {qi(rel)}').fetchone()
        if s['presence']:
            p = qi(s['presence'])
            ensure(s['presence'] in features, 'Master table contract failed')
            invalid = f'{p} IS NULL OR {p} NOT IN (0,1)' if s['presence'].startswith('has_') else f'{p}<=0'
            ensure(con.execute(f'SELECT COUNT(*) FROM {qi(rel)} WHERE {invalid}').fetchone()[0] == 0,
                'Master table contract failed')
            condition = f's.{p}=1' if s['presence'].startswith('has_') else f's.{p}>0'
            history_cases = con.execute(f'SELECT COUNT(*) FROM {qi(rel)} s SEMI JOIN train_base USING(case_id) WHERE {condition}').fetchone()[0]
            presence_basis = s['presence']
        else:
            history_cases, presence_basis = (matched, 'case_id (Static application-level table)')
        s.update(relation=rel,
            schema=sch,
            features=features,
            grain=g,
            matched_cases=matched,
            history_cases=history_cases)
        inventory_rows.append(dict(source_name=name,
            source_notebook=s['source_notebook'],
            notebook_sha256=s['notebook_sha256'],
            file_path=(path.relative_to(root).as_posix() if path.is_relative_to(root) else 'data/processed/' + path.name),
            file_size_bytes=path.stat().st_size,
            rows=g[0],
            columns=len(sch),
            unique_case_id=g[1],
            duplicate_case_id=g[2],
            missing_case_id=g[3],
            feature_count=len(features),
            min_case_id=min_id,
            max_case_id=max_id,
            cases_in_base=matched,
            cases_outside_base=outside,
            cases_missing_from_base=base_rows - matched,
            coverage_percentage=100 * matched / base_rows,
            cases_with_data=history_cases,
            history_coverage_percentage=100 * history_cases / base_rows,
            presence_basis=presence_basis,
            manifest_path=str(s['manifest_path']) if s['manifest_path'] else None,
            quality_path=str(s['quality_path']) if s['quality_path'] else None,
            status='PASS' if outside == 0 else 'PASS_WITH_OUTSIDE_BASE_REPORTED'))
        infinity_rows.extend(inf_profile(con, rel, name))
        for f in features:
            feature_owners[f.lower()].append((name, f))
    master_feature_source_inventory = pd.DataFrame(inventory_rows)
    input_infinity_audit = pd.DataFrame(infinity_rows)
    bad_inf = input_infinity_audit.query('positive_infinity>0 or negative_infinity>0')
    ensure(bad_inf.empty, '±inf ở input: sửa root cause tại notebook nguồn, không replace ở NB08.')
    for owners in feature_owners.values():
        if len(owners) > 1:
            collision_rows.append(dict(feature_name=owners[0][1], sources='; '.join((o[0] for o in owners))))
    feature_collision_audit = pd.DataFrame(collision_rows, columns=['feature_name', 'sources'])
    ensure(feature_collision_audit.empty,
        'Feature collision: cần đổi tên có nguồn gốc tại source, không thêm suffix.')
    feature_columns = [f for s in sources for f in s['features']]
    ensure(len(feature_columns) == len(set(feature_columns)), 'Master table contract failed')
    ensure(not set(feature_columns) & set(metadata_columns), 'Master table contract failed')
    return (feature_columns,
        feature_owners,
        direct_target_pattern,
        master_feature_source_inventory,
        input_infinity_audit,
        feature_collision_audit)

def assemble_master(con, sources, base_grain, base_rows):
    con.execute('CREATE TEMP TABLE master_stage_0 AS SELECT case_id FROM train_base')
    join_rows = []
    current = 'master_stage_0'
    for order, s in enumerate(sources, 1):
        before = grain(con, current)
        previous_schema = schema(con, current)
        next_rel = 'master_stage_' + str(order)
        guarded_left_join(con, current, s['relation'], next_rel, allow_orphans=True)
        after = grain(con, next_rel)
        ensure(after == before == base_grain, ('Row explosion/population change', s['source_name'], before, after))
        ensure(schema(con, next_rel) == previous_schema + [(n, t) for n, t in s['schema'] if n != 'case_id'],
            'Master table contract failed')
        audit = dict(join_order=order,
            source_name=s['source_name'],
            rows_before=before[0],
            rows_after=after[0],
            row_delta=after[0] - before[0],
            unique_case_before=before[1],
            unique_case_after=after[1],
            duplicate_case_after=after[2],
            source_cases=s['grain'][0],
            matched_cases=s['matched_cases'],
            unmatched_base_cases=base_rows - s['matched_cases'],
            source_coverage=s['matched_cases'] / base_rows,
            history_coverage=s['history_cases'] / base_rows,
            features_added=len(s['features']),
            status='PASS')
        join_rows.append(audit)
        con.execute('DROP TABLE ' + qi(current))
        current = next_rel
    con.execute('ALTER TABLE ' + qi(current) + ' RENAME TO master_features')
    master_join_audit = pd.DataFrame(join_rows)
    return master_join_audit

def validate_datasets(con,
    master_schema,
    feature_columns,
    metadata_columns,
    base_grain,
    base_rows,
    master_feature_source_inventory,
    base_target_counts,
    direct_target_pattern):
    master_columns = [n for n, _ in master_schema]
    ensure(master_columns == ['case_id'] + feature_columns, 'Master table contract failed')
    require(check_keys(con, 'master_features'))
    ensure(grain(con, 'master_features') == base_grain, 'Master table contract failed')
    ensure(len(master_columns) == len(set(master_columns)), 'Master table contract failed')
    ensure(len(feature_columns) == int(master_feature_source_inventory.feature_count.sum()),
        'Master table contract failed')
    ensure(not set(master_columns) & {'target', 'date_decision', 'num_group1', 'num_group2'},
        'Master table contract failed')
    ensure(not [n for n in master_columns if n.endswith(('_x', '_y'))], 'Master table contract failed')
    ensure(not [n for n in feature_columns if direct_target_pattern.search(n)], 'Master table contract failed')
    ensure(con.execute('SELECT COUNT(*) FROM master_features ANTI JOIN train_base USING(case_id)').fetchone()[0] == 0,
        'Master table contract failed')
    ensure(con.execute('SELECT COUNT(*) FROM train_base ANTI JOIN master_features USING(case_id)').fetchone()[0] == 0,
        'Master table contract failed')
    model_projection = ', '.join(('b.' + qi(n) for n in metadata_columns)) + ', ' + ', '.join(('m.' + qi(n) for n in feature_columns))
    con.execute(f'CREATE TEMP VIEW model_dataset AS SELECT {model_projection} FROM train_base b LEFT JOIN master_features m USING(case_id)')
    for check in check_join_output(con, 'train_base', 'model_dataset'):
        require(check)
    model_schema = schema(con, 'model_dataset')
    ensure(grain(con, 'model_dataset') == base_grain, 'Master table contract failed')
    ensure([n for n, _ in model_schema] == metadata_columns + feature_columns, 'Master table contract failed')
    ensure(len(model_schema) == len(set((n for n, _ in model_schema))), 'Master table contract failed')
    ensure(not set(feature_columns) & {'case_id', 'target', 'date_decision', 'WEEK_NUM', 'MONTH'},
        'Master table contract failed')
    model_target_counts = con.execute('SELECT target, COUNT(*) AS cases FROM model_dataset GROUP BY target ORDER BY target').df()
    model_target_counts['share'] = model_target_counts.cases / base_rows
    pd.testing.assert_frame_equal(base_target_counts, model_target_counts)
    ensure(con.execute('SELECT COUNT(*) FROM model_dataset m JOIN train_base b USING(case_id) WHERE m.target IS DISTINCT FROM b.target OR m.date_decision IS DISTINCT FROM b.date_decision').fetchone()[0] == 0,
        'Master table contract failed')
    return model_target_counts


@dataclass(frozen=True)
class BuildResult:
    output_dir: Path
    feature_columns: list[str]
    metadata_columns: list[str]
    summary: dict
    audits: dict[str, pd.DataFrame]
    temporal_capabilities: dict
    equivalence: dict
    published: bool


def export_dataset(con, relation, stage, base_rows):
    """Export only into staging and compare every value before publication."""
    path = stage / (relation + '.parquet')
    con.execute(f'COPY (SELECT * FROM {qi(relation)} ORDER BY case_id) '
                f'TO {qs(path.as_posix())} (FORMAT PARQUET, COMPRESSION ZSTD)')
    checks = validate_parquet(con, relation, path, relation + '_exported')
    columns = [n for n, _ in schema(con, relation) if n != 'case_id']
    batches = [c for c in checks if c.check_id == 'round_trip_values']
    audit = [dict(dataset=relation, batch_start=start,
                  columns='; '.join(columns[start:start + 12]),
                  differences=check.observed, rows=base_rows,
                  comparison='FULL_VALUE_IS_DISTINCT_FROM', status='PASS')
             for start, check in zip(range(0, len(columns), 12), batches)]
    # Audit paths describe the stable public contract, never staging locations.
    summary = dict(status='PASS', rows=base_rows,
                   columns=len(schema(con, relation)),
                   path='data/processed/' + path.name)
    return summary, audit


def compare_artifacts(con, reference, candidate):
    """Exact logical equivalence, including CSV ordering and JSON feature lists.

    Parquet compression/physical encoding may differ; all typed values must match.
    This function never writes to either directory.
    """
    candidate = Path(candidate)
    ref = (lambda name: reference[name]) if isinstance(reference, dict) else (lambda name: Path(reference) / name)
    report = {'status': 'PASS', 'datasets': {}, 'audits': {}}
    for name in ('master_features', 'model_dataset'):
        ref_path, new_path = ref(name + '.parquet'), candidate / (name + '.parquet')
        if not ref_path.is_file() or not new_path.is_file():
            raise FileNotFoundError(f'Missing equivalence input: {ref_path} or {new_path}')
        ref_rel = 'equivalence_' + uuid.uuid4().hex
        new_rel = 'equivalence_' + uuid.uuid4().hex
        require(check_physical_schema(con, ref_path))
        con.read_parquet(ref_path.as_posix()).create_view(ref_rel)
        try:
            checks = validate_parquet(con, ref_rel, new_path, new_rel)
            report['datasets'][name] = dict(
                rows=grain(con, ref_rel)[0], columns=len(schema(con, ref_rel)),
                schema=schema(con, ref_rel), differences=0,
                comparison='ALL_ROWS_ALL_COLUMNS_IS_DISTINCT_FROM',
                checks=[c.to_dict() for c in checks], status='PASS')
        finally:
            con.execute('DROP VIEW IF EXISTS ' + qi(new_rel))
            con.execute('DROP VIEW IF EXISTS ' + qi(ref_rel))
    ref_audit, new_audit = ref('master_feature_audit'), candidate / 'master_feature_audit'
    old_files = {p.name for p in ref_audit.iterdir() if p.is_file()}
    new_files = {p.name for p in new_audit.iterdir() if p.is_file()}
    ensure(old_files == new_files, ('Audit file set differs', old_files ^ new_files))
    ensure(bool(old_files), 'Reference audit directory is empty')
    for name in sorted(old_files):
        old, new = ref_audit / name, new_audit / name
        identical = old.read_bytes() == new.read_bytes()
        if not identical:
            if old.suffix == '.json':
                ensure(json.loads(old.read_text(encoding='utf-8')) ==
                       json.loads(new.read_text(encoding='utf-8')), ('JSON audit differs', name))
            elif old.suffix == '.csv':
                pd.testing.assert_frame_equal(
                    pd.read_csv(old, encoding='utf-8-sig', float_precision='round_trip'),
                    pd.read_csv(new, encoding='utf-8-sig', float_precision='round_trip'),
                    check_exact=True)
            else:
                raise ValueError('Unsupported non-identical audit: ' + name)
        report['audits'][name] = dict(status='PASS', byte_identical=identical)
    return report


def _bundle_exists(directory):
    if isinstance(directory, dict):
        return any(p.exists() for p in directory.values())
    return any((directory / name).exists() for name in
               ('master_features.parquet', 'model_dataset.parquet', 'master_feature_audit'))


def _publish_staged(stage, destination):
    """Publish a validated first build without overwriting an existing bundle.

    SUCCESS-equivalent reruns are handled as no-ops by the caller. On an ordinary
    publication failure, remove files created by this call; publish summary last.
    """
    files = sorted(p for p in stage.rglob('*') if p.is_file())
    files.sort(key=lambda p: p.name == 'master_summary.json')
    destination.mkdir(parents=True, exist_ok=True)
    created = []
    audit_dir = destination / 'master_feature_audit'
    audit_existed = audit_dir.exists()
    try:
        for source in files:
            target = destination / source.relative_to(stage)
            if target.exists():
                raise FileExistsError('Refusing to overwrite an existing artifact: ' + str(target))
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(source, target)
            created.append(target)
    except BaseException:
        for target in reversed(created):
            target.unlink()
        if not audit_existed and audit_dir.exists() and not any(audit_dir.iterdir()):
            audit_dir.rmdir()
        raise


def _temporal_capabilities(root, pit_policy, *, inherited_dataset_contract=False):
    if pit_policy is None:
        policies = sorted(external_path('data/processed/temporal_semantics_pit_audit').glob('*/pit_policy.json'))
        if len(policies) > 1:
            raise ValueError('Multiple PIT policies; select pit_policy explicitly')
        pit_policy = policies[0] if policies else None
    if pit_policy is None:
        evidence = TemporalEvidence(dataset_contract_inherited=inherited_dataset_contract)
    else:
        path = Path(pit_policy)
        evidence = evidence_from_nb12(json.loads(path.read_text(encoding='utf-8')),
            inherited_dataset_contract=inherited_dataset_contract, sources=(str(path),))
    return capability_matrix(evidence)


def build_master_table(root, *, output_dir=None, reference_dir=None, pit_policy=None, progress=None, run_id=None):
    """Publish a named immutable external run, or build an explicit isolated review bundle.

    A run manifest is the reader commit point; existing canonical references are never replaced.
    """
    root = Path(root).resolve()
    if output_dir is not None:
        from credit_risk.common.storage import PROJECT_ROOT
        if Path(output_dir).resolve().is_relative_to(PROJECT_ROOT/'data'):
            raise ValueError('Legacy repository output is forbidden')
        return _build_bundle(root, output_dir=output_dir, reference_dir=reference_dir or output_dir,
                             pit_policy=pit_policy, progress=progress)
    if not run_id:
        raise ValueError('An explicit run_id is required for external publication')
    resolver = get_resolver()
    locations = resolver.publication_paths('master', run_id)
    reference = reference_dir or {name: external_path('data/processed/' + name) for name in
                                 ('master_features.parquet', 'model_dataset.parquet', 'master_feature_audit')}
    existed = locations['commit'].exists()
    with tempfile.TemporaryDirectory(prefix='master_publish_') as temporary:
        bundle = Path(temporary)/'bundle'
        built = _build_bundle(root, output_dir=bundle, reference_dir=reference,
                              pit_policy=pit_policy, progress=progress)
        lineage = {resolver.portable_document(p) if Path(p).is_relative_to(resolver.data_root) else
                   'repo://' + Path(p).relative_to(root).as_posix(): h
                   for p,h in built.summary['publication_input_sha256'].items()}
        record = publish_bundle(bundle, 'master', run_id,
                                lineage={'input_sha256': lineage}, resolver=resolver)
    return BuildResult(locations['metadata'], built.feature_columns, built.metadata_columns,
                       dict(built.summary, publication=record), built.audits, built.temporal_capabilities,
                       built.equivalence, not existed)


def _build_bundle(root, *, output_dir, reference_dir, pit_policy=None, progress=None):
    """Build NB08 unchanged, validate in staging, then publish or retain originals.

    Explicit directories are review/staging bundles. External publication is handled
    by build_master_table. Existing reference/destination bundles must be equivalent;
    a mismatch aborts before any final artifact is written. Reruns keep equivalent
    destination files byte-for-byte. No raw-history temporal filters are applied.
    """
    root = Path(root).resolve()
    destination = Path(output_dir).resolve()
    reference = reference_dir if isinstance(reference_dir, dict) else Path(reference_dir).resolve()
    notify = progress if progress is not None else lambda message: None
    sources, base_path = discover_sources(root)
    inputs = {base_path}
    for source in sources:
        inputs.update(p for p in (source['notebook_path'], source['file_path'],
                                  source['manifest_path'], source['quality_path']) if p is not None)
    input_hashes = {p: sha256(p) for p in inputs}
    # Same filesystem as destination, so per-file rename is atomic.
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.master_table_stage_', dir=destination.parent) as temp:
        temporary = Path(temp)
        stage = temporary / 'artifacts'
        audit_dir = stage / 'master_feature_audit'
        audit_dir.mkdir(parents=True)
        spill = temporary / 'spill'
        spill.mkdir()
        with duckdb.connect() as con:
            con.execute('SET threads = 4')
            con.execute("SET memory_limit = '2GB'")
            con.execute('SET preserve_insertion_order = false')
            con.execute('SET temp_directory = ' + qs(spill.as_posix()))
            notify('Validate base and source exports')
            metadata, base_grain, base_rows, base_targets, base_audit = prepare_base(con, base_path)
            features, owners, target_pattern, inventory, input_inf, collisions = validate_sources(
                con, root, sources, base_rows, metadata)
            manifest, records, source_quality, metadata_inventory, pit_features, pit_distribution = build_lineage(
                sources, root, features, target_pattern)
            temporal = _temporal_capabilities(root, pit_policy, inherited_dataset_contract=bool(
                manifest.dataset_pit_status.eq('AS_OF_DECISION_CONFIRMED_BY_SOURCE').fillna(False).any()))
            notify('Assemble five guarded LEFT JOINs')
            joins = assemble_master(con, sources, base_grain, base_rows)
            notify('Compute existing quality and missingness audits')
            master_schema, missingness, quality, master_inf = profile_master(
                con, base_rows, features, owners, source_quality)
            model_targets = validate_datasets(con, master_schema, features, metadata, base_grain,
                base_rows, inventory, base_targets, target_pattern)
            notify('Export to staging and compare every round-trip value')
            master_export, master_roundtrip = export_dataset(con, 'master_features', stage, base_rows)
            model_export, model_roundtrip = export_dataset(con, 'model_dataset', stage, base_rows)
            roundtrip = pd.DataFrame(master_roundtrip + model_roundtrip)
            audits = {
                'master_feature_source_inventory': inventory,
                'master_join_audit': joins,
                'master_feature_manifest': manifest,
                'master_feature_quality_review': quality,
                'master_feature_missingness': missingness,
                'source_manifest_records': records,
                'source_metadata_inventory': metadata_inventory,
                'feature_collision_audit': collisions,
                'input_infinity_audit': input_inf,
                'master_infinity_audit': master_inf,
                'pit_feature_status': pit_features,
                'pit_status_distribution': pit_distribution,
                'base_population_audit': base_audit,
                'base_target_distribution': base_targets,
                'model_target_distribution': model_targets,
                'round_trip_audit': roundtrip,
            }
            summary, audits = summarize(con, base_rows, features, audits, master_export, model_export)
            write_audits(audit_dir, audits, features, metadata, summary)
            ensure(all(sha256(p) == digest for p, digest in input_hashes.items()),
                   'Build inputs changed during execution')
            equivalence = {'status': 'NO_REFERENCE', 'datasets': {}, 'audits': {}}
            if _bundle_exists(reference):
                notify('Compare all rows, columns, types and audits with existing artifacts')
                equivalence = compare_artifacts(con, reference, stage)
            retain = _bundle_exists(destination)
            if retain and destination != reference:
                compare_artifacts(con, destination, stage)
        # Close all DuckDB views/file handles before publication on Windows.
        if not retain:
            _publish_staged(stage, destination)
        notify('PASS: retained equivalent outputs' if retain else 'PASS: published validated outputs')
        # Add runtime lineage only to the return value, preserving the historical FE audit payloads.
        summary = dict(summary, publication_input_sha256={str(p): h for p,h in input_hashes.items()})
        return BuildResult(destination, features, metadata, summary, audits, temporal, equivalence, not retain)
