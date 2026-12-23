"""Run NB08 -> existing NB10 boundaries -> TRAIN-fitted selection -> new artifacts.

Usage: python -m credit_risk.v2 --root PATH
No existing notebook or data artifact is written.
"""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import uuid

import duckdb

from credit_risk.artifacts import check_schema, export_parquet, sha256, write_json
from credit_risk.contracts import METADATA, qi, schema
from credit_risk.quality.keys import check_keys, check_population
from credit_risk.quality.profiles import profile_missingness
from credit_risk.quality.results import require, result, QualityError
from credit_risk.selection import apply_selection, compare_selection, fit_structural_selection
from credit_risk.temporal.policy import capability_matrix, evidence_from_nb12
from credit_risk.temporal.split import temporal_split
from credit_risk.common.storage import external_path, get_resolver
from credit_risk.common.publication import publish_bundle


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def find_unique(root, pattern):
    matches = sorted(Path(root).glob(pattern))
    if len(matches) != 1:
        raise ValueError(f'Expected exactly one {pattern}; found {matches}. Supply an explicit policy path when needed.')
    return matches[0]


def metadata_preference(manifest, predictors):
    """Preserve NB09's documented-lineage/raw preference using metadata, never outcomes."""
    lookup = {row['feature_name']: row for row in manifest}
    ranks = {}
    for index, feature in enumerate(predictors):
        row = lookup.get(feature, {})
        description = row.get('description', '').strip()
        documented = bool(description) and 'chưa có mô tả' not in description.lower()
        lineage = sum(bool(row.get(k)) for k in ('source_column', 'source_table', 'aggregation', 'formula', 'source_notebook'))
        complete = sum(bool(row.get(k)) for k in ('source_table', 'source_column', 'aggregation', 'formula',
                      'description', 'feature_stage', 'quality_status', 'dataset_pit_status', 'production_pit_status'))
        raw = row.get('original__feature_kind') == 'raw' or 'IDENTITY' in row.get('original__transformation', '').upper()
        ranks[feature] = (-int(documented), -lineage, -complete, -int(raw), index)
    return ranks


def validate_lineage(manifest, predictors):
    names = [row['feature_name'] for row in manifest]
    violations = len(names) - len(set(names)) + len(set(names) ^ set(predictors))
    checks = [require(result('lineage_schema', 'master manifest', names, list(predictors), violations,
                             'Exactly one manifest row per predictor'))]
    incomplete = sum(bool(row.get('missing_metadata_fields')) or row.get('metadata_status') != 'AVAILABLE' for row in manifest)
    checks.append(result('lineage_evidence', 'master manifest', incomplete, 'metadata complete', incomplete,
                         'Missing source metadata retained; no synthetic evidence created', warning=True))
    forbidden = [row['feature_name'] for row in manifest if row.get('source_column', '').strip().lower() in {'target', 'label', 'response'}]
    checks.append(require(result('lineage_outcome', 'master manifest', forbidden, [], len(forbidden), 'Outcome dependencies forbidden')))
    return checks


def execute_v2(con, master, predictors, metadata, boundaries, run_dir, matrix, *,
               old_predictors=(), old_decisions=None, lineage=(), provenance=None,
               old_splits=None, integrity_check=None):
    """Shared production/synthetic flow; caller supplies explicit inputs and boundaries."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    manifest_path = run_dir / 'run_manifest.json'
    run = {'run_id': run_dir.name, 'status': 'IN_PROGRESS', 'created_at_utc': datetime.now(timezone.utc).isoformat(),
           'boundaries': boundaries, 'provenance': provenance or {}, 'model_training': False,
           'temporal_feature_creation': False, 'old_artifacts_overwritten': False}
    write_json(manifest_path, run)
    checks = []
    try:
        names = [name for name, _ in schema(con, master)]
        valid = (len(metadata) == len(set(metadata)) and len(predictors) == len(set(predictors))
                 and not (set(metadata) & set(predictors)) and set(names) == set(metadata) | set(predictors)
                 and {'case_id', 'target', 'date_decision'} <= set(metadata)
                 and not (set(predictors) & METADATA))
        checks.append(require(result('input_roles', master, names, 'declared metadata + predictors', int(not valid),
                                     'Explicit predictor/metadata separation')))
        checks.append(require(check_keys(con, master)))
        if lineage:
            checks.extend(validate_lineage(lineage, predictors))
        print('V2: splitting unselected NB08 input at existing boundaries', flush=True)
        raw_splits, split_checks = temporal_split(con, master, boundaries['train_end_date'], boundaries['validation_end_date'])
        checks.extend(split_checks)
        if old_splits:
            for name, old in old_splits.items():
                checks.append(require(check_population(con, old, raw_splits[name])))
        print('V2: fitting structural selection on TRAIN only', flush=True)
        for feature in predictors:
            checks.append(require(profile_missingness(con, raw_splits['train'], feature)))
        fitted = fit_structural_selection(con, raw_splits['train'], predictors,
                                          preference=metadata_preference(lineage, predictors) if lineage else None)
        selection = fitted.to_dict()
        selection['comparison'] = compare_selection(old_predictors, fitted, old_decisions)
        selection['lineage'] = list(lineage)
        selection['selected_lineage'] = [row for row in lineage if row['feature_name'] in fitted.selected]
        selection['temporal_conditions_inherited'] = True
        write_json(run_dir / 'selection_manifest.json', selection)
        write_json(run_dir / 'temporal_capability_matrix.json', matrix)
        # Use the declared metadata order, independently of the input schema ordering.
        types = dict(schema(con, master))
        output_schema = [(n, types[n]) for n in metadata] + [(n, types[n]) for n in fitted.selected]
        run['splits'], artifacts = {}, {}
        for name, raw in raw_splits.items():
            selected = 'v2_selected_' + name
            apply_selection(con, raw, selected, fitted, metadata)
            checks += [require(check_schema(con, selected, output_schema)), require(check_keys(con, selected)),
                       require(check_population(con, raw, selected))]
            path = run_dir / (name + '.parquet')
            print(f'V2: exporting and validating {name}', flush=True)
            checks.extend(export_parquet(con, selected, path, 'v2_readback_' + name))
            rows = con.execute(f'SELECT COUNT(*) FROM {qi(selected)}').fetchone()[0]
            run['splits'][name] = {'rows': rows, 'selected_predictors': len(fitted.selected), 'case_preservation': 'PASS',
                                   'schema': output_schema, 'read_back': 'PASS'}
            artifacts[name] = {'path': path.name, 'sha256': sha256(path), 'bytes': path.stat().st_size}
        if integrity_check:
            checks.append(require(integrity_check()))
        quality = {'status': 'PASS', 'warnings': sum(c.status == 'WARNING' for c in checks),
                   'checks': [c.to_dict() for c in checks]}
        write_json(run_dir / 'quality_report.json', quality)
        for name in ('selection_manifest.json', 'quality_report.json', 'temporal_capability_matrix.json'):
            # Validate JSON serialization and record exact published contents.
            read_json(run_dir / name)
            artifacts[name] = {'path': name, 'sha256': sha256(run_dir / name)}
        run.update(status='SUCCESS', completed_at_utc=datetime.now(timezone.utc).isoformat(), artifacts=artifacts,
                   selected_count=len(fitted.selected), quality_status='PASS', quality_warnings=quality['warnings'])
        write_json(manifest_path, run)
        return run
    except Exception as exc:
        if isinstance(exc, QualityError):
            checks.append(exc.result)
        write_json(run_dir / 'quality_report.json', {'status': 'FAIL', 'checks': [c.to_dict() for c in checks], 'error': str(exc)})
        run.update(status='FAILED', error=str(exc), completed_at_utc=datetime.now(timezone.utc).isoformat())
        write_json(manifest_path, run)
        raise


def verify_protected(root, state):
    changed = [relative for relative, entry in state['protected_files'].items()
               if not input_path(root, relative).is_file() or sha256(input_path(root, relative)) != entry['sha256']]
    return result('old_inputs_unchanged', 'NB01-NB12, skills and old processed artifacts', changed, [],
                  len(changed), 'All pre-task protected fingerprints unchanged')


def input_path(root, relative):
    relative = str(relative).replace('\\', '/')
    if relative.startswith('data/'):
        return external_path(relative, must_exist=True)
    path = (Path(root) / relative).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError('Unregistered input outside source repository')
    return path


def execute_v2_external(con, master, predictors, metadata, boundaries, run_id, matrix, **kwargs):
    """Compute into private staging, then commit a separately named external candidate."""
    resolver = get_resolver()
    locations = resolver.publication_paths('v2', run_id)  # Reject protected IDs before any computation.
    if locations['commit'].exists():
        raise FileExistsError('Run already committed; read its manifest instead of recomputing')
    with tempfile.TemporaryDirectory(prefix='v2_publish_') as temporary:
        stage = Path(temporary)/run_id
        run = execute_v2(con, master, predictors, metadata, boundaries, stage, matrix, **kwargs)
        record = publish_bundle(stage, 'v2', run_id, lineage=kwargs.get('provenance') or {}, resolver=resolver)
    return dict(run, publication=record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--pit-policy', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    master_summary_path = find_unique(external_path('data/processed/master_feature_audit', True), 'master_summary.json')
    split_summary_path = find_unique(external_path('data/processed/temporal_split_audit', True), 'temporal_split_summary.json')
    policy_path = args.pit_policy or find_unique(external_path('data/processed/temporal_semantics_pit_audit', True), '**/pit_policy.json')
    pit_summary_path = policy_path.parent / 'pit_validation_summary.json'
    master_summary, split_summary, policy = map(read_json, (master_summary_path, split_summary_path, policy_path))
    pit_summary = read_json(pit_summary_path)
    nb11_path = input_path(root, pit_summary['nb11_report'])
    nb11 = read_json(nb11_path)
    predictor_path = find_unique(master_summary_path.parent, 'model_feature_columns.json')
    metadata_path = find_unique(master_summary_path.parent, 'model_metadata_columns.json')
    lineage_path = find_unique(master_summary_path.parent, 'master_feature_manifest.csv')
    old_features_path = find_unique(external_path('data/processed/feature_selection_audit', True), '**/final_candidate_features.json')
    old_catalog_path = find_unique(old_features_path.parent, 'feature_selection_catalog.csv')
    model_path = input_path(root, master_summary['model_export']['path'])
    master_path = input_path(root, master_summary['master_export']['path'])
    predictors, metadata, lineage = read_json(predictor_path), read_json(metadata_path), read_csv(lineage_path)
    old_catalog = {row['feature_name']: {k: row.get(k) for k in
        ('structural_reason', 'duplicate_of', 'non_null_count', 'unique_non_null')}
        for row in read_csv(old_catalog_path)}
    inherited = any(row.get('dataset_pit_status') == 'AS_OF_DECISION_CONFIRMED_BY_SOURCE' and
                    row.get('source_table') == policy['source'] for row in lineage)
    sources = [get_resolver().portable_document(str(p)) for p in (policy_path, pit_summary_path, nb11_path, lineage_path)]
    matrix = capability_matrix(evidence_from_nb12(policy, inherited_dataset_contract=inherited, sources=sources))
    state_path = root / 'docs/hardening_v1_before.json'
    state = read_json(state_path)
    require(verify_protected(root, state))
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '_' + uuid.uuid4().hex[:10]
    provenance_paths = [model_path, master_path, master_summary_path, split_summary_path, predictor_path,
                       metadata_path, lineage_path, old_features_path, old_catalog_path, policy_path, pit_summary_path, nb11_path]
    provenance = {'input_sha256': {get_resolver().portable_document(str(p)): sha256(p) for p in provenance_paths},
                  'nb12_pit_validation': pit_summary['pit_validation'], 'nb11_feasibility': nb11['feasibility'],
                  'new_external_temporal_evidence': False,
                  'dataset_contract_scope': 'Inherited NB06/applprev claim; does not certify all master sources or value-level availability',
                  'runtime': {'duckdb': duckdb.__version__},
                  'code_sha256': {str(p.relative_to(root)): sha256(p) for p in (root/'src/credit_risk').rglob('*.py')}}
    with tempfile.TemporaryDirectory(prefix='credit_risk_v2_') as spill, duckdb.connect() as con:
        con.execute("SET memory_limit='2GB'")
        con.execute('SET threads=2')
        con.execute('SET preserve_insertion_order=false')
        con.execute('SET temp_directory=?', [spill])
        con.read_parquet(str(model_path)).create_view('nb08_model')
        con.read_parquet(str(master_path)).create_view('nb08_master')
        require(check_keys(con, 'nb08_master'))
        require(check_population(con, 'nb08_master', 'nb08_model'))
        require(check_schema(con, 'nb08_master', [('case_id', dict(schema(con, 'nb08_model'))['case_id'])] +
                             [(p, dict(schema(con, 'nb08_model'))[p]) for p in predictors]))
        old_splits = {}
        for name in ('train', 'validation', 'test'):
            path = input_path(root, split_summary['artifacts'][name.upper()])
            con.read_parquet(str(path)).create_view('old_' + name)
            require(check_keys(con, 'old_' + name))
            old_splits[name] = 'old_' + name
        run = execute_v2_external(con, 'nb08_model', predictors, metadata,
            {k: split_summary[k] for k in ('train_end_date', 'validation_end_date')},
            run_id, matrix, old_predictors=read_json(old_features_path),
            old_decisions=old_catalog, lineage=lineage, provenance=provenance, old_splits=old_splits,
            integrity_check=lambda: verify_protected(root, state))
    print(json.dumps({'run_id': run_id, 'status': run['status'], 'selected_count': run['selected_count'],
                      'splits': {n: s['rows'] for n, s in run['splits'].items()}}, indent=2))


if __name__ == '__main__':
    main()
