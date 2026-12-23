import ast
import json
import shutil
from pathlib import Path

import duckdb
import pytest

import credit_risk.master_table.build as module
from credit_risk.artifacts import sha256
from credit_risk.master_table.build import build_master_table, compare_artifacts, discover_config
from credit_risk.quality.results import QualityError


@pytest.fixture
def project(tmp_path, monkeypatch):
    root = tmp_path / 'project'
    # Explicit synthetic storage injection; production always uses StorageResolver.
    monkeypatch.setattr(module, 'external_path', lambda relative, **kwargs: root/relative)
    (root/'notebooks').mkdir(parents=True)
    (root/'data/raw').mkdir(parents=True)
    (root/'data/processed').mkdir()
    tables = {
        '03': ('credit_bureau_a', "SELECT * FROM (VALUES (1,1,NULL::DOUBLE),(2,0,'NaN'::DOUBLE),(9,1,99.0)) t(case_id,has_credit_bureau_a,cba_value)"),
        '04': ('credit_bureau_b', 'SELECT 1 AS case_id, 1 AS has_credit_bureau_b, 7 AS cbb_value'),
        '05': ('static', 'SELECT i::INTEGER AS case_id, i*10 AS static_value FROM range(1,4) t(i)'),
        '06': ('previous_application', 'SELECT 1 AS case_id, 2 AS prev_application_count, NULL::DOUBLE AS prev_value'),
        '07': ('person', 'SELECT 2 AS case_id, 1 AS person_record_count, 3.0 AS person_value'),
    }
    with duckdb.connect() as con:
        con.execute("COPY (SELECT * FROM (VALUES (1,'2020-01-01',0),(2,'2020-01-02',1),"
            "(3,'2020-01-03',0)) t(case_id,date_decision,target)) TO ? (FORMAT PARQUET)",
            [str(root/'data/raw/train_base.parquet')])
        for number, (name, sql) in tables.items():
            filename = 'features_'+name+'.parquet'
            con.execute('COPY ('+sql+') TO ? (FORMAT PARQUET)', [str(root/'data/processed'/filename)])
            code = "RAW_DIR = ROOT / 'data/raw'\nOUTPUT_PATH = ROOT / 'data/processed/"+filename+"'\n"
            (root/'notebooks'/(number+'_'+name+'.ipynb')).write_text(
                json.dumps({'cells':[{'cell_type':'code','source':code.splitlines(keepends=True)}]}), encoding='utf-8')
    return root


def hashes(directory):
    return {p.relative_to(directory).as_posix():sha256(p) for p in directory.rglob('*') if p.is_file()}


def test_external_master_publication_without_legacy_directory(project, tmp_path, monkeypatch):
    from credit_risk.common.storage import StorageResolver
    from credit_risk.common.publication import read_publication
    resolver = StorageResolver(data_root=tmp_path/'external')
    checkout = tmp_path/'source_only'
    shutil.copytree(project/'notebooks', checkout/'notebooks')
    protected = {}
    for source in (project/'data').rglob('*'):
        if source.is_file():
            target = resolver.external_path(source.relative_to(project).as_posix())
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            protected[target] = sha256(target)
    monkeypatch.setattr(module, 'external_path', resolver.external_path)
    monkeypatch.setattr(module, 'get_resolver', lambda: resolver)
    real_open = Path.open
    def deny_legacy(path, *args, **kwargs):
        if path.resolve().is_relative_to(project/'data'):
            raise AssertionError('Legacy input access')
        return real_open(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', deny_legacy)
    first = build_master_table(checkout, run_id='candidate_master')
    record = read_publication('master', 'candidate_master', resolver)
    assert first.published and first.summary['rows']==3
    assert not (checkout/'data').exists()
    assert record['files']['model_dataset.parquet']['path'].startswith('03_gold/')
    assert record['files']['master_feature_audit/master_summary.json']['path'].startswith('06_metadata/')
    assert not build_master_table(checkout, run_id='candidate_master').published
    assert all(sha256(path)==h for path,h in protected.items())


def test_end_to_end_build_and_rerun_are_idempotent(project):
    destination = project/'data/processed'
    before = hashes(project)
    first = build_master_table(project, output_dir=project/'data/processed', reference_dir=project/'data/processed')
    assert first.published
    assert first.summary['rows'] == 3
    assert first.feature_columns == ['has_credit_bureau_a','cba_value','has_credit_bureau_b',
        'cbb_value','static_value','prev_application_count','prev_value','person_record_count','person_value']
    assert first.metadata_columns == ['case_id','date_decision','target']
    assert first.summary['outside_base_cases_by_source']['credit_bureau_a'] == 1
    assert first.temporal_capabilities['PRODUCTION_PIT']['status'] == 'BLOCKED'
    assert first.temporal_capabilities['DATASET_AS_OF_DECISION']['status'] == 'BLOCKED'
    assert first.audits['master_feature_manifest'].dataset_pit_status.isna().all()
    with duckdb.connect() as con:
        con.read_parquet(str(destination/'master_features.parquet')).create_view('master')
        assert con.execute('SELECT COUNT(*) FROM master').fetchone()[0] == 3
        assert con.execute('SELECT cbb_value,prev_application_count FROM master WHERE case_id=3').fetchone() == (None,None)
        assert con.execute('SELECT isnan(cba_value) FROM master WHERE case_id=2').fetchone()[0]
        assert con.execute('SELECT has_credit_bureau_a FROM master WHERE case_id=2').fetchone()[0] == 0
    after = hashes(project)
    assert all(after[p] == digest for p,digest in before.items())
    second = build_master_table(project, output_dir=project/'data/processed', reference_dir=project/'data/processed')
    assert not second.published
    assert second.equivalence['status'] == 'PASS'
    assert hashes(project) == after
    assert not list(destination.parent.glob('.master_table_stage_*'))


def test_review_build_matches_existing_all_values_and_audits(project, tmp_path):
    build_master_table(project, output_dir=project/'data/processed', reference_dir=project/'data/processed')
    protected = hashes(project)
    result = build_master_table(project, output_dir=tmp_path/'review', reference_dir=project/'data/processed')
    assert result.equivalence['status'] == 'PASS'
    assert len(result.equivalence['audits']) == 20
    assert all(item['differences'] == 0 for item in result.equivalence['datasets'].values())
    assert hashes(project) == protected


def test_duplicate_source_does_not_write_final_artifacts(project):
    path = project/'data/processed/features_person.parquet'
    with duckdb.connect() as con:
        con.execute('CREATE TABLE bad AS SELECT * FROM read_parquet(?)', [str(path)])
        con.execute('INSERT INTO bad SELECT * FROM bad')
        con.execute('COPY bad TO ? (FORMAT PARQUET)', [str(path)])
    before = hashes(project)
    with pytest.raises(QualityError):
        build_master_table(project, output_dir=project/'data/processed', reference_dir=project/'data/processed')
    assert hashes(project) == before


def test_export_failure_retains_previous_artifacts(project, monkeypatch):
    build_master_table(project, output_dir=project/'data/processed', reference_dir=project/'data/processed')
    before = hashes(project)
    real_export = module.export_dataset
    calls = []
    def fail_second(*args):
        calls.append(args[1])
        if len(calls) == 2:
            raise OSError('simulated interrupted export')
        return real_export(*args)
    monkeypatch.setattr(module, 'export_dataset', fail_second)
    with pytest.raises(OSError, match='interrupted'):
        build_master_table(project, output_dir=project/'data/processed', reference_dir=project/'data/processed')
    assert hashes(project) == before


def test_new_bundle_publication_failure_rolls_back(project, monkeypatch):
    before = hashes(project)
    real_replace = module.os.link
    calls = []
    def fail_third(path, target):
        calls.append(target)
        if len(calls) == 3:
            raise OSError('simulated publication failure')
        return real_replace(path, target)
    monkeypatch.setattr(module.os, 'link', fail_third)
    with pytest.raises(OSError, match='publication'):
        build_master_table(project, output_dir=project/'data/processed', reference_dir=project/'data/processed')
    assert hashes(project) == before
    monkeypatch.setattr(module.os, 'link', real_replace)
    assert build_master_table(project, output_dir=project/'data/processed', reference_dir=project/'data/processed').published


def test_changed_value_fails_equivalence_before_publication(project, tmp_path):
    build_master_table(project, output_dir=project/'data/processed', reference_dir=project/'data/processed')
    path = project/'data/processed/features_person.parquet'
    with duckdb.connect() as con:
        con.execute('CREATE TABLE changed AS SELECT * FROM read_parquet(?)', [str(path)])
        con.execute('UPDATE changed SET person_value=9.0')
        con.execute('COPY changed TO ? (FORMAT PARQUET)', [str(path)])
    before = hashes(project)
    destination = tmp_path/'review'
    with pytest.raises(QualityError):
        build_master_table(project, output_dir=destination, reference_dir=project/'data/processed')
    assert hashes(project) == before
    assert not destination.exists()


def test_audit_mismatch_cannot_publish_equivalent_parquet(project, tmp_path):
    build_master_table(project, output_dir=project/'data/processed', reference_dir=project/'data/processed')
    path = project/'data/processed/master_feature_audit/model_feature_columns.json'
    features = json.loads(path.read_text())
    path.write_text(json.dumps(features[::-1]))
    before = hashes(project)
    with pytest.raises(ValueError, match='JSON audit differs'):
        build_master_table(project, output_dir=tmp_path/'review', reference_dir=project/'data/processed')
    assert hashes(project) == before


@pytest.mark.parametrize('projection', [
    '* REPLACE (static_value::DOUBLE AS static_value)',
    'target,date_decision,case_id,* EXCLUDE (case_id,date_decision,target)',
    '* REPLACE (case_id+100 AS case_id)',
])
def test_equivalence_rejects_dtype_column_order_and_case_population_changes(project, tmp_path, projection):
    build_master_table(project, output_dir=project/'data/processed', reference_dir=project/'data/processed')
    reference = project/'data/processed'
    candidate = tmp_path/'candidate'
    shutil.copytree(reference, candidate)
    path = candidate/'model_dataset.parquet'
    with duckdb.connect() as con:
        con.execute('CREATE TABLE changed AS SELECT '+projection+' FROM read_parquet(?)', [str(path)])
        con.execute('COPY changed TO ? (FORMAT PARQUET)', [str(path)])
        with pytest.raises(QualityError):
            compare_artifacts(con, reference, candidate)


def test_nb08_keeps_ast_paths_and_contains_no_assembly_logic():
    root = Path(__file__).resolve().parents[2]
    notebook = json.loads((root/'notebooks/08_master_feature_table.ipynb').read_text(encoding='utf-8'))
    env = {'ROOT':root}
    paths = {'PROCESSED_DIR','AUDIT_DIR','MASTER_PATH','MODEL_PATH'}
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code':
            continue
        code = ''.join(cell['source'])
        assert 'con.execute' not in code and 'read_parquet' not in code
        for statement in ast.parse(code).body:
            if isinstance(statement, ast.Assign) and len(statement.targets)==1:
                name = getattr(statement.targets[0], 'id', None)
                if name in paths:
                    env[name] = module.path_expr(statement.value, env)
    assert env['PROCESSED_DIR'] == root/'data/processed'
    assert env['AUDIT_DIR'] == root/'data/processed/master_feature_audit'
    assert env['MASTER_PATH'] == root/'data/processed/master_features.parquet'
    assert env['MODEL_PATH'] == root/'data/processed/model_dataset.parquet'


def test_discovery_uses_explicit_base_path_without_raw_dir(tmp_path):
    notebook = tmp_path/'source.ipynb'
    notebook.write_text(json.dumps({'cells':[{'cell_type':'code','source':[
        "BASE_PATH = ROOT / 'base.parquet'\n", "OUTPUT_PATH = ROOT / 'features.parquet'\n"]}]}))
    assert discover_config(tmp_path, notebook, resolve_storage=False)['BASE_PATH'] == tmp_path/'base.parquet'
