import json
import pytest
import credit_risk.v2 as module
from credit_risk.artifacts import sha256, validate_parquet
from credit_risk.quality.results import QualityError
from credit_risk.quality.results import result
from credit_risk.temporal.policy import TemporalEvidence, capability_matrix
from credit_risk.v2 import execute_v2
from credit_risk.v2 import execute_v2_external
from credit_risk.common.storage import StorageResolver
from credit_risk.common.publication import read_publication


def test_external_writer_commits_separate_layers_without_legacy(con, tmp_path, monkeypatch):
    resolver = StorageResolver(data_root=tmp_path/'external')
    monkeypatch.setattr(module, 'get_resolver', lambda: resolver)
    master(con)
    result = execute_v2_external(con, 'master', ['value','constant','missing','copy'],
        ['case_id','date_decision','target'],
        {'train_end_date':'2020-01-01','validation_end_date':'2020-01-02'},
        'candidate_v2', capability_matrix(TemporalEvidence()), provenance={'fixture':'four-rows'})
    committed = read_publication('v2','candidate_v2',resolver)
    assert result['publication'] == committed
    assert not (tmp_path/'data').exists()
    assert committed['lineage']=={'fixture':'four-rows'}
    assert committed['files']['train.parquet']['path'].startswith('03_gold/champion_v2_marts/candidate_v2/')
    assert committed['files']['run_manifest.json']['path'].startswith('06_metadata/manifests/v2_runs/candidate_v2/')
    import credit_risk.baseline as baseline
    monkeypatch.setattr(baseline, 'get_resolver', lambda: resolver)
    monkeypatch.setattr(baseline, 'external_path', resolver.external_path)
    directory, run_record = baseline.discover_v2(tmp_path, run_id='candidate_v2')
    assert run_record['run_id']=='candidate_v2'
    assert directory.is_relative_to(resolver.data_root/'06_metadata')
    with pytest.raises(FileExistsError, match='already committed'):
        execute_v2_external(con, 'master', [], [], {}, 'candidate_v2', {})


def master(con):
    con.execute("CREATE TABLE master AS SELECT * FROM (VALUES "
        "(1,'2020-01-01',0,1,9,NULL::INTEGER,1),"
        "(2,'2020-01-01',1,2,9,NULL,2),"
        "(3,'2020-01-02',0,10,99,20,99),"
        "(4,'2020-01-03',1,20,88,30,100)) "
        "t(case_id,date_decision,target,value,constant,missing,copy)")


def run(con, path):
    return execute_v2(con, 'master', ['value','constant','missing','copy'],
                      ['case_id','date_decision','target'],
                      {'train_end_date': '2020-01-01','validation_end_date': '2020-01-02'},
                      path, capability_matrix(TemporalEvidence()),
                      old_predictors=['value','constant','missing','copy'])


def test_master_split_train_fit_apply_quality_export_roundtrip(con, tmp_path):
    master(con)
    old = tmp_path/'old.parquet'
    con.execute('COPY master TO ? (FORMAT PARQUET)', [str(old)])
    old_hash = sha256(old)
    directory = tmp_path/'run'
    manifest = run(con, directory)
    assert manifest['status'] == 'SUCCESS'
    assert [manifest['splits'][n]['rows'] for n in ('train','validation','test')] == [2,1,1]
    selected = json.loads((directory/'selection_manifest.json').read_text(encoding='utf-8'))
    assert selected['selected_predictors'] == ['value']
    assert selected['fit_scope'] == 'TRAIN_ONLY'
    for name in ('train','validation','test'):
        cols = [r[0] for r in con.execute('DESCRIBE SELECT * FROM read_parquet(?)', [str(directory/(name+'.parquet'))]).fetchall()]
        assert cols == ['case_id','date_decision','target','value']
        assert manifest['artifacts'][name]['sha256'] == sha256(directory/(name+'.parquet'))
    assert con.execute('SELECT value FROM v2_readback_validation').fetchone()[0] == 10
    assert sha256(old) == old_hash
    assert json.loads((directory/'quality_report.json').read_text(encoding='utf-8'))['status'] == 'PASS'


def test_partial_export_never_publishes_success(con, tmp_path, monkeypatch):
    master(con)
    real_export = module.export_parquet
    calls = []
    def fail_second(*args):
        calls.append(args[2])
        if len(calls) == 2:
            raise OSError('simulated interrupted validation export')
        return real_export(*args)
    monkeypatch.setattr(module, 'export_parquet', fail_second)
    directory = tmp_path/'failed_run'
    with pytest.raises(OSError):
        run(con, directory)
    assert (directory/'train.parquet').exists()
    assert json.loads((directory/'run_manifest.json').read_text(encoding='utf-8'))['status'] == 'FAILED'
    assert json.loads((directory/'quality_report.json').read_text(encoding='utf-8'))['status'] == 'FAIL'


def test_existing_run_directory_is_never_overwritten(con, tmp_path):
    master(con)
    existing = tmp_path/'existing'
    existing.mkdir()
    with pytest.raises(FileExistsError):
        run(con, existing)


def test_roundtrip_detects_value_corruption_with_same_keys(con, tmp_path):
    master(con)
    con.execute('CREATE TABLE corrupted AS SELECT * FROM master')
    con.execute('UPDATE corrupted SET value=100 WHERE case_id=1')
    path = tmp_path/'corrupted.parquet'
    con.execute('COPY corrupted TO ? (FORMAT PARQUET)', [str(path)])
    with pytest.raises(QualityError):
        validate_parquet(con, 'master', path, 'loaded_corrupted')


def test_failed_input_integrity_prevents_success_after_exports(con, tmp_path):
    master(con)
    directory = tmp_path/'changed_input'
    with pytest.raises(QualityError):
        execute_v2(con, 'master', ['value','constant','missing','copy'],
                   ['case_id','date_decision','target'],
                   {'train_end_date': '2020-01-01','validation_end_date': '2020-01-02'},
                   directory, capability_matrix(TemporalEvidence()),
                   integrity_check=lambda: result('inputs', 'old files', ['changed'], [], 1, 'Input changed'))
    assert (directory/'test.parquet').exists()
    assert json.loads((directory/'run_manifest.json').read_text(encoding='utf-8'))['status'] == 'FAILED'


def test_duplicate_lineage_cannot_publish_success(con, tmp_path):
    master(con)
    directory = tmp_path/'bad_lineage'
    with pytest.raises(QualityError):
        execute_v2(con, 'master', ['value','constant','missing','copy'],
                   ['case_id','date_decision','target'],
                   {'train_end_date': '2020-01-01','validation_end_date': '2020-01-02'},
                   directory, capability_matrix(TemporalEvidence()),
                   lineage=[{'feature_name':'value'},{'feature_name':'value'}])
    assert json.loads((directory/'run_manifest.json').read_text(encoding='utf-8'))['status'] == 'FAILED'
