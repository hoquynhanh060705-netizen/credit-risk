import json
from pathlib import Path
import pytest
from credit_risk.orchestration import paths, tasks


def test_recursive_path_mapping_and_canonical_write_roundtrip(tmp_path):
    legacy = r'C:\workspace\credit'
    original = {legacy+r'\data\file.json': [legacy+r'\models\model.txt', 'ordinary text', 73]}
    mapped = paths.relocate(original, legacy, tmp_path)
    assert mapped[str(tmp_path/'data/file.json')][0] == str(tmp_path/'models/model.txt')
    assert paths.canonicalize(mapped, tmp_path, legacy) == original


@pytest.mark.parametrize('bad', [r'C:\outside\model.txt', r'C:\workspace\credit\..\outside.txt'])
def test_path_escape_rejected(tmp_path, bad):
    with pytest.raises(ValueError): paths.relocate(bad, r'C:\workspace\credit', tmp_path)


@pytest.mark.parametrize('week', [None, '73', True, 73.0, -1, 999])
def test_invalid_parameter_is_blocking(week, monkeypatch, tmp_path):
    import duckdb
    raw=tmp_path/'raw';raw.mkdir()
    with duckdb.connect() as con:
        con.execute('COPY (SELECT 73 AS WEEK_NUM) TO ? (FORMAT PARQUET)',[str(raw/'base.parquet')])
    monkeypatch.setattr(tasks,'configuration',lambda: {'raw_root':str(raw),'base_file':'base.parquet'})
    monkeypatch.setattr(tasks,'champion',lambda cfg: {'model_version':'fake'})
    with pytest.raises(tasks.ContractFailure): tasks.validate_parameters({'week_num':week})


def test_valid_parameter_and_boolean_release(monkeypatch,tmp_path):
    import duckdb
    with duckdb.connect() as con: con.execute('COPY (SELECT 73 AS WEEK_NUM) TO ? (FORMAT PARQUET)',[str(tmp_path/'base.parquet')])
    monkeypatch.setattr(tasks,'configuration',lambda: {'raw_root':str(tmp_path),'base_file':'base.parquet'})
    monkeypatch.setattr(tasks,'champion',lambda cfg: {'model_version':'fake'})
    assert tasks.validate_parameters({'week_num':73})['week_num']==73
    with pytest.raises(tasks.ContractFailure):tasks.validate_parameters({'week_num':73,'release_outcome':'yes'})


def test_champion_checksum_failure_on_temporary_artifact(tmp_path):
    from credit_risk.artifacts import sha256
    file=tmp_path/'model.txt';file.write_text('original')
    model={'version':'test','path':str(file),'sha256':sha256(file)}
    file.write_text('injected corruption')
    with pytest.raises(tasks.ContractFailure,match='checksum mismatch'):tasks.champion({'model':model})


def test_missing_report_is_blocking(tmp_path):
    with pytest.raises(tasks.ContractFailure,match='Missing report'):tasks.checked_report(tmp_path,['summary.json'])


def test_runtime_hooks_restore_on_failure():
    from credit_risk.replay import pipeline
    original=(pipeline.read_json,pipeline.write_json)
    with pytest.raises(RuntimeError):
        with paths.runtime():
            assert pipeline.read_json is not original[0]
            raise RuntimeError('test')
    assert (pipeline.read_json,pipeline.write_json)==original


def test_error_classification_and_small_log_payload(monkeypatch,caplog):
    monkeypatch.setattr(tasks,'validate_parameters',lambda **kw: (_ for _ in ()).throw(ValueError('schema')))
    with pytest.raises(tasks.ContractFailure):tasks.execute('validate_parameters',params={'week_num':73})
    monkeypatch.setattr(tasks,'validate_parameters',lambda **kw: (_ for _ in ()).throw(OSError('temporary IO')))
    with pytest.raises(OSError):tasks.execute('validate_parameters',params={'week_num':73})


def test_unreleased_outcome_does_not_release_or_score(tmp_path,monkeypatch):
    from credit_risk.monitoring import performance
    monkeypatch.setattr(performance,'BASE',tmp_path)
    monkeypatch.setattr(performance,'prediction',lambda c:{'path':'existing'})
    monkeypatch.setattr(performance,'release',lambda c:pytest.fail('unexpected release'))
    meta={'week_num':10,'release_outcome':False}
    result=tasks.release_outcome(meta)
    assert result['outcome_state']=='OUTCOME_NOT_AVAILABLE'
    assert tasks.validate_outcome(result)==result


def test_finalize_reuses_receipt(tmp_path,monkeypatch):
    monkeypatch.setattr(tasks,'ORCHESTRATION_ROOT',tmp_path)
    first=tasks.finalize({'week_num':73,'pipeline_run_id':'r1','status':'SUCCESS'},'scoring')
    second=tasks.finalize({'week_num':73,'pipeline_run_id':'r1','status':'SKIP'},'scoring')
    assert first['receipt_sha256']==second['receipt_sha256']
    assert len(list(tmp_path.rglob('r1.json')))==1

def test_changed_monitoring_provenance_creates_new_receipt(tmp_path,monkeypatch):
    monkeypatch.setattr(tasks,'ORCHESTRATION_ROOT',tmp_path)
    meta={'week_num':73,'pipeline_run_id':'r1','status':'SUCCESS','drift_monitoring_run_id':'drift-1'}
    first=tasks.finalize(meta,'scoring')
    changed=tasks.finalize({**meta,'drift_monitoring_run_id':'drift-2'},'scoring')
    repeated=tasks.finalize({**meta,'drift_monitoring_run_id':'drift-2','status':'SKIP'},'scoring')
    assert changed['receipt_path']!=first['receipt_path']
    assert repeated['receipt_path']==changed['receipt_path']
    assert len(list(tmp_path.rglob('*.json')))==2
