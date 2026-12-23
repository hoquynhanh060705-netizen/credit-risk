"""Fixture-only NB14 runs; no training or predictions are permitted."""
import csv
import json
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from credit_risk.artifacts import sha256, write_json
from credit_risk.evaluation.history_feasibility import AuditConfig, protected_hashes, run_history_audit
from credit_risk.quality.results import QualityError


def parquet(path, frame):
    with duckdb.connect() as con:
        con.register('frame',frame)
        con.execute('COPY frame TO ? (FORMAT PARQUET)',[str(path)])


@pytest.fixture
def project(tmp_path):
    root = tmp_path/'project'
    raw = root/'data/raw'; raw.mkdir(parents=True)
    v2 = root/'data/processed/runs/v2'; v2.mkdir(parents=True)
    model = root/'data/processed/model_runs/baseline'; model.mkdir(parents=True)
    (root/'notebooks').mkdir()
    for n in ('03','04','06','07'):
        (root/'notebooks'/f'{n}_source.ipynb').write_text('{}')
    (root/'docs').mkdir(); (root/'docs/temporal_assumptions.md').write_text('Unconfirmed semantics')
    policy = root/'data/processed/temporal_semantics_pit_audit/20261005T170700_414286Z'
    policy.mkdir(parents=True); write_json(policy/'pit_policy.json',{})
    counts = [1,2,0,3,1,2,1,3]
    frame = pd.DataFrame(dict(case_id=range(1,9),
        date_decision=['2019-01-01']*4+['2020-01-01']*2+['2020-05-01']*2,
        cba_record_count=counts,cbb_record_count=counts,prev_application_count=counts,person_record_count=counts,
        target=['DO_NOT_READ']*8))
    parquet(raw/'train_base.parquet',frame[['case_id','date_decision','target']])
    for name,index in [('train',slice(0,4)),('validation',slice(4,6)),('test',slice(6,8))]:
        parquet(v2/(name+'.parquet'),frame.iloc[index])
    history = pd.DataFrame([dict(case_id=i,num_group1=j,value=float(i+j),category=str(i%2),
        creationdate_885D='2021-01-01' if j==1 else '2018-01-01',constant=7.0)
        for i,n in enumerate(counts,1) for j in range(n)])
    for prefix,shards in [('train_credit_bureau_a_1_',4),('train_applprev_1_',2)]:
        for i in range(shards):
            parquet(raw/(prefix+str(i)+'.parquet'),history.iloc[i::shards])
    for name in ['train_credit_bureau_b_1.parquet','train_person_1.parquet']:
        parquet(raw/name,history)
    with (raw/'feature_definitions.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f); writer.writerow(['Variable','Description']); writer.writerow(['creationdate_885D','Creation date'])
    write_json(v2/'run_manifest.json',dict(run_id='v2',status='SUCCESS',quality_status='PASS',
        boundaries=dict(train_end_date='2019-12-31',validation_end_date='2020-04-09'),
        splits={s:dict(rows=n) for s,n in [('train',4),('validation',2),('test',2)]}))
    source={p.relative_to(root).as_posix():sha256(p) for p in v2.iterdir()}
    write_json(model/'model_run_manifest.json',dict(status='SUCCESS',preferred_baseline='lightgbm',
        input_v2_run_id='v2',source_sha256=source))
    return root


def test_target_free_run_preserves_all_inputs_and_reruns_idempotently(project,monkeypatch):
    import credit_risk.baseline as baseline
    def forbidden(*args,**kwargs):
        raise AssertionError('NB14 must not fit models or read predictions')
    for name in ('start_run','fit_preprocessing','train_naive','train_logistic','train_strong','evaluate_test_once'):
        monkeypatch.setattr(baseline,name,forbidden)
    before=protected_hashes(project)
    config=AuditConfig(min_multi_record_train_cases=1)
    manifest=run_history_audit(project,baseline_run='baseline',config=config)
    assert before==protected_hashes(project)
    output=project/'reports/history_feasibility_audit'
    assert manifest['target_used'] is False and manifest['prediction_used'] is False
    assert manifest['records_dropped']==0 and manifest['models_trained']==0
    assert len(list(output.iterdir()))==12
    decisions=pd.read_csv(output/'source_decisions.csv')
    assert decisions.structural_status.eq('STRUCTURAL_GO').all()
    assert decisions.sequence_decision.eq('NO-GO').all()
    fields=pd.read_csv(output/'field_coverage_by_depth.csv')
    assert fields.candidate_retained.all()
    assert 'constant' in set(fields.column)
    definitions=json.loads((output/'audit_definitions.json').read_text())
    assert all(b['fit_population']=='TRAIN_CASES_WITH_HISTORY' for b in definitions['bins'].values())
    hashes={p.name:sha256(p) for p in output.iterdir()}
    run_history_audit(project,baseline_run='baseline',config=config)
    assert hashes=={p.name:sha256(p) for p in output.iterdir()}


@pytest.mark.parametrize('corruption', ['duplicate_key','orphan','count_mismatch','date_mismatch','split_overlap','input_hash'])
def test_invalid_input_refuses_publication(project,corruption):
    v2=project/'data/processed/runs/v2'
    path=project/'data/raw/train_credit_bureau_b_1.parquet'
    if corruption in ('duplicate_key','orphan','count_mismatch'):
        with duckdb.connect() as con:
            frame=con.read_parquet(str(path)).df()
        if corruption=='duplicate_key':
            frame=pd.concat([frame,frame.iloc[:1]],ignore_index=True)
        elif corruption=='orphan':
            frame.loc[0,'case_id']=100
        else:
            frame=frame.iloc[1:]
        parquet(path,frame)
    elif corruption in ('date_mismatch','split_overlap'):
        path=v2/'test.parquet'
        with duckdb.connect() as con:
            frame=con.read_parquet(str(path)).df()
        if corruption=='date_mismatch':
            frame.loc[0,'date_decision']='2019-01-01'
        else:
            frame.loc[0,'case_id']=1
        parquet(path,frame)
        manifest_path=project/'data/processed/model_runs/baseline/model_run_manifest.json'
        manifest=json.loads(manifest_path.read_text());manifest['source_sha256'][path.relative_to(project).as_posix()]=sha256(path)
        write_json(manifest_path,manifest)
    else:
        (v2/'run_manifest.json').write_text('{}')
    with pytest.raises((ValueError,QualityError)):
        run_history_audit(project,baseline_run='baseline',config=AuditConfig(min_multi_record_train_cases=1))
    assert not (project/'reports/history_feasibility_audit/analysis_manifest.json').exists()
