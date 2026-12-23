"""Tiny actual neural fits verify TRAIN->VALIDATION->lock->TEST isolation."""
import csv,json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest
torch=pytest.importorskip('torch')

import credit_risk.experiments.previous_set_experiment as module
from credit_risk.artifacts import sha256,write_json
from credit_risk.baseline import probability_metrics
from credit_risk.experiments.previous_set_data import NUMERIC,CATEGORICAL,BOOLEAN,MAPPING,AGGREGATES,verify_mapping
from credit_risk.experiments.previous_set_experiment import ExperimentConfig,run_experiment,verify_lock,evaluate_test_once


BASELINE='20261005T185700_73caf4be66'


def parquet(path,frame):
    with duckdb.connect() as con:
        con.register('frame',frame);con.execute('COPY frame TO ? (FORMAT PARQUET)',[str(path)])


@pytest.fixture
def project(tmp_path):
    root=tmp_path/'project';raw=root/'data/raw';raw.mkdir(parents=True)
    v2=root/'data/processed/runs/v2';v2.mkdir(parents=True)
    model=root/'data/processed/model_runs'/BASELINE;model.mkdir(parents=True)
    audit=root/'data/processed/previous_application_audit';audit.mkdir(parents=True)
    (root/'pyproject.toml').write_text('# approved fixture')
    records=[];rows=[]
    for case in range(1,31):
        n=case%4
        history=[]
        for j in range(n):
            item=dict(case_id=case,num_group1=j)
            item.update({p:float(case+j) for p in NUMERIC})
            item.update({p:str(case%2) for p in CATEGORICAL})
            item.update({p:bool(j%2) for p in BOOLEAN})
            if case==2:
                item['credtype_587L']=None
            history.append(item);records.append(item)
        row=dict(case_id=case,date_decision='2019-01-01' if case<=16 else '2020-01-01' if case<=24 else '2020-05-01',target=case%2)
        for field,features in MAPPING.items():
            values=[r[field] for r in history if r.get(field) is not None] if field!='case_id' else []
            for feature in features:
                if not history: value=None
                elif feature=='prev_application_count': value=n
                elif feature.endswith('_mean'): value=float(np.mean(values)) if values else None
                elif feature.endswith('_min'): value=min(values) if values else None
                elif feature.endswith('_max'): value=max(values) if values else None
                elif feature.endswith('_nunique'): value=len(set(values)) if values else None
                elif feature.endswith(('_non_null_count','_observed_count')): value=len(values)
                elif feature.endswith('_missing_ratio'): value=1-len(values)/n
                elif feature.endswith('_true_share'): value=float(np.mean(values)) if values else None
                row[feature]=value
        rows.append(row)
    rawframe=pd.DataFrame(records)
    parquet(raw/'train_applprev_1_0.parquet',rawframe.iloc[::2]);parquet(raw/'train_applprev_1_1.parquet',rawframe.iloc[1::2])
    frame=pd.DataFrame(rows)
    parquet(raw/'train_base.parquet',frame[['case_id','date_decision']])
    metrics=[];artifacts={}
    for split,selection in [('train',frame.iloc[:16]),('validation',frame.iloc[16:24]),('test',frame.iloc[24:])]:
        parquet(v2/(split+'.parquet'),selection)
        if split!='train':
            predictions=selection[['case_id','date_decision']].copy();predictions['model']='lightgbm'
            predictions['y_true']=selection.target;predictions['y_score']=.1+.2*selection.target
            path=model/('predictions_'+split+'.parquet');parquet(path,predictions)
            artifacts['predictions_'+split]=dict(path=path.name,sha256=sha256(path))
            metrics.append(dict(model='lightgbm',split=split,**probability_metrics(selection.target,predictions.y_score)))
    parquet(model/'metrics_summary.parquet',pd.DataFrame(metrics))
    write_json(model/'preprocessing_manifest.json',dict(predictors=list(AGGREGATES)))
    with (audit/'previous_application_feature_manifest.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['feature_name','source_column','aggregation']);writer.writeheader()
        for field,features in MAPPING.items():
            for name in features: writer.writerow(dict(feature_name=name,source_column=field,aggregation='fixture operation'))
    write_json(v2/'run_manifest.json',dict(run_id='v2',status='SUCCESS',quality_status='PASS',
        boundaries=dict(train_end_date='2019-12-31',validation_end_date='2020-04-09'),
        splits={s:dict(rows=n) for s,n in [('train',16),('validation',8),('test',6)]}))
    source={p.relative_to(root).as_posix():sha256(p) for p in v2.iterdir()}
    write_json(model/'model_run_manifest.json',dict(run_id=BASELINE,status='SUCCESS',preferred_baseline='lightgbm',
        input_v2_run_id='v2',source_sha256=source,artifacts=artifacts))
    return root


def test_real_tiny_fits_match_scope_lock_before_test_preserve_inputs_and_block_retuning(project,monkeypatch):
    before=module.input_snapshot(project,include_test=True)
    original=module.prepare_split
    events=[]
    def guarded(con,path,split,run):
        if split=='test':
            stages=list((project/'data/processed/previous_set_runs').glob('.*.staging'))
            assert (stages[0]/'candidate_lock.json').exists()
            assert (stages[0]/'test_evaluation_receipt.json').exists()
        events.append(split)
        return original(con,path,split,run)
    monkeypatch.setattr(module,'prepare_split',guarded)
    import credit_risk.baseline as baseline
    def forbidden(*args,**kwargs): raise AssertionError('Baseline must not retrain')
    for name in ['train_naive','train_logistic','train_strong','evaluate_test_once']:
        monkeypatch.setattr(baseline,name,forbidden)
    config=ExperimentConfig(widths=(8,),dropouts=(0,),max_epochs=2,patience=1,seeds=(42,43,44),batch_size=8,
        min_cases=1,min_positives=1,min_negatives=1)
    run,manifest=run_experiment(project,config=config,run_id='fixture')
    assert events==['train','validation','test']
    assert manifest['test_evaluation_calls']==1 and manifest['baseline_training_calls']==0
    assert before==module.input_snapshot(project,include_test=True)
    lock=verify_lock(run,manifest['lock_sha256'])
    assert len(lock['field_list'])==11 and len(lock['control_features'])==24
    assert lock['seed_policy']['final_seed']==42 and not lock['seed_policy']['best_seed_selection']
    assert lock['acceptance_decision']['scope']=='VALIDATION_ONLY'
    b,c=manifest['parameter_budget']['B'],manifest['parameter_budget']['C']
    assert abs(b/c-1)<.02
    with pytest.raises(FileExistsError):
        run_experiment(project,config=config,run_id='fixture')
    with pytest.raises(RuntimeError,match='TEST already consumed'):
        run_experiment(project,config=config,run_id='second')
    with pytest.raises(FileExistsError):
        evaluate_test_once(None,project,run,manifest['lock_sha256'],None,None,None,None)


def test_mapping_with_additional_raw_scope_fails_closed(project):
    p=project/'data/processed/previous_application_audit/previous_application_feature_manifest.csv'
    p.write_text(p.read_text().replace('credamount_590A','currdebt_94A'))
    with pytest.raises(ValueError,match='field scope'):
        verify_mapping(project)


def test_test_without_persisted_lock_is_rejected_before_data_access(tmp_path):
    with pytest.raises(ValueError,match='lock missing'):
        evaluate_test_once(None,None,tmp_path,'invalid',None,None,None,None)


def test_changed_checkpoint_refuses_test(tmp_path):
    (tmp_path/'checkpoint.pt').write_bytes(b'original')
    write_json(tmp_path/'preprocessing.json',{})
    write_json(tmp_path/'experiment_config.json',{})
    write_json(tmp_path/'candidate_lock.json',dict(status='LOCKED_BEFORE_TEST',architecture={
        'B':dict(checkpoint='checkpoint.pt',checkpoint_sha256=sha256(tmp_path/'checkpoint.pt'))},
        preprocessing_sha256=sha256(tmp_path/'preprocessing.json'),protocol_sha256=sha256(tmp_path/'experiment_config.json')))
    lock_hash=sha256(tmp_path/'candidate_lock.json')
    (tmp_path/'checkpoint.pt').write_bytes(b'changed')
    with pytest.raises(ValueError,match='checkpoint changed'):
        evaluate_test_once(None,None,tmp_path,lock_hash,None,None,None,None)
