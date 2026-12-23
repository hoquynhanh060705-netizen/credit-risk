"""Integration checks for reporting from locked predictions, without fitting."""
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

import credit_risk.evaluation.segment_analysis as module
from credit_risk.artifacts import sha256
from credit_risk.baseline import probability_metrics
from credit_risk.evaluation.segment_analysis import SEGMENT_COLUMNS, SegmentConfig, run_segment_analysis
from credit_risk.quality.results import QualityError


def write_json(path,value):
    path.write_text(json.dumps(value,indent=2),encoding='utf-8')


def write_parquet(path,frame):
    with duckdb.connect() as con:
        con.register('frame',frame)
        con.execute('COPY frame TO ? (FORMAT PARQUET)',[str(path)])


@pytest.fixture
def locked_run(tmp_path):
    root = tmp_path/'project'
    v2 = root/'data/processed/runs/v2'
    model = root/'data/processed/model_runs/baseline'
    v2.mkdir(parents=True)
    model.mkdir(parents=True)
    (root/'src/credit_risk').mkdir(parents=True)
    (root/'notebooks').mkdir()
    (root/'src/credit_risk/baseline.py').write_text('# Immutable fake source, not executed\n')
    (root/'notebooks/13_baseline_ml_evaluation_v2.ipynb').write_text('{}')
    (root/'pyproject.toml').write_text('# Immutable fixture config\n')
    count_a = np.array([0,0,9,9,10,10,11,12,12,14,14,16])
    count_b = np.array([0,0,0,1,1,2,2,2,3,3,4,5])
    previous = pd.array([None,1,None,1,1,2,2,3,4,5,6,9],dtype='Int64')
    frame = pd.DataFrame(dict(case_id=np.arange(1,13,dtype=np.int64),
        target=np.array([0,1]*6,dtype=np.int64),
        date_decision=pd.date_range('2020-04-10',periods=12).strftime('%Y-%m-%d'),
        cba_record_count=count_a, has_credit_bureau_a=(count_a>0).astype(int),
        cbb_record_count=count_b, has_credit_bureau_b=(count_b>0).astype(int),
        prev_application_count=previous, person_record_count=[1]*5+[2]*5+[3]*2,
        cba_active_limit_observed_count=(count_a>0).astype(int),
        cba_closed_limit_observed_count=(count_a>0).astype(int),
        cbb_active_limit_observed_count=(count_b>0).astype(int),
        prev_credit_amount_missing_ratio=[None,0.3,None]+[0.3]*9,
        prev_main_income_missing_ratio=[None,0.3,None]+[0.3]*9,
        person_main_income_missing_ratio=[0.2]*12,
        static_primary_income_missing_flag=[0,1]*6))
    scores = np.array([0.2,0.6,0.3,0.5,0.4,0.7,0.55,0.8,0.35,0.9,0.1,0.45])
    predictions = pd.DataFrame(dict(model=['lightgbm']*12,case_id=frame.case_id,
        date_decision=frame.date_decision,y_true=frame.target,y_score=scores,y_pred=(scores>=0.5).astype(int)))
    # Other model rows exist in the cached file but must never enter this analysis.
    other = predictions.copy()
    other['model'] = 'naive'
    other['y_score'] = 0.5
    write_parquet(v2/'test.parquet',frame)
    write_parquet(model/'predictions_test.parquet',pd.concat([predictions,other],ignore_index=True))
    metrics = probability_metrics(frame.target,scores)
    write_parquet(model/'metrics_summary.parquet',pd.DataFrame([dict(model='lightgbm',split='test',**metrics)]))
    write_json(v2/'selection_manifest.json',{'selected_predictors':list(SEGMENT_COLUMNS)})
    write_json(v2/'temporal_capability_matrix.json',{'PRODUCTION_PIT':{'status':'BLOCKED'}})
    write_json(v2/'run_manifest.json',dict(run_id='v2',status='SUCCESS',quality_status='PASS',
        artifacts={'test':dict(path='test.parquet',sha256=sha256(v2/'test.parquet'))},
        splits={'test':{'rows':12}},boundaries={'train_end_date':'2019-12-31','validation_end_date':'2020-04-09'}))
    write_json(model/'model_lock.json',dict(preferred_baseline='lightgbm',selected_using='VALIDATION_ONLY',thresholds={'lightgbm':0.5}))
    artifacts = {p.stem:dict(path=p.name,sha256=sha256(p)) for p in model.iterdir()}
    source = {p.relative_to(root).as_posix():sha256(p) for p in v2.iterdir()}
    write_json(model/'model_run_manifest.json',dict(run_id='baseline',status='SUCCESS',
        preferred_baseline='lightgbm',test_evaluation_calls=1,input_v2_run_id='v2',
        source_code_sha256=sha256(root/'src/credit_risk/baseline.py'),source_sha256=source,
        artifacts=artifacts,model_lock_sha256=sha256(model/'model_lock.json'),
        thresholds={'lightgbm':0.5},split_rows={'test':12}))
    return root,model,v2


def fingerprints(directory):
    return {p.relative_to(directory).as_posix():sha256(p) for p in directory.rglob('*') if p.is_file()}


def rewrite_prediction(root,model,mutator):
    path = model/'predictions_test.parquet'
    with duckdb.connect() as con:
        frame = con.read_parquet(str(path)).df()
    frame = mutator(frame)
    write_parquet(path,frame)
    manifest = json.loads((model/'model_run_manifest.json').read_text())
    manifest['artifacts']['predictions_test']['sha256'] = sha256(path)
    write_json(model/'model_run_manifest.json',manifest)


def test_cached_only_analysis_reproduces_metrics_writes_reports_and_preserves_inputs(locked_run,monkeypatch):
    root,model,v2 = locked_run
    before = fingerprints(root)
    # Existing training and prediction entry points are forbidden, including accidental reuse.
    import credit_risk.baseline as baseline
    def forbidden(*args,**kwargs):
        raise AssertionError('No training or new TEST prediction allowed')
    for name in ['start_run','train_naive','train_logistic','train_strong','evaluate_test_once']:
        monkeypatch.setattr(baseline,name,forbidden)
    tables,definitions,manifest = run_segment_analysis(root,baseline_run_id='baseline',config=SegmentConfig(1,1,1))
    assert manifest['status']=='SUCCESS' and manifest['overall_reproduction']=='PASS'
    assert manifest['training_calls']==manifest['new_prediction_calls']==0
    assert manifest['provenance']['input_v2_run_id']=='v2'
    assert tables['overall_metrics'].n_cases.tolist()==[12]
    after = fingerprints(root)
    assert all(after[p]==digest for p,digest in before.items())
    report = root/'reports/baseline_segment_analysis'
    expected = {'overall_metrics.csv','history_presence.csv','history_depth.csv','source_coverage.csv',
        'source_patterns.csv','field_coverage.csv','time_periods.csv','segment_definitions.json','analysis_manifest.json','summary.md'}
    assert {p.name for p in report.iterdir()}==expected
    for name,entry in manifest['artifacts'].items():
        assert sha256(report/name)==entry['sha256']
    assert definitions['history_presence']['person']['comparison_role']=='DESCRIPTIVE_ONLY_INVARIANT'
    assert not list(report.parent.glob('.segment_analysis_stage_*'))
    first = fingerprints(report)
    run_segment_analysis(root,baseline_run_id='baseline',config=SegmentConfig(1,1,1))
    assert fingerprints(report)==first


@pytest.mark.parametrize('mode', ['duplicate','missing_case','wrong_target','wrong_date','wrong_label','invalid_score'])
def test_bad_cached_predictions_fail_without_publishing(locked_run,mode):
    root,model,_ = locked_run
    def mutate(frame):
        index = frame.index[frame.model=='lightgbm'][0]
        if mode=='duplicate':
            return pd.concat([frame,frame.loc[[index]]],ignore_index=True)
        if mode=='missing_case':
            return frame.drop(index=index).reset_index(drop=True)
        field,value = {'wrong_target':('y_true',1),'wrong_date':('date_decision','2020-05-01'),
            'wrong_label':('y_pred',1),'invalid_score':('y_score',np.nan)}[mode]
        frame.loc[index,field] = value
        return frame
    rewrite_prediction(root,model,mutate)
    before = fingerprints(root)
    with pytest.raises(QualityError):
        run_segment_analysis(root,baseline_run_id='baseline')
    assert fingerprints(root)==before
    assert not (root/'reports/baseline_segment_analysis').exists()


def test_fingerprint_mismatch_fails_before_analysis(locked_run):
    root,model,_ = locked_run
    with (model/'predictions_test.parquet').open('ab') as stream:
        stream.write(b'changed')
    with pytest.raises(ValueError,match='hash mismatch'):
        run_segment_analysis(root,baseline_run_id='baseline')
    assert not (root/'reports/baseline_segment_analysis').exists()


def test_recorded_overall_mismatch_prevents_report_publication(locked_run):
    root,model,_ = locked_run
    path = model/'metrics_summary.parquet'
    with duckdb.connect() as con:
        frame = con.read_parquet(str(path)).df()
    frame['ROC_AUC'] = 0.0
    write_parquet(path,frame)
    manifest = json.loads((model/'model_run_manifest.json').read_text())
    manifest['artifacts']['metrics_summary']['sha256'] = sha256(path)
    write_json(model/'model_run_manifest.json',manifest)
    with pytest.raises(QualityError,match='overall_reproduction'):
        run_segment_analysis(root,baseline_run_id='baseline')
    assert not (root/'reports/baseline_segment_analysis').exists()


def test_report_staging_failure_keeps_existing_reports(locked_run,monkeypatch):
    root,_,_ = locked_run
    run_segment_analysis(root,baseline_run_id='baseline')
    report = root/'reports/baseline_segment_analysis'
    before = fingerprints(report)
    def fail(*args,**kwargs):
        raise OSError('simulated report write failure')
    monkeypatch.setattr(pd.DataFrame,'to_csv',fail)
    with pytest.raises(OSError,match='write failure'):
        run_segment_analysis(root,baseline_run_id='baseline')
    assert fingerprints(report)==before


def test_member_columns_must_be_in_locked_predictor_list(locked_run):
    root,model,v2 = locked_run
    path = v2/'selection_manifest.json'
    write_json(path,{'selected_predictors':list(SEGMENT_COLUMNS)[1:]})
    manifest = json.loads((model/'model_run_manifest.json').read_text())
    manifest['source_sha256'][path.relative_to(root).as_posix()] = sha256(path)
    write_json(model/'model_run_manifest.json',manifest)
    with pytest.raises(ValueError,match='locked model inputs'):
        run_segment_analysis(root,baseline_run_id='baseline')
