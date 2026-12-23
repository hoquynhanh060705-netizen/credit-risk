"""Tiny model-run smoke test; never requires the real credit dataset."""
import numpy as np
import pytest

pytest.importorskip('sklearn')
pytest.importorskip('lightgbm')
from credit_risk import baseline as b
from credit_risk.artifacts import sha256,write_json
from credit_risk.contracts import qs
from credit_risk.temporal.policy import TemporalEvidence,capability_matrix


def test_small_baseline_fits_locks_evaluates_and_publishes(con,tmp_path):
    input_dir,run_dir = tmp_path/'v2',tmp_path/'model_run'
    input_dir.mkdir(); run_dir.mkdir()
    input_manifest = {'run_id':'synthetic','splits':{},'artifacts':{}}
    predictors = ['value','cat']
    for index,(split,date) in enumerate([('train','2020-01-01'),('validation','2020-02-01'),('test','2020-03-01')]):
        con.execute(f"CREATE TABLE input_{split} AS SELECT i+{index*80} AS case_id, '{date}' AS date_decision, "
                    "CAST(i%2 AS INTEGER) AS target, CAST(i%2*10+i%3 AS DOUBLE) AS value, "
                    "CASE WHEN i%2=1 THEN 'a' ELSE 'b' END AS cat FROM range(1,81) t(i)")
        path = input_dir/(split+'.parquet')
        con.execute(f'COPY input_{split} TO {qs(path.as_posix())} (FORMAT PARQUET)')
        input_manifest['artifacts'][split] = {'path':path.name,'sha256':sha256(path)}
        input_manifest['splits'][split] = {'rows':80,'schema':[(r[0],r[1]) for r in con.execute('DESCRIBE input_'+split).fetchall()]}
    manifest = {'status':'IN_PROGRESS','source_sha256':{},'test_evaluation_calls':0}
    write_json(run_dir/'model_run_manifest.json',manifest)
    ctx = {'root':tmp_path,'con':con,'input_dir':input_dir,'input_manifest':input_manifest,
           'predictors':predictors,'run_dir':run_dir,'selection':{'selected_lineage':[]},
           'manifest':manifest,'checks':[],'scores':{},'models':{},'thresholds':{},
           'training_warnings':[],'locked':False,'test_evaluated':False,'protected':{},
           'capabilities':capability_matrix(TemporalEvidence())}
    b.pre_model_quality(ctx)
    b.fit_preprocessing(ctx)
    b.train_naive(ctx)
    b.train_logistic(ctx)
    b.train_strong(ctx)
    assert ctx['model_config']['evaluation_metric_order'][0]=='average_precision'
    assert 'average_precision' in ctx['model_config']['early_stopping']
    b.lock_models(ctx)
    lock_hash = sha256(run_dir/'model_lock.json')
    b.evaluate_test_once(ctx)
    assert ctx['manifest']['test_evaluation_calls']==1
    b.classification_and_ranking(ctx)
    b.evaluate_calibration(ctx)
    b.evaluate_temporal(ctx)
    b.feature_importance(ctx)
    b.generalization(ctx)
    summary = b.finalize(ctx)
    assert ctx['manifest']['status']=='SUCCESS'
    assert sha256(run_dir/'model_lock.json')==lock_hash
    assert summary['temporal_capabilities_changed'] is False
    assert summary['predictors']==2
    assert (run_dir/'predictions_validation.parquet').is_file()
    assert (run_dir/'preprocessing_manifest.json').is_file()
    assert all(np.isfinite(ctx['scores'][model]['test']).all() for model in b.MODEL_NAMES)
