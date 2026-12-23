import json
import numpy as np
import pandas as pd
import pytest

pytest.importorskip('sklearn')
pytest.importorskip('lightgbm')
from credit_risk.baseline import (build_preprocessor,calibration_audit,choose_threshold,discover_v2,
    evaluate_test_once,load_matrix,probability_metrics,ranking_metrics,select_preferred,
    shift_label,temporal_table,train_vocabularies)
from credit_risk.artifacts import sha256


def test_vocab_and_statistics_fit_train_only_unseen_is_safe(con):
    con.execute("CREATE TABLE input_train AS SELECT * FROM (VALUES (1,'2020-01-01',0,1.0,'a'),"
                "(2,'2020-01-01',1,3.0,'b'),(3,'2020-01-01',0,NULL,NULL)) t(case_id,date_decision,target,value,cat)")
    con.execute("CREATE TABLE input_validation AS SELECT * FROM (VALUES (4,'2020-02-01',1,NULL::DOUBLE,'unseen')) t(case_id,date_decision,target,value,cat)")
    vocabulary = train_vocabularies(con,'input_train',['cat'])
    x,_ = load_matrix(con,'train',['value','cat'],vocabulary)
    val,_ = load_matrix(con,'validation',['value','cat'],vocabulary)
    assert vocabulary == {'cat':['a','b']}
    assert val[0,1] == -2
    prep,_,_ = build_preprocessor(['value','cat'],['cat'])
    prep.fit(x)
    median = prep.named_transformers_['numeric'].named_steps['imputer'].statistics_.copy()
    prep.transform(val)
    con.execute("UPDATE input_validation SET value=1000000,cat='another_new_category'")
    changed,_ = load_matrix(con,'validation',['value','cat'],vocabulary)
    transformed = prep.transform(changed)
    assert np.isfinite(transformed.data).all()
    assert np.array_equal(median,prep.named_transformers_['numeric'].named_steps['imputer'].statistics_)
    assert median[0] == 2.0


def test_probability_metrics_naive_uses_fixed_train_probability():
    y = np.array([0,0,0,1])
    metrics = probability_metrics(y,np.full(4,0.1))
    assert metrics['ROC_AUC'] == 0.5
    assert metrics['PR_AUC'] == 0.25
    assert metrics['mean_prediction'] == 0.1
    assert metrics['BRIER'] == pytest.approx(0.21)


def test_threshold_and_topk_on_known_rankings():
    y,scores = np.array([1,0,1,0]),np.array([0.9,0.8,0.7,0.1])
    assert choose_threshold(y,scores) == 0.7
    ranking = ranking_metrics(y,scores,np.array([1,2,3,4]),fractions=(0.25,0.5))
    assert ranking[0]['precision_at_top']==1.0
    assert ranking[1]['recall_at_top']==0.5


def test_topk_ties_are_deterministic_by_case_id():
    rows = ranking_metrics(np.array([0,1,0]),np.full(3,0.1),np.array([3,1,2]),fractions=(1/3,))
    assert rows[0]['precision_at_top']==1


def test_single_class_month_has_no_roc_auc():
    meta = pd.DataFrame({'date_decision':['2020-01-01','2020-01-02'],'target':[0,0]})
    frame = temporal_table('naive','test',meta,np.array([0.1,0.1]))
    assert frame.iloc[0]['ROC_AUC'] is None
    assert frame.iloc[0]['PR_AUC'] is None
    assert not frame.iloc[0]['sufficient_bucket']


def test_calibration_flags_probability_bias():
    y = np.array([0,0,0,1])
    assert calibration_audit(y,np.full(4,0.25))['label']=='GOOD'
    assert calibration_audit(y,np.full(4,0.9))['label']=='POOR'


@pytest.mark.parametrize('deltas,label', [((0,0,0),'STABLE'),((-0.02,-0.15,0.003),'MODERATE_DEGRADATION'),
                                       ((-0.05,-0.4,0.01),'STRONG_DEGRADATION')])
def test_documented_generalization_rules(deltas,label):
    assert shift_label(*deltas)==label


def test_test_evaluation_cannot_run_unlocked_or_twice():
    with pytest.raises(ValueError):
        evaluate_test_once({'locked':False,'test_evaluated':False})
    with pytest.raises(ValueError):
        evaluate_test_once({'locked':True,'test_evaluated':True})


def test_model_selection_prefers_simpler_calibrated_model_within_ranking_tolerances():
    validation = pd.DataFrame([{'model':'logistic_regression','PR_AUC':0.2,'ROC_AUC':0.8},
                               {'model':'lightgbm','PR_AUC':0.201,'ROC_AUC':0.801}])
    monthly = pd.DataFrame([{'model':m,'ROC_AUC':0.79,'sufficient_bucket':True} for m in validation.model])
    preferred = select_preferred(validation,monthly,{'logistic_regression':{'ECE':0.003},'lightgbm':{'ECE':0.004}})
    assert preferred == 'logistic_regression'


def test_discover_pinned_success_ignores_newer_runs_and_rejects_corruption(tmp_path):
    root = tmp_path/'data/processed/runs'
    for name,status,time in [('old','SUCCESS','2020-01-01'),('new','SUCCESS','2020-02-01'),('partial','IN_PROGRESS','2020-03-01')]:
        path = root/name
        path.mkdir(parents=True)
        (path/'quality_report.json').write_text(json.dumps({'status':'PASS','checks':[]}),encoding='utf-8')
        (path/'artifact.json').write_text('{}',encoding='utf-8')
        manifest = {'run_id':name,'status':status,'quality_status':'PASS','completed_at_utc':time,
                    'artifacts':{'artifact':{'path':'artifact.json','sha256':sha256(path/'artifact.json')}}}
        (path/'run_manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
    directory,_ = discover_v2(tmp_path, run_id='old', runs_root=root)
    assert directory.name=='old'
    (directory/'artifact.json').write_text('corrupted',encoding='utf-8')
    with pytest.raises(ValueError):
        discover_v2(tmp_path, run_id='old', runs_root=root)
    with pytest.raises(ValueError, match='not successful'):
        discover_v2(tmp_path, run_id='partial', runs_root=root)
