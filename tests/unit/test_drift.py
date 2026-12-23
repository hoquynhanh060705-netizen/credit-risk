"""Injected shifts and distribution contracts; no model/raw archive changes."""
from pathlib import Path
import numpy as np
import pytest

from credit_risk.replay.pipeline import read_json
from credit_risk.monitoring.drift_metrics import fit,counts,codes,psi,feature_result,statistics,severity
from credit_risk.monitoring.drift import aggregate,trend,load_reference


@pytest.fixture
def config():
    return {**read_json(Path(__file__).resolve().parents[2]/'configs/drift.json'),'minimum_observed':10}


def result(values,current,kind,config):
    spec=fit(values,kind,config);spec['source']='test_source'
    return feature_result('test_feature',spec,current,config)


def test_numeric_drift_injection(config):
    reference=np.linspace(0,1,2000)
    observed=result(reference,reference+10,'numeric',config)
    assert observed['severity']=='CRITICAL' and observed['value']>.25


def test_categorical_shift_and_unseen(config):
    reference=np.array(['a']*1000+['b']*1000,dtype=object)
    observed=result(reference,np.array(['new']*2000,dtype=object),'categorical',config)
    assert observed['severity']=='CRITICAL'
    i=observed['bucket_labels'].index('unseen');assert observed['current_counts'][i]==2000


def test_missing_bucket_shift(config):
    reference=np.linspace(0,1,2000);current=reference.copy();current[:1000]=np.nan
    observed=result(reference,current,'numeric',config)
    assert observed['severity']=='CRITICAL' and observed['missing_rate_delta']==.5


def test_score_shift(config):
    reference=np.linspace(.01,.1,2000);current=np.linspace(.8,.9,2000)
    spec=fit(reference,'numeric',config)
    value,_=psi(spec['counts'],counts(current,spec));assert severity(value,config)=='CRITICAL'
    assert statistics(current)['mean_score']>statistics(reference)['mean_score']


def test_no_drift(config):
    reference=np.linspace(0,1,2000)
    observed=result(reference,reference.copy(),'numeric',config)
    assert observed['value']==0 and observed['severity']=='OK'


def test_repeated_edges_and_extreme_buckets(config):
    reference=np.repeat([0.,1.,2.],[1500,400,100])
    spec=fit(reference,'numeric',config)
    assert len(spec['edges'])<11
    observed=counts(np.array([-1.,0.,2.,3.,np.nan]),spec)
    assert sum(observed)==5 and observed[0]==observed[-2]==observed[-1]==1


def test_binary_shift_does_not_collapse_to_one_interval(config):
    reference=np.r_[np.zeros(1000),np.ones(1000)]
    observed=result(reference,np.ones(2000),'numeric',config)
    assert observed['severity']=='CRITICAL' and observed['value']>.25


def test_rare_missing_and_unseen_are_separate(config):
    reference=np.array(['a']*1998+['tiny',None],dtype=object)
    spec=fit(reference,'categorical',{**config,'near_constant_share':1.01})
    observed=counts(np.array(['a','tiny','new',None],dtype=object),spec)
    assert observed[-3:]==[1,1,1]


def test_sparse_strategy_and_exclusion(config):
    values=np.r_[np.linspace(0,1,50),np.full(1950,np.nan)]
    assert fit(values,'numeric',config)['strategy']=='MISSINGNESS_ONLY'
    values=np.r_[np.arange(2),np.full(1998,np.nan)]
    assert fit(values,'numeric',config)['strategy']=='NOT_MONITORED'


def test_constant_uses_explicit_strategy(config):
    assert fit(np.ones(2000),'numeric',config)['strategy']=='MISSINGNESS_ONLY'


@pytest.mark.parametrize('a,b',[([0,0],[1,1]),([1,1],[0,0]),([1],[1,1]),([-1,2],[1,1])])
def test_invalid_counts_rejected(a,b):
    with pytest.raises(ValueError):psi(a,b)


def test_summary_config_and_invalid_scores(config):
    assert aggregate(['WARNING','CRITICAL','OK'],config)=='CRITICAL'
    assert aggregate(['CRITICAL','OK'],{**config,'summary_rule':'score_only'})=='OK'
    with pytest.raises(ValueError):statistics([-.1,.1])


def test_trend_gap_does_not_invent_continuity(tmp_path,config):
    metadata={'reference_id':'ref','model_version':'model'}
    observed=trend(tmp_path,53,metadata,'hash',[{'feature':'x','severity':'WARNING'}],{'severity':'OK'})
    assert observed[0]['first_alert_observed_week']==53 and observed[0]['consecutive_observed_alert_weeks']==1
