"""Scope, TRAIN-only normalization, padding and non-truncation contracts."""
import numpy as np
import pytest
import duckdb

from credit_risk.experiments.previous_set_data import (
    NUMERIC,CATEGORICAL,BOOLEAN,FIELDS,MAPPING,AGGREGATES,_numeric_columns,
    fit_numeric,packed_batch,
)


def test_exact_eleven_raw_fields_generate_twenty_four_aggregates():
    assert len(FIELDS)==11 and len(set(FIELDS))==11
    assert set(MAPPING)-{'case_id'}==set(FIELDS)
    assert len(AGGREGATES)==len(set(AGGREGATES))==24
    assert not any('date' in field or 'group' in field for field in FIELDS)


def test_masked_integer_missing_is_not_silently_zero():
    arrays={'count':np.ma.array([2,99,4],mask=[False,True,False])}
    result=_numeric_columns(arrays,['count'],{'count':dict(median=3,mean=3,scale=1)})
    np.testing.assert_array_equal(result,[[-1,0],[0,1],[1,0]])


def test_fit_uses_only_named_train_relation_and_handles_all_missing():
    with duckdb.connect() as con:
        con.execute('CREATE TABLE train(x DOUBLE,empty DOUBLE)')
        con.execute('INSERT INTO train VALUES(1,NULL),(3,NULL),(NULL,NULL)')
        con.execute('CREATE TABLE validation AS SELECT 9999.0 x,9999.0 empty')
        stats=fit_numeric(con,'train',['x','empty'])
    assert stats['x']['median']==2 and stats['x']['mean']==2
    assert stats['empty']==dict(median=0,mean=0,scale=1)


def test_nonfinite_is_missing_in_experiment_tensor_only():
    original=np.array([1,np.nan,np.inf,-np.inf])
    result=_numeric_columns({'x':original.copy()},['x'],{'x':dict(median=1,mean=1,scale=1)})
    assert np.isfinite(result).all()
    np.testing.assert_array_equal(result[:,1],[0,1,1,1])
    assert np.isinf(original[2])


@pytest.mark.parametrize('length',[0,1,20,21,50])
def test_full_sets_are_never_truncated_and_empty_padding_is_masked(length):
    numeric=np.arange(length*10,dtype=np.float32).reshape(length,10)
    category=np.zeros((length,6),dtype=np.int32)
    data=dict(numeric=numeric,categorical=category,counts=np.array([0,length]),offsets=np.array([0,0,length]))
    x,cat,mask,count=packed_batch(data,np.array([0,1]))
    assert mask.sum()==length and count.tolist()==[0,length]
    assert not mask[0].any()
    np.testing.assert_array_equal(x[1,mask[1]],numeric)
    assert x.shape[1]==max(1,length)
