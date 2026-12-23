"""OOF target isolation, coverage, alignment and interruption recovery."""
import ast
from pathlib import Path

import numpy as np
import pytest
import torch

from credit_risk.experiments import crossfit
from credit_risk.experiments.hybrid import combine, require_development_split
from credit_risk.experiments.previous_set_data import CATEGORICAL, BOOLEAN, NUMERIC


@pytest.fixture
def tiny():
    n=10
    raw=dict(numeric=np.ones((n,len(NUMERIC)*2),dtype=np.float32),
             categorical=np.full((n,len(CATEGORICAL)+len(BOOLEAN)),2,dtype=np.int32),
             counts=np.ones(n,dtype=np.int64),offsets=np.arange(n+1))
    prep={'vocabulary':{p:['value'] for p in CATEGORICAL+BOOLEAN}}
    return raw,prep,dict(width=32,dropout=0.0)


def test_stratified_folds_are_deterministic_and_disjoint():
    ids=np.arange(100);y=np.tile([0,1],50)
    folds=crossfit.make_folds(ids,y,42)
    np.testing.assert_array_equal(folds,crossfit.make_folds(ids,y,42))
    assert not np.array_equal(folds,crossfit.make_folds(ids,y,43))
    seen=np.zeros(100,dtype=int)
    for k in range(5):
        train,holdout=ids[folds!=k],ids[folds==k]
        assert not np.intersect1d(train,holdout).size
        assert set(y[folds==k])=={0,1}
        seen[folds==k]+=1
    assert np.all(seen==1)


def test_every_row_receives_one_embedding_in_original_order():
    ids=np.array([20,10,30,40,50,60,70,80,90,100]);y=np.tile([0,1],5)
    folds=crossfit.make_folds(ids,y,42)
    matrix=np.full((10,66),np.nan,dtype=np.float32);coverage=np.zeros(10,dtype=np.uint8)
    for k in range(5):
        chosen=np.flatnonzero(folds==k)
        crossfit.place_oof(matrix,coverage,chosen,np.repeat(ids[chosen,None],66,axis=1))
    crossfit.finish_oof(matrix,coverage)
    joined=combine(ids[:,None],ids,matrix,ids)
    np.testing.assert_array_equal(joined[:,0],joined[:,1])


def test_duplicate_oof_assignment_rejected():
    matrix=np.zeros((2,66));covered=np.zeros(2,dtype=np.uint8)
    crossfit.place_oof(matrix,covered,[0],np.ones((1,66)))
    with pytest.raises(ValueError,match='Duplicate'):
        crossfit.place_oof(matrix,covered,[0],np.ones((1,66)))


def test_duplicate_indices_in_same_write_rejected():
    with pytest.raises(ValueError,match='Duplicate'):
        crossfit.place_oof(np.zeros((2,66)),np.zeros(2),[0,0],np.zeros((2,66)))


def test_missing_oof_row_rejected():
    with pytest.raises(ValueError,match='Missing'):
        crossfit.finish_oof(np.zeros((2,66)),np.array([1,0]))


@pytest.mark.parametrize('dimension',[65,67])
def test_embedding_shape_is_locked(dimension):
    with pytest.raises(ValueError,match='dimensions'):
        crossfit.place_oof(np.zeros((2,66)),np.zeros(2),[0],np.zeros((1,dimension)))


def test_encoder_fit_uses_only_allowed_rows_and_targets(tiny,tmp_path,monkeypatch):
    raw,prep,config=tiny
    selected=np.array([1,3,7,9]);targets=np.array([0,1,0,1],dtype=np.float32)
    seen=[]; original=crossfit.batch_logits
    def spy(model,kind,data,indices,device):
        assert 'y' not in data and 'target' not in data
        seen.extend(indices.tolist())
        return original(model,kind,data,indices,device)
    monkeypatch.setattr(crossfit,'batch_logits',spy)
    crossfit.fit_encoder(raw,selected,targets,prep,config,42,tmp_path/'model.pt',epochs=1,batch_size=2)
    assert sorted(seen)==selected.tolist()
    assert not set(seen)&{0,2,4,5,6,8}
    with pytest.raises(ValueError,match='covariates only'):
        crossfit.fit_encoder(dict(raw,y=np.arange(10)),selected,targets,prep,config,42,tmp_path/'bad.pt',epochs=1)


def test_resume_restores_optimizer_and_rng_exactly(tiny,tmp_path,monkeypatch):
    raw,prep,config=tiny
    indices=np.arange(10);targets=np.tile([0,1],5).astype(np.float32)
    expected=crossfit.fit_encoder(raw,indices,targets,prep,config,42,tmp_path/'complete.pt',epochs=2,batch_size=10)
    original=crossfit.batch_logits;calls=0
    def interrupted(*args):
        nonlocal calls
        calls+=1
        if calls==2:
            raise RuntimeError('simulated interruption')
        return original(*args)
    monkeypatch.setattr(crossfit,'batch_logits',interrupted)
    with pytest.raises(RuntimeError,match='interruption'):
        crossfit.fit_encoder(raw,indices,targets,prep,config,42,tmp_path/'resume.pt',epochs=2,batch_size=10)
    monkeypatch.setattr(crossfit,'batch_logits',original)
    actual=crossfit.fit_encoder(raw,indices,targets,prep,config,42,tmp_path/'resume.pt',epochs=2,batch_size=10)
    for name,value in expected.state_dict().items():
        torch.testing.assert_close(value,actual.state_dict()[name],rtol=0,atol=0)
    with pytest.raises(ValueError,match='scope or protocol changed'):
        crossfit.fit_encoder(raw,indices,1-targets,prep,config,42,tmp_path/'resume.pt',epochs=2,batch_size=10)


def test_runner_never_fits_validation_or_accesses_test():
    root=Path(__file__).resolve().parents[2]
    tree=ast.parse((root/'scripts/nb18_crossfit_hybrid.py').read_text())
    calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='fit_encoder']
    assert len(calls)==2
    for call in calls:
        assert ast.unparse(call.args[0])=="raw['train']"
        assert 'y_val' not in ast.unparse(call)
    literals=[n.value for n in ast.walk(tree) if isinstance(n,ast.Constant) and isinstance(n.value,str)]
    assert not any('test.parquet' in x or 'predictions_test' in x for x in literals)
    names=[n.id for n in ast.walk(tree) if isinstance(n,ast.Name)]
    assert 'evaluate_test_once' not in names
    with pytest.raises(ValueError):
        require_development_split('test')


def test_prefetch_full_encoder_receives_train_targets_only():
    root=Path(__file__).resolve().parents[2]
    tree=ast.parse((root/'scripts/nb18_prefetch_full_encoders.py').read_text())
    calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='fit_encoder']
    assert len(calls)==1
    assert ast.unparse(calls[0].args[0])=='raw'
    assert ast.unparse(calls[0].args[2])=='y_train'
    assigns=[n for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='raw' for t in n.targets)]
    assert len(assigns)==1 and ast.unparse(assigns[0].value)=="arrays('train')"
    literals=[n.value for n in ast.walk(tree) if isinstance(n,ast.Constant) and isinstance(n.value,str)]
    assert not any('validation_y.npy' in x or 'test.parquet' in x for x in literals)
