"""Verify persisted OOF label scopes and outputs without training or TEST reads."""
from importlib.metadata import version
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import lightgbm as lgb
import numpy as np
import torch
from credit_risk.experiments.crossfit import array_hash, finish_oof


def main():
    stage=ROOT/'data/processed/nb18_crossfit_runs/20261006_crossfit_5fold'
    def read(path):return json.loads(path.read_text(encoding='utf-8'))
    import hashlib
    def digest(path):
        with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
    protocol=read(stage/'protocol.json')
    ids=np.load(stage/'cache/train_ids.npy',mmap_mode='r')
    validation=np.load(stage/'cache/validation_ids.npy',mmap_mode='r')
    target=np.load(stage/'cache/train_y.npy',mmap_mode='r')
    assert len(ids)==len(np.unique(ids))==1070762
    assert len(validation)==len(np.unique(validation))==226794
    assert not np.intersect1d(ids,validation).size
    assert all(digest(ROOT/p)==h for p,h in protocol['protected_inputs'].items())
    assert all(digest(ROOT/p)==h for p,h in protocol['source_sha256'].items())
    assert all(digest(stage/'cache'/p)==h for p,h in read(stage/'cache/complete.json').items())
    features=read(ROOT/'data/processed/model_runs/20261005T185700_73caf4be66/preprocessing_manifest.json')['predictors']
    fingerprints=[]
    manifest=read(ROOT/'artifacts/nb18_fold_manifest.json')
    for seed in (42,43):
        d=stage/f'seed_{seed}'
        folds=np.load(d/'folds.npy')
        oof=np.load(d/'oof.npy',mmap_mode='r');coverage=np.zeros(len(ids),dtype=np.uint8)
        assert digest(d/'folds.npy')==manifest['seeds'][str(seed)]['assignment_sha256']
        for fold in range(5):
            fit=np.flatnonzero(folds!=fold);hold=np.flatnonzero(folds==fold)
            assert not np.intersect1d(ids[fit],ids[hold]).size
            receipt=read(d/f'fold_{fold}.json')
            saved=torch.load(d/f'fold_{fold}.pt',map_location='cpu',weights_only=True)
            assert saved['epoch']==20 and saved['fingerprint']['indices']==array_hash(fit)
            assert saved['fingerprint']['targets']==array_hash(target[fit])
            assert saved['fingerprint']['protocol']==digest(stage/'protocol.json')
            assert receipt['scope']['fit_ids_sha256']==array_hash(ids[fit])
            assert receipt['scope']['holdout_ids_sha256']==array_hash(ids[hold])
            assert receipt['checkpoint_sha256']==digest(d/f'fold_{fold}.pt')
            assert receipt['embedding_sha256']==array_hash(oof[hold])
            coverage[hold]+=1
        finish_oof(oof,coverage)
        saved=torch.load(d/'full_train.pt',map_location='cpu',weights_only=True)
        assert saved['epoch']==20 and saved['fingerprint']['indices']==array_hash(np.arange(len(ids)))
        assert saved['fingerprint']['targets']==array_hash(target)
        assert saved['fingerprint']['protocol']==digest(stage/'protocol.json')
        val=np.load(d/'validation_embeddings.npy',mmap_mode='r')
        assert val.shape==(len(validation),66) and np.isfinite(val).all()
        receipt=read(d/'validation_embeddings.json')
        assert receipt['checkpoint_sha256']==digest(d/'full_train.pt')
        assert receipt['embeddings_sha256']==digest(d/'validation_embeddings.npy')
        model=lgb.Booster(model_str=(d/'hybrid.txt').read_text(encoding='utf-8'))
        assert model.num_feature()==174 and model.feature_name()[:108]==features
        score=np.load(d/'validation_predictions.npy')
        assert score.shape==(len(validation),) and np.isfinite(score).all()
        assert ((score>=0)&(score<=1)).all()
        receipt=read(d/'head.json')
        assert receipt['model_sha256']==digest(d/'hybrid.txt')
        assert receipt['predictions_sha256']==digest(d/'validation_predictions.npy')
        fingerprints.append(dict(seed=seed,oof_sha256=digest(d/'oof.npy'),head_sha256=digest(d/'hybrid.txt')))
    result=read(ROOT/'artifacts/nb18_validation_metrics.json')
    assert len(result['rows'])==36 and {r['seed'] for r in result['rows']}=={42,43} and all(r['split']=='validation' for r in result['rows'])
    assert result['test_evaluated'] is False and result['candidate_locked'] is False
    assert result['completed_seeds']==[42,43] and result['excluded_seeds']==[44]
    assert all(m['n_seeds']==2 and m['seeds']==[42,43] for m in result['mean_metrics'])
    assert result['acceptance_rule']==protocol['rules'] and not result['acceptance_possible']
    stop=read(stage/'seed_44/termination_state.json')
    assert digest(ROOT/stop['checkpoint'])==digest(ROOT/stop['snapshot'])==stop['checkpoint_sha256']
    partial=torch.load(ROOT/stop['checkpoint'],map_location='cpu',weights_only=True)
    assert partial['epoch']==16 and all(k in partial for k in ('model','optimizer','numpy_rng','torch_rng'))
    folds=np.load(stage/'seed_44/folds.npy'); fit=np.flatnonzero(folds!=0)
    assert partial['fingerprint']['indices']==array_hash(fit)
    assert partial['fingerprint']['targets']==array_hash(target[fit])
    assert partial['fingerprint']['protocol']==digest(stage/'protocol.json')
    full=torch.load(stage/'seed_44/full_train.pt',map_location='cpu',weights_only=True)
    assert full['epoch']==20 and full['fingerprint']['indices']==array_hash(np.arange(len(ids)))
    assert full['fingerprint']['targets']==array_hash(target)
    receipt=read(stage/'seed_44/validation_embeddings.json')
    assert receipt['checkpoint_sha256']==digest(stage/'seed_44/full_train.pt')
    assert receipt['embeddings_sha256']==digest(stage/'seed_44/validation_embeddings.npy')
    assert not any((stage/f'seed_44/fold_{i}.json').exists() for i in range(5))
    assert not (stage/'seed_44/validation_predictions.npy').exists()
    report=dict(status='PASS',completed_encoder_fits=13,protocol_sha256=digest(stage/'protocol.json'),
        verified=['seed 44 excluded from all metrics and two-seed means','partial checkpoint model/optimizer/RNG preserved','unchanged all-three-seeds acceptance rule','fold label scopes match saved checkpoint fingerprints','exactly one OOF row per TRAIN case',
        'TRAIN/VALIDATION ID isolation','66D vectors and original 108 A columns','all cache/receipt hashes',
        'A/NB16/NB17 artifacts unchanged','no TEST evaluation'],fingerprints=fingerprints,
        packages={p:version(p) for p in ['torch','numpy','pandas','duckdb','lightgbm','scikit-learn']},
        tests=read(ROOT/'artifacts/nb18_test_results.json'))
    (stage/'verification.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    manifest.update(encoder_config=protocol['encoder'],encoder_epochs=20,hybrid_config=protocol['hybrid'],
                    protocol_path=str((stage/'protocol.json').relative_to(ROOT)),completed_encoder_fits=13,
                    persisted_artifact_checks='PASS')
    (ROOT/'artifacts/nb18_fold_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print('Persisted NB18 leakage/alignment/hash checks: PASS; 12 completed-seed encoders verified; seed-44 completed/partial checkpoints preserved')


if __name__=='__main__':main()
