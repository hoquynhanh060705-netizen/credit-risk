"""Finalize user-terminated NB18 from completed predictions only; never train."""
import csv
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
from nb17_hybrid_experiment import metrics, passes, RULES
STAGE=ROOT/'data/processed/nb18_crossfit_runs/20261006_crossfit_5fold'
OUT=ROOT/'artifacts'
SEEDS=(42,43)
KEYS=('roc_auc','ap','brier','log_loss')
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def write(p,v):
 t=p.with_suffix('.tmp'); t.write_text(json.dumps(v,indent=2)+'\n',encoding='utf-8'); t.replace(p)
def digest(p):
 with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 protocol=read(STAGE/'protocol.json'); stop=read(STAGE/'seed_44/termination_state.json')
 assert protocol['rules']==RULES and protocol['seeds']==[42,43,44]
 assert stop['excluded_from_metrics'] and stop['last_completed_epoch']==16
 assert digest(ROOT/stop['checkpoint'])==stop['checkpoint_sha256']
 assert digest(ROOT/stop['snapshot'])==stop['checkpoint_sha256']
 y=np.load(STAGE/'cache/validation_y.npy'); counts=np.load(STAGE/'cache/validation_counts.npy')
 a=np.load(STAGE/'cache/baseline_validation.npy')
 masks={'OVERALL':np.ones(len(y),dtype=bool),'NO_HISTORY':counts==0,'1-2':(counts>=1)&(counts<=2),'3-4':(counts>=3)&(counts<=4),'5-7':(counts>=5)&(counts<=7),'8+':counts>=8}
 old=read(OUT/'nb17_validation_metrics.json'); rows=[]; decisions=[]
 for seed in SEEDS:
  d=STAGE/f'seed_{seed}'
  assert all((d/f'fold_{fold}.json').exists() for fold in range(5)) and (d/'head.json').exists()
  score=np.load(d/'validation_predictions.npy'); current={}
  for segment,mask in masks.items():
   for model,pred in [('A',a),('NB18_Hybrid',score)]:
    value=metrics(y[mask],pred[mask]); current[model,segment]=value
    rows.append(dict(seed=seed,model=model,split='validation',segment=segment,n_cases=int(mask.sum()),**value))
   ref=next(r for r in old['rows'] if r['seed']==seed and r['segment']==segment and r['model']=='Hybrid')
   rows.append(dict(seed=seed,model='NB17_Hybrid',split='validation',segment=segment,n_cases=int(mask.sum()),**{k:ref[k] for k in KEYS}))
  av,h,av8,h8=[current[x] for x in [('A','OVERALL'),('NB18_Hybrid','OVERALL'),('A','8+'),('NB18_Hybrid','8+')]]
  decisions.append(dict(seed=seed,accepted=passes(av,h,av8,h8),overall_auc_gain=h['roc_auc']-av['roc_auc'],overall_ap_gain=h['ap']-av['ap'],brier_delta=h['brier']-av['brier'],log_loss_delta=h['log_loss']-av['log_loss'],depth8_auc_gain=h8['roc_auc']-av8['roc_auc'],depth8_ap_gain=h8['ap']-av8['ap']))
 assert all(not d['accepted'] for d in decisions)
 assert decisions==read(STAGE/'progress.json')['decisions']
 means=[dict(model=model,segment=segment,n_seeds=2,seeds=list(SEEDS),**{k:float(np.mean([r[k] for r in rows if r['model']==model and r['segment']==segment])) for k in KEYS}) for segment in masks for model in ('A','NB17_Hybrid','NB18_Hybrid')]
 spread={model:dict(auc_population_sd=float(np.std([r['roc_auc'] for r in rows if r['model']==model and r['segment']=='OVERALL'])),auc_range=float(np.ptp([r['roc_auc'] for r in rows if r['model']==model and r['segment']=='OVERALL']))) for model in ('NB17_Hybrid','NB18_Hybrid')}
 overall={m['model']:m for m in means if m['segment']=='OVERALL'}
 assert overall['NB18_Hybrid']['roc_auc']<=overall['NB17_Hybrid']['roc_auc'] and spread['NB18_Hybrid']['auc_population_sd']>=spread['NB17_Hybrid']['auc_population_sd']
 result=dict(decision='CROSSFIT_DOES_NOT_RESOLVE_HYBRID_INSTABILITY',status='TERMINATED_COMPUTATIONAL_FUTILITY',reporting_scope='Diagnostic only; incomplete three-seed experiment',planned_seeds=[42,43,44],completed_seeds=list(SEEDS),excluded_seeds=[44],acceptance_rule=RULES,acceptance_requires_all_planned_seeds=True,acceptance_possible=False,rows=rows,mean_metrics=means,seed_decisions=decisions,spread=spread,termination=stop,test_evaluated=False,candidate_locked=False,retrained=False,protocol_sha256=digest(STAGE/'protocol.json'),interpretation_limitation='Independent encoder coordinates are not guaranteed aligned; TRAIN utilization is not the sole possible explanation.')
 assert len(rows)==36 and {r['seed'] for r in rows}==set(SEEDS)
 write(OUT/'nb18_validation_metrics.json',result); write(STAGE/'result.json',result)
 with (OUT/'nb18_validation_metrics.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
 manifest=read(OUT/'nb18_fold_manifest.json')
 manifest.update(status=result['status'],completed_seeds=list(SEEDS),excluded_from_metrics=[44],completed_encoder_fits=13,partial_encoder_fits=1,unstarted_encoder_fits=4,test_evaluated=False)
 manifest['seeds'].setdefault('44',dict(fold_assignment=str((STAGE/'seed_44/folds.npy').relative_to(ROOT)),assignment_sha256=digest(STAGE/'seed_44/folds.npy'),folds=[])).update(status=result['status'],excluded_from_metrics=True,termination=stop,completed_full_train_encoder=True,incomplete_oof=True)
 write(OUT/'nb18_fold_manifest.json',manifest)
 lines=['# NB18 diagnostic finalization','','**'+result['decision']+'**','','Seed 44 was terminated for computational futility: the predefined acceptance rule required all three seeds (42, 43, 44) to pass, which had already become impossible after seeds 42 and 43 failed. This is an incomplete three-seed experiment; all reported metrics, means and spreads use completed seeds 42 and 43 only, including the matching NB17 comparison. No seed-44 result is included.','','Thresholds, architecture and training protocol are unchanged. No TEST, retraining or candidate lock. All completed fold artifacts are retained. Seed 44 retains its first-fold checkpoint through epoch 16 (model, optimizer, NumPy and Torch RNG), an identical termination snapshot, fold assignments, partial OOF file and completed full-TRAIN encoder/validation embeddings. Any in-flight epoch was discarded. The partial OOF file and seed-44 validation embeddings must not be consumed for reporting.','','| Seed | AUC gain vs A | AP gain | Brier delta | Log-loss delta | 8+ AUC gain | Pass |','|---|---:|---:|---:|---:|---:|---|']
 lines += [f"| {d['seed']} | {d['overall_auc_gain']:.6f} | {d['overall_ap_gain']:.6f} | {d['brier_delta']:.6f} | {d['log_loss_delta']:.6f} | {d['depth8_auc_gain']:.6f} | {d['accepted']} |" for d in decisions]
 lines += ['','## Two-seed diagnostic arithmetic means (not an ensemble)','','| Segment | Model | AUC | AP | Brier | Log loss |','|---|---|---:|---:|---:|---:|']
 lines += [f"| {m['segment']} | {m['model']} | {m['roc_auc']:.6f} | {m['ap']:.6f} | {m['brier']:.6f} | {m['log_loss']:.6f} |" for m in means]
 lines += ['']+[f"{model}: two-seed AUC population SD={v['auc_population_sd']:.6f}; range={v['auc_range']:.6f}." for model,v in spread.items()]
 lines += ['',result['interpretation_limitation'],'','Prior relevant unit checks: 55 passed. Persisted artifact checks are recorded separately in the stage verification.json.','']
 (OUT/'nb18_summary.md').write_text('\n'.join(lines),encoding='utf-8')
 print(json.dumps(dict(decision=result['decision'],overall=overall,spread=spread),indent=2))
if __name__=='__main__': main()
