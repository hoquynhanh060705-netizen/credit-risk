"""NB15: matched Previous field scope, VALIDATION selection, lock then TEST.

All experiments remain TEMPORAL_CONDITIONAL. No baseline fitting or history
date filtering. TEST is a separate, single-use evaluator after persisted lock.
"""
import argparse
from dataclasses import asdict,dataclass
from datetime import datetime,timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import time
import uuid

import duckdb
import numpy as np
import pandas as pd
import torch
from torch import nn

from credit_risk.artifacts import sha256,write_json
from credit_risk.baseline import choose_threshold,probability_metrics
from credit_risk.evaluation.segment_analysis import SegmentConfig,fit_depth_bins,segment_metrics
from credit_risk.experiments.previous_set_data import (
    FIELDS,AGGREGATES,read_json,verify_mapping,initialize_inputs,prepare_split,
    fit_preprocessing,load_arrays,validate_control_values,
)
from credit_risk.experiments.previous_set_model import (
    seed_everything,make_model,parameter_count,batch_logits,predict,
)
from credit_risk.quality.keys import check_keys,check_population
from credit_risk.quality.results import require


@dataclass(frozen=True)
class ExperimentConfig:
    widths: tuple[int,...]=(32,64)
    dropouts: tuple[float,...]=(0.0,0.1)
    seeds: tuple[int,...]=(42,43,44)
    batch_size: int=512
    max_epochs: int=20
    patience: int=3
    learning_rate: float=0.001
    weight_decay: float=0.0001
    threads: int=2
    device: str='cpu'
    cpu_flush_denormal: bool=True
    min_auc_gain: float=0.005
    min_relative_ap_gain: float=0.05
    max_relative_loss_increase: float=0.05
    ap_tie_tolerance: float=0.002
    min_cases: int=1000
    min_positives: int=50
    min_negatives: int=50

    def __post_init__(self):
        if not self.widths or any(w<1 for w in self.widths):
            raise ValueError('Positive widths required')
        if not self.dropouts or any(not 0<=d<1 for d in self.dropouts):
            raise ValueError('Invalid dropout')
        if not self.seeds or len(set(self.seeds))!=len(self.seeds):
            raise ValueError('Distinct seeds required')
        if min(self.batch_size,self.max_epochs,self.patience,self.threads)<1:
            raise ValueError('Training counts must be positive')
        if self.device not in ('cpu','cuda','auto'):
            raise ValueError('CPU, CUDA or auto device required')


def input_snapshot(root,include_test=False):
    """Protect existing artifacts; avoid opening TEST files before lock.

    Historical TEST has been inspected in earlier phases; this experiment does
    not use those results to choose fields, preprocessing or candidates.
    """
    files=[]
    excluded=('previous_set_runs','previous_application_set_experiment','__pycache__')
    for directory in ('data','notebooks','docs','reports','src'):
        for p in (root/directory).rglob('*'):
            if not p.is_file() or any(part in excluded for part in p.parts) or p.suffix=='.pyc':
                continue
            if 'experiments' in p.parts or p.name.startswith('15_'):
                continue
            if not include_test and (p.name in ('test.parquet','predictions_test.parquet') or p.name.endswith('_test.parquet')):
                continue
            files.append(p)
    files.append(root/'pyproject.toml')
    return {p.relative_to(root).as_posix():sha256(p) for p in sorted(set(files))}


def _metrics(data,scores):
    return probability_metrics(data['y'],scores)


def train_candidate(kind,configuration,seed,train,validation,preprocessing,config,path):
    seed_everything(seed,config.threads,config.cpu_flush_denormal)
    device='cuda' if config.device!='cpu' and torch.cuda.is_available() else 'cpu'
    model=make_model(kind,configuration,preprocessing).to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=config.learning_rate,weight_decay=config.weight_decay)
    loss_fn=nn.BCEWithLogitsLoss()
    rng=np.random.default_rng(seed)
    best_ap=-1.0; best_state=None; best_epoch=0; stale=0; history=[]
    for epoch in range(1,config.max_epochs+1):
        started=time.monotonic(); model.train()
        indices=rng.permutation(len(train['y']))
        total_loss=0.0
        for start in range(0,len(indices),config.batch_size):
            batch=indices[start:start+config.batch_size]
            optimizer.zero_grad(set_to_none=True)
            logits=batch_logits(model,kind,train,batch,device)
            target=torch.from_numpy(train['y'][batch]).to(device)
            loss=loss_fn(logits,target)
            loss.backward(); optimizer.step()
            total_loss+=float(loss.detach().cpu())*len(batch)
        scores=predict(model,kind,validation,config.batch_size,device)
        metrics=_metrics(validation,scores)
        ap=metrics['PR_AUC']
        if ap is None:
            raise ValueError('VALIDATION must contain both outcomes')
        item=dict(kind=kind,width=configuration['width'],dropout=configuration['dropout'],seed=seed,epoch=epoch,
            train_loss=total_loss/len(indices),validation_ap=ap,validation_auc=metrics['ROC_AUC'],
            seconds=time.monotonic()-started)
        history.append(item)
        print(f"{kind} width={configuration['width']} dropout={configuration['dropout']} seed={seed} "
              f"epoch={epoch} VAL AUC={metrics['ROC_AUC']:.6f} AP={ap:.6f} "
              f"({item['seconds']:.1f}s)",flush=True)
        if ap>best_ap+1e-5:
            best_ap=ap; best_epoch=epoch; stale=0
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:
            stale+=1
        if stale>=config.patience:
            break
    model.load_state_dict(best_state)
    torch.save(best_state,path)
    scores=predict(model,kind,validation,config.batch_size,device)
    return dict(kind=kind,configuration=configuration,seed=seed,best_epoch=best_epoch,
        parameters=parameter_count(model),checkpoint=path.name,checkpoint_sha256=sha256(path),
        metrics=_metrics(validation,scores),device=device),scores,history


def select_candidate(candidates,config):
    best_ap=max(r['metrics']['PR_AUC'] for r in candidates)
    shortlist=[r for r in candidates if r['metrics']['PR_AUC']>=best_ap-config.ap_tie_tolerance]
    best_auc=max(r['metrics']['ROC_AUC'] for r in shortlist)
    shortlist=[r for r in shortlist if r['metrics']['ROC_AUC']>=best_auc-0.002]
    return min(shortlist,key=lambda r:(r['parameters'],r['configuration']['dropout']))


def depth_labels(counts,bins):
    labels=np.full(len(counts),'NO_HISTORY',dtype=object)
    for interval in bins['bins']:
        mask=counts>=interval['lower_inclusive']
        if interval['upper_inclusive'] is not None:
            mask&=counts<=interval['upper_inclusive']
        labels[mask]=interval['label']
    return labels


def comparison_rows(meta,scores,split,labels,config,seed=None):
    rows=[]
    reliability=SegmentConfig(min_cases=config.min_cases,min_positives=config.min_positives,min_negatives=config.min_negatives)
    for group in ['OVERALL',*dict.fromkeys(labels)]:
        mask=np.ones(len(meta),dtype=bool) if group=='OVERALL' else labels==group
        for model,score in scores.items():
            metrics=segment_metrics(meta.target.to_numpy()[mask],score[mask],reliability)
            rows.append(dict(split=split,segment=group,model=model,seed=seed,**metrics))
    return rows


def gain_decision(b,c,config):
    if b['status']!='RELIABLE' or c['status']!='RELIABLE':
        return dict(status='INSUFFICIENT_SAMPLE',pass_criteria=False)
    auc=b['roc_auc']-c['roc_auc']
    ap=b['average_precision']/c['average_precision']-1 if c['average_precision'] else None
    brier=b['brier_score']/c['brier_score']-1 if c['brier_score'] else None
    loss=b['log_loss']/c['log_loss']-1 if c['log_loss'] else None
    passed=(auc>=config.min_auc_gain and ap is not None and ap>=config.min_relative_ap_gain
            and brier is not None and brier<=config.max_relative_loss_increase
            and loss is not None and loss<=config.max_relative_loss_increase)
    return dict(status='PASS' if passed else 'NOT_MET',pass_criteria=bool(passed),delta_auc=auc,
        relative_ap_gain=ap,relative_brier_change=brier,relative_log_loss_change=loss)


def acceptance(rows,config):
    """Use VALIDATION only; >=2/3 seed stability required for hybrid evidence."""
    decisions=[]
    groups=['OVERALL','8+']
    for seed in config.seeds:
        for group in groups:
            chosen={r['model']:r for r in rows if r['seed']==seed and r['segment']==group}
            if not {'A','B','C'}<=chosen.keys():
                decisions.append(dict(seed=seed,segment=group,status='INSUFFICIENT_SAMPLE',pass_criteria=False))
                continue
            decisions.append(dict(seed=seed,segment=group,**gain_decision(chosen['B'],chosen['C'],config)))
    required=2 if len(config.seeds)==3 else max(1,int(np.ceil(2*len(config.seeds)/3)))
    stable={g:sum(r['pass_criteria'] for r in decisions if r['segment']==g)>=required for g in groups}
    primary=config.seeds[0]
    primary_rows={r['model']:r for r in rows if r['seed']==primary and r['segment']=='OVERALL'}
    competitiveness=gain_decision(primary_rows['B'],primary_rows['A'],config)
    primary_pass={g:any(r['pass_criteria'] for r in decisions if r['seed']==primary and r['segment']==g) for g in groups}
    hybrid=any(stable[g] and primary_pass[g] for g in groups)
    return dict(scope='VALIDATION_ONLY',heuristic_not_significance_test=True,seed_decisions=decisions,
        stable_overall_representation_gain=stable['OVERALL'],stable_deep_history_gain=stable['8+'],
        primary_seed=primary,standalone_vs_full_baseline=competitiveness,
        hybrid_recommendation='CONDITIONAL_FUTURE_RESEARCH' if hybrid else 'DO_NOT_PROCEED',
        test_may_not_change_this_decision=True)


def cached_baseline(con,model_dir,split,meta,baseline):
    entry=baseline['artifacts']['predictions_'+split]
    path=model_dir/entry['path']
    if sha256(path)!=entry['sha256']:
        raise ValueError('Locked baseline predictions changed')
    con.read_parquet(str(path)).filter("model='lightgbm'").project('case_id,date_decision,y_true,y_score').create_view('baseline_'+split)
    require(check_keys(con,'baseline_'+split));require(check_population(con,'cohort_'+split,'baseline_'+split))
    bad=con.execute(f'SELECT COUNT(*) FROM cohort_{split} c JOIN baseline_{split} p USING(case_id) '
        'WHERE c.date_decision IS DISTINCT FROM p.date_decision OR c.target IS DISTINCT FROM p.y_true').fetchone()[0]
    if bad:
        raise ValueError('Baseline target/date mismatch')
    scores=con.execute(f'SELECT y_score FROM baseline_{split} ORDER BY case_id').fetchnumpy()['y_score']
    metrics=probability_metrics(meta.target.to_numpy(),scores)
    expected=con.execute('SELECT * FROM read_parquet(?) WHERE model=? AND split=?',
        [str(model_dir/'metrics_summary.parquet'),'lightgbm',split]).df()
    if len(expected)!=1:
        raise ValueError('Missing baseline metric row')
    for key,value in metrics.items():
        if abs(float(expected.iloc[0][key])-value)>1e-12:
            raise ValueError('Baseline metric reproduction failed: '+key)
    return scores


def save_predictions(con,path,meta,scores,threshold):
    frame=meta[['case_id','date_decision','target']].copy()
    frame['score']=scores;frame['prediction']=(scores>=threshold).astype(np.int8)
    con.register('prediction_export',frame)
    con.execute('COPY prediction_export TO ? (FORMAT PARQUET, COMPRESSION ZSTD)',[str(path)])
    con.read_parquet(str(path)).create_view('prediction_readback',replace=True)
    require(check_keys(con,'prediction_readback'));require(check_population(con,'prediction_export','prediction_readback'))
    diff=con.execute('SELECT COUNT(*) FROM prediction_export e JOIN prediction_readback r USING(case_id) '
        'WHERE e.date_decision IS DISTINCT FROM r.date_decision OR e.target IS DISTINCT FROM r.target '
        'OR e.score IS DISTINCT FROM r.score OR e.prediction IS DISTINCT FROM r.prediction').fetchone()[0]
    if diff:
        raise ValueError('Prediction round-trip failed')


def lock_candidates(stage,selected,preprocessing,config,bins,validation_rows,decision):
    lock=dict(status='LOCKED_BEFORE_TEST',temporal_status='TEMPORAL_CONDITIONAL',field_list=list(FIELDS),
        control_features=list(AGGREGATES),same_raw_field_scope=True,
        preprocessing_config=preprocessing,preprocessing_sha256=sha256(stage/'preprocessing.json'),
        architecture={k:dict(configuration=r['configuration'],parameters=r['parameters'],
            record_encoder='shared MLP' if k=='B' else None,pooling='masked mean/max' if k=='B' else 'fixed existing aggregates',
            checkpoint=r['checkpoint'],checkpoint_sha256=r['checkpoint_sha256']) for k,r in selected.items()},
        hyperparameters=asdict(config),seed_policy=dict(selection_seed=config.seeds[0],stability_seeds=list(config.seeds[1:]),
            final_seed=config.seeds[0],best_seed_selection=False,ensemble=False),
        checkpoint={k:r['checkpoint'] for k,r in selected.items()},depth_definitions=bins,
        validation_metrics=validation_rows,acceptance_decision=decision,
        threshold={k:r['threshold'] for k,r in selected.items()},threshold_selection='VALIDATION_MAX_F1_DIAGNOSTIC_ONLY',
        protocol_sha256=sha256(stage/'experiment_config.json'),
        created_at_utc=datetime.now(timezone.utc).isoformat(),test_evaluation_calls=0)
    write_json(stage/'candidate_lock.json',lock)
    return sha256(stage/'candidate_lock.json')


def verify_lock(stage,expected_hash):
    path=stage/'candidate_lock.json'
    if not path.exists() or sha256(path)!=expected_hash:
        raise ValueError('Persisted candidate lock missing or changed')
    lock=read_json(path)
    if lock['status']!='LOCKED_BEFORE_TEST':
        raise ValueError('Invalid candidate lock state')
    for entry in lock['architecture'].values():
        if sha256(stage/entry['checkpoint'])!=entry['checkpoint_sha256']:
            raise ValueError('Locked checkpoint changed')
    if sha256(stage/'preprocessing.json')!=lock['preprocessing_sha256']:
        raise ValueError('Locked preprocessing changed')
    if sha256(stage/'experiment_config.json')!=lock['protocol_sha256']:
        raise ValueError('Locked protocol changed')
    return lock


def evaluate_test_once(con,root,stage,lock_hash,model_dir,v2,baseline,run):
    """No training functions or mutable selection configuration in this API."""
    lock=verify_lock(stage,lock_hash)
    receipt=stage/'test_evaluation_receipt.json'
    # Atomic exclusive creation precedes any TEST read; failed attempts are consumed.
    with receipt.open('x',encoding='utf-8') as stream:
        json.dump(dict(status='STARTED',lock_sha256=lock_hash,evaluation_calls=1,
                       started_at_utc=datetime.now(timezone.utc).isoformat()),stream)
    config=ExperimentConfig(**{**lock['hyperparameters'],
        'widths':tuple(lock['hyperparameters']['widths']),'dropouts':tuple(lock['hyperparameters']['dropouts']),
        'seeds':tuple(lock['hyperparameters']['seeds'])})
    test_path=v2/'test.parquet'
    key=next(k for k in baseline['source_sha256'] if k.replace('\\','/').endswith('/test.parquet'))
    if sha256(test_path)!=baseline['source_sha256'][key]:
        raise ValueError('Locked TEST input changed')
    meta=prepare_split(con,test_path,'test',run)
    control_check=validate_control_values(con,'test')
    data=load_arrays(con,'test',meta,lock['preprocessing_config'])
    scores={'A':cached_baseline(con,model_dir,'test',meta,baseline)}
    for kind in ('B','C'):
        seed_everything(lock['seed_policy']['final_seed'],config.threads,config.cpu_flush_denormal)
        model=make_model(kind,lock['architecture'][kind]['configuration'],lock['preprocessing_config'])
        model.load_state_dict(torch.load(stage/lock['checkpoint'][kind],map_location='cpu',weights_only=True))
        scores[kind]=predict(model,kind,data,config.batch_size,'cpu')
        save_predictions(con,stage/f'predictions_test_{kind}.parquet',meta,scores[kind],lock['threshold'][kind])
    rows=comparison_rows(meta,scores,'test',depth_labels(data['counts'],lock['depth_definitions']),config,
                         lock['seed_policy']['final_seed'])
    write_json(receipt,dict(status='SUCCESS',lock_sha256=lock_hash,evaluation_calls=1,
        test_cases=len(meta),completed_at_utc=datetime.now(timezone.utc).isoformat()))
    return rows,control_check


def _write_csv(path,rows):
    frame=pd.DataFrame(rows)
    text=frame.to_csv(index=False,float_format='%.17g',lineterminator='\n')
    path.write_text(text,encoding='utf-8')
    if path.read_text(encoding='utf-8')!=text:
        raise ValueError('CSV serialized read-back failed')


def _summary(validation,test,decision,mapping,selected):
    lines=['# NB15 Previous Application Set-Based Experiment','','TEMPORAL_CONDITIONAL. No PIT-safe claim. No chronological modeling or date-based record filtering.',
        'A is the unchanged multi-source LightGBM reference; B/C share exactly 11 raw fields. B–A is standalone competitiveness; B–C is representation evidence.',
        'C reuses existing 24 aggregates, verified against raw fields with exact NULL patterns and documented floating tolerance. Parameter budgets are matched within 2%.','',
        '## Primary-seed metrics','','| Split | Segment | Model | Cases | ROC-AUC | AP | Brier | Log loss | Reliability |',
        '|---|---|---|---:|---:|---:|---:|---:|---|']
    seed=decision['primary_seed']
    for r in validation+test:
        if r['seed']==seed:
            lines.append('| '+' | '.join(str(r[k]) for k in ['split','segment','model','n_cases','roc_auc','average_precision','brier_score','log_loss','status'])+' |')
    lines+=['','## Acceptance (VALIDATION only)','',json.dumps(decision,indent=2),'',
        '## Raw-to-control mapping','','| Raw field | Existing control predictor | Operation |','|---|---|---|']
    lines+=['| '+r['raw_field']+' | '+r['aggregate']+' | '+r['operation']+' |' for r in mapping]
    lines+=['','## Interpretation and limits','',
        '- Thresholds are predefined research heuristics, not significance tests. AP depends on prevalence.',
        '- History depth segments come from TRAIN counts only; 8+ is the predefined deep-history segment.',
        '- Seed stability checks do not select the best seed; primary seed is fixed before TEST.',
        '- Candidate lock, validation acceptance, preprocessing and checkpoints were persisted before the single TEST evaluation.',
        '- TEST was inspected in earlier project phases and is not a pristine untouched holdout. No TEST-driven tuning or fallback candidate.',
        '- Sparse/near-constant audit flags did not automatically exclude fields. The main field scope matches the existing aggregates.',
        '- No availability semantics are newly verified. Reject/status fields remain conditional historical attributes.',
        '- CPU fallback is supported; exact reproduction is scoped to the recorded environment.',
        '- No hybrid model is trained. Continue only if VALIDATION representation criteria justify a separate conditional research step.']
    return '\n'.join(lines)+'\n'


def run_experiment(root,*,config=ExperimentConfig(),run_id=None):
    root=Path(root).resolve()
    run_id=run_id or datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]
    if not run_id or Path(run_id).name!=run_id or run_id in ('.','..'):
        raise ValueError('Run id must be a simple directory name')
    parent=root/'data/processed/previous_set_runs'; parent.mkdir(parents=True,exist_ok=True)
    final=parent/run_id; stage=parent/('.'+run_id+'.staging')
    report=root/'reports/previous_application_set_experiment'/run_id
    if final.exists() or stage.exists() or report.exists():
        raise FileExistsError('Run already exists; no retrain or repeated TEST evaluation')
    if list(parent.rglob('test_evaluation_receipt.json')):
        raise RuntimeError('NB15 TEST already consumed; no further tuning/repeated experiment on this holdout')
    stage.mkdir()
    before=input_snapshot(root)
    con=duckdb.connect();con.execute("SET memory_limit='1GB'");con.execute(f'SET threads={config.threads}')
    con.execute('SET temp_directory='+"'"+str(stage/'spill').replace("'","''")+"'")
    try:
        print('Verify shared 11-field scope and locked baseline/V2 provenance',flush=True)
        mapping=verify_mapping(root)
        model_dir,v2,baseline,run=initialize_inputs(con,root)
        package_versions={name:importlib.metadata.version(name) for name in ('torch','numpy','pandas','duckdb','scikit-learn')}
        code_hashes={p.relative_to(root).as_posix():sha256(p) for p in (root/'src/credit_risk/experiments').glob('*.py')}
        protocol=dict(run_id=run_id,temporal_status='TEMPORAL_CONDITIONAL',config=asdict(config),
            raw_fields=list(FIELDS),control_features=list(AGGREGATES),control_scope='EXACT_SHARED_11_RAW_FIELDS_PLUS_RECORD_COUNT',
            baseline_run_id=baseline['run_id'],v2_run_id=baseline['input_v2_run_id'],
            baseline_protected=True,baseline_retrained=False,python=platform.python_version(),packages=package_versions,
            source_code_sha256=code_hashes,field_mapping=mapping,test_previously_inspected=True,
            selection='B: 4 configurations; C: 2 dropouts with final B parameter budget; AP shortlist .002 then AUC .002 then smaller model',
            seed_policy='first seed selects configuration/final checkpoint; remaining seeds assess fixed-config stability; no best-seed selection',
            records_filtered=0,dates_used=False,positional_encoding=False,target_used_for_representation_design=False)
        protocol['prior_attempts']=[dict(path=p.parent.relative_to(root).as_posix(),**read_json(p))
            for p in parent.glob('.*.staging/failure.json') if read_json(p).get('status')=='ABORTED_PRE_TEST']
        write_json(stage/'experiment_config.json',protocol)
        write_json(stage/'field_manifest.json',dict(fields=list(FIELDS),mapping=mapping,status='EXACT_SCOPE_CONFIRMED',
            excluded_from_main_input=['case_id','num_group1','dates','current balance/debt/DPD'],
            exclusions_reason='Keys are technical; dates/current snapshots deferred by semantic review, not sparse/constant flags'))
        meta_train=prepare_split(con,v2/'train.parquet','train',run)
        meta_val=prepare_split(con,v2/'validation.parquet','validation',run)
        control_checks=[validate_control_values(con,s) for s in ('train','validation')]
        preprocessing=fit_preprocessing(con)
        write_json(stage/'preprocessing.json',preprocessing)
        train=load_arrays(con,'train',meta_train,preprocessing)
        validation=load_arrays(con,'validation',meta_val,preprocessing)
        bins=fit_depth_bins(train['counts']);bins['fit_population']='TRAIN_CASES_WITH_HISTORY'
        if not any(b['label']=='8+' for b in bins['bins']):
            # This check prevents changing the deep-group hypothesis on this project.
            print('Fixture/nonproduction bins: 8+ may be absent; deep acceptance will be INSUFFICIENT_SAMPLE',flush=True)
        write_json(stage/'depth_definitions.json',bins)
        baseline_scores=cached_baseline(con,model_dir,'validation',meta_val,baseline)
        candidates=[];history=[];cached_scores={}
        seed=config.seeds[0]
        for width in config.widths:
            for dropout in config.dropouts:
                configuration=dict(width=width,dropout=dropout)
                name=f'B_w{width}_d{dropout}_s{seed}.pt'
                result,scores,epochs=train_candidate('B',configuration,seed,train,validation,preprocessing,config,stage/name)
                candidates.append(result);cached_scores[name]=scores;history.extend(epochs)
        b=select_candidate(candidates,config)
        controls=[]
        for dropout in config.dropouts:
            configuration=dict(width=b['configuration']['width'],dropout=dropout)
            name=f"C_w{configuration['width']}_d{dropout}_s{seed}.pt"
            result,scores,epochs=train_candidate('C',configuration,seed,train,validation,preprocessing,config,stage/name)
            controls.append(result);cached_scores[name]=scores;history.extend(epochs)
        c=select_candidate(controls,config)
        selected={'B':b,'C':c}
        validation_rows=[]
        labels=depth_labels(validation['counts'],bins)
        for current_seed in config.seeds:
            scores={'A':baseline_scores}
            for kind in ('B','C'):
                primary=selected[kind]
                if current_seed==seed:
                    result=primary;score=cached_scores[primary['checkpoint']]
                else:
                    name=f"{kind}_selected_s{current_seed}.pt"
                    result,score,epochs=train_candidate(kind,primary['configuration'],current_seed,
                        train,validation,preprocessing,config,stage/name)
                    history.extend(epochs)
                    candidates.append(result) if kind=='B' else controls.append(result)
                scores[kind]=score
                threshold=choose_threshold(validation['y'],score)
                if current_seed==seed:
                    primary['threshold']=threshold
                save_predictions(con,stage/f'predictions_validation_{kind}_s{current_seed}.parquet',meta_val,score,threshold)
            validation_rows.extend(comparison_rows(meta_val,scores,'validation',labels,config,current_seed))
        decision=acceptance(validation_rows,config)
        write_json(stage/'validation_acceptance.json',decision)
        _write_csv(stage/'training_history.csv',history)
        for kind,name in [('B','model.pt'),('C','control_model.pt')]:
            primary=selected[kind]
            (stage/name).write_bytes((stage/primary['checkpoint']).read_bytes())
            primary['checkpoint']=name
            primary['checkpoint_sha256']=sha256(stage/name)
        write_json(stage/'candidate_results.json',dict(B=candidates,C=controls))
        if any(sha256(root/path)!=expected for path,expected in code_hashes.items()):
            raise ValueError('Experiment source changed during tuning; refuse TEST access')
        lock_hash=lock_candidates(stage,selected,preprocessing,config,bins,validation_rows,decision)
        print('CANDIDATE LOCK persisted; VALIDATION hybrid decision: '+decision['hybrid_recommendation'],flush=True)
        # Free TRAIN/VALIDATION tensors before any TEST loading.
        del train,validation,cached_scores
        import gc
        gc.collect()
        test_rows,check=evaluate_test_once(con,root,stage,lock_hash,model_dir,v2,baseline,run)
        control_checks.append(check)
        if input_snapshot(root)!=before:
            raise ValueError('Protected input changed; refuse publication')
        # TEST files are now allowed to be hashed and recorded for final integrity.
        after=input_snapshot(root,include_test=True)
        if sha256(stage/'candidate_lock.json')!=lock_hash:
            raise ValueError('Candidate lock modified after TEST')
        report_stage=stage/'reports';report_stage.mkdir()
        _write_csv(report_stage/'validation_comparison.csv',[r for r in validation_rows if r['segment']=='OVERALL'])
        _write_csv(report_stage/'validation_depth_comparison.csv',[r for r in validation_rows if r['segment']!='OVERALL'])
        _write_csv(report_stage/'seed_stability.csv',decision['seed_decisions'])
        _write_csv(report_stage/'test_comparison.csv',[r for r in test_rows if r['segment']=='OVERALL'])
        _write_csv(report_stage/'test_depth_comparison.csv',[r for r in test_rows if r['segment']!='OVERALL'])
        (report_stage/'summary.md').write_text(_summary(validation_rows,test_rows,decision,mapping,selected),encoding='utf-8')
        artifacts={p.relative_to(stage).as_posix():sha256(p) for p in stage.rglob('*') if p.is_file() and 'spill' not in p.parts}
        manifest=dict(status='SUCCESS',run_id=run_id,temporal_status='TEMPORAL_CONDITIONAL',packages=package_versions,
            source_code_sha256=code_hashes,baseline_run_id=baseline['run_id'],v2_run_id=baseline['input_v2_run_id'],
            baseline_training_calls=0,test_evaluation_calls=1,records_filtered=0,lock_sha256=lock_hash,
            acceptance_decision=decision,control_checks=control_checks,
            parameter_budget={k:r['parameters'] for k,r in selected.items()},protected_input_sha256=after,
            non_test_protected_files_unchanged=len(before),artifacts=artifacts,
            completed_at_utc=datetime.now(timezone.utc).isoformat())
        write_json(stage/'run_manifest.json',manifest)
        con.close();con=None
        # A single rename publishes validated data; reports copied from the same
        # validated bundle, with no baseline paths reused or overwritten.
        stage.replace(final)
        report.parent.mkdir(parents=True,exist_ok=True)
        (final/'reports').replace(report)
        manifest['report_directory']=report.relative_to(root).as_posix()
        manifest['artifacts']={k.replace('reports/',report.relative_to(root).as_posix()+'/') if k.startswith('reports/') else k:v
                               for k,v in manifest['artifacts'].items()}
        write_json(final/'run_manifest.json',manifest)
        print('SUCCESS: '+str(final),flush=True)
        return final,manifest
    except Exception as exc:
        write_json(stage/'failure.json',dict(status='FAILED',reason=str(exc),test_receipt_exists=(stage/'test_evaluation_receipt.json').exists()))
        raise
    finally:
        if con is not None:
            con.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',default='.')
    parser.add_argument('--run-id')
    args=parser.parse_args()
    run_experiment(args.root,run_id=args.run_id)


if __name__=='__main__':
    main()
