"""Build immutable TRAIN-only drift distributions and 53-week backtest once."""
import json
from pathlib import Path
from credit_risk.common.storage import external_path, get_champion_artifact, get_champion_v2_split
import csv
import hashlib
import numpy as np
import duckdb

from credit_risk.artifacts import sha256
from credit_risk.contracts import qi,METADATA
from credit_risk.replay.pipeline import read_json,write_json,load_config,score,now
from credit_risk.monitoring.drift_metrics import fit,codes,counts,psi,severity,statistics

ROOT=Path(__file__).resolve().parents[1]


def column(con,name):
    v=con.execute(f'SELECT {qi(name)} FROM features ORDER BY case_id').fetchnumpy()[name]
    if np.ma.isMaskedArray(v):
        if v.dtype.kind in 'biuf': return v.astype(float).filled(np.nan)
        result=np.asarray(v.data,dtype=object).copy();result[np.ma.getmaskarray(v)]=None
        return result
    return v


def main():
    config=read_json(ROOT/'configs/drift.json');replay=load_config(ROOT/'configs/replay_champion.json')
    destination=external_path('data/processed/monitoring/drift')/config['reference_id']
    if destination.exists(): raise FileExistsError('Reference exists; use a new reference_id explicitly')
    staging=destination.with_name('.'+destination.name+'_building')
    if staging.exists(): raise FileExistsError('Prior reference staging exists; inspect before retry')
    pre=read_json(get_champion_artifact('preprocessing'));champion=read_json(get_champion_artifact('verification'))
    train=get_champion_v2_split('train')
    assert sha256(train) in {h for p,h in champion['protected_sha256'].items() if p.replace(chr(92), '/').endswith('/20261005T182032_dbf4896212/train.parquet')}
    assert not set(pre['predictors'])&METADATA and len(pre['predictors'])==108
    with (external_path('data/processed/master_feature_audit/master_feature_manifest.csv')).open(encoding='utf-8-sig') as f:
        sources={r['feature_name']:r['source_name'] for r in csv.DictReader(f)}
    references={};week_results={w:{'week_num':w,'features':[]} for w in range(53)}
    with duckdb.connect() as con:
        con.execute('SET threads=2');con.execute("SET memory_limit='1GB'")
        con.read_parquet(str(train)).project(', '.join(map(qi,['case_id','WEEK_NUM','date_decision',*pre['predictors']]))).create_view('features')
        weeks=column(con,'WEEK_NUM').astype(int);ids=column(con,'case_id')
        masks={w:weeks==w for w in sorted(np.unique(weeks))}
        types=dict((n,t) for n,t,*_ in con.execute('DESCRIBE features').fetchall())
        for i,name in enumerate(pre['predictors']):
            values=column(con,name);kind='categorical' if name in pre['categorical_features'] else 'numeric'
            spec=fit(values,kind,config);spec.update(source=sources[name],dtype=types[name])
            if kind=='numeric':
                numeric=values.astype(float);finite=numeric[~np.isnan(numeric)]
                spec['median_observed']=float(np.median(finite)) if len(finite) else None
            references[name]=spec
            if spec['strategy']!='NOT_MONITORED':
                bucket_codes=codes(values,spec)
                for w,mask in masks.items():
                    current=np.bincount(bucket_codes[mask],minlength=len(spec['labels'])).tolist()
                    value,_=psi(spec['counts'],current,config['epsilon'])
                    week_results[w]['features'].append({'feature':name,'source':spec['source'],'value':value,'severity':severity(value,config)})
            if i%20==0: print(f'[DRIFT REFERENCE] features={i+1}/108',flush=True)
        print('[SCORE REFERENCE] existing champion inference on TRAIN, no labels',flush=True)
        scores=score(con,replay)
        score_config={**config,'exclude_missingness_above':1.0,'sparse_missingness_only_at':1.0,'near_constant_share':1.01,'minimum_observed':1}
        score_spec=fit(scores,'numeric',score_config);score_spec['statistics']=statistics(scores)
        for w,mask in masks.items():
            value,_=psi(score_spec['counts'],counts(scores[mask],score_spec),config['epsilon'])
            fs=week_results[w]['features']
            week_results[w].update(case_count=int(mask.sum()),warning_features=sum(f['severity']=='WARNING' for f in fs),
                critical_features=sum(f['severity']=='CRITICAL' for f in fs),score_psi=value,score_severity=severity(value,config),
                top_drifting_features=sorted(fs,key=lambda f:f['value'],reverse=True)[:5])
        staging.mkdir(parents=True)
        import pandas as pd
        frame=pd.DataFrame({'case_id':ids,'week_num':weeks,'risk_score':scores})
        con.register('score_reference_population',frame)
        con.execute('COPY score_reference_population TO ? (FORMAT PARQUET, COMPRESSION ZSTD)',[str(staging/'train_scores.parquet')])
    backtest={'thresholds':{'warning':config['psi_warning'],'critical':config['psi_critical']},
        'weeks':list(week_results.values()),'warning_week_count':sum(w['warning_features']>0 for w in week_results.values()),
        'critical_week_count':sum(w['critical_features']>0 for w in week_results.values()),
        'score_warning_week_count':sum(w['score_severity']=='WARNING' for w in week_results.values()),
        'score_critical_week_count':sum(w['score_severity']=='CRITICAL' for w in week_results.values()),
        'note':'TRAIN weeks versus full TRAIN, includes natural temporal variation and in-reference observations; not a false-positive estimate'}
    write_json(staging/'reference_config.json',config)
    write_json(staging/'feature_reference.json',references);write_json(staging/'score_reference.json',score_spec)
    write_json(staging/'backtest.json',backtest)
    metadata={'reference_id':config['reference_id'],'model_version':replay['model']['version'],
        'feature_version':sha256(ROOT/'models/champion_a/feature_list.json'),'training_period':['2019-01-01','2019-12-31'],
        'week_range':[0,52],'case_count':len(weeks),'feature_count':108,'created_at':now(),
        'config_hash':sha256(ROOT/'configs/drift.json'),'train_sha256':sha256(train),
        'champion_sha256':replay['model']['sha256'],'preprocessing_sha256':replay['model']['preprocessing_sha256'],
        'source_taxonomy_sha256':sha256(external_path('data/processed/master_feature_audit/master_feature_manifest.csv')),
        'artifacts':{p.name:sha256(p) for p in staging.iterdir() if p.is_file()}}
    write_json(staging/'metadata.json',metadata);staging.rename(destination)
    write_json(ROOT/'docs/drift_train_backtest.json',backtest)
    print(json.dumps({k:v for k,v in backtest.items() if k!='weeks'},indent=2),flush=True)
    print('[REFERENCE PUBLISHED] '+str(destination),flush=True)


if __name__=='__main__':main()
