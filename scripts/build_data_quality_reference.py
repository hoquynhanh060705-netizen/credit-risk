"""One-time empirical reference from frozen TRAIN covariates, not replay weeks."""
from pathlib import Path
from credit_risk.common.storage import external_path, get_champion_artifact, get_champion_v2_split
import json
import numpy as np
import duckdb

from credit_risk.artifacts import sha256
from credit_risk.contracts import qi
from credit_risk.replay.pipeline import load_config,read_json,write_json
from credit_risk.monitoring.data_quality import profile,identity,ROOT


def main():
    destination=external_path('data/processed/monitoring/data_quality/reference_train_v1.json')
    if destination.exists(): raise FileExistsError('Reference immutable; create a new version explicitly')
    config=load_config(ROOT/'configs/replay_champion.json')
    champion=read_json(get_champion_artifact('verification'))
    pre=read_json(get_champion_artifact('preprocessing'))
    train=get_champion_v2_split('train')
    assert sha256(train) in {h for p,h in champion['protected_sha256'].items() if p.replace(chr(92), '/').endswith('/20261005T182032_dbf4896212/train.parquet')}
    raw_columns={'raw_static':['case_id','maininc_215A','credamount_770A'],
        'raw_credit_bureau_a':['case_id','num_group1','totaldebtoverduevalue_178A'],
        'raw_credit_bureau_b':['case_id','num_group1','amount_1115A'],
        'raw_previous_application':['case_id','num_group1','credamount_590A'],
        'raw_person':['case_id','num_group1','mainoccupationinc_384A']}
    samples={}
    with duckdb.connect() as con:
        con.execute('SET threads=2');con.execute("SET memory_limit='1GB'")
        con.read_parquet(str(train)).project(', '.join(map(qi,['case_id','WEEK_NUM','date_decision',*pre['predictors']]))).create_view('training')
        features=[r[0] for r in con.execute("SELECT feature FROM read_parquet(?) ORDER BY gain DESC LIMIT 10",[str(external_path('data/processed/model_runs/20261005T185700_73caf4be66/feature_importance.parquet'))]).fetchall()]
        features=list(dict.fromkeys([*features,*pre['categorical_features'],'cba_record_count','cbb_record_count','prev_application_count','person_record_count']))
        columns={'base':['case_id','WEEK_NUM','date_decision'],'features':features,**raw_columns}
        weeks=[r[0] for r in con.execute('SELECT DISTINCT WEEK_NUM FROM training ORDER BY WEEK_NUM').fetchall()]
        for source in ['base','features',*raw_columns]:
            if source.startswith('raw_'):
                name=source[4:]; paths=[str(Path(config['raw_root'])/f) for f in config['sources'][name]['files']]
                con.read_parquet(paths).create_view('archive',replace=True)
                projection=', '.join('s.'+qi(n) for n in columns[source])
                con.execute('CREATE OR REPLACE TEMP TABLE reference_source AS SELECT '+projection+',t.WEEK_NUM FROM archive s JOIN training t USING(case_id)')
            for week in weeks:
                con.execute(f'CREATE OR REPLACE TEMP VIEW base AS SELECT case_id,WEEK_NUM,date_decision FROM training WHERE WEEK_NUM={week}')
                if source=='base':rel='base'
                elif source=='features':
                    con.execute(f'CREATE OR REPLACE TEMP VIEW reference_batch AS SELECT * EXCLUDE(WEEK_NUM) FROM training WHERE WEEK_NUM={week}');rel='reference_batch'
                else:
                    con.execute(f'CREATE OR REPLACE TEMP VIEW reference_batch AS SELECT * EXCLUDE(WEEK_NUM) FROM reference_source WHERE WEEK_NUM={week}');rel='reference_batch'
                metrics=profile(con,rel,source,columns[source],base='base' if source!='base' else None,
                                week=week,vocabulary=pre['categorical_vocabulary'] if source=='features' else None)
                for m in metrics:
                    if m['metric_name'] in {'row_count','case_count','coverage_rate','missing_rate','avg_records_per_case','p95_records_per_case','unseen_category_rate'} and m['current_value'] is not None:
                        samples.setdefault(identity(m),[]).append(m['current_value'])
            print('[REFERENCE] '+source+' 53 TRAIN weeks profiled',flush=True)
    reference={'version':'train_weekly_v1','period':'2019-01-01 through 2019-12-31','weeks':weeks,
        'train_sha256':sha256(train),'metrics':{},'policy':'WARNING outside historical observed weekly min/max; CRITICAL deterministic contracts only'}
    for key,values in samples.items():
        reference['metrics'][key]={'median':float(np.median(values)),'lower':float(min(values)),'upper':float(max(values)),
                                  'p05':float(np.quantile(values,.05)),'p95':float(np.quantile(values,.95)),'sample_weeks':len(values)}
    # Processed counts and final output counts inherit reference population volume.
    for name in config['sources']:
        for metric_name in ['row_count','case_count']:
            reference['metrics']['processed_'+name+'|'+metric_name+'|']=reference['metrics']['raw_'+name+'|'+metric_name+'|']
    reference['metrics']['predictions|row_count|']=reference['metrics']['base|row_count|']
    reference['metrics']['predictions|case_count|']=reference['metrics']['base|case_count|']
    write_json(destination,reference)
    write_json(ROOT/'configs/data_quality.json',{'version':1,'reference_path':str(destination),
        'output_root':str(external_path('data/processed/monitoring/data_quality/reports')),
        'replay_root':config['output_root'],'strict_schema':True,'columns':columns,
        'vocabulary':pre['categorical_vocabulary'],'warning_bounds':'observed TRAIN min/max',
        'critical_policy':'deterministic_contract_violations','threshold_overrides':{},'reference_sha256':sha256(destination)})


if __name__=='__main__':main()
