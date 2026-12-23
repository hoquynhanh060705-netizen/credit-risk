"""Batch input/score distribution monitoring; drift never trains or judges performance."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import duckdb

from credit_risk.common.storage import external_path
from credit_risk.artifacts import sha256
from credit_risk.replay.pipeline import read_json,write_json,now,batch_lock,load_config
from credit_risk.monitoring.drift_metrics import feature_result,counts,psi,severity,statistics

ROOT=Path(__file__).resolve().parents[3]
SETTINGS=ROOT/'configs/drift.json'


def aggregate(statuses,config):
    if config['summary_rule']=='score_only': return statuses[-1] if statuses else 'OK'
    if config['summary_rule']!='max_severity': raise ValueError('Unknown drift summary rule')
    return 'CRITICAL' if 'CRITICAL' in statuses else 'WARNING' if 'WARNING' in statuses else 'OK'


def load_reference(config,replay):
    directory=external_path('data/processed/monitoring/drift')/config['reference_id']
    metadata=read_json(directory/'metadata.json')
    for name,digest in metadata['artifacts'].items():
        if not (directory/name).resolve().is_relative_to(directory.resolve()) or sha256(directory/name)!=digest:
            raise ValueError('Drift reference artifact integrity failure: '+name)
    if metadata['model_version']!=replay['model']['version'] or metadata['champion_sha256']!=sha256(replay['model']['path']) or metadata['preprocessing_sha256']!=sha256(replay['model']['preprocessing_path']):
        raise ValueError('Drift reference/champion mismatch')
    return metadata,read_json(directory/'feature_reference.json'),read_json(directory/'score_reference.json')


def trend(report_root,week,metadata,config_hash,feature_results,score_result):
    previous={}
    for path in Path(report_root).glob('week_*/*/*/summary.json'):
        s=read_json(path)
        if s['reference_id']!=metadata['reference_id'] or s['model_version']!=metadata['model_version'] or s['config_hash']!=config_hash or s['week_num']>=week: continue
        if s['week_num'] not in previous or s['created_at']>previous[s['week_num']][0]:
            previous[s['week_num']]=(s['created_at'],path.parent)
    history={w:{f['feature']:f['severity'] for f in read_json(p/'feature_drift.json')} for w,(_,p) in previous.items()}
    for w,(_,p) in previous.items(): history[w]['risk_score']=read_json(p/'score_drift.json')['severity']
    findings=[]
    for f in [*feature_results,{'feature':'risk_score','severity':score_result['severity']}]:
        name=f['feature'];alerted=f['severity']!='OK' and f.get('status')!='NOT_MONITORED'
        streak=1 if alerted else 0;cursor=week-1
        while alerted and cursor in history and history[cursor].get(name,'OK')!='OK': streak+=1;cursor-=1
        first=min([w for w in history if history[w].get(name,'OK')!='OK']+([week] if alerted else []),default=None)
        findings.append({'feature':name,'first_alert_observed_week':first,'consecutive_observed_alert_weeks':streak})
    return findings


def monitor(replay,record,force=False,report_root=None):
    if not SETTINGS.exists() or not replay.get('model'): return None
    # Keep other synthetic/feature-only replay roots backward compatible.
    champion_config=ROOT/'configs/replay_champion.json'
    if str(Path(replay['output_root']).resolve())!=str(Path(read_json(champion_config)['output_root']).resolve()): return None
    config=read_json(SETTINGS);metadata,references,score_reference=load_reference(config,replay)
    feature_thresholds={}
    if config.get('feature_threshold_policy')=='train_weekly_envelope':
        if sha256(config['threshold_artifact'])!=config['threshold_sha256']: raise ValueError('Threshold artifact checksum mismatch')
        threshold_metadata=read_json(config['threshold_artifact'])
        if threshold_metadata['reference_id']!=metadata['reference_id'] or threshold_metadata['reference_metadata_sha256']!=sha256(external_path('data/processed/monitoring/drift')/metadata['reference_id']/'metadata.json'):
            raise ValueError('Threshold/reference provenance mismatch')
        feature_thresholds=threshold_metadata['features']
    if not record.get('outputs',{}).get('predictions'): return None
    from credit_risk.monitoring.data_quality import monitor as dq_monitor
    dq=record.get('data_quality_post') or dq_monitor(replay,record)
    interpretation='LIMITED_BY_DATA_QUALITY' if dq and dq['critical_count'] else 'DISTRIBUTION_SHIFT_ONLY'
    inputs={n:record['outputs'][n] for n in ['features','predictions']}
    for name,entry in inputs.items():
        if sha256(entry['path'])!=entry['sha256']: raise ValueError('Drift input integrity failed: '+name)
    config_hash=sha256(SETTINGS)
    signature=hashlib.sha256(json.dumps({'config':config,'reference':metadata,'inputs':inputs,'dq':dq},sort_keys=True).encode()).hexdigest()[:16]
    output_root=Path(report_root) if report_root is not None else Path(config['output_root'])
    directory=output_root/record['batch_id']/record['run_id']/signature
    if (directory/'summary.json').exists() and not force:
        summary=read_json(directory/'summary.json')
        print(f'[DRIFT SKIP] week={record["week_num"]} unchanged monitoring_run_id={signature}')
        return summary
    with duckdb.connect() as con:
        con.read_parquet(inputs['features']['path']).create_view('feature_input')
        feature_columns={r[0] for r in con.execute('DESCRIBE feature_input').fetchall()}
        if 'target' in feature_columns or not set(references)<=feature_columns: raise ValueError('Label leakage/missing drift feature')
        columns=['case_id','WEEK_NUM',*references]
        from credit_risk.contracts import qi
        frame=con.execute('SELECT '+', '.join(map(qi,columns))+' FROM feature_input ORDER BY case_id').df()
        predictions=con.execute('SELECT * FROM read_parquet(?) ORDER BY case_id',[inputs['predictions']['path']]).df()
    if len(frame)==0 or not frame.case_id.is_unique or not predictions.case_id.is_unique or not np.array_equal(frame.case_id.to_numpy(),predictions.case_id.to_numpy()): raise ValueError('Invalid drift population alignment')
    if not frame.WEEK_NUM.eq(record['week_num']).all() or not predictions.week_num.eq(record['week_num']).all() or not predictions.model_version.eq(metadata['model_version']).all(): raise ValueError('Drift week/model version mismatch')
    results=[]
    for name,spec in references.items():
        values=frame[name].to_numpy(dtype=object,na_value=None) if spec['kind']=='categorical' else frame[name].to_numpy(dtype=float,na_value=np.nan)
        feature_config={**config,**feature_thresholds.get(name,{}),**config.get('feature_threshold_overrides',{}).get(name,{})}
        r=feature_result(name,spec,values,feature_config)
        r['thresholds']={'warning':feature_config['psi_warning'],'critical':feature_config['psi_critical']}
        r.update(week_num=record['week_num'],run_id=record['run_id'],reference_id=metadata['reference_id'])
        results.append(r)
    score_values=predictions.risk_score.to_numpy();current_counts=counts(score_values,score_reference)
    score_psi,parts=psi(score_reference['counts'],current_counts,config['epsilon'])
    stats=statistics(score_values)
    score_result={'metric':'PSI','value':score_psi,'severity':severity(score_psi,config),**stats,
        'reference_statistics':score_reference['statistics'],
        'statistic_delta':{k:v-score_reference['statistics'][k] for k,v in stats.items()},
        'bucket_labels':score_reference['labels'],'bin_edges':score_reference['edges'],
        'reference_counts':score_reference['counts'],'current_counts':current_counts,
        'reference_shares':(np.array(score_reference['counts'])/sum(score_reference['counts'])).tolist(),
        'current_shares':(np.array(current_counts)/sum(current_counts)).tolist(),'psi_contributions':parts,
        'week_num':record['week_num'],'reference_id':metadata['reference_id']}
    monitored=[r for r in results if r['status']=='MONITORED'];groups=[]
    for source in sorted({r['feature_group'] for r in results}):
        members=[r for r in monitored if r['feature_group']==source]
        groups.append({'week_num':record['week_num'],'feature_group':source,'monitored_features':len(members),
            'warning_features':sum(r['severity']=='WARNING' for r in members),'critical_features':sum(r['severity']=='CRITICAL' for r in members),
            'mean_drift':float(np.mean([r['value'] for r in members])) if members else None,
            'max_drift':max([r['value'] for r in members],default=None),'status':aggregate([r['severity'] for r in members],{**config,'summary_rule':'max_severity'})})
    maximum=max(monitored,key=lambda r:r['value'],default=None);created=now()
    summary={'week_num':record['week_num'],'batch_id':record['batch_id'],'run_id':record['run_id'],'monitoring_run_id':signature,
        'reference_id':metadata['reference_id'],'model_version':metadata['model_version'],'config_hash':config_hash,
        'monitored_feature_count':len(monitored),'excluded_feature_count':108-len(monitored),
        'ok_feature_count':sum(r['severity']=='OK' for r in monitored),'warning_feature_count':sum(r['severity']=='WARNING' for r in monitored),
        'critical_feature_count':sum(r['severity']=='CRITICAL' for r in monitored),
        'max_drift_feature':maximum['feature'] if maximum else None,'max_drift_value':maximum['value'] if maximum else None,
        'score_psi':score_psi,'score_status':score_result['severity'],
        'overall_status':aggregate([r['severity'] for r in monitored]+[score_result['severity']],config),
        'drift_interpretation_status':interpretation,'data_quality_report':dq,
        'evaluation_scope':'IN_REFERENCE_SANITY_CHECK' if record['week_num']<=52 else 'OUT_OF_REFERENCE_HISTORICAL_REPLAY',
        'created_at':created,'report_path':str(directory),'action':'OBSERVE_DISTRIBUTION_SHIFT_NOT_PERFORMANCE'}
    alerts=[]
    for r in [*monitored,{'feature':'risk_score','feature_group':'score','value':score_psi,'severity':score_result['severity']}]:
        if r['severity']=='OK': continue
        alerts.append({'alert_id':hashlib.sha256((signature+r['feature']).encode()).hexdigest()[:24],
            'monitoring_run_id':signature,'run_id':record['run_id'],'week_num':record['week_num'],'reference_id':metadata['reference_id'],
            'model_version':metadata['model_version'],'feature':r['feature'],'feature_group':r['feature_group'],
            'metric':'PSI','value':r['value'],'severity':r['severity'],'created_at':created,
            'message':'Distribution differs from frozen TRAIN reference; cause and model performance unknown',
            'evidence':{'interpretation_status':interpretation,'missing_bucket_shift':r.get('missing_rate_delta'),
                'dq_completeness_overlap':bool(r.get('missing_rate_delta')),'thresholds':r.get('thresholds',{'warning':config['psi_warning'],'critical':config['psi_critical']})}})
    trends=trend(output_root,record['week_num'],metadata,config_hash,results,score_result)
    for name,value in [('feature_drift.json',results),('group_drift.json',groups),('score_drift.json',score_result),('alerts.json',alerts),('trend.json',trends)]:write_json(directory/name,value)
    write_json(directory/'summary.json',summary)
    print(f'[DRIFT] Week {record["week_num"]}: {summary["overall_status"]}; features warning={summary["warning_feature_count"]}, critical={summary["critical_feature_count"]}; score PSI={score_psi:.6f}; Report={directory}')
    return summary


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',default='configs/replay_champion.json');parser.add_argument('--week',type=int,required=True);parser.add_argument('--force',action='store_true')
    args=parser.parse_args();replay=load_config(args.config)
    with batch_lock(replay,args.week):
        record=read_json(Path(replay['output_root'])/'metadata'/f'week_{args.week:03d}'/'success.json')
        # Standalone monitoring recomputes current DQ interpretation instead of trusting stale metadata.
        from credit_risk.monitoring.data_quality import monitor as dq_monitor
        record['data_quality_post']=dq_monitor(replay,record)
        summary=monitor(replay,record,args.force)
    if not summary: parser.exit(1,'Drift unavailable for this replay root or feature-only batch\n')


if __name__=='__main__':main()
