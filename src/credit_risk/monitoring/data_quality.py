"""Versioned DQ evidence with deterministic gates and empirical warning bounds."""
import argparse
import hashlib
import json
from pathlib import Path

import duckdb

from credit_risk.contracts import TableContract, qi
from credit_risk.quality.keys import check_keys, check_orphans, check_population
from credit_risk.quality.profiles import profile_missingness
from credit_risk.replay.pipeline import read_json, write_json, now
from credit_risk.artifacts import sha256

ROOT = Path(__file__).resolve().parents[3]
SETTINGS = ROOT/'configs/data_quality.json'


def metric(source, name, value, column=None, severity='OK', evidence=None):
    return dict(source=source, metric_name=name, column_name=column, current_value=value,
                reference_value=None, delta=None, severity=severity,
                message=name.replace('_', ' '), evidence=evidence or {})


def identity(m):
    return '|'.join([m['source'], m['metric_name'], m['column_name'] or ''])


def compare(metrics, reference, previous=None):
    for m in metrics:
        ref = reference.get(identity(m))
        if ref and isinstance(m['current_value'], (int, float)):
            value = m['current_value']
            m.update(reference_value=ref['median'], delta=value-ref['median'])
            m['evidence']['reference_bounds'] = [ref['lower'], ref['upper']]
            m['evidence']['baseline_change_pct'] = 100*(value/ref['median']-1) if ref['median'] else None
            if m['severity'] == 'OK' and (value < ref['lower'] or value > ref['upper']):
                m['severity'] = 'WARNING'
                m['message'] = 'Outside empirical TRAIN weekly quality envelope; manual review'
        if previous and identity(m) in previous and isinstance(m['current_value'], (int, float)):
            old = previous[identity(m)]
            m['evidence']['previous_week_value'] = old
            m['evidence']['previous_week_change_pct'] = 100*(m['current_value']/old-1) if old else None
    return metrics


def profile(con, relation, source, columns, expected=None, base=None, week=None, vocabulary=None, strict=False):
    result = []
    actual = [[n, t] for n, t, *_ in con.execute('DESCRIBE '+qi(relation)).fetchall()]
    types = dict(actual)
    if expected is not None:
        exp = dict(expected)
        missing, extra = sorted(set(exp)-set(types)), sorted(set(types)-set(exp))
        changed = {n: [exp[n], types[n]] for n in set(exp)&set(types) if exp[n] != types[n]}
        evidence = dict(missing_columns=missing, unexpected_columns=extra, dtype_changes=changed,
                        schema_hash=hashlib.sha256(json.dumps(actual).encode()).hexdigest(), schema_version='1', strict=strict)
        result.append(metric(source, 'schema', int(bool(missing or changed or (strict and extra))),
                             severity='CRITICAL' if missing or changed or (strict and extra) else 'OK', evidence=evidence))
    rows = con.execute('SELECT COUNT(*) FROM '+qi(relation)).fetchone()[0]
    result.append(metric(source, 'row_count', rows, severity='CRITICAL' if source in {'base','features','predictions'} and not rows else 'OK'))
    keys = ('case_id', 'num_group1') if source.startswith(('raw_','processed_')) and source not in {'raw_static','processed_static'} else ('case_id',)
    key_check = check_keys(con, relation, TableContract(keys, True, source in {'base','features','predictions'}))
    evidence = key_check.observed
    violation = evidence.get('null_key_rows',0)+evidence.get('duplicate_extra_rows',0)+len(evidence.get('missing_columns',[]))
    result.append(metric(source, 'key_contract', violation, severity='CRITICAL' if violation else 'OK', evidence={'keys':list(keys),**evidence}))
    duplicates=evidence.get('duplicate_extra_rows',0)
    result.extend([metric(source,'duplicate_count',duplicates,severity='CRITICAL' if duplicates else 'OK',evidence={'keys':list(keys)}),
        metric(source,'duplicate_rate',duplicates/rows if rows else None),
        metric(source,'null_key_count',evidence.get('null_key_rows',0),severity='CRITICAL' if evidence.get('null_key_rows',0) else 'OK')])
    if 'case_id' not in types:
        return result
    cases = con.execute('SELECT COUNT(DISTINCT case_id) FROM '+qi(relation)).fetchone()[0]
    result.append(metric(source, 'case_count', cases))
    if base and source.startswith('raw_'):
        orphans = check_orphans(con, relation, base).observed
        base_cases = con.execute('SELECT COUNT(DISTINCT case_id) FROM '+qi(base)).fetchone()[0]
        matched_cases = con.execute(f'SELECT COUNT(DISTINCT case_id) FROM {qi(relation)} SEMI JOIN {qi(base)} USING(case_id)').fetchone()[0]
        coverage = matched_cases/base_cases if base_cases else 0
        avg, p95 = con.execute(f'SELECT AVG(n),QUANTILE_CONT(n,.95) FROM (SELECT COUNT(*) n FROM {qi(relation)} GROUP BY case_id)').fetchone()
        result.extend([metric(source,'orphan_record_count',orphans,severity='CRITICAL' if orphans else 'OK'),
            metric(source,'matched_record_rate',(rows-orphans)/rows if rows else None),
            metric(source,'orphan_record_rate',orphans/rows if rows else None),
            metric(source,'coverage_rate',coverage), metric(source,'no_record_case_count',base_cases-matched_cases,
                evidence={'classification':'NO_RECORD','not_source_failure':True}),
            metric(source,'avg_records_per_case',float(avg) if avg else 0),metric(source,'p95_records_per_case',float(p95) if p95 else 0)])
    if base and source in {'features','predictions'}:
        population = check_population(con,base,relation).observed
        nbase = con.execute('SELECT COUNT(*) FROM '+qi(base)).fetchone()[0]
        result.append(metric(source,'case_alignment',sum(population.values()),severity='CRITICAL' if any(population.values()) else 'OK',evidence=population))
        result.append(metric(source,'join_expansion_ratio',rows/nbase if nbase else None,
                             severity='CRITICAL' if rows != nbase else 'OK'))
    for column in columns:
        if column not in types:
            result.append(metric(source,'required_column',1,column,'CRITICAL'))
            continue
        values = profile_missingness(con,relation,column).observed
        missing = values['sql_null']+values['nan']
        result.extend([metric(source,'missing_count',missing,column,evidence={'classification':'MISSING_VALUE',**values}),
                       metric(source,'missing_rate',missing/rows if rows else None,column),
                       metric(source,'infinity_count',values['positive_inf']+values['negative_inf'],column,
                              'CRITICAL' if values['positive_inf']+values['negative_inf'] else 'OK')])
        if vocabulary and column in vocabulary:
            q=qi(column)
            unseen=con.execute(f'SELECT COUNT(*) FROM {qi(relation)} WHERE {q} IS NOT NULL AND {q} NOT IN (SELECT UNNEST(?))',[vocabulary[column]]).fetchone()[0]
            result.append(metric(source,'unseen_category_rate',unseen/rows if rows else None,column))
    if source=='base' and 'WEEK_NUM' in types and week is not None:
        wrong=con.execute(f'SELECT COUNT(*) FROM {qi(relation)} WHERE WEEK_NUM IS NULL OR WEEK_NUM != ?', [week]).fetchone()[0]
        result.append(metric(source,'wrong_week_count',wrong,severity='CRITICAL' if wrong else 'OK'))
    if source=='base' and 'date_decision' in types:
        bad=con.execute(f'SELECT COUNT(*) FROM {qi(relation)} WHERE TRY_CAST(date_decision AS DATE) IS NULL').fetchone()[0]
        result.append(metric(source,'invalid_time_count',bad,severity='CRITICAL' if bad else 'OK'))
    if source=='predictions' and 'risk_score' in types:
        bad=con.execute(f'SELECT COUNT(*) FROM {qi(relation)} WHERE risk_score IS NULL OR NOT isfinite(risk_score) OR risk_score<0 OR risk_score>1').fetchone()[0]
        result.append(metric(source,'invalid_output_value_count',bad,severity='CRITICAL' if bad else 'OK'))
    if source.startswith('raw_') and base:
        dates=[n for n,t in actual if n.endswith('D') or t=='DATE']
        for column in dates:
            q='s.'+qi(column)
            invalid,future=con.execute(f'SELECT COUNT(*) FILTER (WHERE {q} IS NOT NULL AND TRY_CAST({q} AS DATE) IS NULL), COUNT(*) FILTER (WHERE TRY_CAST({q} AS DATE)>TRY_CAST(b.date_decision AS DATE)) FROM {qi(relation)} s JOIN {qi(base)} b USING(case_id)').fetchone()
            result.append(metric(source,'invalid_time_count',invalid,column,'CRITICAL' if invalid else 'OK'))
            result.append(metric(source,'stored_date_after_decision_count',future,column,evidence={'diagnostic_only':True,'available_at':'UNAVAILABLE','not_proof_of_future_leakage':True}))
    return result


def persist(config, record, phase, metrics, settings, reference, force=False):
    # Config + reference + phase distinguish reports; same pipeline run is idempotent.
    signature=hashlib.sha256(json.dumps({'settings':settings,'reference':reference,'observations':metrics},sort_keys=True).encode()).hexdigest()[:16]
    directory=Path(settings['output_root'])/record['batch_id']/record['run_id']/(phase+'_'+signature)
    if (directory/'summary.json').exists() and not force:
        return read_json(directory/'summary.json')
    previous=None
    candidates=[]
    for p in Path(settings['output_root']).glob('week_*/*/post_*/summary.json'):
        summary=read_json(p)
        if summary['week_num']==record['week_num']-1 and summary['reference_version']==reference['version']:
            candidates.append((summary['created_at'],p))
    if candidates:
        previous={identity(m):m['current_value'] for m in read_json(max(candidates)[1].parent/'metrics.json')}
    reference_metrics={key:dict(value) for key,value in reference['metrics'].items()}
    for key, bounds in settings.get('threshold_overrides',{}).items():
        if key not in reference_metrics or set(bounds)-{'lower','upper'}:
            raise ValueError('Invalid DQ threshold override: '+key)
        reference_metrics[key].update(bounds)
        if reference_metrics[key]['lower']>reference_metrics[key]['upper']:
            raise ValueError('Inverted DQ warning bounds: '+key)
    compare(metrics,reference_metrics,previous)
    created=now()
    for m in metrics: m.update(run_id=record['run_id'],week_num=record['week_num'],batch_id=record['batch_id'],phase=phase)
    alerts=[dict(alert_id=hashlib.sha256((record['run_id']+phase+identity(m)).encode()).hexdigest()[:24],
                 created_at=created,**m) for m in metrics if m['severity']!='OK']
    critical=sum(m['severity']=='CRITICAL' for m in metrics); warnings=sum(m['severity']=='WARNING' for m in metrics)
    summary=dict(run_id=record['run_id'],batch_id=record['batch_id'],week_num=record['week_num'],phase=phase,
                 overall_status='CRITICAL' if critical else 'WARNING' if warnings else 'OK',warning_count=warnings,
                 critical_count=critical,created_at=created,reference_version=reference['version'],
                 monitoring_run_id=phase+'_'+signature,
                 action='BLOCK' if critical else 'MANUAL_REVIEW' if warnings else 'CONTINUE',report_path=str(directory))
    write_json(directory/'metrics.json',metrics);write_json(directory/'alerts.json',alerts);write_json(directory/'summary.json',summary)
    print(f'[DATA QUALITY] Week {record["week_num"]} {phase}: {summary["overall_status"]}; Critical={critical}, Warnings={warnings}; Report={directory}')
    for a in alerts[:3]: print(f'  - {a["source"]}: {a["metric_name"]} {a["column_name"] or ""}: {a["message"]}')
    return summary


def monitor(config, record, phase='post', force=False, failure=None):
    if not SETTINGS.exists(): return None
    settings=read_json(SETTINGS)
    if str(Path(config['output_root']).resolve())!=str(Path(settings['replay_root']).resolve()): return None
    reference=read_json(settings['reference_path'])
    if sha256(settings['reference_path'])!=settings['reference_sha256']:
        raise ValueError('DQ reference fingerprint mismatch')
    manifest_path=Path(config['output_root'])/'incoming'/record['batch_id']/'manifest.json'
    metrics=[]
    with duckdb.connect() as con:
        con.execute('SET threads=2')
        if manifest_path.exists():
            manifest=read_json(manifest_path)
            entries={'base':manifest['base'],**{'raw_'+n:e for n,e in manifest['sources'].items()}}
            for source,entry in entries.items():
                try:
                    if sha256(entry['path'])!=entry['sha256']: raise ValueError('Incoming checksum mismatch')
                    con.read_parquet(entry['path']).create_view(source)
                    expected=[r for r in config['base_schema'] if r[0]!='target'] if source=='base' else config['sources'][source[4:]]['schema']
                    metrics.extend(profile(con,source,source,settings['columns'].get(source,[]),expected,
                        None if source=='base' else 'base',record['week_num'],strict=settings['strict_schema']))
                except Exception as exc:
                    metrics.append(metric(source,'source_failure',1,severity='CRITICAL',evidence={'classification':'SOURCE_FAILURE','error':str(exc)}))
            if phase=='post':
                for name,entry in record.get('outputs',{}).items():
                    source='processed_'+name[len('processed_'):] if name.startswith('processed_') else name
                    try:
                        if sha256(entry['path'])!=entry['sha256']: raise ValueError('Output checksum mismatch')
                        con.read_parquet(entry['path']).create_view(source)
                        expected=config['expected_features'] if source=='features' else config['sources'][source[len('processed_'):]]['schema'] if source.startswith('processed_') else [['case_id','BIGINT'],['week_num','BIGINT'],['risk_score','DOUBLE'],['model_version','VARCHAR'],['run_id','VARCHAR'],['scored_at','VARCHAR']] if source=='predictions' else None
                        # Features also carry case/week/date metadata.
                        if source=='features': expected=[['case_id',dict(config['base_schema'])['case_id']],['WEEK_NUM',dict(config['base_schema'])['WEEK_NUM']],['date_decision',dict(config['base_schema'])['date_decision']],*expected]
                        metrics.extend(profile(con,source,source,settings['columns'].get(source,[]),expected,'base',
                            record['week_num'],settings.get('vocabulary') if source=='features' else None,settings['strict_schema']))
                    except Exception as exc:
                        metrics.append(metric(source,'source_failure',1,severity='CRITICAL',evidence={'error':str(exc)}))
        else: metrics.append(metric('batch','source_failure',1,severity='CRITICAL',evidence={'classification':'SOURCE_FAILURE','error':'No READY manifest'}))
    if failure: metrics.append(metric('validation','pipeline_contract',1,severity='CRITICAL',evidence={'error':str(failure)}))
    metrics.append(metric('batch','active_commit_count',int(bool(record.get('outputs'))),evidence={'policy':'one atomic success pointer per batch; immutable historical runs are not duplicate outputs'}))
    return persist(config,record,phase,metrics,settings,reference,force)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',default='configs/replay_champion.json');parser.add_argument('--week',type=int,required=True);parser.add_argument('--force',action='store_true')
    args=parser.parse_args()
    from credit_risk.replay.pipeline import load_config,batch_lock
    config=load_config(args.config)
    with batch_lock(config,args.week):
        record=read_json(Path(config['output_root'])/'metadata'/f'week_{args.week:03d}'/'success.json')
        summary=monitor(config,record,force=args.force)
    if not summary: parser.exit(1,'DQ settings missing or replay root mismatch\n')
    if summary['critical_count']: parser.exit(1,'CRITICAL quality findings; inspect report\n')


if __name__=='__main__': main()
