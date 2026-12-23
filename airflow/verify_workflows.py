"""Run the real scheduler workflows sequentially and record Phase 4 evidence."""
import json
from pathlib import Path
import time
from control import trigger
from credit_risk.orchestration.paths import ROOT, runtime
from credit_risk.orchestration import tasks
from credit_risk.artifacts import sha256
from credit_risk.replay import pipeline
from credit_risk.common.storage import external_path, get_resolver
from credit_risk.monitoring import performance


def snapshots():
    with runtime():
        cfg=tasks.configuration()
        predictions={}
        for week in [10,73]:
            record,_=tasks.committed(cfg,week)
            predictions[week]={'run_id':record['run_id'],'path':record['outputs']['predictions']['path'],'sha256':sha256(record['outputs']['predictions']['path'])}
        return predictions


def counts():
    replay = Path(tasks.configuration()['output_root'])
    dq = Path(pipeline.read_json(ROOT/'configs/data_quality.json')['output_root'])
    drift = Path(pipeline.read_json(ROOT/'configs/drift.json')['output_root'])
    return {name:len(list(path.glob(pattern))) for name,path,pattern in [
        ('predictions',replay/'predictions','**/predictions.parquet'),
        ('features',replay/'features','**/features.parquet'),
        ('dq_reports',dq,'**/summary.json'),
        ('drift_reports',drift,'**/summary.json'),
        ('performance_reports',performance.BASE/'reports','**/summary.json')]}


def run():
    before=snapshots(); runs=[]; cases=[]
    for week in [10,73]:
        first=trigger('scoring',week,wait=True)
        assert first['state']=='success',first
        after_first=counts()
        again=trigger('scoring',week,wait=True)
        assert again['state']=='success',again
        assert counts()==after_first,'Duplicate artifact on scoring rerun'
        with runtime():
            cfg=tasks.configuration();record,_=tasks.committed(cfg,week)
            # Use the committed identity and receipt, read through runtime mapping.
            receipt=pipeline.read_json(tasks.ORCHESTRATION_ROOT/'scoring'/f'week_{week:03d}'/(record['run_id']+'.json'))
        assert receipt['status']=='SKIP',receipt
        if week==10:assert receipt['data_quality']=='OK'
        if week==73:assert receipt['feature_drift']=='CRITICAL' and receipt['score_drift']=='OK'
        cases.append({'scenario':f'scoring_week_{week}','expected':'SUCCESS with reused predictions','actual':first['state'],'pipeline_action':receipt['status'],'dq':receipt['data_quality'],'feature_drift':receipt['feature_drift'],'score_drift':receipt['score_drift'],'rerun':'NO_DUPLICATE','result':'PASS'})
        runs.extend([first,again])
    pending=trigger('evaluation',10,wait=True)
    assert pending['state']=='success'
    assert any(t['task_id']=='evaluate_performance' and t['state']=='skipped' for t in pending['tasks']),pending
    cases.append({'scenario':'unreleased_outcome','expected':'SUCCESS; evaluation skipped','actual':pending['state'],'result':'PASS'})
    runs.append(pending)
    for week,release in [(10,True),(73,False)]:
        first=trigger('evaluation',week,release,True)
        assert first['state']=='success',first
        after_first=counts()
        second=trigger('evaluation',week,False,True)
        assert second['state']=='success',second
        assert counts()==after_first,'Duplicate evaluation report on rerun'
        cases.append({'scenario':f'evaluation_week_{week}','expected':'SUCCESS','actual':first['state'],'rerun':'NO_DUPLICATE','result':'PASS'})
        runs.extend([first,second])
    invalid=trigger('scoring',999,wait=True)
    assert invalid['state']=='failed'
    assert next(t for t in invalid['tasks'] if t['task_id']=='validate_run_parameters')['try_number']==1
    assert all(t['state']=='upstream_failed' for t in invalid['tasks'] if t['task_id']!='validate_run_parameters'),invalid
    cases.append({'scenario':'invalid_week','expected':'FAIL without retry; downstream blocked','actual':invalid['state'],'result':'PASS'})
    runs.append(invalid)
    after=snapshots();assert before==after,'Predictions changed/rescored'
    protected=json.loads((ROOT/'docs/airflow_protected_before.json').read_text(encoding='utf8'))
    for path, checksum in protected.items():
        relative = path.replace('\\', '/')
        resolved = external_path(relative, must_exist=True) if relative.startswith(('data/', 'models/', 'artifacts/')) else ROOT/relative
        assert sha256(resolved) == checksum, path
    result={'integration_cases':cases,'runs':runs,'predictions_before':before,'predictions_after':after,'protected_artifacts':'UNCHANGED_SHA256','champion_retraining':False,'champion_rescoring':False,'final_artifact_counts':counts()}
    destination = get_resolver().document('storage://05_artifacts/reports/airflow/airflow_integration_results.json')
    pipeline.write_json(destination, result)
    print(json.dumps({'cases':cases,'protected_artifacts':'UNCHANGED_SHA256'},indent=2))


if __name__=='__main__':run()
