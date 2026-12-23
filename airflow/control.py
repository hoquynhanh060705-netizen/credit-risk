"""Manual triggers and scheduler run evidence; no data processing logic."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time


def trigger(flow, week, release=False, wait=False):
    dag_id='credit_risk_weekly_scoring' if flow=='scoring' else 'credit_risk_performance_evaluation'
    run_id='phase4_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')
    params={'week_num':week}
    if flow=='evaluation':params['release_outcome']=release
    subprocess.run(['airflow','dags','unpause',dag_id],check=True)
    subprocess.run(['airflow','dags','trigger',dag_id,'--run-id',run_id,'--conf',json.dumps(params)],check=True)
    print(json.dumps({'dag_id':dag_id,'run_id':run_id,'params':params}),flush=True)
    if not wait:return
    from airflow.models.dagrun import DagRun
    from airflow.models.taskinstance import TaskInstance
    from airflow.utils.session import create_session
    deadline=time.monotonic()+1800
    while time.monotonic()<deadline:
        with create_session() as session:
            run=session.query(DagRun).filter(DagRun.dag_id==dag_id,DagRun.run_id==run_id).one_or_none()
            if run and run.state in ['success','failed']:
                rows=session.query(TaskInstance).filter(TaskInstance.dag_id==dag_id,TaskInstance.run_id==run_id).all()
                result={'dag_id':dag_id,'run_id':run_id,'params':params,'state':run.state,'tasks':[{'task_id':r.task_id,'state':r.state,'try_number':r.try_number} for r in rows]}
                path=Path('/opt/credit-risk/docs/airflow_runs')/(run_id+'.json')
                path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(result,indent=2),encoding='utf8')
                print(json.dumps(result,indent=2),flush=True)
                return result
        time.sleep(3)
    raise TimeoutError('Airflow scheduler run did not finish: '+run_id)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('flow',choices=['scoring','evaluation'])
    parser.add_argument('--week',type=int,required=True)
    parser.add_argument('--release-outcome',action='store_true')
    parser.add_argument('--wait',action='store_true')
    args=parser.parse_args()
    result=trigger(args.flow,args.week,args.release_outcome,args.wait)
    if result and result['state']!='success':raise SystemExit(1)


if __name__=='__main__':main()
