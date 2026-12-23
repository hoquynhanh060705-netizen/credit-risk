"""Real Airflow tests: run in the Linux image, never mock the Airflow parser."""
from pathlib import Path
import pytest
from airflow.models.dagbag import DagBag
from airflow.exceptions import AirflowFailException
from credit_risk.orchestration import dags, tasks


@pytest.fixture(scope='module')
def bag():
    parsed=DagBag(dag_folder=str(Path(__file__).resolve().parents[1]/'dags'),include_examples=False)
    assert not parsed.import_errors,parsed.import_errors
    return parsed


@pytest.mark.parametrize('dag_id,order',[
 ('credit_risk_weekly_scoring',['validate_run_parameters','run_replay_pipeline','verify_outputs','finalize_run']),
 ('credit_risk_performance_evaluation',['validate_run_parameters','release_outcome','validate_outcome','evaluate_performance','verify_performance_report','finalize_run'])])
def test_graph_and_resource_policy(bag,dag_id,order):
    dag=bag.dags[dag_id]
    assert set(dag.task_ids)==set(order)
    assert dag.max_active_runs==dag.max_active_tasks==1
    assert dag.catchup is False
    for i,name in enumerate(order):
        op=dag.task_dict[name]
        assert op.downstream_task_ids==(set() if i==len(order)-1 else {order[i+1]})
        assert op.pool=='credit_risk_serial' and op.pool_slots==1
        assert op.retries==(0 if i==0 else 1)
        assert op.trigger_rule=='all_success'
    assert dag.params['week_num'] is None


def test_contract_failure_maps_to_no_retry(monkeypatch):
    monkeypatch.setattr(tasks,'execute',lambda *a,**kw:(_ for _ in ()).throw(tasks.ContractFailure('invalid input')))
    with pytest.raises(AirflowFailException):dags.invoke('validate_parameters')


def test_transient_error_can_retry(monkeypatch):
    monkeypatch.setattr(tasks,'execute',lambda *a,**kw:(_ for _ in ()).throw(OSError('temporary IO')))
    with pytest.raises(OSError):dags.invoke('run_replay_pipeline')


def test_critical_monitoring_remains_success_payload(monkeypatch):
    result={'week_num':73,'status':'SKIP','feature_drift':'CRITICAL','score_drift':'OK'}
    monkeypatch.setattr(tasks,'execute',lambda *a,**kw:result)
    assert dags.invoke('verify_outputs',{})==result

@pytest.mark.parametrize('problem',['missing','corrupt','alignment'])
def test_blocking_artifact_injection_is_airflow_failure(tmp_path,monkeypatch,problem):
    import duckdb
    from credit_risk.artifacts import sha256
    from credit_risk.replay import pipeline
    cfg={'model':{'version':'test','feature_names':['f']},'sources':{},'output_root':str(tmp_path),'_sha256':'test'}
    feature=tmp_path/'features.parquet';pred=tmp_path/'predictions.parquet'
    with duckdb.connect() as con:
        con.execute('COPY (SELECT 1::BIGINT AS case_id, 73::BIGINT AS WEEK_NUM, 1.0 AS f) TO ? (FORMAT PARQUET)',[str(feature)])
        case=2 if problem=='alignment' else 1
        con.execute(f"COPY (SELECT {case}::BIGINT AS case_id, 73::BIGINT AS week_num, .1 AS risk_score, 'test' AS model_version, 'r1' AS run_id) TO ? (FORMAT PARQUET)",[str(pred)])
    record={'run_id':'r1','records_valid':1,'outputs':{'features':{'path':str(feature),'sha256':sha256(feature)},'predictions':{'path':str(pred),'sha256':sha256(pred)}}}
    monkeypatch.setattr(tasks,'configuration',lambda:cfg)
    monkeypatch.setattr(tasks,'champion',lambda cfg:{'model_version':'test'})
    monkeypatch.setattr(tasks,'committed',lambda cfg,w:(record,tmp_path/'success.json'))
    if problem=='missing':pred.unlink()
    if problem=='corrupt':pred.write_bytes(b'injected corruption')
    with pytest.raises(AirflowFailException):dags.invoke('verify_outputs',{'week_num':73,'pipeline_run_id':'r1','status':'SUCCESS'})


def test_champion_injection_fails_before_replay(tmp_path,monkeypatch):
    from credit_risk.artifacts import sha256
    from credit_risk.replay import pipeline
    model=tmp_path/'model.txt';model.write_text('temporary model')
    cfg={'model':{'version':'test','path':str(model),'sha256':sha256(model)}}
    model.write_text('corrupted temporary artifact')
    monkeypatch.setattr(tasks,'configuration',lambda:cfg)
    monkeypatch.setattr(pipeline,'run_week',lambda *a,**kw:pytest.fail('must fail before scoring'))
    with pytest.raises(AirflowFailException,match='checksum mismatch'):dags.invoke('run_replay_pipeline',{'week_num':73})

def test_real_airflow_transient_retry(tmp_path,monkeypatch):
    from datetime import datetime,timezone
    import json
    marker=tmp_path/'attempt_marker'
    file=tmp_path/'retry_probe.py'
    file.write_text('''from datetime import datetime, timedelta, timezone
from pathlib import Path
from airflow.sdk import DAG, task
with DAG(dag_id='phase4_transient_retry_probe', schedule=None, start_date=datetime(2026,1,1,tzinfo=timezone.utc), catchup=False, max_active_runs=1) as dag:
    @task(task_id='transient_probe', retries=1, retry_delay=timedelta(seconds=1), execution_timeout=timedelta(seconds=30))
    def probe():
        marker=Path('''+repr(str(marker))+''')
        if not marker.exists():
            marker.write_text('first attempt')
            raise OSError('controlled transient filesystem error')
        return {'status':'RECOVERED'}
    probe()
''',encoding='utf8')
    # Give Dag.test its own local bundle; Airflow 3 must serialize a DAG version
    # before creating a DagRun, and its supervisor reloads from that bundle.
    from airflow.models.dagbag import BundleDagBag, sync_bag_to_db
    from airflow.dag_processing.bundles.manager import DagBundlesManager
    bundle_name='phase4-test-probe'
    monkeypatch.setenv('AIRFLOW__DAG_PROCESSOR__DAG_BUNDLE_CONFIG_LIST',json.dumps([{'name':bundle_name,'classpath':'airflow.dag_processing.bundles.local.LocalDagBundle','kwargs':{'path':str(tmp_path)}}]))
    DagBundlesManager().sync_bundles_to_db()
    parsed=BundleDagBag(dag_folder=tmp_path,bundle_path=tmp_path)
    sync_bag_to_db(parsed,bundle_name,None)
    dag=parsed.dags['phase4_transient_retry_probe']
    run=dag.test(logical_date=datetime.now(timezone.utc))
    assert run.state=='success'
    ti=run.get_task_instances()[0]
    assert ti.try_number==2 and ti.state=='success'
    result={'scenario':'transient_filesystem_failure','expected':'retry once then SUCCESS','actual':run.state,'try_number':ti.try_number,'result':'PASS','dag_id':dag.dag_id,'run_id':run.run_id}
    Path('/opt/credit-risk/docs/airflow_retry_results.json').write_text(json.dumps(result,indent=2),encoding='utf8')
