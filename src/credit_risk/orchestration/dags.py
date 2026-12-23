"""DAG definitions only. Heavy project imports happen inside task execution."""
from datetime import datetime, timedelta, timezone
from airflow.sdk import DAG, Param, task, get_current_context
from airflow.exceptions import AirflowFailException, AirflowSkipException


def invoke(action, metadata=None, **kwargs):
    from credit_risk.orchestration.tasks import ContractFailure, execute
    try:
        return execute(action, metadata, **kwargs)
    except ContractFailure as exc:
        raise AirflowFailException(str(exc)) from exc


def build(flow):
    is_scoring = flow == 'scoring'
    dag_id = 'credit_risk_weekly_scoring' if is_scoring else 'credit_risk_performance_evaluation'
    params = {'week_num': Param(None, type=['null', 'integer'], description='Required archive WEEK_NUM; manually supplied per run')}
    if not is_scoring:
        params['release_outcome'] = Param(False, type='boolean', description='Explicitly simulate historical outcome release; false uses already released outcomes only')
    with DAG(dag_id=dag_id, schedule=None, start_date=datetime(2026, 1, 1, tzinfo=timezone.utc), catchup=False, max_active_runs=1, max_active_tasks=1, params=params, tags=['credit-risk', 'historical-replay', flow], default_args={'owner': 'credit-risk', 'depends_on_past': False, 'retries': 1, 'retry_delay': timedelta(seconds=30), 'retry_exponential_backoff': False, 'execution_timeout': timedelta(minutes=60), 'pool': 'credit_risk_serial', 'pool_slots': 1}, description='Manual WEEK_NUM simulation; calls existing modules; no training') as dag:
        @task(task_id='validate_run_parameters', retries=0, multiple_outputs=False)
        def validate():
            return invoke('validate_parameters', params=get_current_context()['params'])

        @task(task_id='finalize_run', multiple_outputs=False)
        def finalize(metadata):
            return invoke('finalize', metadata, flow=flow)

        parameters = validate()
        if is_scoring:
            @task(task_id='run_replay_pipeline', multiple_outputs=False)
            def run(metadata):
                return invoke('run_replay_pipeline', metadata)

            @task(task_id='verify_outputs', multiple_outputs=False)
            def verify(metadata):
                return invoke('verify_outputs', metadata)

            finalize(verify(run(parameters)))
        else:
            @task(task_id='release_outcome', multiple_outputs=False)
            def release(metadata):
                return invoke('release_outcome', metadata)

            @task(task_id='validate_outcome', multiple_outputs=False)
            def validate_labels(metadata):
                result = invoke('validate_outcome', metadata)
                if result['outcome_state'] == 'OUTCOME_NOT_AVAILABLE':
                    raise AirflowSkipException('OUTCOME_NOT_AVAILABLE: valid pending outcome, evaluation skipped')
                return result

            @task(task_id='evaluate_performance', multiple_outputs=False)
            def evaluate(metadata):
                return invoke('evaluate_performance', metadata)

            @task(task_id='verify_performance_report', multiple_outputs=False)
            def verify(metadata):
                return invoke('verify_performance_report', metadata)

            finalize(verify(evaluate(validate_labels(release(parameters)))))
    return dag
