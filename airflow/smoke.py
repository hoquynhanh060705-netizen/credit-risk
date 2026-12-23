"""Real Airflow parse/metadata/UI smoke check, run inside the Linux container."""
import json
import subprocess
import urllib.request
from pathlib import Path
from airflow.models.dagbag import DagBag


def main():
    subprocess.run(['airflow', 'db', 'check'], check=True)
    with urllib.request.urlopen('http://localhost:8080/api/v2/monitor/health', timeout=10) as response:
        health = json.load(response)
    with urllib.request.urlopen('http://localhost:8080/', timeout=10) as response:
        ui_status = response.status
    bag = DagBag(dag_folder='/opt/credit-risk/airflow/dags', include_examples=False)
    assert not bag.import_errors, bag.import_errors
    expected = {'credit_risk_weekly_scoring', 'credit_risk_performance_evaluation'}
    assert expected <= set(bag.dags), list(bag.dags)
    assert health['metadatabase']['status'] == 'healthy', health
    assert ui_status == 200
    result = {'airflow_version': __import__('airflow').__version__, 'metadata_db': health['metadatabase']['status'], 'ui_http_status': ui_status, 'dag_ids': sorted(bag.dags), 'dag_import_errors': bag.import_errors, 'health': health, 'executor': 'LocalExecutor', 'parallelism': 1}
    Path('/opt/credit-risk/docs/airflow_environment_results.json').write_text(json.dumps(result, indent=2), encoding='utf8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
