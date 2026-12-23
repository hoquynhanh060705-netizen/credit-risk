"""Airflow DAG discovery entry point; orchestration only."""
from credit_risk.orchestration.dags import build

dag = build('evaluation')
