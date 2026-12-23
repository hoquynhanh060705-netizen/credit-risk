"""Local environment startup; metadata DB/pool only, never project business data."""
import os
import subprocess

subprocess.run(['airflow', 'db', 'migrate'], check=True)
subprocess.run(['airflow', 'pools', 'set', 'credit_risk_serial', '1', 'One heavy task across both credit-risk DAGs'], check=True)
os.execvp('airflow', ['airflow', 'standalone'])
