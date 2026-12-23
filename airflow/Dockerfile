FROM apache/airflow:slim-3.1.8-python3.12
USER root
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
USER airflow
COPY airflow/requirements.txt /tmp/credit-risk-requirements.txt
# Airflow is pinned explicitly; business pins match the frozen champion runtime.
# Upstream image already supplies its constrained Airflow dependencies.
RUN python -m pip install --no-cache-dir "apache-airflow==3.1.8" "apache-airflow-providers-standard==1.12.0" "psycopg2-binary==2.9.11" -r /tmp/credit-risk-requirements.txt && python -m pip check
RUN python -m pip install --no-cache-dir "asyncpg==0.31.0" && python -m pip check
ENV PYTHONPATH=/opt/credit-risk/src
WORKDIR /opt/credit-risk
