# dags/forecast_dag.py
"""
Airflow DAG: optional orchestration for the forecast pipeline.
Install Airflow separately:  pip install apache-airflow
Place this file in Airflow's DAGs folder or set AIRFLOW_HOME and include this repo on PYTHONPATH.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator

_REPO = os.environ.get("ANTHROPIC_FORECAST_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

default_args = {
    "owner": "anthropic-forecast",
    "depends_on_past": False,
    "email_on_failure": False,
    "retries": 0,
    "retry_delay": timedelta(minutes=5),
}

with DAG(
    dag_id="forecast_pipeline",
    default_args=default_args,
    description="Synthetic data → features → backtest + causal → DuckDB store",
    schedule_interval=None,
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["forecasting"],
) as dag:
    BashOperator(
        task_id="run_pipeline",
        bash_command=f'cd "{_REPO}" && python -m src.pipeline.run_pipeline --models lgbm,prophet,ets',
    )
