
from datetime import datetime

from airflow import DAG
from airflow.operators.bash import BashOperator


# Project directory inside Docker
PROJECT_DIR = "/opt/airflow/project"


# Define the DAG
with DAG(
    dag_id="sharon_house_price_prediction_pipeline",
    description="Train house price models and select the best model using MLflow",
    start_date=datetime(2026, 12, 1),
    schedule=None,
    catchup=False,
    tags=["machine-learning", "house-price", "mlflow"],
) as dag:

    # Task 1: Train three Random Forest models
    train_models = BashOperator(
        task_id="train_house_price_models",
        bash_command=(
            f"python {PROJECT_DIR}/src/train_model.py"
        ),
    )

    # Task 2: Select the best model based on lowest MAE
    select_best_model = BashOperator(
        task_id="select_best_model",
        bash_command=(
            f"python {PROJECT_DIR}/src/select_best_model.py"
        ),
    )

    # Define task execution order
    train_models >> select_best_model
