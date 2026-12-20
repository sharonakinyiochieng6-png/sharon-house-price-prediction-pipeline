# House Price Prediction Pipeline

An end-to-end machine learning pipeline for predicting house prices per unit area using **Apache Airflow**, **MLflow**, **FastAPI**, and **Docker**.

## Architecture & Workflow
* **Orchestration (`dags/`):** Apache Airflow DAG (`house_price_prediction_pipeline`) automates model training (`train_model`) and model selection (`select_best_model`).
* **Experiment Tracking (`src/` & `models/`):** MLflow logs metrics, parameters, and artifacts across Random Forest experiments (`Random_Forest_1`, `Random_Forest_2`, `Random_Forest_3`).
* **Model Serving (`api/`):** FastAPI exposes a `/predict` REST endpoint that accepts property features and returns predicted house prices.
* **Containerization:** Configured with `Dockerfile.airflow` and `docker-compose.yaml` for reproducible deployment.

## How to Run
1. Start the services using Docker Compose:
   ```bash
   docker-compose up -d
   ```
2. Access the interfaces locally:
   * **Airflow UI:** `http://localhost:8080`
   * **MLflow UI:** `http://localhost:5000`
   * **FastAPI Docs:** `http://localhost:8000/docs`

## Execution Evidence
Screenshots verifying the MLflow experiment runs, FastAPI `/predict` endpoint response, and Airflow DAG execution are available in [`evidence/house_price_pipeline_evidence.pdf`](evidence/house_price_pipeline_evidence.pdf).
