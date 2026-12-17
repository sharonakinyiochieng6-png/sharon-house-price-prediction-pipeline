
import os
import json
import mlflow
from mlflow.tracking import MlflowClient

# Connect to MLflow
mlflow.set_tracking_uri(
    os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
)

client = MlflowClient()

# Find our experiment
experiment_name = "Sharon House Price Prediction"

experiment = client.get_experiment_by_name(experiment_name)

if experiment is None:
    raise ValueError(f"Experiment '{experiment_name}' was not found.")

# Retrieve completed runs
runs = client.search_runs(
    experiment_ids=[experiment.experiment_id],
    filter_string="attributes.status = 'FINISHED'",
    order_by=["metrics.mae ASC"]
)

if not runs:
    raise ValueError("No completed model runs were found.")

# Select the run with the lowest MAE
best_run = runs[0]

best_mae = best_run.data.metrics["mae"]
best_run_id = best_run.info.run_id

# Find the logged model artifact
logged_models = client.search_logged_models(
    experiment_ids=[experiment.experiment_id],
    filter_string=f"source_run_id = '{best_run_id}'"
)

if not logged_models:
    raise ValueError("No logged model was found for the best run.")

best_model = logged_models[0]

# Save the selected model URI and details
PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

output_path = os.path.join(
    PROJECT_DIR, "models", "best_model.json"
)

os.makedirs(os.path.dirname(output_path), exist_ok=True)

selection = {
    "experiment_name": experiment_name,
    "best_run_id": best_run_id,
    "best_mae": best_mae,
    "model_uri": best_model.model_uri,
    "parameters": best_run.data.params
}

with open(output_path, "w") as file:
    json.dump(selection, file, indent=4)

print("BEST MODEL SELECTED SUCCESSFULLY")
print("--------------------------------")
print("Run ID:", best_run_id)
print("MAE:", best_mae)
print("Model URI:", best_model.model_uri)
print("Parameters:", best_run.data.params)
print("Saved selection to:", output_path)
