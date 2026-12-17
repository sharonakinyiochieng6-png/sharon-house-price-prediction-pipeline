
import os
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# 1. Connect to MLflow
mlflow.set_tracking_uri(
    os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
)


# 2. Create or select an experiment
experiment_name = "Sharon House Price Prediction"
mlflow.set_experiment(experiment_name)


# 3. Identify the project directory
PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

# 4. Locate the cleaned dataset
data_path = os.path.join(
    PROJECT_DIR,
    "data",
    "cleaned_house_prices.csv"
)

print("Project directory:", PROJECT_DIR)
print("Dataset path:", data_path)

if not os.path.exists(data_path):
    raise FileNotFoundError(f"Dataset not found: {data_path}")

# 5. Load the dataset
df = pd.read_csv(data_path)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# 6. Separate features and target
X = df.drop(columns=["Y house price of unit area"])
y = df["Y house price of unit area"]


# 7. Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# 8. Define three model configurations
configurations = [
    {"n_estimators": 50, "max_depth": 5},
    {"n_estimators": 100, "max_depth": 10},
    {"n_estimators": 150, "max_depth": None}
]


# 9. Train, evaluate and track each model
for index, config in enumerate(configurations, start=1):

    with mlflow.start_run(
        run_name=f"Random_Forest_Model_{index}"
    ):

        model = RandomForestRegressor(
            n_estimators=config["n_estimators"],
            max_depth=config["max_depth"],
            random_state=42
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        # Calculate evaluation metrics
        mae = mean_absolute_error(y_test, predictions)
        rmse = mean_squared_error(y_test, predictions) ** 0.5
        r2 = r2_score(y_test, predictions)

        # Log model parameters
        mlflow.log_param("model_type", "RandomForestRegressor")
        mlflow.log_param("n_estimators", config["n_estimators"])
        mlflow.log_param("max_depth", str(config["max_depth"]))

        # Log evaluation metrics
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("r2", r2)

        # Save model artifact in MLflow
        mlflow.sklearn.log_model(
    model,
    name="model",
    skops_trusted_types=["sklearn.tree._tree.Tree"]
)

        # Display results
        print(f"\nModel {index}")
        print(f"Configuration: {config}")
        print(f"MAE: {mae:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"R2: {r2:.4f}")


print("\nAll three models have been trained successfully!")
