
import os
import json

import mlflow
import mlflow.pyfunc
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Create FastAPI application
app = FastAPI(
    title="Sharon House Price Prediction API",
    description="Predict house prices using the best Random Forest model.",
    version="1.0.0"
)

# Configure MLflow
mlflow.set_tracking_uri(
    os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
)

# Locate project directory
PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

# Load best model information
MODEL_INFO_PATH = os.path.join(
    PROJECT_DIR, "models", "best_model.json"
)

with open(MODEL_INFO_PATH, "r") as file:
    model_info = json.load(file)

# Load selected model from MLflow
model = mlflow.pyfunc.load_model(model_info["model_uri"])


# Define expected input features
class HouseFeatures(BaseModel):
    transaction_date: float = Field(..., example=2013.5)
    house_age: float = Field(..., example=20.0)
    distance_to_mrt: float = Field(..., example=500.0)
    convenience_stores: int = Field(..., example=5)
    latitude: float = Field(..., example=24.98)
    longitude: float = Field(..., example=121.54)


@app.get("/")
def home():
    return {
        "message": "Sharon House Price Prediction API is running",
        "model": model_info["model_uri"]
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


@app.post("/predict")
def predict(features: HouseFeatures):

    try:
        input_data = pd.DataFrame([{
            "X1 transaction date": features.transaction_date,
            "X2 house age": features.house_age,
            "X3 distance to the nearest MRT station": features.distance_to_mrt,
            "X4 number of convenience stores": features.convenience_stores,
            "X5 latitude": features.latitude,
            "X6 longitude": features.longitude
        }])

        prediction = model.predict(input_data)

        return {
            "predicted_house_price_per_unit_area": round(
                float(prediction[0]), 2
            )
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
