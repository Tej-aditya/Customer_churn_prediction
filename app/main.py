from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import joblib
import numpy as np
import shap
from pathlib import Path

from src.config import MODEL_PATH, PROCESSED_DATA_PATH
from src.explain import compute_shap_values, save_shap_plot

app = FastAPI(title="Customer Churn Prediction API")

class PredictionRequest(BaseModel):
    # Accept raw feature values as a dict; users must match the original feature names after preprocessing
    features: dict

def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}")
    return joblib.load(MODEL_PATH)

def preprocess_input(raw_features: dict) -> pd.DataFrame:
    """Wrap raw feature dict into a DataFrame with proper ordering.
    This simple implementation assumes the incoming dict already contains the
    exactly the columns produced by src.preprocessing.preprocess (i.e., after
    one‑hot encoding). In practice you would repeat the preprocessing pipeline
    here or expose a separate endpoint for raw CSV upload.
    """
    df = pd.DataFrame([raw_features])
    # Ensure column order matches model training
    model = load_model()
    expected_cols = model.get_booster().feature_names if hasattr(model, "get_booster") else model.feature_names_in_
    missing = set(expected_cols) - set(df.columns)
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing features: {missing}")
    df = df[expected_cols]
    return df

@app.post("/predict")
def predict(req: PredictionRequest):
    model = load_model()
    try:
        X = preprocess_input(req.features)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    prob = model.predict_proba(X)[:, 1][0]
    label = int(prob >= 0.5)
    return {"probability": float(prob), "prediction": label}

@app.post("/explain")
def explain(req: PredictionRequest):
    model = load_model()
    X = preprocess_input(req.features)
    shap_vals = compute_shap_values(X, model)
    plot_path = save_shap_plot(X, model)
    # Return SHAP values and path (path is absolute, user can open locally)
    return {"shap_values": shap_vals, "shap_plot_path": str(plot_path)}
