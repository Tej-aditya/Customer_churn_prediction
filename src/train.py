import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import classification_report, roc_auc_score
from xgboost import XGBClassifier

from .config import MODEL_DIR, MODEL_PATH, ENCODER_PATH, RANDOM_STATE, PROCESSED_DATA_PATH
from .preprocessing import load_raw_data, preprocess, split_data, save_processed


def main():
    # Load raw data
    df = load_raw_data()
    # Target column is assumed to be named "Churn" (common in telco datasets)
    if "Churn" not in df.columns:
        raise KeyError("Target column 'Churn' not found in the dataset")
    y = df["Churn"].map({"Yes": 1, "No": 0}) if df["Churn"].dtype == object else df["Churn"]
    X_raw = df.drop(columns=["Churn"])

    # Preprocess features
    X_processed = preprocess(X_raw)

    # Save processed data for later use (e.g., API inference)
    save_processed(X_processed, y)

    # Train‑test split
    X_train, X_test, y_train, y_test = split_data(X_processed, y)

    # Model: XGBoost (gradient‑boosted trees) – robust for tabular churn data
    model = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_STATE,
        eval_metric="logloss",
        use_label_encoder=False,
    )
    model.fit(X_train, y_train)

    # Evaluation
    preds = model.predict(X_test)
    probas = model.predict_proba(X_test)[:, 1]
    print("--- Classification Report ---")
    print(classification_report(y_test, preds))
    print(f"ROC‑AUC: {roc_auc_score(y_test, probas):.4f}")

    # Persist the model and the preprocessing pipeline (ColumnTransformer stored inside model)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    # No separate encoder needed because pipeline is inside model; keep placeholder for compatibility
    joblib.dump(None, ENCODER_PATH)
    print(f"Model saved to {MODEL_PATH}")

if __name__ == "__main__":
    main()
