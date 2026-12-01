"""Universal schema-agnostic tabular churn pipeline."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from .config import MODEL_DIR, RANDOM_STATE

SAAS_PIPELINE_PATH = MODEL_DIR / "saas_churn_pipeline.pkl"
CUSTOM_PIPELINE_PATH = MODEL_DIR / "custom_churn_pipeline.pkl"

ID_COLUMN_CANDIDATES = {
    "customerid", "customer_id", "id", "rownumber", "row_number",
    "surname", "name", "userid", "user_id", "clientid", "client_id",
}

TARGET_COLUMN_CANDIDATES = [
    "churn", "exited", "target", "label", "is_churn", "churn_flag",
    "churned", "attrition", "attrition_flag",
]


def find_target_column(columns: list[str]) -> str | None:
    """Find a likely churn target column name (case-insensitive)."""
    lower_map = {c.strip().lower(): c for c in columns}
    for cand in TARGET_COLUMN_CANDIDATES:
        if cand in lower_map:
            return lower_map[cand]
    return None


def encode_binary_target(series: pd.Series) -> pd.Series:
    """Convert common binary churn target representations to 0/1."""
    if pd.api.types.is_numeric_dtype(series):
        return series
    mapping = {
        "yes": 1, "no": 0,
        "true": 1, "false": 0,
        "1": 1, "0": 0,
        "1.0": 1, "0.0": 0,
        "churn": 1, "churned": 1, "stayed": 0, "retained": 0,
        "attrited customer": 1, "existing customer": 0,
    }
    mapped = series.astype(str).str.strip().str.lower().map(mapping)
    return mapped


def drop_id_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Drop obvious identifier columns so they don't leak or overfit."""
    cols_to_drop = [
        c for c in df.columns
        if c.strip().lower() in ID_COLUMN_CANDIDATES
    ]
    return df.drop(columns=cols_to_drop, errors="ignore")


def train_universal_pipeline(
    df: pd.DataFrame,
    target_col: str,
    model_name: str = "Universal Churn Model",
    max_train_rows: int = 100_000,
) -> dict:
    """Train a self-contained sklearn+XGBoost pipeline on any tabular churn dataset."""
    df_clean = df.dropna(subset=[target_col]).copy()
    y = encode_binary_target(df_clean[target_col])
    valid_mask = y.notna()
    df_clean = df_clean.loc[valid_mask]
    y = y.loc[valid_mask].astype(int)

    if len(df_clean) < 20 or y.nunique() < 2:
        raise ValueError(
            "Dataset needs at least 20 valid rows and both churn/non-churn classes to train."
        )

    X = drop_id_columns(df_clean.drop(columns=[target_col]))
    feature_columns = list(X.columns)

    # Subsample if very large so interactive training remains fast
    if len(X) > max_train_rows:
        X_sample, _, y_sample, _ = train_test_split(
            X, y, train_size=max_train_rows, random_state=RANDOM_STATE, stratify=y
        )
    else:
        X_sample, y_sample = X, y

    numeric_cols = X_sample.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = [c for c in X_sample.columns if c not in numeric_cols]

    # Drop high-cardinality text columns (>50 unique values) from OHE to avoid memory explosion
    categorical_cols = [
        c for c in categorical_cols if X_sample[c].nunique(dropna=True) <= 50
    ]
    kept_features = numeric_cols + categorical_cols
    X_sample = X_sample[kept_features]

    transformers = []
    if numeric_cols:
        transformers.append((
            "num",
            SimpleImputer(strategy="median"),
            numeric_cols,
        ))
    if categorical_cols:
        transformers.append((
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            categorical_cols,
        ))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    clf = XGBClassifier(
        n_estimators=120,
        max_depth=5,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_STATE,
        eval_metric="logloss",
        n_jobs=-1,
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", clf),
    ])

    X_train, X_val, y_train, y_val = train_test_split(
        X_sample, y_sample, test_size=0.2, random_state=RANDOM_STATE, stratify=y_sample
    )
    pipeline.fit(X_train, y_train)
    val_probs = pipeline.predict_proba(X_val)[:, 1]
    roc_auc = float(roc_auc_score(y_val, val_probs))

    return {
        "pipeline": pipeline,
        "feature_columns": kept_features,
        "all_input_columns": feature_columns,
        "target_col": target_col,
        "roc_auc": roc_auc,
        "model_name": model_name,
    }


def save_pipeline_artifact(artifact: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path)
