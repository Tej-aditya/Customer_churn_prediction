import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from .config import RAW_DATA_PATH, PROCESSED_DATA_PATH, RANDOM_STATE


def load_raw_data() -> pd.DataFrame:
    """Load the raw CSV dataset.

    Returns
    -------
    pd.DataFrame
        The raw data as read from ``RAW_DATA_PATH``.
    """
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(f"Raw data file not found: {RAW_DATA_PATH}")
    return pd.read_csv(RAW_DATA_PATH)


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Enhanced preprocessing and feature engineering.

    Adds industry‑relevant temporal, usage and macro‑economic features before
    encoding. The function remains generic – it will only create a feature when
    the corresponding source columns exist in the input DataFrame.
    """
    # ---------------------------------------------------------------------
    # 1️⃣ Basic clean‑up
    # ---------------------------------------------------------------------
    df = df.rename(columns=lambda x: x.strip())

    # ---------------------------------------------------------------------
    # 2️⃣ Binary Yes/No → 1/0 conversion (keeps existing behaviour)
    # ---------------------------------------------------------------------
    binary_cols = [c for c in df.columns if df[c].dropna().isin(["Yes", "No"]).all()]
    for col in binary_cols:
        df[col] = df[col].map({"Yes": 1, "No": 0})

    # ---------------------------------------------------------------------
    # 3️⃣ Industry‑relevant engineered features (added only if columns exist)
    # ---------------------------------------------------------------------
    # Tenure‑to‑Monthly‑Charges ratio (already in original script) – guard against 0.
    if {"tenure", "MonthlyCharges"}.issubset(df.columns):
        df["tenure_charge_ratio"] = df["tenure"] / df["MonthlyCharges"].replace(0, pd.NA)

    # Average revenue per month (TotalCharges / tenure) – common KPI.
    if {"TotalCharges", "tenure"}.issubset(df.columns):
        df["avg_rev_per_month"] = df["TotalCharges"] / df["tenure"].replace(0, pd.NA)

    # Recent activity velocity: change in MonthlyCharges over the last 30 days.
    # This assumes columns like "MonthlyCharges_30d_ago" may be present.
    if {"MonthlyCharges", "MonthlyCharges_30d_ago"}.issubset(df.columns):
        df["monthly_charge_velocity"] = (
            df["MonthlyCharges"] - df["MonthlyCharges_30d_ago"]
        ) / df["MonthlyCharges_30d_ago"].replace(0, pd.NA)

    # Payment‑retry rate – proportion of payment attempts that required a retry.
    if {"PaymentAttempts", "PaymentRetries"}.issubset(df.columns):
        df["payment_retry_rate"] = df["PaymentRetries"] / df["PaymentAttempts"].replace(0, pd.NA)

    # Support‑ticket intensity (tickets per month of tenure).
    if {"SupportTickets", "tenure"}.issubset(df.columns):
        df["ticket_rate"] = df["SupportTickets"] / df["tenure"].replace(0, pd.NA)

    # ---------------------------------------------------------------------
    # 4️⃣ Optional macro‑economic indicator (unemployment rate).
    # ---------------------------------------------------------------------
    # If a column "UnemploymentRate" already exists (e.g., fetched externally), we keep it.
    # Otherwise we create a placeholder column with NaN that can be filled later.
    if "UnemploymentRate" not in df.columns:
        df["UnemploymentRate"] = pd.NA

    # ---------------------------------------------------------------------
    # 5️⃣ Missing‑value handling and encoding
    # ---------------------------------------------------------------------
    numeric_features = df.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = df.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    X_processed = preprocessor.fit_transform(df)
    cat_ohe = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    cat_features = cat_ohe.get_feature_names_out(categorical_features)
    feature_names = numeric_features + list(cat_features)
    X_df = pd.DataFrame(
        X_processed.toarray() if hasattr(X_processed, "toarray") else X_processed,
        columns=feature_names,
        index=df.index,
    )
    return X_df
    """Basic preprocessing and feature engineering.

    Parameters
    ----------
    df : pd.DataFrame
        Raw data.

    Returns
    -------
    pd.DataFrame
        Processed dataframe ready for modelling.
    """
    # Example generic steps – users can extend
    # 1. Trim whitespace from column names
    df = df.rename(columns=lambda x: x.strip())

    # 2. Convert binary "Yes/No" columns to 1/0
    binary_cols = [c for c in df.columns if df[c].dropna().isin(["Yes", "No"]).all()]
    for col in binary_cols:
        df[col] = df[col].map({"Yes": 1, "No": 0})

    # 3. Temporal feature: tenure to monthly charges ratio (if columns exist)
    if {"tenure", "MonthlyCharges"}.issubset(df.columns):
        df["tenure_charge_ratio"] = df["tenure"] / df["MonthlyCharges"].replace(0, np.nan)

    # 4. Fill missing numeric values with median, categorical with most_frequent
    numeric_features = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = df.select_dtypes(exclude=[np.number]).columns.tolist()

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    # Fit‑transform and return a DataFrame with feature names
    X_processed = preprocessor.fit_transform(df)
    # Get feature names from the transformer
    cat_ohe = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    cat_features = cat_ohe.get_feature_names_out(categorical_features)
    feature_names = numeric_features + list(cat_features)
    X_df = pd.DataFrame(X_processed.toarray() if hasattr(X_processed, "toarray") else X_processed,
                        columns=feature_names,
                        index=df.index)
    return X_df


def split_data(X: pd.DataFrame, y: pd.Series):
    """Train‑test split with a fixed random state."""
    return train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)


def save_processed(X: pd.DataFrame, y: pd.Series):
    """Persist processed data for quick re‑loading in later steps."""
    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    data = pd.concat([X, y.rename("target")], axis=1)
    data.to_parquet(PROCESSED_DATA_PATH, index=False)

