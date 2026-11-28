import pathlib

# Base directory of the project
BASE_DIR = pathlib.Path(__file__).resolve().parents[2]

# Data directories
RAW_DATA_PATH = BASE_DIR / "data" / "churn_data.csv"
PROCESSED_DATA_PATH = BASE_DIR / "data" / "processed.parquet"

# Model artifacts
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "churn_model.pkl"
ENCODER_PATH = MODEL_DIR / "encoder.pkl"

# SHAP artifacts
SHAP_DIR = BASE_DIR / "shap"  # store SHAP values / plots

# Monitoring thresholds
DRIFT_THRESHOLD = 0.2  # example value for population drift detection
PERFORMANCE_DROP_THRESHOLD = 0.05  # 5% drop triggers retraining

# Misc
RANDOM_STATE = 42
