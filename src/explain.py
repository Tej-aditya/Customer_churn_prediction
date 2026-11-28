import joblib
import numpy as np
import pandas as pd
import shap
from pathlib import Path

from .config import MODEL_PATH, SHAP_DIR


def load_model():
    """Load the trained XGBoost model from disk."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


def compute_shap_values(instance: pd.DataFrame, model=None):
    """Compute SHAP values for a single pre‑processed instance.

    Parameters
    ----------
    instance : pd.DataFrame
        A single-row dataframe with the same feature columns used during training.
    model : optional
        If supplied, skip loading from disk.
    Returns
    -------
    dict
        Mapping of feature name to SHAP value.
    """
    model = model or load_model()
    # Use TreeExplainer for XGBoost
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(instance)
    # shap_vals shape: (1, n_features)
    shap_dict = dict(zip(instance.columns, shap_vals[0]))
    return shap_dict


def save_shap_plot(instance: pd.DataFrame, model=None):
    """Generate and save a force plot for the given instance.

    Returns the path to the saved PNG.
    """
    model = model or load_model()
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(instance)
    # Create force plot (requires matplotlib backend)
    shap.initjs()
    # Save to file
    SHAP_DIR.mkdir(parents=True, exist_ok=True)
    plot_path = SHAP_DIR / f"shap_{np.random.randint(0,1e9)}.png"
    shap.force_plot(explainer.expected_value, shap_vals, instance, matplotlib=True).savefig(plot_path)
    return plot_path
