import pandas as pd
from sklearn.cluster import KMeans
from pathlib import Path

from .config import PROCESSED_DATA_PATH, MODEL_DIR

def run_segmentation(k: int = 4, random_state: int = 42):
    """Load processed features, run K‑Means clustering, and persist cluster IDs.

    The resulting CSV contains two columns: the original index and the assigned
    cluster label.
    """
    if not PROCESSED_DATA_PATH.exists():
        raise FileNotFoundError(f"Processed data not found at {PROCESSED_DATA_PATH}")
    df = pd.read_parquet(PROCESSED_DATA_PATH)
    # Drop target column if present
    if "target" in df.columns:
        X = df.drop(columns=["target"])
    else:
        X = df
    kmeans = KMeans(n_clusters=k, random_state=random_state, n_init="auto")
    clusters = kmeans.fit_predict(X)
    out = pd.DataFrame({"index": df.index, "cluster": clusters})
    out_path = MODEL_DIR / "segments.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"Segmentation saved to {out_path}")

if __name__ == "__main__":
    run_segmentation()
