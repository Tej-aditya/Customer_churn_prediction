"""Prediction history logging (SQLite) and data drift detection (KS-test)."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from .config import BASE_DIR, MODEL_DIR

DB_PATH = BASE_DIR / "data" / "churn_history.db"
SAAS_BASELINE_PATH = MODEL_DIR / "saas_baseline.json"
TELCO_BASELINE_PATH = MODEL_DIR / "telco_baseline.json"


def init_db() -> None:
    """Ensure the SQLite history database and table exist."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                filename TEXT NOT NULL,
                model_used TEXT NOT NULL,
                total_rows INTEGER NOT NULL,
                churn_count INTEGER NOT NULL,
                churn_rate REAL NOT NULL,
                avg_prob REAL NOT NULL,
                high_risk_count INTEGER NOT NULL,
                revenue_at_risk REAL NOT NULL,
                roc_auc REAL,
                drift_status TEXT NOT NULL,
                drift_score REAL NOT NULL,
                drifted_features TEXT NOT NULL
            )
            """
        )
        conn.commit()


def log_prediction_run(
    *,
    filename: str,
    model_used: str,
    total_rows: int,
    churn_count: int,
    churn_rate: float,
    avg_prob: float,
    high_risk_count: int,
    revenue_at_risk: float,
    roc_auc: float | None,
    drift_status: str,
    drift_score: float,
    drifted_features: list[str],
) -> None:
    """Persist a scored batch summary to SQLite."""
    init_db()
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO prediction_runs (
                created_at, filename, model_used, total_rows, churn_count,
                churn_rate, avg_prob, high_risk_count, revenue_at_risk,
                roc_auc, drift_status, drift_score, drifted_features
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                filename,
                model_used,
                total_rows,
                churn_count,
                churn_rate,
                avg_prob,
                high_risk_count,
                revenue_at_risk,
                roc_auc,
                drift_status,
                drift_score,
                json.dumps(drifted_features),
            ),
        )
        conn.commit()


def get_prediction_history(limit: int = 50) -> list[dict]:
    """Fetch recent prediction runs ordered newest-first."""
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM prediction_runs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    result = []
    for r in rows:
        item = dict(r)
        try:
            item["drifted_features"] = json.loads(item["drifted_features"])
        except Exception:
            item["drifted_features"] = []
        result.append(item)
    return result


def save_baseline_sample(df: pd.DataFrame, path: Path, sample_size: int = 300) -> None:
    """Save a compact numeric feature sample for KS-test drift detection."""
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    sample_df = df[numeric_cols].dropna()
    if len(sample_df) > sample_size:
        sample_df = sample_df.sample(n=sample_size, random_state=42)
    payload = {col: sample_df[col].round(4).tolist() for col in numeric_cols if len(sample_df[col]) > 0}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def compute_drift_report(df_incoming: pd.DataFrame, baseline_path: Path | None) -> dict:
    """Compare incoming numeric feature distributions against baseline via 2-sample KS test."""
    if baseline_path is None or not baseline_path.exists():
        return {
            "status": "Baseline N/A",
            "score": 0.0,
            "drifted_features": [],
            "checked_features": 0,
        }

    try:
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    except Exception:
        return {
            "status": "Baseline N/A",
            "score": 0.0,
            "drifted_features": [],
            "checked_features": 0,
        }

    drifted = []
    ks_scores = []
    checked = 0

    for col, ref_vals in baseline.items():
        if col not in df_incoming.columns or not ref_vals:
            continue
        inc_vals = pd.to_numeric(df_incoming[col], errors="coerce").dropna().values
        if len(inc_vals) < 15:
            continue
        if len(inc_vals) > 1000:
            rng = np.random.default_rng(42)
            inc_vals = rng.choice(inc_vals, size=1000, replace=False)

        stat, p_val = ks_2samp(ref_vals, inc_vals)
        checked += 1
        ks_scores.append(float(stat))
        if stat >= 0.25 and p_val < 0.01:
            drifted.append(col)

    if checked == 0:
        return {
            "status": "Stable",
            "score": 0.0,
            "drifted_features": [],
            "checked_features": 0,
        }

    avg_ks = round(float(np.mean(ks_scores)), 3)
    drift_ratio = len(drifted) / checked
    if drift_ratio >= 0.3:
        status = "High Drift"
    elif len(drifted) >= 1:
        status = "Moderate Drift"
    else:
        status = "Stable"

    return {
        "status": status,
        "score": avg_ks,
        "drifted_features": drifted,
        "checked_features": checked,
    }
