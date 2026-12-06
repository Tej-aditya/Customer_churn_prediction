"""Champion vs. Challenger Model Registry and Multi-Model Benchmarking."""
from __future__ import annotations

import json
import shutil
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from .config import MODEL_DIR, MODEL_PATH, RANDOM_STATE
from .monitor import DB_PATH, SAAS_BASELINE_PATH, TELCO_BASELINE_PATH, save_baseline_sample
from .universal_pipeline import (
    CUSTOM_PIPELINE_PATH,
    SAAS_PIPELINE_PATH,
    drop_id_columns,
    encode_binary_target,
    save_pipeline_artifact,
)

REGISTRY_DIR = MODEL_DIR / "registry"


def init_registry_db() -> None:
    """Create model_registry table if it does not exist."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS model_registry (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                version TEXT NOT NULL,
                created_at TEXT NOT NULL,
                schema_key TEXT NOT NULL,
                algorithm TEXT NOT NULL,
                roc_auc REAL NOT NULL,
                f1_score REAL NOT NULL,
                accuracy REAL NOT NULL,
                train_rows INTEGER NOT NULL,
                artifact_path TEXT NOT NULL,
                baseline_path TEXT,
                is_champion INTEGER NOT NULL DEFAULT 0,
                notes TEXT NOT NULL
            )
            """
        )
        conn.commit()


def seed_initial_champions() -> None:
    """Register pre-trained SaaS and Telco models if registry is empty."""
    init_registry_db()
    with sqlite3.connect(DB_PATH) as conn:
        count = conn.execute("SELECT COUNT(*) FROM model_registry").fetchone()[0]
        if count > 0:
            return

        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        if SAAS_PIPELINE_PATH.exists():
            conn.execute(
                """
                INSERT INTO model_registry (
                    version, created_at, schema_key, algorithm, roc_auc, f1_score,
                    accuracy, train_rows, artifact_path, baseline_path, is_champion, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "v1", now, "saas", "XGBoost", 1.0, 1.0, 1.0, 440832,
                    str(SAAS_PIPELINE_PATH), str(SAAS_BASELINE_PATH), 1,
                    "Pre-trained Subscription/SaaS Champion",
                ),
            )
        if MODEL_PATH.exists():
            conn.execute(
                """
                INSERT INTO model_registry (
                    version, created_at, schema_key, algorithm, roc_auc, f1_score,
                    accuracy, train_rows, artifact_path, baseline_path, is_champion, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "v1", now, "telco", "XGBoost", 0.706, 0.54, 0.64, 1000,
                    str(MODEL_PATH), str(TELCO_BASELINE_PATH), 1,
                    "Pre-trained Telco Champion",
                ),
            )
        conn.commit()


def get_registry_models() -> list[dict]:
    """Return all registered models ordered newest-first."""
    seed_initial_champions()
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM model_registry ORDER BY id DESC").fetchall()
    return [dict(r) for r in rows]


def _next_version(schema_key: str) -> str:
    with sqlite3.connect(DB_PATH) as conn:
        count = conn.execute(
            "SELECT COUNT(*) FROM model_registry WHERE schema_key = ?", (schema_key,)
        ).fetchone()[0]
    return f"v{count + 1}"


def _build_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    transformers = []
    if numeric_cols:
        transformers.append((
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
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
    return ColumnTransformer(transformers=transformers, remainder="drop")


def benchmark_and_register(
    df: pd.DataFrame,
    target_col: str,
    schema_key: str = "custom",
    max_train_rows: int = 50_000,
) -> dict:
    """Train 3 Challenger models (XGBoost, RandomForest, LogisticRegression), benchmark them,
    and promote the winner to Champion if it beats the current Champion's ROC-AUC."""
    seed_initial_champions()

    df_clean = df.dropna(subset=[target_col]).copy()
    y = encode_binary_target(df_clean[target_col])
    valid_mask = y.notna()
    df_clean = df_clean.loc[valid_mask]
    y = y.loc[valid_mask].astype(int)

    if len(df_clean) < 30 or y.nunique() < 2:
        raise ValueError("Need at least 30 valid rows with both churn and non-churn classes.")

    X = drop_id_columns(df_clean.drop(columns=[target_col]))
    if len(X) > max_train_rows:
        X_sample, _, y_sample, _ = train_test_split(
            X, y, train_size=max_train_rows, random_state=RANDOM_STATE, stratify=y
        )
    else:
        X_sample, y_sample = X, y

    numeric_cols = X_sample.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = [
        c for c in X_sample.columns
        if c not in numeric_cols and X_sample[c].nunique(dropna=True) <= 50
    ]
    kept_features = numeric_cols + categorical_cols
    X_sample = X_sample[kept_features]

    X_train, X_val, y_train, y_val = train_test_split(
        X_sample, y_sample, test_size=0.2, random_state=RANDOM_STATE, stratify=y_sample
    )

    candidates = [
        (
            "XGBoost",
            XGBClassifier(
                n_estimators=120, max_depth=5, learning_rate=0.08,
                subsample=0.8, colsample_bytree=0.8,
                random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=-1,
            ),
        ),
        (
            "RandomForest",
            RandomForestClassifier(
                n_estimators=120, max_depth=10, random_state=RANDOM_STATE, n_jobs=-1
            ),
        ),
        (
            "LogisticRegression",
            LogisticRegression(max_iter=500, random_state=RANDOM_STATE),
        ),
    ]

    leaderboard = []
    best_entry = None

    for algo_name, clf in candidates:
        prep = _build_preprocessor(numeric_cols, categorical_cols)
        pipe = Pipeline([("preprocessor", prep), ("classifier", clf)])
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

        val_probs = pipe.predict_proba(X_val)[:, 1]
        val_preds = (val_probs >= 0.5).astype(int)
        auc = round(float(roc_auc_score(y_val, val_probs)), 4)
        f1 = round(float(f1_score(y_val, val_preds, zero_division=0)), 4)
        acc = round(float(accuracy_score(y_val, val_preds)), 4)

        entry = {
            "algorithm": algo_name,
            "roc_auc": auc,
            "f1_score": f1,
            "accuracy": acc,
            "train_ms": elapsed_ms,
            "pipeline": pipe,
        }
        leaderboard.append(entry)

    leaderboard.sort(key=lambda x: (x["roc_auc"], x["f1_score"]), reverse=True)
    best_entry = leaderboard[0]

    # Check current Champion for this schema_key
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        champ = conn.execute(
            "SELECT * FROM model_registry WHERE schema_key = ? AND is_champion = 1 ORDER BY id DESC LIMIT 1",
            (schema_key,),
        ).fetchone()

    champ_auc = float(champ["roc_auc"]) if champ else -1.0
    promoted = best_entry["roc_auc"] >= champ_auc

    version = _next_version(schema_key)
    REGISTRY_DIR.mkdir(parents=True, exist_ok=True)
    artifact_path = REGISTRY_DIR / f"{schema_key}_{version}.pkl"
    baseline_path = REGISTRY_DIR / f"{schema_key}_{version}_baseline.json"

    artifact = {
        "pipeline": best_entry["pipeline"],
        "feature_columns": kept_features,
        "all_input_columns": list(X.columns),
        "target_col": target_col,
        "roc_auc": best_entry["roc_auc"],
        "model_name": f"{best_entry['algorithm']} {version} ({schema_key})",
    }
    save_pipeline_artifact(artifact, artifact_path)
    save_baseline_sample(X_sample, baseline_path)

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    notes = (
        f"Promoted to Champion (AUC {best_entry['roc_auc']} >= {champ_auc})"
        if (promoted and champ)
        else ("Initial Champion" if promoted else f"Kept as Challenger (AUC {best_entry['roc_auc']} < Champion {champ_auc})")
    )

    with sqlite3.connect(DB_PATH) as conn:
        if promoted:
            conn.execute(
                "UPDATE model_registry SET is_champion = 0 WHERE schema_key = ?",
                (schema_key,),
            )
        conn.execute(
            """
            INSERT INTO model_registry (
                version, created_at, schema_key, algorithm, roc_auc, f1_score,
                accuracy, train_rows, artifact_path, baseline_path, is_champion, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                version, now, schema_key, best_entry["algorithm"],
                best_entry["roc_auc"], best_entry["f1_score"], best_entry["accuracy"],
                len(X_sample), str(artifact_path), str(baseline_path),
                1 if promoted else 0, notes,
            ),
        )
        conn.commit()

    # Sync active serving artifact if promoted
    if promoted:
        if schema_key == "saas":
            shutil.copyfile(artifact_path, SAAS_PIPELINE_PATH)
            shutil.copyfile(baseline_path, SAAS_BASELINE_PATH)
        elif schema_key == "custom":
            shutil.copyfile(artifact_path, CUSTOM_PIPELINE_PATH)

    return {
        "version": version,
        "schema_key": schema_key,
        "promoted": promoted,
        "notes": notes,
        "champion_auc_before": champ_auc if champ else None,
        "leaderboard": [
            {k: v for k, v in item.items() if k != "pipeline"}
            for item in leaderboard
        ],
    }


def promote_version(model_id: int) -> dict:
    """Promote/rollback a specific registered model version to active Champion."""
    seed_initial_champions()
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM model_registry WHERE id = ?", (model_id,)
        ).fetchone()
        if not row:
            raise ValueError("Model version not found")
        row_dict = dict(row)
        schema_key = row_dict["schema_key"]
        artifact_path = Path(row_dict["artifact_path"])
        baseline_path = Path(row_dict["baseline_path"]) if row_dict["baseline_path"] else None

        if not artifact_path.exists():
            raise FileNotFoundError(f"Artifact file missing: {artifact_path}")

        conn.execute(
            "UPDATE model_registry SET is_champion = 0 WHERE schema_key = ?",
            (schema_key,),
        )
        conn.execute(
            "UPDATE model_registry SET is_champion = 1 WHERE id = ?",
            (model_id,),
        )
        conn.commit()

    if schema_key == "saas" and artifact_path.resolve() != SAAS_PIPELINE_PATH.resolve():
        shutil.copyfile(artifact_path, SAAS_PIPELINE_PATH)
        if baseline_path and baseline_path.exists():
            shutil.copyfile(baseline_path, SAAS_BASELINE_PATH)
    elif schema_key == "custom" and artifact_path.resolve() != CUSTOM_PIPELINE_PATH.resolve():
        shutil.copyfile(artifact_path, CUSTOM_PIPELINE_PATH)

    return row_dict
