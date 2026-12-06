from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import joblib
import pandas as pd
import shap
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, UploadFile, File, Form
from fastapi.responses import JSONResponse, HTMLResponse, FileResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

import io
import numpy as np
from src.config import MODEL_PATH, ENCODER_PATH, PROCESSED_DATA_PATH
from src.explain import compute_shap_values, save_shap_plot, explain_instance_top_drivers
from src.preprocessing import preprocess
from src.universal_pipeline import (
    SAAS_PIPELINE_PATH,
    CUSTOM_PIPELINE_PATH,
    find_target_column,
    encode_binary_target,
    train_universal_pipeline,
    save_pipeline_artifact,
)
from src.monitor import (
    log_prediction_run,
    get_prediction_history,
    compute_drift_report,
    SAAS_BASELINE_PATH,
    TELCO_BASELINE_PATH,
)
from src.registry import (
    get_registry_models,
    benchmark_and_register,
    promote_version,
)

app = FastAPI(title="Customer Churn Prediction API")

templates = Jinja2Templates(directory=str(Path(__file__).resolve().parent / "templates"))

class PredictionRequest(BaseModel):
    # Accept raw feature values as a dict
    features: dict

def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}")
    return joblib.load(MODEL_PATH)

def load_encoder():
    if not ENCODER_PATH.exists():
        raise FileNotFoundError(f"Encoder not found at {ENCODER_PATH}")
    return joblib.load(ENCODER_PATH)

def preprocess_input(raw_features: dict) -> pd.DataFrame:
    df = pd.DataFrame([raw_features])
    encoder = load_encoder()
    X = preprocess(df, preprocessor=encoder)
    return X

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

REVENUE_COLUMN_CANDIDATES = ["MonthlyCharges", "Total Spend", "TotalCharges", "Balance", "EstimatedSalary"]

TELCO_REQUIRED_COLUMNS = [
    "tenure", "MonthlyCharges", "Contract", "PaymentMethod", "SeniorCitizen",
    "Partner", "Dependents", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "PaperlessBilling", "TotalCharges",
]

LAST_PREDICTIONS_PATH = Path(__file__).resolve().parents[1] / "data" / "last_predictions.csv"
LAST_HIGH_RISK_PATH = Path(__file__).resolve().parents[1] / "data" / "last_high_risk_predictions.csv"


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """Render a simple upload page."""
    return templates.TemplateResponse(request=request, name="index.html")


@app.get("/simulator", response_class=HTMLResponse)
async def simulator_page(request: Request):
    """Render the interactive single-customer What-If Churn Simulator."""
    return templates.TemplateResponse(request=request, name="simulator.html")


@app.get("/history", response_class=HTMLResponse)
async def history_page(request: Request):
    """Render Prediction History & Data Drift Monitor."""
    runs = get_prediction_history(limit=50)
    total_runs = len(runs)
    total_customers = sum(r["total_rows"] for r in runs)
    avg_churn_rate = round(sum(r["churn_rate"] for r in runs) / total_runs, 1) if total_runs else 0.0
    drift_alerts = sum(1 for r in runs if r["drift_status"] in ("Moderate Drift", "High Drift"))

    ordered = list(reversed(runs))
    trend_labels = [f"#{r['id']} {r['filename'][:16]}" for r in ordered]
    trend_churn = [r["churn_rate"] for r in ordered]
    trend_drift = [r["drift_score"] for r in ordered]

    return templates.TemplateResponse(
        request=request,
        name="history.html",
        context={
            "runs": runs,
            "summary": {
                "total_runs": total_runs,
                "total_customers": f"{total_customers:,}",
                "avg_churn_rate": avg_churn_rate,
                "drift_alerts": drift_alerts,
            },
            "trend_labels": trend_labels,
            "trend_churn": trend_churn,
            "trend_drift": trend_drift,
        },
    )


@app.get("/registry", response_class=HTMLResponse)
async def registry_page(request: Request, msg: str | None = None):
    """Render the Champion vs. Challenger Model Registry."""
    models = get_registry_models()
    return templates.TemplateResponse(
        request=request,
        name="registry.html",
        context={"models": models, "message": msg},
    )


@app.post("/registry/retrain", response_class=HTMLResponse)
async def registry_retrain(
    request: Request,
    file: UploadFile = File(...),
    schema_key: str = Form("auto"),
):
    """Train & benchmark 3 Challenger models on an uploaded labeled CSV."""
    if not file.filename.lower().endswith(".csv"):
        return templates.TemplateResponse(
            request=request,
            name="registry.html",
            context={"models": get_registry_models(), "error": "Please upload a .csv file."},
            status_code=400,
        )

    contents = await file.read()
    try:
        text = contents.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = contents.decode("utf-16", errors="replace")

    try:
        df_raw = pd.read_csv(io.StringIO(text))
        df_raw.columns = [c.strip() for c in df_raw.columns]
    except Exception as e:
        return templates.TemplateResponse(
            request=request,
            name="registry.html",
            context={"models": get_registry_models(), "error": f"CSV parse error: {e}"},
            status_code=400,
        )

    target_col = find_target_column(list(df_raw.columns))
    if target_col is None:
        return templates.TemplateResponse(
            request=request,
            name="registry.html",
            context={
                "models": get_registry_models(),
                "error": "No target column (e.g. 'Churn' or 'Exited') found in CSV.",
            },
            status_code=400,
        )

    resolved_key = schema_key
    if schema_key == "auto":
        if SAAS_PIPELINE_PATH.exists():
            saas_cols = set(joblib.load(SAAS_PIPELINE_PATH)["feature_columns"])
            resolved_key = "saas" if saas_cols.issubset(set(df_raw.columns)) else "custom"
        else:
            resolved_key = "custom"

    try:
        result = benchmark_and_register(df_raw, target_col=target_col, schema_key=resolved_key)
    except Exception as e:
        return templates.TemplateResponse(
            request=request,
            name="registry.html",
            context={"models": get_registry_models(), "error": f"Retrain failed: {e}"},
            status_code=400,
        )

    return templates.TemplateResponse(
        request=request,
        name="registry.html",
        context={
            "models": get_registry_models(),
            "benchmark_result": result,
        },
    )


@app.post("/registry/promote/{model_id}")
async def registry_promote(model_id: int):
    """Promote or roll back to a specific registered model version."""
    try:
        promote_version(model_id)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    return RedirectResponse(url="/registry?msg=Model+version+promoted+to+Champion", status_code=303)


class SimulateRequest(BaseModel):
    schema_type: str  # "saas" or "telco"
    features: dict


def _build_recommendations(schema_type: str, features: dict, prob: float) -> list[str]:
    recs = []
    if schema_type == "saas":
        if float(features.get("Support Calls", 0)) >= 4:
            recs.append("High support call volume detected: assign a dedicated Customer Success Manager for proactive issue resolution.")
        if float(features.get("Payment Delay", 0)) >= 10:
            recs.append("Payment delay is elevated: enable automated billing reminders or offer flexible payment dates.")
        if str(features.get("Contract Length", "")) == "Monthly":
            recs.append("Monthly contract increases churn exposure: incentivize an Annual or Quarterly plan with a 15% loyalty discount.")
        if float(features.get("Usage Frequency", 10)) <= 8:
            recs.append("Low product usage: trigger an automated onboarding/feature-adoption email sequence.")
    else:
        if str(features.get("Contract", "")) == "Month-to-month":
            recs.append("Month-to-month contract: offer a 1-year or 2-year bundle discount to lock in retention.")
        if float(features.get("tenure", 12)) < 12:
            recs.append("Early-tenure customer (<12 months): schedule a 90-day check-in and welcome perks.")
        if str(features.get("TechSupport", "0")) in ("0", "No"):
            recs.append("No Tech Support add-on: offer a complimentary 3-month Tech Support trial.")
        if str(features.get("PaymentMethod", "")) == "Electronic check":
            recs.append("Electronic check users churn at higher rates: promote autopay via credit card or bank transfer.")

    if not recs:
        if prob >= 0.7:
            recs.append("Customer is in the High Risk tier: prioritize immediate retention outreach with a targeted loyalty offer.")
        elif prob >= 0.4:
            recs.append("Moderate churn risk: monitor engagement over the next 14 days and send a satisfaction pulse survey.")
        else:
            recs.append("Customer shows strong retention signals: ideal candidate for referral or upsell campaigns.")
    return recs


@app.post("/api/simulate")
async def simulate_customer(req: SimulateRequest):
    """Run live single-customer prediction for the What-If Simulator."""
    try:
        if req.schema_type == "saas":
            if not SAAS_PIPELINE_PATH.exists():
                raise HTTPException(status_code=404, detail="SaaS model not trained yet")
            art = joblib.load(SAAS_PIPELINE_PATH)
            df_one = pd.DataFrame([req.features])
            probs, preds, model_used, _ = _predict_with_artifact(df_one, art)
            prob = float(probs[0])
            pred = int(preds[0])
        elif req.schema_type == "telco":
            df_one = pd.DataFrame([req.features])
            encoder = load_encoder()
            X_proc = preprocess(df_one, preprocessor=encoder)
            model = load_model()
            prob = float(model.predict_proba(X_proc)[:, 1][0])
            pred = int(prob >= 0.5)
            model_used = "Telco Churn Model (XGBoost)"
        else:
            raise HTTPException(status_code=400, detail="Unsupported schema_type")

        risk_level = "High Risk" if prob >= 0.7 else ("Medium Risk" if prob >= 0.4 else "Low Risk")
        recs = _build_recommendations(req.schema_type, req.features, prob)
        return {
            "probability": round(prob, 4),
            "probability_pct": round(prob * 100, 1),
            "prediction": pred,
            "risk_level": risk_level,
            "model_used": model_used,
            "recommendations": recs,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/sample_csv")
async def download_sample_csv():
    """Download the sample CSV template."""
    sample_path = Path(__file__).resolve().parents[1] / "sample.csv"
    if not sample_path.exists():
        raise HTTPException(status_code=404, detail="Sample CSV not found")
    return FileResponse(path=sample_path, filename="sample.csv", media_type="text/csv")


@app.get("/download_predictions")
async def download_predictions(risk: str | None = None):
    """Download the full predictions CSV (or high-risk subset) from the latest run."""
    if risk == "high":
        if not LAST_HIGH_RISK_PATH.exists():
            raise HTTPException(status_code=404, detail="No high-risk predictions available yet")
        return FileResponse(
            path=LAST_HIGH_RISK_PATH,
            filename="high_risk_churn_predictions.csv",
            media_type="text/csv",
        )
    if not LAST_PREDICTIONS_PATH.exists():
        raise HTTPException(status_code=404, detail="No predictions available to download yet")
    return FileResponse(
        path=LAST_PREDICTIONS_PATH,
        filename="churn_predictions.csv",
        media_type="text/csv",
    )


def _extract_top_features(model_or_pipeline, fallback_names: list[str] | None = None, top_k: int = 8) -> dict:
    """Extract top K feature importances for Chart.js visualization."""
    try:
        if hasattr(model_or_pipeline, "named_steps"):
            prep = model_or_pipeline.named_steps["preprocessor"]
            clf = model_or_pipeline.named_steps["classifier"]
            importances = clf.feature_importances_
            try:
                names = list(prep.get_feature_names_out())
                names = [n.split("__", 1)[-1] for n in names]
            except Exception:
                names = fallback_names or [f"Feature {i}" for i in range(len(importances))]
        else:
            clf = model_or_pipeline
            importances = clf.feature_importances_
            names = list(getattr(clf, "feature_names_in_", fallback_names or []))
            if not names:
                names = [f"Feature {i}" for i in range(len(importances))]

        pairs = sorted(zip(names, importances), key=lambda x: x[1], reverse=True)[:top_k]
        return {
            "labels": [p[0] for p in pairs],
            "values": [round(float(p[1]) * 100, 2) for p in pairs],
        }
    except Exception:
        return {"labels": [], "values": []}


def _predict_with_artifact(df_raw: pd.DataFrame, artifact: dict) -> tuple[np.ndarray, np.ndarray, str, dict]:
    feature_cols = artifact["feature_columns"]
    pipeline = artifact["pipeline"]
    X = df_raw[feature_cols]
    probs = pipeline.predict_proba(X)[:, 1]
    preds = (probs >= 0.5).astype(int)
    top_features = _extract_top_features(pipeline, fallback_names=feature_cols)
    return probs, preds, artifact.get("model_name", "Universal Churn Model"), top_features


@app.get("/api/explain_row/{row_idx}")
async def explain_row(row_idx: int):
    """Compute per-customer SHAP reason codes for a row from the latest predictions."""
    if not LAST_PREDICTIONS_PATH.exists():
        raise HTTPException(status_code=404, detail="No predictions found")
    df_all = pd.read_csv(LAST_PREDICTIONS_PATH)
    if row_idx < 0 or row_idx >= len(df_all):
        raise HTTPException(status_code=404, detail="Row index out of range")

    row_full = df_all.iloc[[row_idx]].copy()
    prob = float(row_full["churn_probability"].iloc[0])
    risk_level = str(row_full["risk_level"].iloc[0])

    drop_pred_cols = ["churn_probability", "prediction", "risk_level", "Churn"]
    row_features = row_full.drop(columns=drop_pred_cols, errors="ignore")
    cols_set = set(row_features.columns)

    try:
        if set(TELCO_REQUIRED_COLUMNS).issubset(cols_set):
            encoder = load_encoder()
            X_proc = preprocess(row_features, preprocessor=encoder)
            model = load_model()
            drivers = explain_instance_top_drivers(X_proc, model, top_k=6)
        elif SAAS_PIPELINE_PATH.exists() and set(
            (saas_art := joblib.load(SAAS_PIPELINE_PATH))["feature_columns"]
        ).issubset(cols_set):
            X_row = row_features[saas_art["feature_columns"]]
            drivers = explain_instance_top_drivers(X_row, saas_art["pipeline"], top_k=6)
        elif CUSTOM_PIPELINE_PATH.exists() and set(
            (custom_art := joblib.load(CUSTOM_PIPELINE_PATH))["feature_columns"]
        ).issubset(cols_set):
            X_row = row_features[custom_art["feature_columns"]]
            drivers = explain_instance_top_drivers(X_row, custom_art["pipeline"], top_k=6)
        else:
            drivers = []
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not explain row: {e}")

    return {
        "row_idx": row_idx,
        "probability_pct": round(prob * 100, 1),
        "risk_level": risk_level,
        "drivers": drivers,
    }


@app.post("/predict_csv", response_class=HTMLResponse)
async def predict_csv(request: Request, file: UploadFile = File(...)):
    """Accept any customer churn CSV file, run predictions, and display results."""
    if not file.filename.lower().endswith(".csv"):
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={"error": "Invalid file type. Please upload a .csv file."},
            status_code=400,
        )

    contents = await file.read()
    try:
        text = contents.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = contents.decode("utf-16", errors="replace")

    try:
        df_raw = pd.read_csv(io.StringIO(text))
    except Exception as e:
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={"error": f"Could not parse CSV file: {e}"},
            status_code=400,
        )

    if df_raw.empty:
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={"error": "The uploaded CSV file is empty."},
            status_code=400,
        )

    df_raw.columns = [c.strip() for c in df_raw.columns]
    cols_set = set(df_raw.columns)

    baseline_path = None
    try:
        # 1. Check Telco schema
        if set(TELCO_REQUIRED_COLUMNS).issubset(cols_set):
            X_raw = df_raw.drop(columns=["Churn"], errors="ignore")
            encoder = load_encoder()
            X_processed = preprocess(X_raw, preprocessor=encoder)
            model = load_model()
            probs = model.predict_proba(X_processed)[:, 1]
            preds = (probs >= 0.5).astype(int)
            model_used = "Telco Churn Model (XGBoost)"
            top_features = _extract_top_features(model, fallback_names=list(X_processed.columns))
            baseline_path = TELCO_BASELINE_PATH

        # 2. Check SaaS / Subscription Master schema
        elif SAAS_PIPELINE_PATH.exists() and set(
            (saas_art := joblib.load(SAAS_PIPELINE_PATH))["feature_columns"]
        ).issubset(cols_set):
            probs, preds, model_used, top_features = _predict_with_artifact(df_raw, saas_art)
            baseline_path = SAAS_BASELINE_PATH

        # 3. Check previously auto-trained custom schema
        elif CUSTOM_PIPELINE_PATH.exists() and set(
            (custom_art := joblib.load(CUSTOM_PIPELINE_PATH))["feature_columns"]
        ).issubset(cols_set):
            probs, preds, model_used, top_features = _predict_with_artifact(df_raw, custom_art)

        # 4. Dynamic Auto-Train on any new churn dataset that includes a target column
        else:
            target_col = find_target_column(list(df_raw.columns))
            if target_col is None:
                return templates.TemplateResponse(
                    request=request,
                    name="index.html",
                    context={
                        "error": (
                            "Unrecognized CSV schema and no target column (e.g. 'Churn' or 'Exited') found. "
                            "Upload a Telco or Subscription/SaaS CSV, or include a target column so the app can auto-train on your dataset."
                        )
                    },
                    status_code=400,
                )
            artifact = train_universal_pipeline(
                df_raw,
                target_col=target_col,
                model_name=f"Auto-Trained XGBoost (target: {target_col})",
            )
            save_pipeline_artifact(artifact, CUSTOM_PIPELINE_PATH)
            probs, preds, model_used, top_features = _predict_with_artifact(df_raw, artifact)
            model_used = f"{model_used} · Val AUC: {artifact['roc_auc']:.3f}"

    except Exception as e:
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={"error": f"Prediction failed: {e}"},
            status_code=400,
        )

    risk_levels = np.where(
        probs >= 0.7, "High Risk", np.where(probs >= 0.4, "Medium Risk", "Low Risk")
    )

    result_df = df_raw.copy()
    result_df["churn_probability"] = np.round(probs, 4)
    result_df["prediction"] = preds
    result_df["risk_level"] = risk_levels

    # Save full predictions and high-risk subset for download
    LAST_PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(LAST_PREDICTIONS_PATH, index=False)
    high_risk_df = result_df[result_df["risk_level"] == "High Risk"]
    high_risk_df.to_csv(LAST_HIGH_RISK_PATH, index=False)

    total_rows = len(result_df)
    churn_count = int(preds.sum())
    high_risk_count = int((risk_levels == "High Risk").sum())
    med_risk_count = int((risk_levels == "Medium Risk").sum())
    low_risk_count = int((risk_levels == "Low Risk").sum())
    churn_rate = round((churn_count / total_rows) * 100, 1) if total_rows else 0.0
    avg_prob = round(float(probs.mean()) * 100, 1) if total_rows else 0.0

    # Probability histogram bins: 0-20%, 20-40%, 40-60%, 60-80%, 80-100%
    hist_counts, _ = np.histogram(probs, bins=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0001])

    # Revenue-at-Risk calculation
    revenue_col_name = next((c for c in REVENUE_COLUMN_CANDIDATES if c in df_raw.columns), None)
    revenue_at_risk = 0.0
    if revenue_col_name is not None:
        rev_series = pd.to_numeric(df_raw[revenue_col_name], errors="coerce").fillna(0.0)
        revenue_at_risk = float(rev_series[preds == 1].sum())

    # Live Batch Evaluation Scorecard (if ground-truth target column is present)
    batch_metrics = None
    gt_col = find_target_column(list(df_raw.columns))
    if gt_col is not None:
        y_true = encode_binary_target(df_raw[gt_col])
        valid = y_true.notna()
        if valid.sum() >= 10 and y_true[valid].nunique() == 2:
            yt = y_true[valid].astype(int)
            yp = preds[valid.values]
            yprob = probs[valid.values]
            batch_metrics = {
                "target_col": gt_col,
                "accuracy": round(float(accuracy_score(yt, yp)) * 100, 1),
                "precision": round(float(precision_score(yt, yp, zero_division=0)) * 100, 1),
                "recall": round(float(recall_score(yt, yp, zero_division=0)) * 100, 1),
                "f1": round(float(f1_score(yt, yp, zero_division=0)) * 100, 1),
                "roc_auc": round(float(roc_auc_score(yt, yprob)), 4),
            }

    drift_report = compute_drift_report(df_raw, baseline_path)
    log_prediction_run(
        filename=file.filename or "uploaded.csv",
        model_used=model_used,
        total_rows=total_rows,
        churn_count=churn_count,
        churn_rate=churn_rate,
        avg_prob=avg_prob,
        high_risk_count=high_risk_count,
        revenue_at_risk=round(revenue_at_risk, 2),
        roc_auc=batch_metrics["roc_auc"] if batch_metrics else None,
        drift_status=drift_report["status"],
        drift_score=drift_report["score"],
        drifted_features=drift_report["drifted_features"],
    )

    preview_df = result_df.head(150).fillna("—")
    preview_cols = list(preview_df.columns)
    preview_rows = preview_df.to_dict(orient="records")

    return templates.TemplateResponse(
        request=request,
        name="results.html",
        context={
            "filename": file.filename,
            "preview_cols": preview_cols,
            "preview_rows": preview_rows,
            "total_rows": f"{total_rows:,}",
            "churn_count": f"{churn_count:,}",
            "churn_count_raw": churn_count,
            "high_risk_count": f"{high_risk_count:,}",
            "churn_rate": churn_rate,
            "avg_prob": avg_prob,
            "revenue_at_risk": round(revenue_at_risk, 2),
            "revenue_at_risk_fmt": f"${revenue_at_risk:,.0f}",
            "revenue_col_name": revenue_col_name,
            "batch_metrics": batch_metrics,
            "drift_report": drift_report,
            "model_used": model_used,
            "preview_truncated": total_rows > 150,
            "risk_counts": [high_risk_count, med_risk_count, low_risk_count],
            "hist_counts": [int(x) for x in hist_counts],
            "top_features": top_features,
        },
    )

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


