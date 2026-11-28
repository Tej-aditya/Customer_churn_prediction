# Customer Churn Predictive Analytics

## Overview
This repository contains a **complete end‑to‑end pipeline** for predicting customer churn, suitable as a final‑year project. It follows modern industry practices:

1. **Data ingestion & preprocessing** – robust handling of missing values, categorical encoding, and feature engineering.
2. **Model training** – uses both classical (Logistic Regression, Random Forest) and state‑of‑the‑art gradient‑boosted trees (XGBoost) with hyper‑parameter tuning.
3. **Explainability** – SHAP values are computed to interpret why a customer is predicted to churn.
4. **Model monitoring** – drift detection (population and performance) is built into the API.
5. **Deployment** – a lightweight FastAPI service wrapped in Docker for easy deployment.

## Project Structure
```
customer_churn_project/
├─ data/                 # place your raw CSV here (e.g., churn_data.csv)
├─ src/
│   ├─ __init__.py
│   ├─ config.py         # paths & constants
│   ├─ preprocessing.py  # data cleaning & feature engineering
│   ├─ train.py          # model training & evaluation
│   ├─ explain.py        # SHAP explanation utilities
│   └─ monitor.py        # drift detection helpers
├─ app/
│   ├─ main.py          # FastAPI entry‑point
│   └─ Dockerfile        # container definition
├─ notebooks/
│   └─ exploration.ipynb # Jupyter notebook for EDA & quick runs
├─ requirements.txt     # Python dependencies
└─ README.md            # this file
```

## Quick Start
```bash
# 1️⃣ Clone / create the project (already done)
cd C:\Users\tejad\.gemini\antigravity\scratch\customer_churn_project

# 2️⃣ Install dependencies (within a virtual env is recommended)
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

# 3️⃣ Put your raw data inside `data/` (CSV named `churn_data.csv`).
# 4️⃣ Run the training script
python -m src.train

# 5️⃣ Start the API
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000/docs` to explore the Swagger UI.

---
### Suggested Extra Features (based on current industry analysis)
- **Temporal features**: last month activity, tenure‑to‑monthly‑charge ratio.
- **Customer‑level aggregations**: average call duration, support tickets count.
- **External signals**: add a macro‑economic indicator (e.g., unemployment rate) via a public API.
- **Model explainability**: auto‑generated SHAP plots per prediction.
- **Continuous monitoring**: data‑drift detection with `alibi‑detect` and automatic retraining trigger.
- **CI/CD**: GitHub Actions workflow to lint, test, and build the Docker image on push.

Feel free to modify `src/config.py` to enable/disable any of the above.

---
## License
MIT – you are free to adapt and publish the work as part of your thesis.
