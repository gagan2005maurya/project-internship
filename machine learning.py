"""
Churn Model Deployment Pipeline
Complete, runnable implementation covering:
  1. Scikit-learn Pipeline (cleaning text charges, OneHotEncoder unseen handling,
     StandardScaler, balanced classifier, CV tuning, cost-based thresholding)
  2. Artefact versioning (SHA-256 data hash, metrics, library versions)
  3. FastAPI service (Pydantic validation, X-API-Key auth, structured JSON logging,
     /health, /predict, /predict/batch, /drift-check PSI endpoint)
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import platform
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Literal, Optional

import joblib
import numpy as np
import pandas as pd
import sklearn
from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Configuration & Structured JSON Logging
# ---------------------------------------------------------------------------
MODEL_DIR = Path("artifacts")
MODEL_PATH = MODEL_DIR / "churn_pipeline_v1.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"
API_KEY = os.getenv("CHURN_API_KEY", "dev-secret-key-change-in-prod")
PSI_THRESHOLD = 0.20

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("churn_api")


def log_structured(event: str, **kwargs) -> None:
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": event,
        **kwargs,
    }
    logger.info(json.dumps(payload))


# ---------------------------------------------------------------------------
# 1. Training, Cost-Based Thresholding & Artefact Versioning
# ---------------------------------------------------------------------------
NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = ["Contract", "InternetService", "PaymentMethod", "TechSupport"]


def sha256_of_dataframe(df: pd.DataFrame) -> str:
    data_bytes = df.to_csv(index=False).encode("utf-8")
    return hashlib.sha256(data_bytes).hexdigest()


def clean_charges_column(df: pd.DataFrame) -> pd.DataFrame:
    """Convert text-stored numeric charges to float safely."""
    out = df.copy()
    if "TotalCharges" in out.columns:
        out["TotalCharges"] = pd.to_numeric(out["TotalCharges"], errors="coerce")
    return out


def optimize_cost_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cost_fn: float = 500.0,   # Cost of missed churner
    cost_fp: float = 50.0,    # Cost of wasted retention offer
) -> tuple[float, float]:
    """Find decision threshold minimizing total business cost."""
    best_t, best_cost = 0.50, float("inf")
    for t in np.linspace(0.10, 0.90, 81):
        preds = (y_prob >= t).astype(int)
        fn = int(np.sum((y_true == 1) & (preds == 0)))
        fp = int(np.sum((y_true == 0) & (preds == 1)))
        total_cost = fn * cost_fn + fp * cost_fp
        if total_cost < best_cost:
            best_cost = total_cost
            best_t = float(round(t, 2))
    return best_t, best_cost


def build_pipeline() -> Pipeline:
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, NUMERIC_FEATURES),
        ("cat", categorical_transformer, CATEGORICAL_FEATURES),
    ])
    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])


def train_and_version_model(df: pd.DataFrame, target_col: str = "Churn") -> dict:
    """Train, tune with CV, optimize threshold, and save versioned artefact."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    df_clean = clean_charges_column(df)
    X = df_clean[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df_clean[target_col].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    search = GridSearchCV(
        build_pipeline(),
        param_grid={"classifier__C": [0.1, 1.0, 5.0]},
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    best_pipe = search.best_estimator_

    probs = best_pipe.predict_proba(X_test)[:, 1]
    opt_threshold, min_cost = optimize_cost_threshold(y_test.values, probs)
    preds = (probs >= opt_threshold).astype(int)

    baseline_stats = {
        col: X_train[col].dropna().astype(float).quantile(np.linspace(0, 1, 11)).tolist()
        for col in NUMERIC_FEATURES
    }
    baseline_ratios = {
        col: (
            np.histogram(
                X_train[col].dropna().astype(float),
                bins=[-np.inf] + baseline_stats[col][1:-1] + [np.inf],
            )[0] / len(X_train[col].dropna())
        ).tolist()
        for col in NUMERIC_FEATURES
    }

    metadata = {
        "model_version": "churn-model-v1.0.0",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_data_sha256": sha256_of_dataframe(df),
        "best_params": search.best_params_,
        "decision_threshold": opt_threshold,
        "estimated_test_cost": min_cost,
        "metrics": {
            "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
            "pr_auc": round(float(average_precision_score(y_test, probs)), 4),
            "f1_at_threshold": round(float(f1_score(y_test, preds)), 4),
        },
        "library_versions": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
        "baseline_quantiles": baseline_stats,
        "baseline_ratios": baseline_ratios,
    }

    joblib.dump(best_pipe, MODEL_PATH)
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


# ---------------------------------------------------------------------------
# 2. Drift Calculation (Population Stability Index)
# ---------------------------------------------------------------------------
def compute_psi(expected_pct: np.ndarray, breakpoints: list[float], actual_values: list[float]) -> float:
    bins = [-np.inf] + breakpoints[1:-1] + [np.inf]
    actual_counts = np.histogram(np.array(actual_values, dtype=float), bins=bins)[0]
    actual_pct = actual_counts / max(len(actual_values), 1)
    eps = 1e-6
    e = np.clip(np.array(expected_pct, dtype=float), eps, None)
    a = np.clip(actual_pct, eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


# ---------------------------------------------------------------------------
# 3. FastAPI Application, Auth & Pydantic Schemas
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Churn Model Deployment API",
    description="Secure real-time telecom churn prediction service with drift monitoring.",
    version="1.0.0",
)


class CustomerFeatures(BaseModel):
    tenure: float = Field(..., ge=0, description="Months with the telecom provider")
    MonthlyCharges: float = Field(..., gt=0, description="Monthly subscription charge")
    TotalCharges: Optional[str | float] = Field(None, description="Numeric or text-stored total charges")
    Contract: str = Field(..., min_length=1)
    InternetService: str = Field(..., min_length=1)
    PaymentMethod: str = Field(..., min_length=1)
    TechSupport: str = Field(..., min_length=1)


class PredictionResponse(BaseModel):
    request_id: str
    churn_probability: float
    churn_prediction: Literal[0, 1]
    decision_threshold: float
    model_version: str
    latency_ms: float


class BatchPredictionRequest(BaseModel):
    customers: List[CustomerFeatures] = Field(..., min_length=1, max_length=500)


class DriftCheckRequest(BaseModel):
    feature_samples: Dict[str, List[float]]


def verify_api_key(x_api_key: str = Header(..., alias="X-API-Key")) -> str:
    if not hmac.compare_digest(x_api_key, API_KEY):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
        )
    return x_api_key


@app.middleware("http")
async def add_structured_logging(request: Request, call_next):
    req_id = str(uuid.uuid4())
    start = time.perf_counter()
    response = await call_next(request)
    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    log_structured(
        "http_request",
        request_id=req_id,
        method=request.method,
        path=request.url.path,
        status_code=response.status_code,
        latency_ms=latency_ms,
    )
    response.headers["X-Request-ID"] = req_id
    return response


def _load_artefacts():
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        raise HTTPException(status_code=503, detail="Model artefact not loaded.")
    return joblib.load(MODEL_PATH), json.loads(METADATA_PATH.read_text(encoding="utf-8"))


@app.get("/health")
def health_check():
    loaded = MODEL_PATH.exists() and METADATA_PATH.exists()
    version = None
    if loaded:
        version = json.loads(METADATA_PATH.read_text(encoding="utf-8")).get("model_version")
    return {"status": "ok" if loaded else "model_missing", "model_version": version}


@app.post("/predict", response_model=PredictionResponse, dependencies=[Depends(verify_api_key)])
def predict_single(customer: CustomerFeatures):
    start = time.perf_counter()
    pipe, meta = _load_artefacts()
    df = clean_charges_column(pd.DataFrame([customer.model_dump()]))
    prob = float(pipe.predict_proba(df)[0, 1])
    thresh = float(meta["decision_threshold"])
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    return PredictionResponse(
        request_id=str(uuid.uuid4()),
        churn_probability=round(prob, 4),
        churn_prediction=1 if prob >= thresh else 0,
        decision_threshold=thresh,
        model_version=meta["model_version"],
        latency_ms=latency_ms,
    )


@app.post("/predict/batch", dependencies=[Depends(verify_api_key)])
def predict_batch(payload: BatchPredictionRequest):
    start = time.perf_counter()
    pipe, meta = _load_artefacts()
    df = clean_charges_column(pd.DataFrame([c.model_dump() for c in payload.customers]))
    probs = pipe.predict_proba(df)[:, 1]
    thresh = float(meta["decision_threshold"])
    results = [
        {
            "churn_probability": round(float(p), 4),
            "churn_prediction": 1 if p >= thresh else 0,
        }
        for p in probs
    ]
    return {
        "model_version": meta["model_version"],
        "count": len(results),
        "decision_threshold": thresh,
        "latency_ms": round((time.perf_counter() - start) * 1000, 2),
        "predictions": results,
    }


@app.post("/drift-check", dependencies=[Depends(verify_api_key)])
def drift_check(payload: DriftCheckRequest):
    _, meta = _load_artefacts()
    results = {}
    flagged = []
    for feat, values in payload.feature_samples.items():
        if feat not in meta["baseline_quantiles"] or len(values) < 10:
            continue
        psi = compute_psi(meta["baseline_ratios"][feat], meta["baseline_quantiles"][feat], values)
        is_drifted = psi > PSI_THRESHOLD
        results[feat] = {"psi": round(psi, 4), "drift_flagged": is_drifted}
        if is_drifted:
            flagged.append(feat)
    return {
        "model_version": meta["model_version"],
        "psi_threshold": PSI_THRESHOLD,
        "flagged_features": flagged,
        "feature_drift": results,
    }
