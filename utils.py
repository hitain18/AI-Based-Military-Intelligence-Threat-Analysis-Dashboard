"""
utils.py
---------
Shared helper functions used across the Streamlit dashboard pages:
data loading/caching, model loading, risk scoring, recommendation
generation, and small formatting utilities.
"""

from __future__ import annotations

import json
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

DATA_PATH = "dataset/incidents.csv"
MODEL_PATH = "models/threat_model.pkl"
PREPROCESSOR_PATH = "models/preprocessor.pkl"
METRICS_PATH = "models/metrics.json"

THREAT_COLORS = {
    "Low": "#2ECC71",
    "Medium": "#F5B041",
    "High": "#E74C3C",
}

THREAT_ORDER = ["Low", "Medium", "High"]


# ----------------------------------------------------------------------
# Cached loaders
# ----------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Run `python generate_dataset.py` first."
        )
    df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
    return df


@st.cache_resource(show_spinner=False)
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run `python train_model.py` first."
        )
    return joblib.load(MODEL_PATH)


@st.cache_resource(show_spinner=False)
def load_preprocessor():
    if not os.path.exists(PREPROCESSOR_PATH):
        raise FileNotFoundError(
            f"Preprocessor not found at {PREPROCESSOR_PATH}. Run `python train_model.py` first."
        )
    return joblib.load(PREPROCESSOR_PATH)


@st.cache_data(show_spinner=False)
def load_metrics() -> dict:
    if not os.path.exists(METRICS_PATH):
        return {}
    with open(METRICS_PATH, "r") as f:
        return json.load(f)


def artifacts_ready() -> bool:
    return all(os.path.exists(p) for p in [DATA_PATH, MODEL_PATH, PREPROCESSOR_PATH])


# ----------------------------------------------------------------------
# Prediction helpers
# ----------------------------------------------------------------------
def predict_incident(input_dict: dict) -> dict:
    """
    Run a single incident record through the preprocessing pipeline and
    trained model, returning the predicted class, confidence, per-class
    probabilities, and a 0-100 risk score.
    """
    model = load_model()
    preprocessor = load_preprocessor()

    df = pd.DataFrame([input_dict])
    X = preprocessor.transform(df)

    proba = model.predict_proba(X)[0]
    class_names = preprocessor.target_classes()

    pred_idx = int(np.argmax(proba))
    predicted_label = class_names[pred_idx]
    confidence = float(proba[pred_idx]) * 100

    prob_map = {cls: float(p) * 100 for cls, p in zip(class_names, proba)}

    # Risk score 0-100: weighted blend of class probabilities
    class_weight = {"Low": 20, "Medium": 55, "High": 95}
    risk_score = sum(prob_map.get(cls, 0) / 100 * class_weight.get(cls, 50)
                      for cls in class_names)
    risk_score = round(min(max(risk_score, 0), 100), 1)

    return {
        "predicted_label": predicted_label,
        "confidence": round(confidence, 2),
        "probabilities": prob_map,
        "risk_score": risk_score,
    }


def get_recommendation(predicted_label: str, risk_score: float, input_dict: dict) -> list[str]:
    """Generate rule-based security recommendations for the analyst."""
    recs = []

    if predicted_label == "High":
        recs.append("Escalate immediately to regional command for situational awareness.")
        recs.append("Deploy rapid-reaction reconnaissance assets to confirm ground truth.")
        recs.append("Increase force protection posture at nearby installations.")
    elif predicted_label == "Medium":
        recs.append("Maintain heightened monitoring of the area for 72 hours.")
        recs.append("Cross-reference with recent regional intelligence reports.")
        recs.append("Pre-position response units within rapid reach of the area.")
    else:
        recs.append("Continue routine monitoring; no immediate escalation required.")
        recs.append("Log incident for trend analysis and pattern-of-life tracking.")

    if input_dict.get("Border_Activity") == 1:
        recs.append("Coordinate with border security units given detected cross-border activity.")

    if input_dict.get("Cyber_Involvement") == 1:
        recs.append("Notify cyber defense team; correlate with network intrusion logs.")

    if input_dict.get("Intel_Reliability") in ("D - Doubtful", "E - Unreliable", "F - Cannot Be Judged"):
        recs.append("Seek corroborating intelligence sources before committing resources.")

    if risk_score >= 85:
        recs.append("Consider issuing a red-level area alert to all nearby units.")

    return recs


# ----------------------------------------------------------------------
# Formatting helpers
# ----------------------------------------------------------------------
def fmt_number(n) -> str:
    try:
        return f"{int(n):,}"
    except (ValueError, TypeError):
        return str(n)


def threat_badge(level: str) -> str:
    color = THREAT_COLORS.get(level, "#95A5A6")
    return (
        f"<span style='background-color:{color}20; color:{color}; "
        f"padding:4px 12px; border-radius:12px; font-weight:600; "
        f"border:1px solid {color}; font-size:0.85rem;'>{level}</span>"
    )


def compute_anomalies(df: pd.DataFrame, z_thresh: float = 2.5) -> pd.DataFrame:
    """Flag incidents whose casualty counts are statistical outliers."""
    work = df.copy()
    mean_c = work["Casualties"].mean()
    std_c = work["Casualties"].std() or 1
    work["Casualty_Z"] = (work["Casualties"] - mean_c) / std_c
    return work[work["Casualty_Z"].abs() >= z_thresh].sort_values(
        "Casualty_Z", ascending=False
    )


def country_risk_ranking(df: pd.DataFrame) -> pd.DataFrame:
    """Rank countries by a composite risk index."""
    weight_map = {"Low": 1, "Medium": 2, "High": 3}
    work = df.copy()
    work["Threat_Weight"] = work["Threat_Level"].map(weight_map)

    ranking = (
        work.groupby("Country")
        .agg(
            Total_Incidents=("Incident_ID", "count"),
            Avg_Threat_Weight=("Threat_Weight", "mean"),
            Total_Casualties=("Casualties", "sum"),
            High_Threat_Count=("Threat_Level", lambda s: (s == "High").sum()),
        )
        .reset_index()
    )
    ranking["Risk_Index"] = (
        ranking["Avg_Threat_Weight"] * 30
        + (ranking["High_Threat_Count"] / ranking["Total_Incidents"]) * 50
        + np.log1p(ranking["Total_Casualties"]) * 5
    ).round(1)
    ranking = ranking.sort_values("Risk_Index", ascending=False).reset_index(drop=True)
    ranking.index += 1
    return ranking
