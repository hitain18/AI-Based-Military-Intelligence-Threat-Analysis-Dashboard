"""
train_model.py
----------------
Trains and compares multiple classification models to predict Threat_Level
(Low / Medium / High) from the incidents dataset, then persists the
best-performing model, the fitted preprocessor, and evaluation artifacts
to disk via joblib for use by the Streamlit dashboard.

Run:
    python train_model.py
"""

import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import label_binarize

from preprocessing import IncidentPreprocessor

warnings.filterwarnings("ignore")

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


DATA_PATH = "dataset/incidents.csv"
MODEL_OUTPUT_PATH = "models/threat_model.pkl"
PREPROCESSOR_OUTPUT_PATH = "models/preprocessor.pkl"
METRICS_OUTPUT_PATH = "models/metrics.json"

RANDOM_STATE = 42


def load_data() -> pd.DataFrame:
    print(f"Loading dataset from {DATA_PATH} ...")
    df = pd.read_csv(DATA_PATH)
    print(f"  -> {len(df):,} rows, {df.shape[1]} columns")
    return df


def build_models() -> dict:
    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=14, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.08, random_state=RANDOM_STATE
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=12, random_state=RANDOM_STATE
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE
        ),
    }
    if XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.08,
            random_state=RANDOM_STATE,
            eval_metric="mlogloss",
            use_label_encoder=False,
            n_jobs=-1,
        )
    else:
        print("  (xgboost not installed - skipping XGBoost model)")
    return models


def evaluate_model(name, model, X_test, y_test, class_names):
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="weighted")

    roc_auc = None
    try:
        y_proba = model.predict_proba(X_test)
        y_test_bin = label_binarize(y_test, classes=list(range(len(class_names))))
        roc_auc = roc_auc_score(y_test_bin, y_proba, average="weighted", multi_class="ovr")
    except Exception:
        pass

    report = classification_report(
        y_test, y_pred, target_names=class_names, output_dict=True
    )
    cm = confusion_matrix(y_test, y_pred).tolist()

    return {
        "accuracy": acc,
        "f1_weighted": f1,
        "roc_auc_weighted": roc_auc,
        "classification_report": report,
        "confusion_matrix": cm,
    }


def main():
    start_time = time.time()
    df = load_data()

    preprocessor = IncidentPreprocessor()
    X, y = preprocessor.fit_transform(df)
    class_names = preprocessor.target_classes()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Train size: {len(X_train):,} | Test size: {len(X_test):,}")

    models = build_models()
    results = {}
    trained_models = {}

    print("\nTraining models...")
    for name, model in models.items():
        t0 = time.time()
        model.fit(X_train, y_train)
        elapsed = time.time() - t0

        metrics = evaluate_model(name, model, X_test, y_test, class_names)
        metrics["train_time_seconds"] = round(elapsed, 2)

        results[name] = metrics
        trained_models[name] = model

        print(
            f"  {name:<22} accuracy={metrics['accuracy']:.4f}  "
            f"f1={metrics['f1_weighted']:.4f}  "
            f"time={elapsed:.2f}s"
        )

    # ------------------------------------------------------------------
    # Select best model by weighted F1 score (robust to class imbalance)
    # ------------------------------------------------------------------
    best_name = max(results, key=lambda n: results[n]["f1_weighted"])
    best_model = trained_models[best_name]
    print(f"\nBest model selected: {best_name} "
          f"(F1={results[best_name]['f1_weighted']:.4f}, "
          f"Accuracy={results[best_name]['accuracy']:.4f})")

    # Feature importance (for tree-based models)
    feature_importance = None
    if hasattr(best_model, "feature_importances_"):
        feature_importance = dict(
            zip(X.columns.tolist(), best_model.feature_importances_.tolist())
        )
        feature_importance = dict(
            sorted(feature_importance.items(), key=lambda kv: kv[1], reverse=True)
        )

    # ------------------------------------------------------------------
    # Persist artifacts
    # ------------------------------------------------------------------
    joblib.dump(best_model, MODEL_OUTPUT_PATH)
    joblib.dump(preprocessor, PREPROCESSOR_OUTPUT_PATH)

    summary = {
        "best_model": best_name,
        "feature_columns": X.columns.tolist(),
        "class_names": class_names,
        "feature_importance": feature_importance,
        "model_comparison": {
            name: {
                "accuracy": res["accuracy"],
                "f1_weighted": res["f1_weighted"],
                "roc_auc_weighted": res["roc_auc_weighted"],
                "train_time_seconds": res["train_time_seconds"],
            }
            for name, res in results.items()
        },
        "detailed_results": results,
        "xgboost_available": XGBOOST_AVAILABLE,
        "trained_at": pd.Timestamp.now().isoformat(),
    }

    with open(METRICS_OUTPUT_PATH, "w") as f:
        json.dump(summary, f, indent=2, default=str)

    elapsed_total = time.time() - start_time
    print(f"\nSaved best model to {MODEL_OUTPUT_PATH}")
    print(f"Saved preprocessor to {PREPROCESSOR_OUTPUT_PATH}")
    print(f"Saved metrics to {METRICS_OUTPUT_PATH}")
    print(f"Total training time: {elapsed_total:.2f}s")


if __name__ == "__main__":
    main()
