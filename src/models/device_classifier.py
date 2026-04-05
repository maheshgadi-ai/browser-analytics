"""
device_classifier.py
====================
Train, evaluate, and persist a multi-class classifier that predicts
device type (Android / iOS / Other) from browsing behaviour features.

Pipeline
--------
1. Impute missing values
2. Standard-scale numeric features
3. Train a Random Forest baseline + XGBoost model
4. Report classification metrics and feature importances
5. Save best model with joblib
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer

try:
    from xgboost import XGBClassifier
    _XGB_AVAILABLE = True
except Exception:
    # XGBoost may raise XGBoostError (not ImportError) when libomp is missing on macOS.
    # Run `brew install libomp` to enable XGBoost, then restart the kernel.
    _XGB_AVAILABLE = False

MODELS_DIR = Path(__file__).resolve().parents[2] / "models" / "saved"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def build_pipelines(random_state: int = 42) -> dict[str, Pipeline]:
    """
    Return a dict of named sklearn Pipelines ready for cross-validation.

    Each pipeline: Imputer → Scaler → Classifier
    """
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    pipelines: dict[str, Pipeline] = {
        "LogisticRegression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                max_iter=1000, random_state=random_state
            )),
        ]),
        "RandomForest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=200, max_depth=12, random_state=random_state, n_jobs=-1
            )),
        ]),
    }

    if _XGB_AVAILABLE:
        pipelines["XGBoost"] = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", XGBClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                eval_metric="mlogloss",
                random_state=random_state,
                n_jobs=-1,
            )),
        ])

    return pipelines


def train_and_evaluate(
    X: pd.DataFrame,
    y: pd.Series,
    cv_folds: int = 5,
    random_state: int = 42,
) -> dict[str, dict]:
    """
    Cross-validate all pipelines, refit best model on full data,
    and save to disk.

    Returns
    -------
    results : dict  {model_name: {"cv_f1_macro": float, "report": str}}
    """
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    pipelines = build_pipelines(random_state)
    results: dict[str, dict] = {}
    best_score = -1.0
    best_name = ""
    best_pipeline: Pipeline | None = None

    for name, pipe in pipelines.items():
        scores = cross_val_score(pipe, X, y_enc, cv=cv, scoring="f1_macro", n_jobs=-1)
        mean_f1 = scores.mean()
        print(f"  {name:20s}  CV F1-macro = {mean_f1:.4f}  ± {scores.std():.4f}")
        results[name] = {"cv_f1_macro": mean_f1, "cv_std": scores.std()}

        if mean_f1 > best_score:
            best_score = mean_f1
            best_name = name
            best_pipeline = pipe

    # Refit best model on all data
    assert best_pipeline is not None
    best_pipeline.fit(X, y_enc)
    y_pred = best_pipeline.predict(X)
    report = classification_report(y_enc, y_pred, target_names=le.classes_)
    results[best_name]["report"] = report
    results[best_name]["best"] = True

    # Persist
    model_path = MODELS_DIR / "device_classifier.pkl"
    joblib.dump({"pipeline": best_pipeline, "label_encoder": le}, model_path)
    print(f"\n  Best model: {best_name} (F1={best_score:.4f}) saved → {model_path}")
    print("\n  Classification Report (train):\n", report)

    return results


def load_model(path: str | Path = MODELS_DIR / "device_classifier.pkl") -> dict:
    """Load a previously saved model artefact."""
    return joblib.load(path)


def predict(X: pd.DataFrame, model_artefact: dict) -> np.ndarray:
    """Return decoded string predictions for new data."""
    pipe: Pipeline = model_artefact["pipeline"]
    le: LabelEncoder = model_artefact["label_encoder"]
    y_enc = pipe.predict(X)
    return le.inverse_transform(y_enc)
