"""
clustering.py
=============
Audience segmentation via K-Means clustering with elbow + silhouette
analysis to select the optimal number of clusters.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

MODELS_DIR = Path(__file__).resolve().parents[2] / "models" / "saved"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def elbow_analysis(
    X_scaled: np.ndarray,
    k_range: range = range(2, 11),
    random_state: int = 42,
) -> tuple[list[float], list[float]]:
    """
    Compute inertia and silhouette score for each K in k_range.

    Returns
    -------
    inertias         : list of WCSS values
    silhouette_scores: list of silhouette scores
    """
    inertias: list[float] = []
    sil_scores: list[float] = []

    for k in k_range:
        km = KMeans(n_clusters=k, random_state=random_state, n_init="auto")
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        sil_scores.append(silhouette_score(X_scaled, labels, sample_size=min(2000, len(X_scaled))))
        print(f"  K={k:2d}  inertia={km.inertia_:>12.1f}  silhouette={sil_scores[-1]:.4f}")

    return inertias, sil_scores


def fit_kmeans(
    X_scaled: np.ndarray,
    n_clusters: int,
    random_state: int = 42,
) -> KMeans:
    """Fit and return a KMeans model."""
    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init="auto")
    km.fit(X_scaled)
    return km


def cluster_profiles(
    user_df: pd.DataFrame,
    feature_cols: list[str],
    labels: np.ndarray,
) -> pd.DataFrame:
    """
    Compute mean feature values per cluster for interpretation.

    Returns a DataFrame with clusters as rows and features as columns,
    values are z-scored for easy comparison.
    """
    df = user_df[feature_cols].copy()
    df["Cluster"] = labels

    scaler = StandardScaler()
    df_scaled = pd.DataFrame(
        scaler.fit_transform(df[feature_cols]),
        columns=feature_cols,
    )
    df_scaled["Cluster"] = labels

    return df_scaled.groupby("Cluster").mean().round(3)


def save_clustering_artefact(
    km: KMeans,
    scaler: StandardScaler,
    feature_cols: list[str],
    path: str | Path = MODELS_DIR / "kmeans_segmentation.pkl",
) -> None:
    joblib.dump({"model": km, "scaler": scaler, "features": feature_cols}, path)
    print(f"  Clustering artefact saved → {path}")


def assign_segments(
    user_df: pd.DataFrame,
    feature_cols: list[str],
    artefact_path: str | Path = MODELS_DIR / "kmeans_segmentation.pkl",
) -> pd.DataFrame:
    """Load saved clustering artefact and assign segment labels to a user DataFrame."""
    artefact = joblib.load(artefact_path)
    km: KMeans = artefact["model"]
    scaler: StandardScaler = artefact["scaler"]
    features: list[str] = artefact["features"]

    X = user_df[features].fillna(0)
    X_scaled = scaler.transform(X)
    user_df = user_df.copy()
    user_df["Segment"] = km.predict(X_scaled)
    return user_df
