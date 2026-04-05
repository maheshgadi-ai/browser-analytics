"""
visualization.py
================
Reusable plotting helpers used across notebooks.
All functions return a matplotlib Figure so callers can save or display them.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

# Consistent style across all notebooks
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
FIGSIZE_DEFAULT = (10, 6)


# ---------------------------------------------------------------------------
# General helpers
# ---------------------------------------------------------------------------

def savefig(fig: plt.Figure, path: str) -> None:
    """Save a figure to disk and close it."""
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# EDA
# ---------------------------------------------------------------------------

def plot_value_counts(
    series: pd.Series,
    title: str,
    top_n: int = 20,
    figsize: tuple[int, int] = FIGSIZE_DEFAULT,
) -> plt.Figure:
    """Horizontal bar chart of the top-N most frequent values."""
    counts = series.value_counts().head(top_n)
    fig, ax = plt.subplots(figsize=figsize)
    counts.sort_values().plot(kind="barh", ax=ax, color=sns.color_palette("muted")[0])
    ax.set_title(title)
    ax.set_xlabel("Count")
    fig.tight_layout()
    return fig


def plot_distribution(
    series: pd.Series,
    title: str,
    bins: int = 40,
    figsize: tuple[int, int] = FIGSIZE_DEFAULT,
) -> plt.Figure:
    """KDE + histogram for a numeric series."""
    fig, ax = plt.subplots(figsize=figsize)
    sns.histplot(series.dropna(), bins=bins, kde=True, ax=ax)
    ax.set_title(title)
    ax.set_xlabel(series.name)
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(
    df: pd.DataFrame,
    title: str = "Feature Correlation Matrix",
    figsize: tuple[int, int] = (10, 8),
) -> plt.Figure:
    """Annotated heatmap of Pearson correlations for numeric columns."""
    numeric = df.select_dtypes(include="number")
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        numeric.corr(),
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        ax=ax,
        linewidths=0.5,
    )
    ax.set_title(title)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Device prediction
# ---------------------------------------------------------------------------

def plot_confusion_matrix(
    y_true,
    y_pred,
    labels: list[str] | None = None,
    title: str = "Confusion Matrix",
    figsize: tuple[int, int] = (7, 6),
) -> plt.Figure:
    """Normalised confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")
    fig, ax = plt.subplots(figsize=figsize)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_feature_importance(
    importances: np.ndarray,
    feature_names: list[str],
    title: str = "Feature Importances",
    top_n: int = 15,
    figsize: tuple[int, int] = FIGSIZE_DEFAULT,
) -> plt.Figure:
    """Sorted bar chart of feature importances."""
    idx = np.argsort(importances)[-top_n:]
    fig, ax = plt.subplots(figsize=figsize)
    ax.barh(
        [feature_names[i] for i in idx],
        importances[idx],
        color=sns.color_palette("muted")[2],
    )
    ax.set_title(title)
    ax.set_xlabel("Importance")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------

def plot_elbow_curve(
    inertias: list[float],
    k_range: range,
    title: str = "Elbow Curve — Optimal K",
    figsize: tuple[int, int] = (8, 5),
) -> plt.Figure:
    """Line plot of inertia vs number of clusters."""
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(list(k_range), inertias, marker="o", linewidth=2)
    ax.set_xlabel("Number of Clusters (K)")
    ax.set_ylabel("Inertia (WCSS)")
    ax.set_title(title)
    ax.set_xticks(list(k_range))
    fig.tight_layout()
    return fig


def plot_silhouette_scores(
    scores: list[float],
    k_range: range,
    title: str = "Silhouette Score vs K",
    figsize: tuple[int, int] = (8, 5),
) -> plt.Figure:
    """Bar chart of silhouette scores for each K."""
    fig, ax = plt.subplots(figsize=figsize)
    ax.bar(list(k_range), scores, color=sns.color_palette("muted")[1])
    ax.set_xlabel("Number of Clusters (K)")
    ax.set_ylabel("Silhouette Score")
    ax.set_title(title)
    ax.set_xticks(list(k_range))
    fig.tight_layout()
    return fig


def plot_cluster_profiles(
    cluster_means: pd.DataFrame,
    title: str = "Cluster Profiles (Scaled Mean Features)",
    figsize: tuple[int, int] = (12, 6),
) -> plt.Figure:
    """Grouped bar chart comparing mean feature values per cluster."""
    fig, ax = plt.subplots(figsize=figsize)
    cluster_means.T.plot(kind="bar", ax=ax, colormap="tab10")
    ax.set_title(title)
    ax.set_xlabel("Feature")
    ax.set_ylabel("Scaled Mean Value")
    ax.legend(title="Cluster", bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# User lifecycle
# ---------------------------------------------------------------------------

def plot_monthly_activity(
    df: pd.DataFrame,
    title: str = "Monthly Active Users",
    figsize: tuple[int, int] = FIGSIZE_DEFAULT,
) -> plt.Figure:
    """Line plot of unique active users per month."""
    monthly = (
        df.groupby(df["session_date"].dt.to_period("M"))["Hashed_ui"]
        .nunique()
        .reset_index()
    )
    monthly["session_date"] = monthly["session_date"].astype(str)
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(monthly["session_date"], monthly["Hashed_ui"], marker="o", linewidth=2)
    ax.set_title(title)
    ax.set_xlabel("Month")
    ax.set_ylabel("Unique Users")
    plt.xticks(rotation=45)
    fig.tight_layout()
    return fig
