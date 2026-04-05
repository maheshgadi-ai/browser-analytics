"""
features.py
===========
Feature-set builders for each ML task in the project.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


# ---------------------------------------------------------------------------
# Task 1 — Device Type Prediction
# ---------------------------------------------------------------------------

DEVICE_FEATURE_COLS = [
    "Screen_width",
    "Screen_Height",
    "screen_area",
    "screen_aspect",
    "Pageviews",
    "days_since_install",
    "session_dow",
    "DomainCategory",   # must be label-encoded first
    "Country",          # must be label-encoded first
]


def build_device_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Return (X, y) for device-type prediction.

    Expects df to already have:
        - screen_area, screen_aspect  (from preprocessing.add_screen_features)
        - DeviceType                   (from preprocessing.add_device_label)
        - DomainCategory, Country      (label-encoded integers)
    """
    available = [c for c in DEVICE_FEATURE_COLS if c in df.columns]
    X = df[available].fillna(0)
    y = df["DeviceType"]
    return X, y


# ---------------------------------------------------------------------------
# Task 2 — User Lifecycle: RFM-style engagement features
# ---------------------------------------------------------------------------

def build_rfm_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build Recency–Frequency–Monetary (RFM) style features at user level.

    Parameters
    ----------
    df : session-level DataFrame with 'session_date' column.

    Returns
    -------
    DataFrame indexed by Hashed_ui with columns:
        recency   : days since most recent session (relative to dataset max)
        frequency : total sessions
        monetary  : total pageviews  (proxy for value)
    """
    reference_date = df["session_date"].max()

    rfm = (
        df.groupby("Hashed_ui")
        .agg(
            recency=("session_date", lambda x: (reference_date - x.max()).days),
            frequency=("session_date", "count"),
            monetary=("Pageviews", "sum"),
        )
        .reset_index()
    )
    return rfm


# ---------------------------------------------------------------------------
# Task 3 — Audience Segmentation: user-level behavioural features
# ---------------------------------------------------------------------------

def build_segmentation_features(user_df: pd.DataFrame) -> pd.DataFrame:
    """
    Select and scale features for K-Means clustering.

    Parameters
    ----------
    user_df : output of preprocessing.build_user_features()

    Returns
    -------
    DataFrame of numeric features (NaN-filled), ready for StandardScaler.
    """
    cols = [
        "total_sessions",
        "total_pageviews",
        "avg_pageviews",
        "unique_domains",
        "unique_categories",
        "avg_days_since_install",
        "avg_screen_area",
    ]
    available = [c for c in cols if c in user_df.columns]
    return user_df[available].fillna(0)


# ---------------------------------------------------------------------------
# Task 4 — Recommendation: user–domain interaction matrix
# ---------------------------------------------------------------------------

def build_interaction_matrix(
    df: pd.DataFrame,
) -> tuple[csr_matrix, list[str], list[str]]:
    """
    Build a sparse user–domain interaction matrix weighted by Pageviews.

    Returns
    -------
    matrix       : csr_matrix of shape (n_users, n_domains)
    user_ids     : list of Hashed_ui values (row index)
    domain_ids   : list of Domain values (column index)
    """
    df_agg = (
        df.groupby(["Hashed_ui", "Domain"])["Pageviews"]
        .sum()
        .reset_index()
    )

    user_ids = df_agg["Hashed_ui"].unique().tolist()
    domain_ids = df_agg["Domain"].unique().tolist()

    user_idx = {u: i for i, u in enumerate(user_ids)}
    domain_idx = {d: i for i, d in enumerate(domain_ids)}

    rows = df_agg["Hashed_ui"].map(user_idx).values
    cols = df_agg["Domain"].map(domain_idx).values
    data = df_agg["Pageviews"].values.astype(float)

    matrix = csr_matrix((data, (rows, cols)), shape=(len(user_ids), len(domain_ids)))
    return matrix, user_ids, domain_ids


def top_domains_by_category(
    df: pd.DataFrame, n: int = 10
) -> pd.DataFrame:
    """Return the top-n domains ranked by total pageviews for each category."""
    return (
        df.groupby(["DomainCategory", "Domain"])["Pageviews"]
        .sum()
        .reset_index()
        .sort_values(["DomainCategory", "Pageviews"], ascending=[True, False])
        .groupby("DomainCategory")
        .head(n)
        .reset_index(drop=True)
    )
