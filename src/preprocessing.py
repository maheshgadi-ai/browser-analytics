"""
preprocessing.py
================
Feature engineering and preprocessing utilities shared across all notebooks.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler


# ---------------------------------------------------------------------------
# Device-type labelling
# ---------------------------------------------------------------------------

_IOS_PATTERN = re.compile(r"apple|iphone|ipad|ipod", re.IGNORECASE)
_ANDROID_PATTERN = re.compile(
    r"android|samsung|htc|lg|huawei|motorola|nexus|pixel|sony|"
    r"zte|alcatel|lenovo|oneplus|oppo|vivo|realme|xiaomi",
    re.IGNORECASE,
)


def label_device_type(device: str) -> str:
    """
    Map a raw device string to one of: 'iOS', 'Android', 'Other'.

    Heuristic:
        - Apple brand keywords → 'iOS'
        - Android-ecosystem brands → 'Android'
        - Everything else (BlackBerry, Nokia, unknown, …) → 'Other'
    """
    if pd.isna(device) or device.lower() in ("unknown", ""):
        return "Other"
    if _IOS_PATTERN.search(device):
        return "iOS"
    if _ANDROID_PATTERN.search(device):
        return "Android"
    return "Other"


def add_device_label(df: pd.DataFrame) -> pd.DataFrame:
    """Add a 'DeviceType' column derived from the Device column."""
    df = df.copy()
    df["DeviceType"] = df["Device"].apply(label_device_type)
    return df


# ---------------------------------------------------------------------------
# Screen-size features
# ---------------------------------------------------------------------------

def add_screen_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive composite screen features:
        - screen_area       : Screen_width * Screen_Height
        - screen_aspect     : Screen_width / Screen_Height (with 0-guard)
        - screen_size_bin   : ordinal bucket (small / medium / large / xlarge)
    """
    df = df.copy()
    df["screen_area"] = df["Screen_width"] * df["Screen_Height"]
    df["screen_aspect"] = df["Screen_width"] / df["Screen_Height"].replace(0, np.nan)

    bins = [0, 150_000, 300_000, 600_000, np.inf]
    labels = ["small", "medium", "large", "xlarge"]
    df["screen_size_bin"] = pd.cut(
        df["screen_area"], bins=bins, labels=labels, right=False
    )
    return df


# ---------------------------------------------------------------------------
# User-level aggregation
# ---------------------------------------------------------------------------

def build_user_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate the session-level DataFrame to a user-level feature table.

    Columns produced per user (Hashed_ui):
        - total_sessions        : number of rows
        - total_pageviews       : sum of Pageviews
        - avg_pageviews         : mean Pageviews per session
        - unique_domains        : distinct domains visited
        - unique_categories     : distinct DomainCategory values
        - avg_days_since_install: mean days_since_install
        - max_days_since_install: lifespan proxy
        - device_type           : modal DeviceType
        - country               : modal Country
        - avg_screen_area       : mean screen_area
    """
    if "DeviceType" not in df.columns:
        df = add_device_label(df)
    if "screen_area" not in df.columns:
        df = add_screen_features(df)

    agg = df.groupby("Hashed_ui").agg(
        total_sessions=("Pageviews", "count"),
        total_pageviews=("Pageviews", "sum"),
        avg_pageviews=("Pageviews", "mean"),
        unique_domains=("Domain", "nunique"),
        unique_categories=("DomainCategory", "nunique"),
        avg_days_since_install=("days_since_install", "mean"),
        max_days_since_install=("days_since_install", "max"),
        device_type=("DeviceType", lambda x: x.mode().iloc[0] if len(x) > 0 else "Other"),
        country=("Country", lambda x: x.mode().iloc[0] if len(x) > 0 else "unknown"),
        avg_screen_area=("screen_area", "mean"),
    ).reset_index()

    return agg


# ---------------------------------------------------------------------------
# Encoding helpers
# ---------------------------------------------------------------------------

def encode_categoricals(
    df: pd.DataFrame, columns: list[str]
) -> tuple[pd.DataFrame, dict[str, LabelEncoder]]:
    """
    Label-encode a list of categorical columns.

    Returns
    -------
    df_encoded : DataFrame with new integer columns (original cols replaced)
    encoders   : dict mapping column name → fitted LabelEncoder
    """
    df = df.copy()
    encoders: dict[str, LabelEncoder] = {}
    for col in columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le
    return df, encoders


def scale_features(
    X: pd.DataFrame | np.ndarray,
    scaler: StandardScaler | None = None,
) -> tuple[np.ndarray, StandardScaler]:
    """
    Standard-scale feature matrix.  If no fitted scaler is passed, fit a new one.

    Returns
    -------
    X_scaled : np.ndarray
    scaler   : fitted StandardScaler
    """
    if scaler is None:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = scaler.transform(X)
    return X_scaled, scaler
