"""
data_loader.py
==============
Loads and performs initial cleaning of the web_usage.csv dataset.

The raw CSV contains byte-string literals (e.g., b'Android_VM670') which are
artifacts from a Python 2 → 3 migration. This module strips those wrappers
and returns a clean DataFrame ready for feature engineering.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

# Default path relative to project root
DEFAULT_DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "web_usage.csv"


def _strip_byte_literal(value: str) -> str:
    """Remove Python byte-string wrapper:  b'foo'  →  foo."""
    if isinstance(value, str) and value.startswith("b'") and value.endswith("'"):
        return value[2:-1]
    return value


def load_raw(path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """
    Load the raw CSV file and return a DataFrame with byte-string wrappers
    stripped from all object columns.

    Parameters
    ----------
    path : str or Path
        Path to web_usage.csv.

    Returns
    -------
    pd.DataFrame
        Raw DataFrame with clean string values.
    """
    df = pd.read_csv(path, index_col=0)

    # Strip b'...' wrappers from all string columns
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].apply(_strip_byte_literal)

    return df


def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert numeric date columns (YYYYMMDD.0) to proper datetime objects
    and derive useful temporal features.

    Adds columns:
        - session_date      : datetime from TimeStamp
        - install_date      : datetime from Installation_day
        - days_since_install: int, age of user at session time
        - session_dow       : int 0–6 (Mon–Sun)
        - session_month     : int 1–12
    """
    df = df.copy()

    df["session_date"] = pd.to_datetime(
        df["TimeStamp"].astype(int).astype(str), format="%Y%m%d", errors="coerce"
    )
    df["install_date"] = pd.to_datetime(
        df["Installation_day"].astype(int).astype(str), format="%Y%m%d", errors="coerce"
    )

    df["days_since_install"] = (df["session_date"] - df["install_date"]).dt.days
    df["session_dow"] = df["session_date"].dt.dayofweek
    df["session_month"] = df["session_date"].dt.month

    return df


def load_clean(path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """
    Full pipeline: load CSV → strip byte literals → parse dates.

    Returns
    -------
    pd.DataFrame
        Analysis-ready DataFrame.
    """
    df = load_raw(path)
    df = parse_dates(df)
    return df
