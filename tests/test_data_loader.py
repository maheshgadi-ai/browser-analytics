"""
tests/test_data_loader.py
==========================
Unit tests for src/data_loader.py
"""

import sys
from pathlib import Path
import io

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data_loader import _strip_byte_literal, load_raw, parse_dates


# ---------------------------------------------------------------------------
# _strip_byte_literal
# ---------------------------------------------------------------------------

class TestStripByteLiteral:
    def test_strips_wrapper(self):
        assert _strip_byte_literal("b'hello'") == "hello"

    def test_leaves_plain_string(self):
        assert _strip_byte_literal("hello") == "hello"

    def test_leaves_non_string(self):
        assert _strip_byte_literal(42) == 42

    def test_empty_byte_string(self):
        assert _strip_byte_literal("b''") == ""

    def test_string_with_spaces(self):
        assert _strip_byte_literal("b'Social Networking'") == "Social Networking"


# ---------------------------------------------------------------------------
# parse_dates
# ---------------------------------------------------------------------------

class TestParseDates:
    @pytest.fixture
    def base_df(self):
        return pd.DataFrame({
            "Hashed_ui":        ["u1", "u2"],
            "TimeStamp":        [20130801.0, 20130815.0],
            "Installation_day": [20110618.0, 20120101.0],
            "Pageviews":        [5.0, 10.0],
        })

    def test_adds_session_date(self, base_df):
        result = parse_dates(base_df)
        assert "session_date" in result.columns
        assert pd.api.types.is_datetime64_any_dtype(result["session_date"])

    def test_adds_install_date(self, base_df):
        result = parse_dates(base_df)
        assert "install_date" in result.columns

    def test_days_since_install_non_negative(self, base_df):
        result = parse_dates(base_df)
        assert (result["days_since_install"] >= 0).all()

    def test_session_dow_range(self, base_df):
        result = parse_dates(base_df)
        assert result["session_dow"].between(0, 6).all()

    def test_session_month_range(self, base_df):
        result = parse_dates(base_df)
        assert result["session_month"].between(1, 12).all()

    def test_does_not_mutate_original(self, base_df):
        parse_dates(base_df)
        assert "session_date" not in base_df.columns


# ---------------------------------------------------------------------------
# load_raw (integration test against actual CSV)
# ---------------------------------------------------------------------------

class TestLoadRaw:
    DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "web_usage.csv"

    @pytest.mark.skipif(
        not DATA_PATH.exists(),
        reason="data/web_usage.csv not present"
    )
    def test_loads_without_error(self):
        df = load_raw(self.DATA_PATH)
        assert len(df) > 0

    @pytest.mark.skipif(
        not DATA_PATH.exists(),
        reason="data/web_usage.csv not present"
    )
    def test_no_byte_wrappers(self):
        df = load_raw(self.DATA_PATH)
        for col in df.select_dtypes(include=["object", "string"]).columns:
            sample = df[col].dropna().head(100).astype(str)
            assert not sample.str.startswith("b'").any(), \
                f"Column {col!r} still has byte-string wrappers"

    @pytest.mark.skipif(
        not DATA_PATH.exists(),
        reason="data/web_usage.csv not present"
    )
    def test_expected_columns(self):
        df = load_raw(self.DATA_PATH)
        expected = {"Hashed_ui", "Country", "Domain", "TimeStamp",
                    "Device", "Screen_width", "Screen_Height",
                    "DomainCategory", "Installation_day", "Pageviews"}
        assert expected.issubset(set(df.columns))
