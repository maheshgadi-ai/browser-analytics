"""
tests/test_preprocessing.py
============================
Unit tests for src/preprocessing.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from preprocessing import (
    label_device_type,
    add_device_label,
    add_screen_features,
    build_user_features,
    encode_categoricals,
    scale_features,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "Hashed_ui":        ["user1", "user1", "user2", "user3"],
        "Country":          ["New York", "New York", "Los Angeles", "Chicago"],
        "Domain":           ["facebook.com", "google.com", "youtube.com", "amazon.com"],
        "TimeStamp":        [20130801.0, 20130802.0, 20130801.0, 20130801.0],
        "Device":           ["b'Apple_iPhone'", "b'Android_VM670'", "b'Nokia_C1-01'", "b'unknown'"],
        "Screen_width":     [320.0, 320.0, 240.0, 480.0],
        "Screen_Height":    [480.0, 407.0, 320.0, 800.0],
        "DomainCategory":   ["Social Networking", "Search Engine", "Video", "Shopping"],
        "Installation_day": [20110618.0, 20110618.0, 20120101.0, 20110101.0],
        "Pageviews":        [18.0, 4.0, 10.0, 25.0],
        "session_date":     pd.to_datetime(["2013-08-01", "2013-08-02", "2013-08-01", "2013-08-01"]),
        "install_date":     pd.to_datetime(["2011-06-18", "2011-06-18", "2012-01-01", "2011-01-01"]),
        "days_since_install": [775, 776, 213, 942],
        "session_dow":      [3, 4, 3, 3],
        "session_month":    [8, 8, 8, 8],
    })


# ---------------------------------------------------------------------------
# label_device_type
# ---------------------------------------------------------------------------

class TestLabelDeviceType:
    def test_ios_apple(self):
        assert label_device_type("Apple_iPhone") == "iOS"

    def test_ios_ipad(self):
        assert label_device_type("Apple_iPad") == "iOS"

    def test_android_device(self):
        assert label_device_type("Android_VM670") == "Android"

    def test_android_samsung(self):
        assert label_device_type("Samsung_GT-S5360") == "Android"

    def test_android_htc(self):
        assert label_device_type("HTC_One_V") == "Android"

    def test_other_nokia(self):
        assert label_device_type("Nokia_C1-01") == "Other"

    def test_other_blackberry(self):
        assert label_device_type("BlackBerry_9650") == "Other"

    def test_unknown_string(self):
        assert label_device_type("unknown") == "Other"

    def test_nan_value(self):
        assert label_device_type(float("nan")) == "Other"

    def test_empty_string(self):
        assert label_device_type("") == "Other"

    def test_case_insensitive(self):
        assert label_device_type("apple_iphone") == "iOS"


# ---------------------------------------------------------------------------
# add_device_label
# ---------------------------------------------------------------------------

class TestAddDeviceLabel:
    def test_adds_column(self, sample_df):
        result = add_device_label(sample_df)
        assert "DeviceType" in result.columns

    def test_does_not_mutate_original(self, sample_df):
        add_device_label(sample_df)
        assert "DeviceType" not in sample_df.columns

    def test_correct_labels(self, sample_df):
        result = add_device_label(sample_df)
        labels = result["DeviceType"].tolist()
        assert labels[0] == "iOS"
        assert labels[1] == "Android"
        assert labels[2] == "Other"  # Nokia
        assert labels[3] == "Other"  # unknown


# ---------------------------------------------------------------------------
# add_screen_features
# ---------------------------------------------------------------------------

class TestAddScreenFeatures:
    def test_adds_expected_columns(self, sample_df):
        result = add_screen_features(sample_df)
        assert "screen_area" in result.columns
        assert "screen_aspect" in result.columns
        assert "screen_size_bin" in result.columns

    def test_screen_area_correct(self, sample_df):
        result = add_screen_features(sample_df)
        expected = (sample_df["Screen_width"] * sample_df["Screen_Height"]).values
        np.testing.assert_array_almost_equal(result["screen_area"].values, expected)

    def test_screen_aspect_correct(self, sample_df):
        result = add_screen_features(sample_df)
        # row 0: 320/480 ≈ 0.667
        assert abs(result["screen_aspect"].iloc[0] - 320 / 480) < 1e-6

    def test_does_not_mutate_original(self, sample_df):
        add_screen_features(sample_df)
        assert "screen_area" not in sample_df.columns


# ---------------------------------------------------------------------------
# build_user_features
# ---------------------------------------------------------------------------

class TestBuildUserFeatures:
    def test_one_row_per_user(self, sample_df):
        df = add_device_label(sample_df)
        df = add_screen_features(df)
        result = build_user_features(df)
        assert result["Hashed_ui"].nunique() == result.shape[0]

    def test_expected_columns(self, sample_df):
        df = add_device_label(sample_df)
        df = add_screen_features(df)
        result = build_user_features(df)
        for col in ["total_sessions", "total_pageviews", "avg_pageviews",
                    "unique_domains", "unique_categories"]:
            assert col in result.columns


# ---------------------------------------------------------------------------
# encode_categoricals
# ---------------------------------------------------------------------------

class TestEncodeCategoricals:
    def test_encodes_to_int(self, sample_df):
        result, encoders = encode_categoricals(sample_df, ["Country"])
        assert result["Country"].dtype in [int, np.int64, np.int32]

    def test_returns_encoder_per_col(self, sample_df):
        _, encoders = encode_categoricals(sample_df, ["Country", "DomainCategory"])
        assert "Country" in encoders
        assert "DomainCategory" in encoders

    def test_does_not_mutate_original(self, sample_df):
        original_country = sample_df["Country"].tolist()
        encode_categoricals(sample_df, ["Country"])
        assert sample_df["Country"].tolist() == original_country


# ---------------------------------------------------------------------------
# scale_features
# ---------------------------------------------------------------------------

class TestScaleFeatures:
    def test_output_shape(self, sample_df):
        X = sample_df[["Pageviews", "Screen_width"]].fillna(0)
        X_scaled, _ = scale_features(X)
        assert X_scaled.shape == X.shape

    def test_mean_near_zero(self, sample_df):
        X = sample_df[["Pageviews", "Screen_width"]].fillna(0)
        X_scaled, _ = scale_features(X)
        assert abs(X_scaled.mean()) < 1.0  # roughly centered

    def test_reuse_scaler(self, sample_df):
        X = sample_df[["Pageviews", "Screen_width"]].fillna(0)
        X_scaled, scaler = scale_features(X)
        X_scaled2, _ = scale_features(X, scaler=scaler)
        np.testing.assert_array_almost_equal(X_scaled, X_scaled2)
