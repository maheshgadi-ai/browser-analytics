"""
tests/test_features.py
=======================
Unit tests for src/features.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from features import (
    build_rfm_features,
    build_interaction_matrix,
    top_domains_by_category,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def session_df():
    return pd.DataFrame({
        "Hashed_ui":      ["u1", "u1", "u2", "u2", "u3"],
        "Domain":         ["a.com", "b.com", "a.com", "c.com", "b.com"],
        "DomainCategory": ["Social", "News", "Social", "Video", "News"],
        "Pageviews":      [10.0, 5.0, 8.0, 3.0, 12.0],
        "session_date":   pd.to_datetime([
            "2013-08-01", "2013-08-05",
            "2013-08-02", "2013-08-03",
            "2013-08-01",
        ]),
    })


# ---------------------------------------------------------------------------
# build_rfm_features
# ---------------------------------------------------------------------------

class TestBuildRFMFeatures:
    def test_one_row_per_user(self, session_df):
        rfm = build_rfm_features(session_df)
        assert rfm["Hashed_ui"].nunique() == rfm.shape[0]

    def test_expected_columns(self, session_df):
        rfm = build_rfm_features(session_df)
        assert {"recency", "frequency", "monetary"}.issubset(rfm.columns)

    def test_recency_non_negative(self, session_df):
        rfm = build_rfm_features(session_df)
        assert (rfm["recency"] >= 0).all()

    def test_frequency_correct(self, session_df):
        rfm = build_rfm_features(session_df)
        u1_freq = rfm.loc[rfm["Hashed_ui"] == "u1", "frequency"].iloc[0]
        assert u1_freq == 2  # u1 has 2 sessions

    def test_monetary_correct(self, session_df):
        rfm = build_rfm_features(session_df)
        u1_mon = rfm.loc[rfm["Hashed_ui"] == "u1", "monetary"].iloc[0]
        assert u1_mon == 15.0  # 10 + 5


# ---------------------------------------------------------------------------
# build_interaction_matrix
# ---------------------------------------------------------------------------

class TestBuildInteractionMatrix:
    def test_returns_sparse_matrix(self, session_df):
        matrix, user_ids, domain_ids = build_interaction_matrix(session_df)
        assert isinstance(matrix, csr_matrix)

    def test_shape(self, session_df):
        matrix, user_ids, domain_ids = build_interaction_matrix(session_df)
        assert matrix.shape == (len(user_ids), len(domain_ids))

    def test_non_negative_values(self, session_df):
        matrix, _, _ = build_interaction_matrix(session_df)
        assert (matrix.data >= 0).all()

    def test_all_users_present(self, session_df):
        _, user_ids, _ = build_interaction_matrix(session_df)
        assert set(user_ids) == {"u1", "u2", "u3"}

    def test_all_domains_present(self, session_df):
        _, _, domain_ids = build_interaction_matrix(session_df)
        assert set(domain_ids) == {"a.com", "b.com", "c.com"}

    def test_pageview_aggregation(self, session_df):
        matrix, user_ids, domain_ids = build_interaction_matrix(session_df)
        u1_idx = user_ids.index("u1")
        a_idx  = domain_ids.index("a.com")
        # u1 visited a.com once with 10 pageviews
        assert matrix[u1_idx, a_idx] == 10.0


# ---------------------------------------------------------------------------
# top_domains_by_category
# ---------------------------------------------------------------------------

class TestTopDomainsByCategory:
    def test_limits_to_n(self, session_df):
        result = top_domains_by_category(session_df, n=1)
        # Each category should have at most 1 domain
        counts = result.groupby("DomainCategory")["Domain"].count()
        assert (counts <= 1).all()

    def test_columns_present(self, session_df):
        result = top_domains_by_category(session_df)
        assert {"DomainCategory", "Domain", "Pageviews"}.issubset(result.columns)

    def test_sorted_descending_within_category(self, session_df):
        result = top_domains_by_category(session_df, n=10)
        for cat, grp in result.groupby("DomainCategory"):
            pv = grp["Pageviews"].tolist()
            assert pv == sorted(pv, reverse=True), f"Category {cat!r} not sorted"
