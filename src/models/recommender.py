"""
recommender.py
==============
Content-based and collaborative-filtering recommendation systems for
predicting domains a user is likely to visit next.

Two approaches:
    1. Popularity baseline         — recommend globally popular domains,
                                     filtered to user's preferred categories.
    2. Item-based collaborative    — cosine similarity between domain vectors
                                     in the user-interaction matrix (ALS-ready).
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

MODELS_DIR = Path(__file__).resolve().parents[2] / "models" / "saved"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Popularity-based recommender
# ---------------------------------------------------------------------------

class PopularityRecommender:
    """
    Recommend the top-N globally popular domains that the user has NOT
    already visited, optionally restricted to a specific category.
    """

    def __init__(self) -> None:
        self._domain_scores: pd.Series | None = None
        self._domain_category: dict[str, str] = {}

    def fit(self, df: pd.DataFrame) -> "PopularityRecommender":
        """
        Fit on session-level DataFrame.

        Parameters
        ----------
        df : must contain columns [Domain, Pageviews, DomainCategory]
        """
        domain_agg = (
            df.groupby("Domain")
            .agg(total_pv=("Pageviews", "sum"), category=("DomainCategory", "first"))
            .reset_index()
        )
        self._domain_scores = domain_agg.set_index("Domain")["total_pv"]
        self._domain_category = domain_agg.set_index("Domain")["category"].to_dict()
        return self

    def recommend(
        self,
        user_domains: list[str],
        n: int = 10,
        category_filter: str | None = None,
    ) -> pd.DataFrame:
        """
        Return top-N recommended domains for a user.

        Parameters
        ----------
        user_domains     : domains the user has already visited
        n                : number of recommendations
        category_filter  : if given, restrict to this DomainCategory
        """
        assert self._domain_scores is not None, "Call fit() first."

        candidates = self._domain_scores.drop(index=user_domains, errors="ignore")

        if category_filter:
            mask = pd.Series(self._domain_category).reindex(candidates.index) == category_filter
            candidates = candidates[mask]

        top = candidates.nlargest(n).reset_index()
        top.columns = ["Domain", "Popularity_Score"]
        top["Category"] = top["Domain"].map(self._domain_category)
        return top


# ---------------------------------------------------------------------------
# Item-based collaborative-filtering recommender
# ---------------------------------------------------------------------------

class ItemBasedRecommender:
    """
    Item-based collaborative filtering using cosine similarity on the
    transposed user–domain interaction matrix.

    Suitable for the dataset size (< 10 k users, < 1 k domains).
    """

    def __init__(self) -> None:
        self._sim_matrix: np.ndarray | None = None
        self._domain_ids: list[str] = []
        self._user_ids: list[str] = []
        self._interaction: csr_matrix | None = None

    def fit(
        self,
        interaction_matrix: csr_matrix,
        user_ids: list[str],
        domain_ids: list[str],
    ) -> "ItemBasedRecommender":
        """
        Parameters
        ----------
        interaction_matrix : (n_users × n_domains) sparse matrix of pageviews
        user_ids           : row index labels
        domain_ids         : column index labels
        """
        self._interaction = interaction_matrix
        self._user_ids = user_ids
        self._domain_ids = domain_ids

        # Cosine similarity between domain vectors (columns)
        item_matrix = interaction_matrix.T  # (n_domains × n_users)
        self._sim_matrix = cosine_similarity(item_matrix)  # (n_domains × n_domains)
        return self

    def recommend(self, user_id: str, n: int = 10) -> pd.DataFrame:
        """
        Recommend top-N domains for a given user based on item similarity.

        For each domain the user has visited, accumulate similarity-weighted
        scores for all other domains. Return the top-N unseen domains.
        """
        assert self._sim_matrix is not None, "Call fit() first."

        if user_id not in self._user_ids:
            return pd.DataFrame(columns=["Domain", "Score"])

        u_idx = self._user_ids.index(user_id)
        user_vector = np.array(self._interaction[u_idx].todense()).flatten()

        # Weighted sum of similarities for visited domains
        scores = self._sim_matrix.T @ user_vector

        # Zero out already-visited domains
        visited_mask = user_vector > 0
        scores[visited_mask] = 0.0

        top_idx = np.argsort(scores)[::-1][:n]
        recommendations = pd.DataFrame({
            "Domain": [self._domain_ids[i] for i in top_idx],
            "Score": scores[top_idx],
        })
        return recommendations[recommendations["Score"] > 0]

    def save(self, path: str | Path = MODELS_DIR / "item_based_recommender.pkl") -> None:
        joblib.dump(self, path)
        print(f"  Recommender saved → {path}")

    @staticmethod
    def load(path: str | Path = MODELS_DIR / "item_based_recommender.pkl") -> "ItemBasedRecommender":
        return joblib.load(path)


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def precision_at_k(recommended: list[str], relevant: list[str], k: int) -> float:
    """Precision@K metric."""
    rec_k = recommended[:k]
    hits = len(set(rec_k) & set(relevant))
    return hits / k if k > 0 else 0.0


def recall_at_k(recommended: list[str], relevant: list[str], k: int) -> float:
    """Recall@K metric."""
    rec_k = recommended[:k]
    hits = len(set(rec_k) & set(relevant))
    return hits / len(relevant) if relevant else 0.0


def mean_average_precision(
    all_recommended: list[list[str]],
    all_relevant: list[list[str]],
    k: int = 10,
) -> float:
    """Mean Average Precision@K across all users."""
    ap_scores = []
    for rec, rel in zip(all_recommended, all_relevant):
        if not rel:
            continue
        hits = 0
        precision_sum = 0.0
        for i, domain in enumerate(rec[:k], 1):
            if domain in rel:
                hits += 1
                precision_sum += hits / i
        ap_scores.append(precision_sum / min(len(rel), k))
    return float(np.mean(ap_scores)) if ap_scores else 0.0
