"""
Hybrid recommendation engine for EchoMe.

Fuses content-based audio-feature similarity with user-based collaborative
filtering to produce ranked song recommendations.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple

AUDIO_FEATURES = [
    'danceability',
    'energy',
    'speechiness',
    'acousticness',
    'instrumentalness',
    'liveness',
    'valence',
    'tempo_norm',
]


def extract_feature_vector(track_features: Dict) -> np.ndarray:
    """
    Return a unit-interval numpy vector from a track's audio feature dict.

    Accepts both raw Spotify API dicts (with 'tempo' in BPM) and synthetic
    dicts (with pre-normalised 'tempo_norm'). All values are clipped to [0, 1].
    """
    tempo_norm = track_features.get('tempo_norm')
    if tempo_norm is None:
        tempo_norm = track_features.get('tempo', 0.0) / 220.0

    vec = np.array([
        track_features.get('danceability', 0.0),
        track_features.get('energy', 0.0),
        track_features.get('speechiness', 0.0),
        track_features.get('acousticness', 0.0),
        track_features.get('instrumentalness', 0.0),
        track_features.get('liveness', 0.0),
        track_features.get('valence', 0.0),
        tempo_norm,
    ], dtype=np.float64)
    return np.clip(vec, 0.0, 1.0)


def build_feature_matrix(tracks: List[Dict]) -> np.ndarray:
    """Stack per-track feature vectors into an (n, d) matrix."""
    return np.vstack([extract_feature_vector(t) for t in tracks])


def _cosine_batch(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Cosine similarity between query (d,) and each row of matrix (n, d)."""
    q_norm = np.linalg.norm(query)
    if q_norm == 0:
        return np.zeros(len(matrix))
    normed_q = query / q_norm
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1e-9
    normed_mat = matrix / norms
    return normed_mat @ normed_q


class ContentRecommender:
    """
    Content-based filter: ranks songs by cosine similarity of Spotify audio
    feature vectors against the user's mean listening profile.
    """

    def compute_user_profile(self, history_features: List[Dict]) -> np.ndarray:
        """Average audio feature vector across the user's listening history."""
        if not history_features:
            raise ValueError("history_features must not be empty")
        return build_feature_matrix(history_features).mean(axis=0)

    def score_candidates(
        self,
        user_profile: np.ndarray,
        candidate_features: List[Dict],
    ) -> np.ndarray:
        """Cosine similarity of user_profile against each candidate track."""
        if not candidate_features:
            return np.array([])
        return _cosine_batch(user_profile, build_feature_matrix(candidate_features))


class CollaborativeFilter:
    """
    User-based collaborative filter on a binary user-item interaction matrix.

    R[i, j] = 1  means user i has interacted with item j (e.g. added to a playlist).

    For a new query user represented by their item interaction vector, we compute
    cosine similarity to every row in R and aggregate their item scores.
    """

    def __init__(self) -> None:
        self._R: Optional[np.ndarray] = None

    def fit(self, interaction_matrix: np.ndarray) -> None:
        """Store and cache the interaction matrix."""
        self._R = interaction_matrix.astype(np.float64)

    def score_for_user(
        self,
        user_history_indices: List[int],
        n_items: int,
    ) -> np.ndarray:
        """
        Produce a score vector of length n_items for a query user.

        Parameters
        ----------
        user_history_indices : global item indices the query user has seen
        n_items : total catalogue size (determines output length)
        """
        if self._R is None:
            raise RuntimeError("Call fit() before score_for_user()")

        query_vec = np.zeros(n_items, dtype=np.float64)
        for idx in user_history_indices:
            if 0 <= idx < n_items:
                query_vec[idx] = 1.0

        user_sims = _cosine_batch(query_vec, self._R)
        scores = user_sims @ self._R
        max_score = scores.max()
        if max_score > 0:
            scores /= max_score
        return scores


class HybridRecommender:
    """
    Blends content-based and collaborative-filtering scores.

    Parameters
    ----------
    cf_weight : float in [0, 1]
        Weight of the CF signal. 0 = pure content, 1 = pure CF.
        Default 0.4 (content-biased; CF improves with more users).
    """

    def __init__(self, cf_weight: float = 0.4) -> None:
        if not 0.0 <= cf_weight <= 1.0:
            raise ValueError("cf_weight must be in [0, 1]")
        self.cf_weight = cf_weight
        self.content_rec = ContentRecommender()
        self.cf = CollaborativeFilter()

    def recommend(
        self,
        history_features: List[Dict],
        candidate_features: List[Dict],
        candidate_ids: Optional[List[str]] = None,
        history_indices: Optional[List[int]] = None,
        interaction_matrix: Optional[np.ndarray] = None,
        top_k: int = 10,
    ) -> List[Tuple[str, float]]:
        """
        Rank candidates and return up to top_k (track_id, score) pairs.

        Parameters
        ----------
        history_features : audio feature dicts for the user's known tracks
        candidate_features : audio feature dicts for songs to score
        candidate_ids : parallel list of string ids for candidate_features
        history_indices : global catalogue indices for the user's history tracks
        interaction_matrix : R (n_users x n_items); required for CF signal
        top_k : maximum results to return
        """
        if not candidate_features:
            return []

        n = len(candidate_features)
        if candidate_ids is None:
            candidate_ids = [str(i) for i in range(n)]

        profile = self.content_rec.compute_user_profile(history_features)
        content_scores = self.content_rec.score_candidates(profile, candidate_features)

        max_cs = content_scores.max()
        if max_cs > 0:
            content_scores = content_scores / max_cs

        cf_scores = np.zeros(n, dtype=np.float64)
        if (
            self.cf_weight > 0
            and interaction_matrix is not None
            and history_indices is not None
        ):
            n_total = interaction_matrix.shape[1]
            self.cf.fit(interaction_matrix)
            full_cf = self.cf.score_for_user(history_indices, n_total)
            try:
                for pos, cid in enumerate(candidate_ids):
                    gidx = int(cid)
                    if 0 <= gidx < n_total:
                        cf_scores[pos] = full_cf[gidx]
            except (ValueError, TypeError):
                pass

        hybrid = (1.0 - self.cf_weight) * content_scores + self.cf_weight * cf_scores
        top_count = min(top_k, n)
        ranked = np.argsort(-hybrid)[:top_count]
        return [(candidate_ids[i], float(hybrid[i])) for i in ranked]
