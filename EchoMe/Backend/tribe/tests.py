"""
Tests for the EchoMe recommendation engine and evaluation harness.

Run from EchoMe/Backend:
    pytest tribe/tests.py -v
"""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from tribe.recommender import (
    AUDIO_FEATURES,
    CollaborativeFilter,
    ContentRecommender,
    HybridRecommender,
    build_feature_matrix,
    extract_feature_vector,
)
from tribe.evaluation.eval_harness import dcg, ndcg, precision_at_k, run_evaluation


# Representative tracks spanning the audio-feature space
TRACK_DANCE = {
    'danceability': 0.85, 'energy': 0.88, 'speechiness': 0.04,
    'acousticness': 0.02, 'instrumentalness': 0.00, 'liveness': 0.09,
    'valence': 0.91, 'tempo': 128.0,
}
TRACK_ACOUSTIC = {
    'danceability': 0.12, 'energy': 0.11, 'speechiness': 0.45,
    'acousticness': 0.93, 'instrumentalness': 0.75, 'liveness': 0.05,
    'valence': 0.08, 'tempo': 58.0,
}
TRACK_SIMILAR_TO_DANCE = {
    'danceability': 0.80, 'energy': 0.82, 'speechiness': 0.05,
    'acousticness': 0.03, 'instrumentalness': 0.00, 'liveness': 0.11,
    'valence': 0.87, 'tempo': 124.0,
}


class TestExtractFeatureVector:
    def test_output_length_matches_feature_list(self):
        vec = extract_feature_vector(TRACK_DANCE)
        assert vec.shape == (len(AUDIO_FEATURES),)

    def test_tempo_normalised_from_bpm(self):
        vec = extract_feature_vector({'tempo': 220.0})
        assert abs(vec[-1] - 1.0) < 1e-6

    def test_tempo_norm_used_directly_when_present(self):
        vec = extract_feature_vector({'tempo_norm': 0.5})
        assert abs(vec[-1] - 0.5) < 1e-6

    def test_all_values_clipped_to_unit_interval(self):
        track = {k: 5.0 for k in AUDIO_FEATURES}
        track['tempo'] = 999.0
        vec = extract_feature_vector(track)
        assert np.all(vec >= 0.0)
        assert np.all(vec <= 1.0)

    def test_missing_fields_default_to_zero(self):
        vec = extract_feature_vector({})
        assert np.all(vec == 0.0)

    def test_dtype_is_float64(self):
        vec = extract_feature_vector(TRACK_DANCE)
        assert vec.dtype == np.float64


class TestBuildFeatureMatrix:
    def test_shape(self):
        mat = build_feature_matrix([TRACK_DANCE, TRACK_ACOUSTIC, TRACK_SIMILAR_TO_DANCE])
        assert mat.shape == (3, len(AUDIO_FEATURES))

    def test_single_track_returns_2d(self):
        mat = build_feature_matrix([TRACK_DANCE])
        assert mat.ndim == 2
        assert mat.shape[0] == 1


class TestContentRecommender:
    def setup_method(self):
        self.rec = ContentRecommender()

    def test_user_profile_shape(self):
        profile = self.rec.compute_user_profile([TRACK_DANCE, TRACK_SIMILAR_TO_DANCE])
        assert profile.shape == (len(AUDIO_FEATURES),)

    def test_single_track_history_equals_its_vector(self):
        profile = self.rec.compute_user_profile([TRACK_DANCE])
        expected = extract_feature_vector(TRACK_DANCE)
        np.testing.assert_allclose(profile, expected)

    def test_empty_history_raises_value_error(self):
        with pytest.raises(ValueError):
            self.rec.compute_user_profile([])

    def test_empty_candidates_returns_empty_array(self):
        profile = self.rec.compute_user_profile([TRACK_DANCE])
        scores = self.rec.score_candidates(profile, [])
        assert len(scores) == 0

    def test_similar_track_scores_higher_than_dissimilar(self):
        profile = self.rec.compute_user_profile([TRACK_DANCE])
        scores = self.rec.score_candidates(profile, [TRACK_ACOUSTIC, TRACK_SIMILAR_TO_DANCE])
        assert scores[1] > scores[0]

    def test_scores_in_cosine_range(self):
        profile = self.rec.compute_user_profile([TRACK_DANCE])
        scores = self.rec.score_candidates(profile, [TRACK_DANCE, TRACK_ACOUSTIC, TRACK_SIMILAR_TO_DANCE])
        assert np.all(scores >= -1e-6)
        assert np.all(scores <= 1.0 + 1e-6)

    def test_identical_track_achieves_max_score(self):
        profile = self.rec.compute_user_profile([TRACK_DANCE])
        scores = self.rec.score_candidates(profile, [TRACK_DANCE, TRACK_ACOUSTIC])
        assert scores[0] > scores[1]
        assert abs(scores[0] - 1.0) < 1e-6


class TestCollaborativeFilter:
    """
    Interaction matrix:
        Users 0-1 like items 0-2 (cluster A)
        Users 2-3 like items 3-5 (cluster B)
    """

    def setup_method(self):
        self.cf = CollaborativeFilter()
        self.R = np.array([
            [1, 1, 1, 0, 0, 0],
            [1, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 1, 0],
            [0, 0, 0, 1, 1, 1],
        ], dtype=np.float64)
        self.cf.fit(self.R)

    def test_score_for_user_requires_fit(self):
        cf = CollaborativeFilter()
        with pytest.raises(RuntimeError):
            cf.score_for_user([0], 6)

    def test_output_length_equals_n_items(self):
        scores = self.cf.score_for_user([0, 1], 6)
        assert len(scores) == 6

    def test_scores_are_nonnegative(self):
        scores = self.cf.score_for_user([0, 1], 6)
        assert np.all(scores >= 0.0)

    def test_cluster_a_user_prefers_cluster_a_items(self):
        scores = self.cf.score_for_user([0, 1], 6)
        assert scores[2] > scores[3]
        assert scores[2] > scores[4]
        assert scores[2] > scores[5]

    def test_cluster_b_user_prefers_cluster_b_items(self):
        scores = self.cf.score_for_user([3, 4], 6)
        assert scores[5] > scores[0]
        assert scores[5] > scores[2]

    def test_out_of_range_history_index_ignored(self):
        scores = self.cf.score_for_user([0, 999], 6)
        assert len(scores) == 6

    def test_scores_normalised_to_max_one(self):
        scores = self.cf.score_for_user([0, 1, 2], 6)
        assert scores.max() <= 1.0 + 1e-9


class TestHybridRecommender:
    def setup_method(self):
        self.rec = HybridRecommender(cf_weight=0.0)

    def test_invalid_cf_weight_raises(self):
        with pytest.raises(ValueError):
            HybridRecommender(cf_weight=1.5)

    def test_negative_cf_weight_raises(self):
        with pytest.raises(ValueError):
            HybridRecommender(cf_weight=-0.1)

    def test_returns_up_to_top_k(self):
        results = self.rec.recommend(
            history_features=[TRACK_DANCE],
            candidate_features=[TRACK_ACOUSTIC, TRACK_DANCE, TRACK_SIMILAR_TO_DANCE],
            top_k=2,
        )
        assert len(results) == 2

    def test_fewer_candidates_than_k_returns_all_candidates(self):
        results = self.rec.recommend(
            history_features=[TRACK_DANCE],
            candidate_features=[TRACK_ACOUSTIC],
            top_k=10,
        )
        assert len(results) == 1

    def test_empty_candidates_returns_empty_list(self):
        results = self.rec.recommend(
            history_features=[TRACK_DANCE],
            candidate_features=[],
            top_k=10,
        )
        assert results == []

    def test_similar_track_ranked_first(self):
        results = self.rec.recommend(
            history_features=[TRACK_DANCE],
            candidate_features=[TRACK_ACOUSTIC, TRACK_SIMILAR_TO_DANCE],
            candidate_ids=['acoustic', 'similar'],
            top_k=2,
        )
        assert results[0][0] == 'similar'

    def test_scores_are_positive_floats(self):
        results = self.rec.recommend(
            history_features=[TRACK_DANCE],
            candidate_features=[TRACK_ACOUSTIC, TRACK_SIMILAR_TO_DANCE],
            top_k=2,
        )
        assert all(isinstance(score, float) for _, score in results)
        assert all(score > 0 for _, score in results)

    def test_result_is_list_of_tuples(self):
        results = self.rec.recommend(
            history_features=[TRACK_DANCE],
            candidate_features=[TRACK_ACOUSTIC],
            top_k=1,
        )
        assert len(results) == 1
        assert len(results[0]) == 2

    def test_cf_component_runs_without_error(self):
        R = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float64)
        rec_cf = HybridRecommender(cf_weight=0.8)
        rec_cf.cf.fit(R)
        candidates = [TRACK_DANCE, TRACK_ACOUSTIC, TRACK_SIMILAR_TO_DANCE]
        results = rec_cf.recommend(
            history_features=[TRACK_DANCE],
            candidate_features=candidates,
            candidate_ids=['0', '1', '2'],
            history_indices=[0],
            interaction_matrix=R,
            top_k=3,
        )
        assert len(results) == 3


class TestMetricFunctions:
    def test_precision_all_relevant(self):
        assert precision_at_k(['a', 'b', 'c'], {'a', 'b', 'c'}, 3) == pytest.approx(1.0)

    def test_precision_none_relevant(self):
        assert precision_at_k(['a', 'b', 'c'], {'d', 'e'}, 3) == pytest.approx(0.0)

    def test_precision_half_relevant(self):
        assert precision_at_k(['a', 'b', 'c', 'd'], {'a', 'c'}, 4) == pytest.approx(0.5)

    def test_precision_at_k_ignores_beyond_k(self):
        assert precision_at_k(['b', 'c', 'a'], {'a'}, 2) == pytest.approx(0.0)

    def test_dcg_single_hit_at_first_position(self):
        assert dcg([1, 0, 0], 3) == pytest.approx(1.0 / math.log2(2))

    def test_dcg_zero_all_irrelevant(self):
        assert dcg([0, 0, 0], 3) == pytest.approx(0.0)

    def test_ndcg_perfect_ranking_is_one(self):
        assert ndcg([1, 0, 0], 3) == pytest.approx(1.0)

    def test_ndcg_all_zeros_is_zero(self):
        assert ndcg([0, 0, 0], 3) == pytest.approx(0.0)

    def test_ndcg_reversed_order_less_than_one(self):
        val = ndcg([0, 0, 1], 3)
        assert 0.0 < val < 1.0

    def test_ndcg_bounded_in_unit_interval(self):
        for rels in [[1, 0, 1, 0, 1], [0, 1, 0], [1, 1, 1]]:
            val = ndcg(rels, len(rels))
            assert 0.0 <= val <= 1.0 + 1e-9


class TestEvaluationHarness:
    """Integration test: load the committed query set and run the full pipeline."""

    _query_set_path = Path(__file__).parent / 'evaluation' / 'query_set.json'

    def test_query_set_exists(self):
        assert self._query_set_path.exists(), (
            "query_set.json not found. Run 'python -m tribe.evaluation.generate_query_set' first."
        )

    def test_eval_produces_valid_precision(self):
        if not self._query_set_path.exists():
            pytest.skip("query_set.json not present")
        results = run_evaluation(self._query_set_path, k=10)
        assert 0.0 <= results['precision_at_k'] <= 1.0

    def test_eval_produces_valid_ndcg(self):
        if not self._query_set_path.exists():
            pytest.skip("query_set.json not present")
        results = run_evaluation(self._query_set_path, k=10)
        assert 0.0 <= results['ndcg_at_k'] <= 1.0

    def test_eval_covers_all_queries(self):
        if not self._query_set_path.exists():
            pytest.skip("query_set.json not present")
        results = run_evaluation(self._query_set_path, k=10)
        assert results['n_queries'] == 200

    def test_eval_ndcg_beats_random_baseline(self):
        if not self._query_set_path.exists():
            pytest.skip("query_set.json not present")
        results = run_evaluation(self._query_set_path, k=10)
        # For binary relevance with uniform random ranking, E[NDCG@k] = n_relevant / n_candidates.
        # Our NDCG@10 should be substantially above this random expectation.
        assert results['ndcg_at_k'] > results['random_baseline_ndcg_at_k'], (
            f"Recommender NDCG@10 {results['ndcg_at_k']} should exceed random baseline "
            f"{results['random_baseline_ndcg_at_k']}"
        )
