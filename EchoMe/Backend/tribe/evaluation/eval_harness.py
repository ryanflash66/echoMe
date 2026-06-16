"""
Evaluation harness for the EchoMe hybrid recommendation engine.

Loads the committed query_set.json, runs HybridRecommender on all 200 queries
in a leave-some-out setting, and computes precision@10 and NDCG@10.

Leave-some-out protocol:
    Each user has 20 training songs (recommender input) and 10 held-out test
    songs (ground truth). Candidates are all 480 catalogue songs not in train.
    A hit is a held-out song that appears in the top-10 results.

Usage:
    cd EchoMe/Backend
    python -m tribe.evaluation.eval_harness
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

# Allow running as a script or as a module from Backend/
_here = Path(__file__).parent
_backend = _here.parent.parent
if str(_backend) not in sys.path:
    sys.path.insert(0, str(_backend))

from tribe.recommender import HybridRecommender


def dcg(relevances: list, k: int) -> float:
    """Discounted Cumulative Gain at position k."""
    total = 0.0
    for i, rel in enumerate(relevances[:k]):
        total += rel / math.log2(i + 2)
    return total


def ndcg(relevances: list, k: int) -> float:
    """Normalised DCG at position k."""
    ideal_dcg = dcg(sorted(relevances, reverse=True), k)
    if ideal_dcg == 0.0:
        return 0.0
    return dcg(relevances, k) / ideal_dcg


def precision_at_k(recommended_ids: list, relevant_set: set, k: int) -> float:
    """Fraction of top-k results that are relevant."""
    hits = sum(1 for r in recommended_ids[:k] if r in relevant_set)
    return hits / k


def run_evaluation(query_set_path: Path, k: int = 10) -> dict:
    with open(query_set_path) as f:
        data = json.load(f)

    catalog_list = data['catalog']
    n_items = len(catalog_list)
    n_users = len(data['queries'])

    catalog_by_id = {item['track_id']: item for item in catalog_list}

    # Build binary interaction matrix from training interactions
    interaction_matrix = np.zeros((n_users, n_items), dtype=np.float64)
    for uid, train_indices in enumerate(data['interactions']):
        for idx in train_indices:
            interaction_matrix[uid, idx] = 1.0

    rec = HybridRecommender(cf_weight=0.4)
    # Pre-fit CF so it is not refitted on every query
    rec.cf.fit(interaction_matrix)

    p_scores = []
    ndcg_scores = []

    for query in data['queries']:
        train_ids = query['train_track_ids']
        test_id_set = set(query['test_track_ids'])
        train_id_set = set(train_ids)

        history_features = [catalog_by_id[tid] for tid in train_ids]
        history_indices = [int(tid) for tid in train_ids]

        # Candidates: every catalogue item not in the training set
        candidate_features = [
            item for item in catalog_list
            if item['track_id'] not in train_id_set
        ]
        candidate_ids = [item['track_id'] for item in candidate_features]

        # Reuse the already-fitted CF; pass interaction_matrix so recommend()
        # can index into it by candidate_id
        results = rec.recommend(
            history_features=history_features,
            candidate_features=candidate_features,
            candidate_ids=candidate_ids,
            history_indices=history_indices,
            interaction_matrix=interaction_matrix,
            top_k=k,
        )

        recommended_ids = [r[0] for r in results]
        relevances = [1 if rid in test_id_set else 0 for rid in recommended_ids]

        p_scores.append(precision_at_k(recommended_ids, test_id_set, k))
        ndcg_scores.append(ndcg(relevances, k))

    n_test_per_user = data['meta']['n_test_per_user']
    n_candidates = n_items - data['meta']['n_train_per_user']
    # For binary relevance with random ranking, E[NDCG@k] = n_relevant / n_candidates
    random_baseline = round(n_test_per_user / n_candidates, 4)
    return {
        'k': k,
        'n_queries': n_users,
        'n_items': n_items,
        'cf_weight': 0.4,
        'precision_at_k': round(float(np.mean(p_scores)), 4),
        'ndcg_at_k': round(float(np.mean(ndcg_scores)), 4),
        'precision_std': round(float(np.std(p_scores)), 4),
        'ndcg_std': round(float(np.std(ndcg_scores)), 4),
        'random_baseline_precision_at_k': random_baseline,
        'random_baseline_ndcg_at_k': random_baseline,
        'ndcg_lift_over_random': round(float(np.mean(ndcg_scores)) / random_baseline, 2),
    }


if __name__ == '__main__':
    here = Path(__file__).parent
    query_set_path = here / 'query_set.json'

    if not query_set_path.exists():
        print("ERROR: query_set.json not found. Run generate_query_set.py first.")
        sys.exit(1)

    print("Running evaluation...")
    results = run_evaluation(query_set_path, k=10)

    print(json.dumps(results, indent=2))

    out_path = here / 'results.json'
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nPrecision@10              : {results['precision_at_k']:.4f}")
    print(f"NDCG@10                   : {results['ndcg_at_k']:.4f}")
    print(f"Random baseline (P@10 and NDCG@10): {results['random_baseline_ndcg_at_k']:.4f}")
    print(f"NDCG lift over random     : {results['ndcg_lift_over_random']:.2f}x")
    print(f"\nResults written to {out_path}")
