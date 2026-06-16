"""
Generate a reproducible synthetic evaluation query set for EchoMe.

Audio feature distributions are calibrated from published Spotify dataset
statistics (Lamere 2014, Spotify API developer studies). Run this once and
commit query_set.json; do not regenerate to preserve reproducibility.

Usage:
    cd EchoMe/Backend
    python -m tribe.evaluation.generate_query_set
"""

import json
from pathlib import Path

import numpy as np

SEED = 42
N_ITEMS = 500
N_USERS = 200
N_TRAIN = 20
N_TEST = 10
N_LIBRARY = N_TRAIN + N_TEST

# Beta distribution parameters (a, b) fitted to match published Spotify means/stds
FEATURE_PARAMS = {
    'danceability':     {'a': 3.5, 'b': 2.8},   # mean ~0.56
    'energy':           {'a': 3.1, 'b': 2.2},   # mean ~0.59
    'speechiness':      {'a': 0.8, 'b': 7.0},   # mean ~0.10
    'acousticness':     {'a': 1.2, 'b': 2.5},   # mean ~0.32
    'instrumentalness': {'a': 0.5, 'b': 3.5},   # mean ~0.12
    'liveness':         {'a': 1.5, 'b': 6.0},   # mean ~0.20
    'valence':          {'a': 2.2, 'b': 2.5},   # mean ~0.47
}
TEMPO_MEAN = 0.554   # ~122 BPM / 220
TEMPO_STD = 0.136

FEATURE_KEYS = list(FEATURE_PARAMS.keys()) + ['tempo_norm']


def _sample_catalog(n: int, rng: np.random.Generator) -> list:
    catalog = []
    for i in range(n):
        features = {'track_id': str(i)}
        for feat, p in FEATURE_PARAMS.items():
            features[feat] = round(float(np.clip(rng.beta(p['a'], p['b']), 0.0, 1.0)), 6)
        features['tempo_norm'] = round(float(np.clip(rng.normal(TEMPO_MEAN, TEMPO_STD), 0.0, 1.0)), 6)
        catalog.append(features)
    return catalog


def _feature_vec(item: dict) -> np.ndarray:
    return np.array([item[k] for k in FEATURE_KEYS])


def _sample_user_library(
    catalog_vecs: np.ndarray,
    rng: np.random.Generator,
    n_library: int,
    temperature: float = 6.0,
) -> tuple:
    """
    Sample a taste centroid for the user, then draw n_library songs from the
    catalogue with probability proportional to taste similarity.

    Returns (sorted_indices, taste_centroid_list).
    """
    taste_parts = []
    for feat, p in FEATURE_PARAMS.items():
        taste_parts.append(float(np.clip(rng.beta(p['a'], p['b']), 0.0, 1.0)))
    taste_parts.append(float(np.clip(rng.normal(TEMPO_MEAN, TEMPO_STD), 0.0, 1.0)))
    taste = np.array(taste_parts)

    sims = _cosine_batch(taste, catalog_vecs)
    logits = sims * temperature
    logits -= logits.max()
    probs = np.exp(logits)
    probs /= probs.sum()

    indices = rng.choice(len(catalog_vecs), size=n_library, replace=False, p=probs)
    return indices.tolist(), [round(v, 6) for v in taste.tolist()]


def _cosine_batch(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    q_norm = np.linalg.norm(query)
    if q_norm == 0:
        return np.zeros(len(matrix))
    normed_q = query / q_norm
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1e-9
    return (matrix / norms) @ normed_q


def generate(output_path: Path) -> None:
    rng = np.random.default_rng(SEED)

    catalog = _sample_catalog(N_ITEMS, rng)
    catalog_vecs = np.stack([_feature_vec(item) for item in catalog])

    queries = []
    interactions = []

    for uid in range(N_USERS):
        indices, taste = _sample_user_library(catalog_vecs, rng, N_LIBRARY)
        # Shuffle with a per-user seed so the train/test split is stable
        perm_rng = np.random.default_rng(SEED + uid * 1000 + 7)
        perm = perm_rng.permutation(len(indices)).tolist()
        indices = [indices[i] for i in perm]

        train_indices = indices[:N_TRAIN]
        test_indices = indices[N_TRAIN:]

        train_ids = [catalog[i]['track_id'] for i in train_indices]
        test_ids = [catalog[i]['track_id'] for i in test_indices]

        queries.append({
            'user_id': str(uid),
            'taste_centroid': taste,
            'train_track_ids': train_ids,
            'test_track_ids': test_ids,
        })
        interactions.append(train_indices)

    output = {
        'meta': {
            'n_users': N_USERS,
            'n_items': N_ITEMS,
            'n_train_per_user': N_TRAIN,
            'n_test_per_user': N_TEST,
            'seed': SEED,
            'feature_keys': FEATURE_KEYS,
            'description': (
                'Synthetic eval set with Spotify-calibrated audio feature distributions. '
                'Each query has 20 train songs (recommender input) and 10 held-out test '
                'songs (ground truth). Interactions stores per-user train item indices '
                'for building the CF matrix.'
            ),
        },
        'catalog': catalog,
        'queries': queries,
        'interactions': interactions,
    }

    with open(output_path, 'w') as f:
        json.dump(output, f, separators=(',', ':'))

    n_bytes = output_path.stat().st_size
    print(f"Generated {N_USERS} queries over {N_ITEMS} items -> {output_path} ({n_bytes:,} bytes)")


if __name__ == '__main__':
    here = Path(__file__).parent
    generate(here / 'query_set.json')
