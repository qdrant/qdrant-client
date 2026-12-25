import numpy as np

from qdrant_client.http.models import RecommendStrategy, SparseVector
from qdrant_client.local.sparse_distances import (
    SparseRecoQuery,
    calculate_sparse_recommend_best_scores,
)


def test_sparse_recommend_best_scores_empty_examples_returns_finite_zeros():
    query = SparseRecoQuery(
        positive=[],
        negative=[],
        strategy=RecommendStrategy.BEST_SCORE,
    )
    vectors = [
        SparseVector(indices=[1, 2], values=[1.0, 2.0]),
        SparseVector(indices=[3], values=[0.5]),
    ]
    scores = calculate_sparse_recommend_best_scores(query, vectors)
    assert scores.dtype == np.float32
    assert np.array_equal(scores, np.zeros(len(vectors), dtype=np.float32))
    assert np.all(np.isfinite(scores))


def test_sparse_recommend_best_scores_empty_vectors():
    query = SparseRecoQuery(
        positive=[],
        negative=[],
        strategy=RecommendStrategy.BEST_SCORE,
    )
    scores = calculate_sparse_recommend_best_scores(query, [])
    assert scores.dtype == np.float32
    assert scores.shape == (0,)
