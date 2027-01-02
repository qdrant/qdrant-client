import weakref

import numpy as np
import pytest

from qdrant_client import models
from qdrant_client.conversions import common_types as types
from qdrant_client.local import distances
from qdrant_client.local.multi_distances import (
    MultiRecoQuery,
    calculate_multi_recommend_sum_scores,
)
from qdrant_client.local.sparse_distances import (
    SparseRecoQuery,
    calculate_sparse_recommend_sum_scores,
)


def test_recommend_sum_scores_releases_example_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    original = distances.calculate_distance_core
    rows: list[weakref.ReferenceType[types.NumpyArray]] = []

    def track_scores(
        example: types.NumpyArray, vectors: types.NumpyArray, distance: models.Distance
    ) -> types.NumpyArray:
        # The previous row can still belong to the loop variable, but older rows
        # should not be retained for the entire query.
        if len(rows) >= 2:
            assert rows[-2]() is None
        scores = original(example, vectors, distance)
        rows.append(weakref.ref(scores))
        return scores

    monkeypatch.setattr(distances, "calculate_distance_core", track_scores)
    query = distances.RecoQuery(
        positive=[[1.0], [2.0], [3.0]],
        negative=[[4.0]],
        strategy=models.RecommendStrategy.SUM_SCORES,
    )
    vectors = np.array([[1.0], [2.0]])
    scores = distances.calculate_recommend_sum_scores(query, vectors, models.Distance.DOT)
    np.testing.assert_array_equal(scores, [2.0, 4.0])


@pytest.mark.parametrize("count", [0, 1, 3])
def test_recommend_sum_scores_preserves_float32_reduction(count: int) -> None:
    # NumPy can use pairwise summation when there is just one candidate.
    examples = [[1e8]] + [[1.0]] * 15 + [[-1e8]]
    query = distances.RecoQuery(positive=examples, strategy=models.RecommendStrategy.SUM_SCORES)
    vectors = np.ones((count, 1))
    expected = np.repeat(np.array(examples, dtype=np.float32), count, axis=1).sum(axis=0)
    scores = distances.calculate_recommend_sum_scores(query, vectors, models.Distance.DOT)
    assert scores.dtype == np.float32
    np.testing.assert_array_equal(scores, expected)


def test_sparse_recommend_sum_scores_counts_disjoint_examples_as_zero() -> None:
    first = models.SparseVector(indices=[1], values=[2.0])
    second = models.SparseVector(indices=[2], values=[3.0])
    query = SparseRecoQuery(
        positive=[first, first], negative=[second], strategy=models.RecommendStrategy.SUM_SCORES
    )
    scores = calculate_sparse_recommend_sum_scores(query, [first, second])
    np.testing.assert_array_equal(scores, [8.0, -9.0])


def test_multi_recommend_sum_scores_negative_only() -> None:
    query = MultiRecoQuery(
        negative=[[[1.0], [2.0]], [[3.0]]], strategy=models.RecommendStrategy.SUM_SCORES
    )
    matrices = [np.array([[1.0], [2.0]]), np.array([[-1.0]])]
    scores = calculate_multi_recommend_sum_scores(query, matrices, models.Distance.DOT)
    np.testing.assert_array_equal(scores, [-12.0, 6.0])
