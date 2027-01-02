from collections.abc import Iterator

import numpy as np
import pytest

from qdrant_client.http import models
from qdrant_client.local.distances import (
    RecoQuery,
    calculate_recommend_best_scores,
    max_recommend_scores,
)
from qdrant_client.local.multi_distances import (
    MultiRecoQuery,
    calculate_multi_recommend_best_scores,
)
from qdrant_client.local.sparse_distances import (
    SparseRecoQuery,
    calculate_sparse_recommend_best_scores,
)


@pytest.mark.parametrize("kind", ["dense", "sparse", "multi"])
@pytest.mark.parametrize("side", ["both", "positive", "negative"])
def test_best_scores_per_candidate(kind: str, side: str) -> None:
    # Dot products against the basis vectors are the example values themselves.
    # The best example differs by candidate. The last pair ties only after casting to float32.
    positive = [[-4.0, 3.0, 2.0], [-2.0, 1.0, 5.00000001]] if side != "negative" else []
    negative = [[-3.0, 4.0, 1.0], [-5.0, 0.0, 5.0]] if side != "positive" else []
    vectors = np.eye(3, dtype=np.float32)
    strategy = models.RecommendStrategy.BEST_SCORE
    if kind == "dense":
        actual = calculate_recommend_best_scores(
            RecoQuery(positive, negative, strategy), vectors, models.Distance.DOT
        )
    elif kind == "multi":
        actual = calculate_multi_recommend_best_scores(
            MultiRecoQuery([[p] for p in positive], [[n] for n in negative], strategy),
            [row[None, :] for row in vectors],
            models.Distance.DOT,
        )
    else:

        def sparse(row: list[float]) -> models.SparseVector:
            return models.SparseVector(indices=[0, 1, 2], values=row)

        actual = calculate_sparse_recommend_best_scores(
            SparseRecoQuery(
                [sparse(p) for p in positive], [sparse(n) for n in negative], strategy
            ),
            [sparse(row.tolist()) for row in vectors],
        )

    expected = {
        "both": [1 / 6, -9 / 10, -11 / 12],
        "positive": [1 / 6, 7 / 8, 11 / 12],
        "negative": [-1 / 8, -9 / 10, -11 / 12],
    }
    assert actual.dtype == np.float32
    np.testing.assert_allclose(actual, expected[side], atol=1e-7)


def test_max_recommend_scores_reduces_one_row_at_a_time() -> None:
    def rows() -> Iterator[np.ndarray]:
        # A reused result buffer must be consumed before the next example.
        row = np.array([np.nan, -4.0, 2.0])
        yield row
        row[:] = [8.0, -2.0, 1.0]
        yield row

    actual = max_recommend_scores(rows(), 3)
    assert actual.dtype == np.float32
    np.testing.assert_array_equal(actual, [np.nan, -2.0, 2.0])
    np.testing.assert_array_equal(max_recommend_scores([], 2), [-np.inf, -np.inf])
