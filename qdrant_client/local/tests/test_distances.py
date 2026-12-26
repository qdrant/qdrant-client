from unittest.mock import patch

import numpy as np
import pytest

from qdrant_client.http import models
from qdrant_client.local import sparse_distances
from qdrant_client.local.distances import (
    ContextPair,
    DiscoveryQuery,
    NaiveFeedbackCoefficients,
    RecoQuery,
    calculate_distance,
)
from qdrant_client.local.multi_distances import (
    MultiDiscoveryQuery,
    MultiRecoQuery,
    calculate_multi_distance,
)
from qdrant_client.local.sparse_distances import calculate_distance_sparse, sparse_avg


def test_distances() -> None:
    query = np.array([1.0, 2.0, 3.0])
    vectors = np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])
    assert np.allclose(calculate_distance(query, vectors, models.Distance.DOT), [14.0, 14.0])
    assert np.allclose(calculate_distance(query, vectors, models.Distance.EUCLID), [0.0, 0.0])
    assert np.allclose(calculate_distance(query, vectors, models.Distance.MANHATTAN), [0.0, 0.0])
    assert np.allclose(calculate_distance(query, vectors, models.Distance.COSINE), [1.0, 1.0])

    query = np.array([1.0, 0.0, 1.0])
    vectors = np.array([[1.0, 2.0, 3.0], [0.0, 1.0, 0.0]])

    assert np.allclose(
        calculate_distance(query, vectors, models.Distance.DOT), [4.0, 0.0], atol=0.0001
    )
    assert np.allclose(
        calculate_distance(query, vectors, models.Distance.EUCLID),
        [2.82842712, 1.7320508],
        atol=0.0001,
    )

    assert np.allclose(
        calculate_distance(query, vectors, models.Distance.MANHATTAN),
        [4.0, 3.0],
        atol=0.0001,
    )
    assert np.allclose(
        calculate_distance(query, vectors, models.Distance.COSINE),
        [0.75592895, 0.0],
        atol=0.0001,
    )

    sparse_query = models.SparseVector(indices=[1, 2], values=[1, 2])
    sparse_vectors = [models.SparseVector(indices=[10, 20], values=[1, 2])]

    assert calculate_distance_sparse(sparse_query, sparse_vectors) == [np.float32("-inf")]

    sparse_vectors = [
        models.SparseVector(indices=[1, 2], values=[3, 4]),
        models.SparseVector(indices=[1, 2, 3], values=[1, 2, 3]),
    ]
    assert np.allclose(
        calculate_distance_sparse(sparse_query, sparse_vectors), [11.0, 5], atol=0.0001
    )

    multivector_query = np.array([[1, 2, 3], [3, 4, 5]])
    docs = [np.array([[1, 2, 3], [0, 1, 2]])]
    assert calculate_multi_distance(multivector_query, docs, models.Distance.DOT)[0] == 40.0


def test_sparse_average_keeps_cancelled_entries_and_counts_empty_examples() -> None:
    examples = [
        models.SparseVector(indices=[3, 9], values=[2.0, 3.0]),
        models.SparseVector(indices=[1, 3], values=[-6.0, -2.0]),
        models.SparseVector(indices=[], values=[]),
    ]
    # A shared index with a zero score is distinct from no overlap in sparse search.
    assert sparse_avg(examples) == models.SparseVector(indices=[1, 3, 9], values=[-2.0, 0.0, 1.0])
    assert sparse_avg([]) == models.SparseVector(indices=[], values=[])


@pytest.mark.parametrize(("score_budget", "batches"), [(15, 1), (6, 3)])
def test_sparse_feedback_reuses_each_example_score(score_budget: int, batches: int) -> None:
    vectors = [models.SparseVector(indices=[i], values=[1.0]) for i in range(4)]
    query = sparse_distances.SparseNaiveFeedbackQuery(
        target=vectors[0],
        feedback=[
            sparse_distances.SparseFeedbackItem(vectors[0], 1.0),
            sparse_distances.SparseFeedbackItem(vectors[1], 0.25),
            sparse_distances.SparseFeedbackItem(vectors[2], 0.0),
        ],
        coefficients=NaiveFeedbackCoefficients(a=0.5, b=2.0, c=1.0),
    )

    # With a budget of six scores and three examples, the last point is a batch of one.
    vectors.append(models.SparseVector(indices=[0, 2], values=[2.0, 3.0]))
    with (
        patch.object(sparse_distances, "_MAX_FEEDBACK_SCORES_PER_BATCH", score_budget),
        patch.object(
            sparse_distances, "calculate_distance_sparse", wraps=calculate_distance_sparse
        ) as distance,
    ):
        scores = sparse_distances.calculate_sparse_naive_feedback_scores(query, vectors)

    # The three pairs have weights 0.75**2, 1 and 0.25**2. The fourth vector has no overlap.
    np.testing.assert_array_equal(scores, [2.0625, -0.5, -1.0625, 0.0, 0.9375])
    assert distance.call_count == 1 + batches * len(query.feedback)


def test_sparse_feedback_skips_pairs_for_tied_ratings() -> None:
    vector = models.SparseVector(indices=[1], values=[2.0])
    query = sparse_distances.SparseNaiveFeedbackQuery(
        target=vector,
        feedback=[sparse_distances.SparseFeedbackItem(vector, 0.5) for _ in range(3)],
        coefficients=NaiveFeedbackCoefficients(a=0.5, b=2.0, c=1.0),
    )

    with patch.object(sparse_distances, "permutations") as pairs:
        scores = sparse_distances.calculate_sparse_naive_feedback_scores(query, [vector])

    np.testing.assert_array_equal(scores, [2.0])
    pairs.assert_not_called()


def test_cosine_does_not_mutate_query() -> None:
    # cosine_similarity used to normalize its `query` argument in place,
    # corrupting caller-owned arrays. `vectors` is intentionally still
    # normalized in place: on cosine collections it is always already
    # unit-normalized through the normal client API (normalized on upsert),
    # so mutating it in place is a no-op there, and it avoids an unnecessary
    # copy of what can be a large candidate set.
    query = np.array([3.0, 4.0], dtype=np.float32)
    vectors = np.array([[6.0, 8.0], [1.0, 0.0]], dtype=np.float32)
    query_snapshot = query.copy()

    result = calculate_distance(query, vectors, models.Distance.COSINE)

    assert np.array_equal(query, query_snapshot), "query must not be mutated"
    # [6, 8] is colinear with the query -> 1.0; [1, 0] -> 3/5 = 0.6
    assert np.allclose(result, [1.0, 0.6], atol=0.0001)

    # 2D (multivector-style) query path must also leave the query untouched
    query_2d = np.array([[3.0, 4.0], [0.0, 5.0]], dtype=np.float32)
    query_2d_snapshot = query_2d.copy()
    vectors_for_2d = np.array([[6.0, 8.0], [1.0, 0.0]], dtype=np.float32)
    result_2d = calculate_distance(query_2d, vectors_for_2d, models.Distance.COSINE)
    assert np.array_equal(query_2d, query_2d_snapshot), "2D query must not be mutated"
    # per-row cosine of [[3, 4], [0, 5]] against [[6, 8], [1, 0]]
    assert np.allclose(result_2d, [[1.0, 0.6], [0.8, 0.0]], atol=0.0001)


def test_cosine_accepts_integer_dtype_query() -> None:
    # In-place normalization of `query` used to raise UFuncTypeError on an
    # integer query array, unlike the dot/euclidean/manhattan distances.
    # `vectors` is still expected to be float, matching how the client always
    # stores cosine vectors (see comment in cosine_similarity).
    query = np.array([3, 4], dtype=np.int64)
    vectors = np.array([[6.0, 8.0], [1.0, 0.0]], dtype=np.float32)
    result = calculate_distance(query, vectors, models.Distance.COSINE)
    assert np.allclose(result, [1.0, 0.6], atol=0.0001)


def test_nan_rejected() -> None:
    nan_vector = [1.0, float("nan"), 3.0]
    vectors = np.array([[1.0, 2.0, 3.0]])

    with pytest.raises(ValueError, match="Query vector must not contain NaN"):
        calculate_distance(np.array(nan_vector), vectors, models.Distance.DOT)

    with pytest.raises(ValueError, match="Query matrix must not contain NaN"):
        calculate_multi_distance(
            np.array([nan_vector]), [np.array([[1.0, 2.0, 3.0]])], models.Distance.DOT
        )

    with pytest.raises(ValueError, match="Positive vectors must not contain NaN"):
        RecoQuery(positive=[nan_vector], strategy=models.RecommendStrategy.BEST_SCORE)

    with pytest.raises(ValueError, match="Positive vector must not contain NaN"):
        ContextPair(positive=nan_vector, negative=[1.0, 2.0, 3.0])

    with pytest.raises(ValueError, match="Target vector must not contain NaN"):
        DiscoveryQuery(target=nan_vector, context=[])

    with pytest.raises(ValueError, match="Positive vectors must not contain NaN"):
        MultiRecoQuery(positive=[[nan_vector]], strategy=models.RecommendStrategy.BEST_SCORE)

    with pytest.raises(ValueError, match="Target vector must not contain NaN"):
        MultiDiscoveryQuery(target=[nan_vector], context=[])
