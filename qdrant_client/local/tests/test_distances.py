import numpy as np
import pytest

from qdrant_client.http import models
from qdrant_client.local.distances import (
    ContextPair,
    DiscoveryQuery,
    RecoQuery,
    calculate_distance,
    calculate_distance_core,
    calculate_recommend_best_scores,
    fast_sigmoid,
    scaled_fast_sigmoid,
)
from qdrant_client.local.multi_distances import (
    MultiDiscoveryQuery,
    MultiRecoQuery,
    calculate_multi_distance,
    calculate_multi_recommend_best_scores,
)
from qdrant_client.local.sparse_distances import (
    SparseRecoQuery,
    calculate_distance_sparse,
    calculate_sparse_recommend_best_scores,
    sparse_avg,
)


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


def _scaled_fast_sigmoid_finite(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return np.float32(0.5) * (x / (np.float32(1.0) + np.abs(x)) + np.float32(1.0))


def test_fast_sigmoid_infinities_nan_and_finite_values() -> None:
    pos_inf = fast_sigmoid(np.float32(np.inf))
    neg_inf = fast_sigmoid(np.float32(-np.inf))
    nan_value = fast_sigmoid(np.float32(np.nan))

    assert pos_inf == np.float32(1.0)
    assert neg_inf == np.float32(-1.0)
    assert np.isnan(nan_value)
    assert pos_inf.dtype == np.float32
    assert neg_inf.dtype == np.float32

    assert scaled_fast_sigmoid(np.float32(np.inf)) == np.float32(1.0)
    assert scaled_fast_sigmoid(np.float32(-np.inf)) == np.float32(0.0)
    assert np.isnan(scaled_fast_sigmoid(np.float32(np.nan)))
    assert scaled_fast_sigmoid(np.float32(np.inf)).dtype == np.float32
    assert scaled_fast_sigmoid(np.float32(-np.inf)).dtype == np.float32

    finite = np.float32(2.0)
    assert fast_sigmoid(finite) == pytest.approx(finite / (1.0 + abs(finite)))
    assert scaled_fast_sigmoid(finite) == pytest.approx(0.5 * (finite / (1.0 + abs(finite)) + 1.0))
    assert -1.0 < float(fast_sigmoid(np.float32(-8.0))) < 0.0
    assert 0.0 < float(scaled_fast_sigmoid(np.float32(-8.0))) < 0.5


DISTANCES = [
    models.Distance.DOT,
    models.Distance.COSINE,
    models.Distance.EUCLID,
    models.Distance.MANHATTAN,
]


@pytest.mark.parametrize("distance", DISTANCES)
def test_recommend_best_scores_empty_positive_and_negative(distance: models.Distance) -> None:
    vectors = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]], dtype=np.float32)
    query = RecoQuery(positive=[], negative=[], strategy=models.RecommendStrategy.BEST_SCORE)

    scores = calculate_recommend_best_scores(query, vectors, distance)

    assert scores.shape == (3,)
    assert scores.dtype == np.float32
    assert np.all(np.isfinite(scores))
    assert np.allclose(scores, np.zeros(3, dtype=np.float32))


@pytest.mark.parametrize("distance", DISTANCES)
def test_recommend_best_scores_only_positive(distance: models.Distance) -> None:
    vectors = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]], dtype=np.float32)
    positive = [[1.0, 0.0], [0.5, 0.5]]
    query = RecoQuery(positive=positive, negative=[], strategy=models.RecommendStrategy.BEST_SCORE)

    scores = calculate_recommend_best_scores(query, vectors, distance)
    best_positive = np.maximum(
        calculate_distance_core(np.array(positive[0], dtype=np.float32), vectors, distance),
        calculate_distance_core(np.array(positive[1], dtype=np.float32), vectors, distance),
    )
    expected = _scaled_fast_sigmoid_finite(best_positive)

    assert scores.shape == (3,)
    assert scores.dtype == np.float32
    assert np.all(np.isfinite(scores))
    assert np.allclose(scores, expected)


@pytest.mark.parametrize("distance", DISTANCES)
def test_recommend_best_scores_only_negative(distance: models.Distance) -> None:
    vectors = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]], dtype=np.float32)
    negative = [[1.0, 0.0], [0.0, 1.0]]
    query = RecoQuery(positive=[], negative=negative, strategy=models.RecommendStrategy.BEST_SCORE)

    scores = calculate_recommend_best_scores(query, vectors, distance)
    best_negative = np.maximum(
        calculate_distance_core(np.array(negative[0], dtype=np.float32), vectors, distance),
        calculate_distance_core(np.array(negative[1], dtype=np.float32), vectors, distance),
    )
    expected = -_scaled_fast_sigmoid_finite(best_negative)

    assert scores.shape == (3,)
    assert scores.dtype == np.float32
    assert np.all(np.isfinite(scores))
    assert np.allclose(scores, expected)


@pytest.mark.parametrize("distance", DISTANCES)
def test_recommend_best_scores_positive_and_negative(distance: models.Distance) -> None:
    vectors = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]], dtype=np.float32)
    positive = [[1.0, 0.0]]
    negative = [[-1.0, 0.0]]
    query = RecoQuery(
        positive=positive, negative=negative, strategy=models.RecommendStrategy.BEST_SCORE
    )

    scores = calculate_recommend_best_scores(query, vectors, distance)
    best_positive = calculate_distance_core(
        np.array(positive[0], dtype=np.float32), vectors, distance
    )
    best_negative = calculate_distance_core(
        np.array(negative[0], dtype=np.float32), vectors, distance
    )
    expected = np.where(
        best_positive > best_negative,
        _scaled_fast_sigmoid_finite(best_positive),
        -_scaled_fast_sigmoid_finite(best_negative),
    )

    assert scores.shape == (3,)
    assert scores.dtype == np.float32
    assert np.all(np.isfinite(scores))
    assert np.allclose(scores, expected)


@pytest.mark.parametrize("distance", DISTANCES)
def test_multi_recommend_best_scores_empty_examples(distance: models.Distance) -> None:
    matrices = [
        np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        np.array([[0.5, 0.5]], dtype=np.float32),
    ]
    query = MultiRecoQuery(positive=[], negative=[], strategy=models.RecommendStrategy.BEST_SCORE)

    scores = calculate_multi_recommend_best_scores(query, matrices, distance)

    assert scores.shape == (2,)
    assert scores.dtype == np.float32
    assert np.all(np.isfinite(scores))
    assert np.allclose(scores, np.zeros(2, dtype=np.float32))


def test_sparse_recommend_best_scores_empty_examples() -> None:
    vectors = [
        models.SparseVector(indices=[0, 1], values=[1.0, 0.0]),
        models.SparseVector(indices=[1], values=[1.0]),
    ]
    query = SparseRecoQuery(positive=[], negative=[], strategy=models.RecommendStrategy.BEST_SCORE)

    scores = calculate_sparse_recommend_best_scores(query, vectors)

    assert scores.shape == (2,)
    assert scores.dtype == np.float32
    assert np.all(np.isfinite(scores))
    assert np.allclose(scores, np.zeros(2, dtype=np.float32))
