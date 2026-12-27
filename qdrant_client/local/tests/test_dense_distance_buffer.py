import numpy as np
import pytest

from qdrant_client.http import models
from qdrant_client.local import distances


def _reference(query: np.ndarray, vectors: np.ndarray, *, euclidean: bool) -> np.ndarray:
    differences = vectors - query
    if euclidean:
        return np.linalg.norm(differences, axis=-1)
    return np.sum(np.abs(differences), axis=-1)


def test_large_public_distance_buffer_matches_numpy_and_preserves_inputs() -> None:
    rng = np.random.default_rng(2701)
    # Exceeds the element guard and leaves a partial final block.
    vectors = rng.standard_normal((8193, 128)).astype(np.float32)
    query = rng.standard_normal(128).astype(np.float64)
    vectors_before = vectors.copy()
    query_before = query.copy()

    for euclidean, metric in (
        (True, models.Distance.EUCLID),
        (False, models.Distance.MANHATTAN),
    ):
        actual = distances.calculate_distance(query, vectors, metric)
        expected = _reference(query, vectors, euclidean=euclidean)
        assert actual.dtype == expected.dtype == np.float64
        # Both paths subtract in float64 and reduce each row with NumPy's sum.
        np.testing.assert_array_equal(actual, expected)

    np.testing.assert_array_equal(vectors, vectors_before)
    np.testing.assert_array_equal(query, query_before)


def test_chunked_distance_bounds_subtract_workspace(monkeypatch: pytest.MonkeyPatch) -> None:
    vectors = np.ones((8193, 128), dtype=np.float32)
    query = np.zeros(128, dtype=np.float64)
    workspace_bytes: list[int] = []
    original_subtract = np.subtract

    def record_subtract(
        first: np.ndarray, second: np.ndarray, /, *, out: np.ndarray | None = None
    ) -> np.ndarray:
        if out is not None:
            workspace_bytes.append(out.nbytes)
        return original_subtract(first, second, out=out)

    monkeypatch.setattr(np, "subtract", record_subtract)
    actual = distances.manhattan_distance(query, vectors)
    monkeypatch.undo()

    expected = np.sum(np.abs(vectors - query), axis=-1)
    np.testing.assert_array_equal(actual, expected)
    assert len(workspace_bytes) > 1
    assert max(workspace_bytes) <= 512 * 1024
    assert workspace_bytes[-1] < workspace_bytes[0]


def test_large_public_distance_buffer_handles_permuted_ties_and_zero_query() -> None:
    query = np.zeros(128, dtype=np.float64)
    base = np.linspace(1e-6, 1e6, 128, dtype=np.float32)
    vectors = np.tile(base, (8193, 1))
    vectors[1::2] = vectors[1::2, ::-1]

    for metric, euclidean in (
        (models.Distance.EUCLID, True),
        (models.Distance.MANHATTAN, False),
    ):
        actual = distances.calculate_distance(query, vectors, metric)
        expected = _reference(query, vectors, euclidean=euclidean)
        np.testing.assert_array_equal(actual, expected)
        assert np.array_equal(np.argsort(actual), np.argsort(expected))


def test_chunked_public_distance_handles_eligible_odd_width() -> None:
    rng = np.random.default_rng(2702)
    vectors = rng.standard_normal((4097, 257)).astype(np.float32)
    query = rng.standard_normal(257).astype(np.float64)

    for metric, euclidean in (
        (models.Distance.EUCLID, True),
        (models.Distance.MANHATTAN, False),
    ):
        actual = distances.calculate_distance(query, vectors, metric)
        expected = _reference(query, vectors, euclidean=euclidean)
        np.testing.assert_array_equal(actual, expected)


def test_public_distance_fallback_shapes_match_numpy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(2703)
    below_threshold_vectors = rng.standard_normal((8191, 128)).astype(np.float32)
    large_vectors = rng.standard_normal((8192, 128)).astype(np.float32)
    non_contiguous_vectors = rng.standard_normal((8192, 256)).astype(np.float32)[:, ::2]
    wide_vectors = rng.standard_normal((1366, 769)).astype(np.float32)
    query = rng.standard_normal(128).astype(np.float64)

    def fail_if_chunked(query: np.ndarray, vectors: np.ndarray, *, euclidean: bool) -> np.ndarray:
        raise AssertionError("fallback input reached the chunked distance path")

    monkeypatch.setattr(distances, "_chunked_public_distance", fail_if_chunked)
    for candidate_query, vectors in (
        (query.astype(np.float32), large_vectors),
        (query, non_contiguous_vectors),
        (rng.standard_normal(769).astype(np.float64), wide_vectors),
        (query, below_threshold_vectors),
        (query, np.empty((0, 128), dtype=np.float32)),
        (query, rng.standard_normal((1, 128)).astype(np.float32)),
    ):
        for metric, euclidean in (
            (models.Distance.EUCLID, True),
            (models.Distance.MANHATTAN, False),
        ):
            actual = distances.calculate_distance(candidate_query, vectors, metric)
            expected = _reference(candidate_query, vectors, euclidean=euclidean)
            np.testing.assert_array_equal(actual, expected)

    # 2D queries and small workloads continue through the existing expressions.
    small_vectors = np.arange(12, dtype=np.float32).reshape(3, 4)
    small_query = np.arange(8, dtype=np.float64).reshape(2, 4)
    for metric, euclidean in (
        (models.Distance.EUCLID, True),
        (models.Distance.MANHATTAN, False),
    ):
        actual = distances.calculate_distance(small_query, small_vectors, metric)
        differences = small_vectors - small_query[:, np.newaxis]
        expected = (
            np.linalg.norm(differences, axis=-1)
            if euclidean
            else np.sum(np.abs(differences), axis=-1)
        )
        np.testing.assert_array_equal(actual, expected)


def test_opt_in_nytro_without_extension_falls_back_to_numpy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from qdrant_client.local import _nytro_distance

    monkeypatch.setenv("QDRANT_LOCAL_NYTRO_DISTANCE", "1")
    monkeypatch.setattr(_nytro_distance, "_load_native", lambda: None)
    rng = np.random.default_rng(2704)
    vectors = rng.standard_normal((8193, 128)).astype(np.float32)
    query = rng.standard_normal(128).astype(np.float64)

    for metric, euclidean in (
        (models.Distance.EUCLID, True),
        (models.Distance.MANHATTAN, False),
    ):
        actual = distances.calculate_distance(query, vectors, metric)
        expected = _reference(query, vectors, euclidean=euclidean)
        np.testing.assert_array_equal(actual, expected)


def test_nytro_adapter_reuses_full_blocks_and_numpy_tail(monkeypatch: pytest.MonkeyPatch) -> None:
    from qdrant_client.local import _nytro_distance

    calls: list[int] = []

    def absdiff(x: np.ndarray, query: np.ndarray, out: np.ndarray) -> int:
        np.subtract(x.reshape(512, 128), query, out=out.reshape(512, 128))
        np.abs(out, out=out)
        calls.append(x.size)
        return x.size

    def sqdiff(x: np.ndarray, query: np.ndarray, out: np.ndarray) -> int:
        np.subtract(x.reshape(512, 128), query, out=out.reshape(512, 128))
        np.square(out, out=out)
        calls.append(x.size)
        return x.size

    monkeypatch.setattr(_nytro_distance, "_load_native", lambda: (absdiff, sqdiff))
    rng = np.random.default_rng(2705)
    vectors = rng.standard_normal((8193, 128)).astype(np.float32)
    query = rng.standard_normal(128).astype(np.float64)

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        for euclidean in (True, False):
            actual = _nytro_distance.score(query, vectors, euclidean=euclidean)
            assert actual is not None
            expected = _reference(query, vectors, euclidean=euclidean)
            np.testing.assert_array_equal(actual, expected)
    assert calls == [65536] * 32


@pytest.mark.parametrize(
    ("euclidean", "query_value", "vector_value", "error_policy"),
    [
        (True, 1e154, 0.0, {"over": "raise"}),
        (True, 1e-200, 0.0, {"under": "raise"}),
        (True, float("inf"), float("inf"), {"invalid": "raise"}),
        (False, 1e307, 0.0, {"over": "raise"}),
    ],
)
def test_nytro_adapter_preserves_numpy_fp_errors(
    monkeypatch: pytest.MonkeyPatch,
    euclidean: bool,
    query_value: float,
    vector_value: float,
    error_policy: dict[str, str],
) -> None:
    from qdrant_client.local import _nytro_distance

    monkeypatch.setenv("QDRANT_LOCAL_NYTRO_DISTANCE", "1")
    monkeypatch.setattr(
        _nytro_distance,
        "_load_native",
        lambda: (lambda *_args: 65536, lambda *_args: 65536),
    )
    query = np.full(128, query_value, dtype=np.float64)
    vectors = np.full((8192, 128), vector_value, dtype=np.float32)
    metric = models.Distance.EUCLID if euclidean else models.Distance.MANHATTAN

    assert _nytro_distance.score(query, vectors, euclidean=euclidean) is None
    with np.errstate(**error_policy), pytest.raises(FloatingPointError):
        distances.calculate_distance(query, vectors, metric)


def test_nytro_adapter_preserves_numpy_fp_warnings(monkeypatch: pytest.MonkeyPatch) -> None:
    from qdrant_client.local import _nytro_distance

    monkeypatch.setenv("QDRANT_LOCAL_NYTRO_DISTANCE", "1")
    monkeypatch.setattr(
        _nytro_distance,
        "_load_native",
        lambda: (_ for _ in ()).throw(AssertionError("unsafe error mode reached native code")),
    )
    query = np.full(128, 1e154, dtype=np.float64)
    vectors = np.zeros((8192, 128), dtype=np.float32)

    with np.errstate(over="warn"), pytest.warns(RuntimeWarning, match="overflow"):
        distances.calculate_distance(query, vectors, models.Distance.EUCLID)
