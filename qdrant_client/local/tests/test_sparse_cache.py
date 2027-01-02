from __future__ import annotations

import threading

import numpy as np
import pytest

from qdrant_client import QdrantClient, models
from qdrant_client.local.sparse_cache import SparsePostingCache


def _create(client: QdrantClient, name: str) -> None:
    client.create_collection(
        name,
        vectors_config={},
        sparse_vectors_config={"s": models.SparseVectorParams()},
    )


def _point(point_id: int, indices: list[int], values: list[float]) -> models.PointStruct:
    return models.PointStruct(
        id=point_id,
        vector={"s": models.SparseVector(indices=indices, values=values)},
    )


def _query(
    client: QdrantClient,
    name: str,
    query: models.SparseVector,
    offset: int = 1,
    using: str = "s",
):
    return client.query_points(
        name, query=query, using=using, limit=20, offset=offset, with_payload=False
    ).points


def test_sparse_cache_keeps_changed_rows_dirty_across_queries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QDRANT_LOCAL_SPARSE_CACHE_BYTES", "1048576")
    cached = QdrantClient(":memory:")
    _create(cached, "c")
    monkeypatch.delenv("QDRANT_LOCAL_SPARSE_CACHE_BYTES")
    reference = QdrantClient(":memory:")
    _create(reference, "r")
    points = [_point(i, [i % 7, 100 + i], [1.0, float(i % 5)]) for i in range(300)]
    cached.upsert("c", points)
    reference.upsert("r", points)

    queries = [
        models.SparseVector(indices=[1, 2, 3, 100], values=[0.5, 2.0, -1.0, 0.75]),
        models.SparseVector(indices=[0, 4, 5, 101], values=[1.0, -2.0, 0.25, 3.0]),
    ]
    assert _query(cached, "c", queries[0]) == _query(reference, "r", queries[0])
    cached_collection = cached._client._get_collection("c")
    assert "s" in cached_collection._sparse_posting_caches
    assert cached_collection._sparse_cache_bytes > 0

    replacement = _point(0, [1, 9, 100], [100.0, 3.0, 100.0])
    cached.upsert("c", [replacement])
    reference.upsert("r", [replacement])
    # Both queries after the write must rescore the changed slot; a prior query
    # must not consume the dirty marker.
    for query in queries:
        assert _query(cached, "c", query) == _query(reference, "r", query)
    # At offset zero, the updated point can become the leader on one query and
    # must stay absent from the other query's result when its score is negative.
    for query in queries:
        assert _query(cached, "c", query, offset=0) == _query(reference, "r", query, offset=0)

    vector_update = models.SparseVector(indices=[2, 8, 101], values=[5.0, -1.0, 2.0])
    with pytest.raises(KeyError):
        cached.update_vectors(
            "c",
            [
                models.PointVectors(id=1, vector={"s": vector_update}),
                models.PointVectors(id=9999, vector={"s": vector_update}),
            ],
        )
    with pytest.raises(KeyError):
        reference.update_vectors(
            "r",
            [
                models.PointVectors(id=1, vector={"s": vector_update}),
                models.PointVectors(id=9999, vector={"s": vector_update}),
            ],
        )
    for query in queries:
        assert _query(cached, "c", query) == _query(reference, "r", query)

    with pytest.raises(KeyError):
        cached.delete_vectors("c", ["s"], [4, 9999])
    with pytest.raises(KeyError):
        reference.delete_vectors("r", ["s"], [4, 9999])
    for query in queries:
        assert _query(cached, "c", query) == _query(reference, "r", query)

    cached.delete_vectors("c", ["s"], [2])
    reference.delete_vectors("r", ["s"], [2])
    cached.delete("c", [3])
    reference.delete("r", [3])
    for query in queries:
        assert _query(cached, "c", query) == _query(reference, "r", query)

    replacements = [_point(i, [i % 7, 150 + i], [-1.5, float(i % 3)]) for i in range(130)]
    cached.upsert("c", replacements)
    reference.upsert("r", replacements)
    assert "s" not in cached_collection._sparse_posting_caches
    for query in queries:
        assert _query(cached, "c", query) == _query(reference, "r", query)

    appended = _point(1000, [1, 101], [10.0, -3.0])
    cached.upsert("c", [appended])
    reference.upsert("r", [appended])
    for query in queries:
        assert _query(cached, "c", query) == _query(reference, "r", query)

    cached.close()
    reference.close()


def test_sparse_cache_is_disabled_by_default_or_invalid_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("QDRANT_LOCAL_SPARSE_CACHE_BYTES", raising=False)
    client = QdrantClient(":memory:")
    _create(client, "default")
    collection = client._client._get_collection("default")
    assert collection._sparse_cache_budget == 0
    client.close()

    monkeypatch.setenv("QDRANT_LOCAL_SPARSE_CACHE_BYTES", "not-a-number")
    client = QdrantClient(":memory:")
    _create(client, "invalid")
    collection = client._client._get_collection("invalid")
    assert collection._sparse_cache_budget == 0
    client.close()


def test_sparse_cache_budget_miss_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QDRANT_LOCAL_SPARSE_CACHE_BYTES", "64")
    cached = QdrantClient(":memory:")
    _create(cached, "c")
    monkeypatch.delenv("QDRANT_LOCAL_SPARSE_CACHE_BYTES")
    reference = QdrantClient(":memory:")
    _create(reference, "r")
    points = [_point(i, [i % 5], [float(i)]) for i in range(20)]
    cached.upsert("c", points)
    reference.upsert("r", points)
    collection = cached._client._get_collection("c")
    query = models.SparseVector(indices=[1], values=[1.0])
    actual = _query(cached, "c", query)
    assert actual == _query(reference, "r", query)
    assert collection._sparse_posting_caches == {}
    assert collection._sparse_cache_bytes == 0
    cached.close()
    reference.close()


def test_sparse_cache_float32_cast_honors_numpy_overflow_setting() -> None:
    cache = SparsePostingCache.build([models.SparseVector(indices=[1], values=[1e30])], 1024)
    assert cache is not None
    previous = np.seterr(over="raise")
    try:
        with pytest.raises(FloatingPointError):
            cache.score(models.SparseVector(indices=[1], values=[1e10]))
    finally:
        np.seterr(**previous)


def test_dirty_cached_overflow_is_skipped_before_rescore(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QDRANT_LOCAL_SPARSE_CACHE_BYTES", "1048576")
    client = QdrantClient(":memory:")
    _create(client, "c")
    client.upsert("c", [_point(1, [1], [1e30]), _point(2, [1], [1.0])])
    query = models.SparseVector(indices=[1], values=[1e10])
    assert _query(client, "c", query, offset=0)[0].id == 1
    client.upsert("c", [_point(1, [1], [1.0])])

    previous = np.seterr(over="raise")
    try:
        assert _query(client, "c", query, offset=0)[0].id == 2
    finally:
        np.seterr(**previous)
        client.close()


def test_sparse_cache_empty_postings_use_compact_snapshot() -> None:
    cache = SparsePostingCache.build([models.SparseVector(indices=[], values=[])] * 100_000, 8)
    assert cache is not None
    assert cache.rows.size == 0
    assert cache.values.size == 0
    assert cache.offsets.tolist() == [0]
    assert cache.nbytes == 8


def test_sparse_cache_build_memory_error_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QDRANT_LOCAL_SPARSE_CACHE_BYTES", "1048576")
    client = QdrantClient(":memory:")
    _create(client, "c")
    client.upsert("c", [_point(1, [1], [2.0])])

    def fail_build(vectors, max_bytes):
        raise MemoryError

    monkeypatch.setattr(SparsePostingCache, "build", fail_build)
    result = _query(client, "c", models.SparseVector(indices=[1], values=[3.0]), offset=0)
    assert len(result) == 1
    assert result[0].score == 6.0
    client.close()


def test_sparse_cache_thread_handoff_is_atomic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QDRANT_LOCAL_SPARSE_CACHE_BYTES", "1048576")
    client = QdrantClient(":memory:")
    _create(client, "c")
    client.upsert("c", [_point(i, [i % 3], [float(i + 1)]) for i in range(40)])
    collection = client._client._get_collection("c")
    query = models.SparseVector(indices=[1], values=[2.0])
    assert _query(client, "c", query, offset=0)
    assert "s" in collection._sparse_posting_caches

    cache_score_entered = threading.Event()
    handoff_attempted = threading.Event()
    contention_probed = threading.Event()
    contention_observed = []
    original_score = SparsePostingCache.score

    def blocked_score(self, query, dirty_rows=None):
        cache_score_entered.set()
        assert handoff_attempted.wait(timeout=5)
        # Keep scoring open until the worker probes whether this call holds
        # the cache lock.
        assert contention_probed.wait(timeout=5)
        return original_score(self, query, dirty_rows)

    monkeypatch.setattr(SparsePostingCache, "score", blocked_score)
    handoff_started = threading.Barrier(2)
    worker_result = []

    def handoff_query():
        handoff_started.wait(timeout=5)
        assert cache_score_entered.wait(timeout=5)
        handoff_attempted.set()
        acquired = collection._sparse_cache_lock.acquire(blocking=False)
        if acquired:
            collection._sparse_cache_lock.release()
        contention_observed.append(not acquired)
        contention_probed.set()
        worker_result.append(
            collection._score_sparse_with_postings("s", query, collection.sparse_vectors["s"])
        )

    worker = threading.Thread(target=handoff_query)
    worker.start()
    handoff_started.wait(timeout=5)
    # The owning thread reaches the blocked scoring call first. The worker then
    # attempts the cross-thread handoff while scoring holds the cache lock.
    try:
        owner_scores = collection._score_sparse_with_postings(
            "s", query, collection.sparse_vectors["s"]
        )
    finally:
        worker.join(timeout=5)
    assert not worker.is_alive()
    assert contention_observed == [True]
    assert owner_scores is not None
    assert worker_result == [None]
    assert collection._sparse_cache_disabled
    client.close()


def test_sparse_cache_budget_retry_preserves_other_vector_marker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QDRANT_LOCAL_SPARSE_CACHE_BYTES", "60")
    client = QdrantClient(":memory:")
    client.create_collection(
        "c",
        vectors_config={},
        sparse_vectors_config={
            "a": models.SparseVectorParams(),
            "b": models.SparseVectorParams(),
        },
    )
    client.upsert(
        "c",
        [
            models.PointStruct(
                id=1,
                vector={
                    "a": models.SparseVector(indices=[1], values=[1.0]),
                    "b": models.SparseVector(indices=[2], values=[2.0]),
                },
            )
        ],
    )
    collection = client._client._get_collection("c")
    query_a = models.SparseVector(indices=[1], values=[1.0])
    query_b = models.SparseVector(indices=[2], values=[1.0])

    assert _query(client, "c", query_a, offset=0, using="a")
    assert collection._sparse_cache_bytes == 32
    assert _query(client, "c", query_b, offset=0, using="b")
    assert "b" in collection._sparse_cache_unbuildable
    assert "b" not in collection._sparse_posting_caches

    collection._discard_sparse_posting_cache("a")
    assert "b" in collection._sparse_cache_unbuildable
    assert _query(client, "c", query_b, offset=0, using="b")
    assert "b" in collection._sparse_posting_caches
    assert "b" not in collection._sparse_cache_unbuildable
    assert collection._sparse_cache_bytes == 32
    client.close()


def test_sparse_cache_metadata_is_released_on_close_and_vector_delete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QDRANT_LOCAL_SPARSE_CACHE_BYTES", "1048576")
    client = QdrantClient(":memory:")
    client.create_collection(
        "c",
        vectors_config={},
        sparse_vectors_config={"a": models.SparseVectorParams()},
    )
    client.upsert(
        "c",
        [
            models.PointStruct(
                id=1,
                vector={"a": models.SparseVector(indices=[1], values=[1.0])},
            )
        ],
    )
    collection = client._client._get_collection("c")
    query = models.SparseVector(indices=[1], values=[1.0])
    assert _query(client, "c", query, offset=0, using="a")
    assert "a" in collection._sparse_posting_caches

    client.delete_vector_name("c", "a")
    assert "a" not in collection._sparse_cache_generation
    assert "a" not in collection._sparse_cache_dirty
    assert "a" not in collection._sparse_cache_unbuildable
    assert "a" not in collection._sparse_posting_caches

    client.create_vector_name(
        "c", "b", models.SparseVectorNameConfig(sparse=models.SparseVectorConfig())
    )
    client.upsert(
        "c",
        [
            models.PointStruct(
                id=2, vector={"b": models.SparseVector(indices=[2], values=[2.0])}
            )
        ],
    )
    assert _query(
        client, "c", models.SparseVector(indices=[2], values=[1.0]), offset=0, using="b"
    )
    assert "b" in collection._sparse_posting_caches
    client.close()
    assert collection._sparse_posting_caches == {}
    assert collection._sparse_cache_dirty == {}
    assert collection._sparse_cache_unbuildable == {}
    assert collection._sparse_cache_generation == {}
    assert collection._sparse_cache_bytes == 0
