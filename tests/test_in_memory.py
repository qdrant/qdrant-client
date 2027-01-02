import math

import pytest

from qdrant_client import AsyncQdrantClient, QdrantClient, models
from qdrant_client.local.local_collection import LocalCollection


@pytest.fixture
def qdrant() -> QdrantClient:
    return QdrantClient(":memory:")


def test_dense_in_memory_key_filter_returns_results(qdrant: QdrantClient):
    qdrant.create_collection(
        collection_name="test_collection",
        vectors_config=models.VectorParams(size=4, distance=models.Distance.DOT),
    )

    operation_info = qdrant.upsert(
        collection_name="test_collection",
        wait=True,
        points=[
            models.PointStruct(id=1, vector=[0.05, 0.61, 0.76, 0.74], payload={"city": "Berlin"}),
            models.PointStruct(
                id=2,
                vector=[0.19, 0.81, 0.75, 0.11],
                payload={"city": ["Berlin", "London"]},
            ),
            models.PointStruct(
                id=3,
                vector=[0.36, 0.55, 0.47, 0.94],
                payload={"city": ["Berlin", "Moscow"]},
            ),
            models.PointStruct(
                id=4,
                vector=[0.18, 0.01, 0.85, 0.80],
                payload={"city": ["London", "Moscow"]},
            ),
            models.PointStruct(id=5, vector=[0.24, 0.18, 0.22, 0.44], payload={"count": [0]}),
            models.PointStruct(id=6, vector=[0.35, 0.08, 0.11, 0.44]),
        ],
    )

    assert operation_info.operation_id == 0
    assert operation_info.status == models.UpdateStatus.COMPLETED

    search_result = qdrant.query_points(
        collection_name="test_collection",
        query=[0.2, 0.1, 0.9, 0.7],
        query_filter=models.Filter(
            must=[models.FieldCondition(key="city", match=models.MatchValue(value="London"))]
        ),
        limit=3,
    ).points

    assert [r.id for r in search_result] == [4, 2]


def test_sparse_in_memory_key_filter_returns_results(qdrant: QdrantClient):
    qdrant.create_collection(
        collection_name="test_collection",
        vectors_config={},
        sparse_vectors_config={"text": models.SparseVectorParams()},
    )

    operation_info = qdrant.upsert(
        collection_name="test_collection",
        wait=True,
        points=[
            models.PointStruct(
                id=1,
                vector={
                    "text": models.SparseVector(
                        indices=[0, 1, 2, 3], values=[0.05, 0.61, 0.76, 0.74]
                    )
                },
                payload={"city": "Berlin"},
            ),
            models.PointStruct(
                id=2,
                vector={
                    "text": models.SparseVector(
                        indices=[0, 1, 2, 3], values=[0.19, 0.81, 0.75, 0.11]
                    )
                },
                payload={"city": ["Berlin", "London"]},
            ),
            models.PointStruct(
                id=3,
                vector={
                    "text": models.SparseVector(
                        indices=[0, 1, 2, 3], values=[0.36, 0.55, 0.47, 0.94]
                    )
                },
                payload={"city": ["Berlin", "Moscow"]},
            ),
            models.PointStruct(
                id=4,
                vector={
                    "text": models.SparseVector(
                        indices=[0, 1, 2, 3], values=[0.18, 0.01, 0.85, 0.80]
                    )
                },
                payload={"city": ["London", "Moscow"]},
            ),
        ],
    )

    assert operation_info.operation_id == 0
    assert operation_info.status == models.UpdateStatus.COMPLETED

    search_result = qdrant.query_points(
        collection_name="test_collection",
        using="text",
        query=models.SparseVector(indices=[0, 1, 2, 3], values=[0.2, 0.1, 0.9, 0.7]),
        query_filter=models.Filter(
            must=[models.FieldCondition(key="city", match=models.MatchValue(value="London"))]
        ),
        limit=3,
    ).points

    assert [r.id for r in search_result] == [4, 2]


def test_fusion_rrf_score_threshold(qdrant: QdrantClient):
    """Test that RRF fusion with score_threshold correctly filters results.

    RRF scores in local mode are normalized and for 5 points we get roughly:
    - ID 1: 1.0
    - ID 2: 0.667
    - ID 3: 0.5
    - ID 5: 0.4
    - ID 4: 0.333

    A threshold of 0.45 should filter out IDs 4 and 5.
    """
    qdrant.create_collection(
        collection_name="test_collection",
        vectors_config={
            "text": models.VectorParams(size=4, distance=models.Distance.COSINE),
            "image": models.VectorParams(size=4, distance=models.Distance.COSINE),
        },
    )

    qdrant.upsert(
        collection_name="test_collection",
        wait=True,
        points=[
            models.PointStruct(
                id=1,
                vector={"text": [1.0, 0.0, 0.0, 0.0], "image": [1.0, 0.0, 0.0, 0.0]},
            ),
            models.PointStruct(
                id=2,
                vector={"text": [0.9, 0.1, 0.0, 0.0], "image": [0.9, 0.1, 0.0, 0.0]},
            ),
            models.PointStruct(
                id=3,
                vector={"text": [0.5, 0.5, 0.0, 0.0], "image": [0.5, 0.5, 0.0, 0.0]},
            ),
            models.PointStruct(
                id=4,
                vector={"text": [0.0, 1.0, 0.0, 0.0], "image": [0.0, 1.0, 0.0, 0.0]},
            ),
            models.PointStruct(
                id=5,
                vector={"text": [0.0, 0.0, 1.0, 0.0], "image": [0.0, 0.0, 1.0, 0.0]},
            ),
        ],
    )

    query_vector = [1.0, 0.0, 0.0, 0.0]

    # Without score_threshold - should return all 5 points
    result_no_threshold = qdrant.query_points(
        collection_name="test_collection",
        prefetch=[
            models.Prefetch(query=query_vector, using="text", limit=10),
            models.Prefetch(query=query_vector, using="image", limit=10),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=10,
    )
    assert len(result_no_threshold.points) == 5

    # Find points with scores below 0.45 - IDs 4 (0.333) and 5 (0.4) should be filtered
    low_score_count = sum(1 for p in result_no_threshold.points if p.score < 0.45)
    assert low_score_count == 2, f"Expected 2 low-scoring points, got {low_score_count}"

    # With a threshold of 0.45, points with scores below should be filtered
    result_with_threshold = qdrant.query_points(
        collection_name="test_collection",
        prefetch=[
            models.Prefetch(query=query_vector, using="text", limit=10),
            models.Prefetch(query=query_vector, using="image", limit=10),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        score_threshold=0.45,
        limit=10,
    )

    # Verify all returned points have score >= threshold
    for point in result_with_threshold.points:
        assert point.score >= 0.45, f"Score {point.score} is below threshold 0.45"

    # Key assertion: filtering should reduce the count from 5 to 3
    assert len(result_with_threshold.points) == 3, (
        f"Expected 3 points after filtering (threshold 0.45), got {len(result_with_threshold.points)}. "
        f"Scores: {[p.score for p in result_no_threshold.points]}"
    )


def test_fusion_dbsf_score_threshold(qdrant: QdrantClient):
    """Test that DBSF fusion with score_threshold correctly filters results.

    DBSF scores for the test data:
    - ID 1: ~1.30
    - ID 2: ~1.30
    - ID 3: ~1.11
    - ID 4: ~0.64
    - ID 5: ~0.64

    A threshold of 1.0 should filter out IDs 4 and 5.
    """
    qdrant.create_collection(
        collection_name="test_collection",
        vectors_config={
            "text": models.VectorParams(size=4, distance=models.Distance.COSINE),
            "image": models.VectorParams(size=4, distance=models.Distance.COSINE),
        },
    )

    qdrant.upsert(
        collection_name="test_collection",
        wait=True,
        points=[
            models.PointStruct(
                id=1,
                vector={"text": [1.0, 0.0, 0.0, 0.0], "image": [1.0, 0.0, 0.0, 0.0]},
            ),
            models.PointStruct(
                id=2,
                vector={"text": [0.9, 0.1, 0.0, 0.0], "image": [0.9, 0.1, 0.0, 0.0]},
            ),
            models.PointStruct(
                id=3,
                vector={"text": [0.5, 0.5, 0.0, 0.0], "image": [0.5, 0.5, 0.0, 0.0]},
            ),
            models.PointStruct(
                id=4,
                vector={"text": [0.0, 1.0, 0.0, 0.0], "image": [0.0, 1.0, 0.0, 0.0]},
            ),
            models.PointStruct(
                id=5,
                vector={"text": [0.0, 0.0, 1.0, 0.0], "image": [0.0, 0.0, 1.0, 0.0]},
            ),
        ],
    )

    query_vector = [1.0, 0.0, 0.0, 0.0]

    # Without score_threshold - should return all 5 points
    result_no_threshold = qdrant.query_points(
        collection_name="test_collection",
        prefetch=[
            models.Prefetch(query=query_vector, using="text", limit=10),
            models.Prefetch(query=query_vector, using="image", limit=10),
        ],
        query=models.FusionQuery(fusion=models.Fusion.DBSF),
        limit=10,
    )
    assert len(result_no_threshold.points) == 5

    # Find points with scores below 1.0 - IDs 4 and 5 (~0.64) should be filtered
    low_score_count = sum(1 for p in result_no_threshold.points if p.score < 1.0)
    assert low_score_count == 2, f"Expected 2 low-scoring points, got {low_score_count}"

    # With score_threshold of 1.0, points below should be filtered
    result_with_threshold = qdrant.query_points(
        collection_name="test_collection",
        prefetch=[
            models.Prefetch(query=query_vector, using="text", limit=10),
            models.Prefetch(query=query_vector, using="image", limit=10),
        ],
        query=models.FusionQuery(fusion=models.Fusion.DBSF),
        score_threshold=1.0,
        limit=10,
    )

    # Verify all returned points have score >= threshold
    for point in result_with_threshold.points:
        assert point.score >= 1.0, f"Score {point.score} is below threshold 1.0"

    # Key assertion: filtering should reduce the count from 5 to 3
    assert len(result_with_threshold.points) == 3, (
        f"Expected 3 points after filtering (threshold 1.0), got {len(result_with_threshold.points)}. "
        f"Scores: {[p.score for p in result_no_threshold.points]}"
    )


@pytest.mark.parametrize("operation", ["points", "vectors_upsert", "vectors_update"])
def test_idf_statistics_after_deletion(qdrant: QdrantClient, operation: str):
    """Deleting points or their sparse vectors has to take them out of the IDF statistics.

    Only the local client can be held to this. `IdfScope.GLOBAL` reads the sparse index on
    the server, which goes on counting deleted points for as long as they sit in it, so the
    two are expected to differ here and a congruence test cannot pin it down. What can be
    pinned down is that the global scope agrees with a corpus selecting every live point,
    and that both match the IDF formula.
    """
    qdrant.create_collection(
        collection_name="test_collection",
        vectors_config={},
        sparse_vectors_config={"text": models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    vector = models.SparseVector(indices=[0], values=[1.0])
    qdrant.upsert(
        collection_name="test_collection",
        points=[models.PointStruct(id=i, vector={"text": vector}) for i in range(3)]
        # a point without the sparse vector is not part of the corpus to begin with
        + [models.PointStruct(id=3, vector={})],
    )

    def assert_scores(corpus_size: int):
        # ((n - df + 0.5) / (df + 0.5) + 1).ln() with every document holding the one term
        expected = math.log((corpus_size + 1) / (corpus_size + 0.5))
        for idf in (models.IdfScope.GLOBAL, models.IdfCorpusParams(corpus=models.Filter())):
            points = qdrant.query_points(
                collection_name="test_collection",
                using="text",
                query=vector,
                search_params=models.SearchParams(idf=idf),
            ).points
            assert len(points) == corpus_size
            assert [point.score for point in points] == pytest.approx([expected] * corpus_size)

    assert_scores(3)

    # repeating a deletion must not take the same document frequencies out twice
    for _ in range(2):
        if operation == "points":
            qdrant.delete("test_collection", points_selector=[1, 2, 3])
        else:
            qdrant.delete_vectors("test_collection", vectors=["text"], points=[1, 2, 3])
        assert_scores(1)

    if operation == "vectors_update":
        qdrant.update_vectors(
            "test_collection",
            [models.PointVectors(id=i, vector={"text": vector}) for i in (1, 2)],
        )
    else:
        qdrant.upsert(
            "test_collection",
            [models.PointStruct(id=i, vector={"text": vector}) for i in (1, 2)],
        )
    assert_scores(3)


def test_reupserting_identical_cosine_vector_stores_identical_vectors(qdrant: QdrantClient):
    """Re-upserting a point must store the same normalized cosine vectors as inserting it."""
    qdrant.create_collection(
        collection_name="test_collection",
        vectors_config={
            "dense": models.VectorParams(size=4, distance=models.Distance.COSINE),
            "multi": models.VectorParams(
                size=4,
                distance=models.Distance.COSINE,
                multivector_config=models.MultiVectorConfig(
                    comparator=models.MultiVectorComparator.MAX_SIM
                ),
            ),
        },
    )
    vector = [1.0, 2.0, 3.0, 4.0]
    point = models.PointStruct(id=1, vector={"dense": vector, "multi": [vector]})

    qdrant.upsert("test_collection", [point])  # inserts the point
    inserted = qdrant.retrieve("test_collection", [1], with_vectors=True)[0].vector
    qdrant.upsert("test_collection", [point])  # updates the existing point
    updated = qdrant.retrieve("test_collection", [1], with_vectors=True)[0].vector

    assert updated == inserted


@pytest.mark.parametrize("offset", [0, 3, 5, 6, 12])
@pytest.mark.parametrize("filtered", [False, True])
def test_plain_search_skips_discarded_hits_before_loading_payload_and_vectors(
    qdrant: QdrantClient, mocker, offset: int, filtered: bool
):
    qdrant.create_collection(
        "docs", vectors_config=models.VectorParams(size=2, distance=models.Distance.DOT)
    )
    qdrant.upsert(
        "docs",
        points=[
            models.PointStruct(id=i, vector=[float(i), 1.0], payload={"n": i, "ok": i % 2 == 0})
            for i in range(12)
        ],
    )
    condition = (
        models.Filter(must=[models.FieldCondition(key="ok", match=models.MatchValue(value=True))])
        if filtered
        else None
    )
    params = {
        "collection_name": "docs",
        "query": [1.0, 0.0],
        "with_payload": True,
        "with_vectors": True,
        "query_filter": condition,
        "score_threshold": 0.5,
    }
    reference = qdrant.query_points(**params, limit=12).points
    wanted = reference[offset : offset + 2]

    vectors_spy = mocker.spy(LocalCollection, "_get_vectors")
    payload_spy = mocker.spy(LocalCollection, "_get_payload")

    actual = qdrant.query_points(**params, limit=2, offset=offset).points

    assert actual == wanted
    assert vectors_spy.call_count == len(wanted)
    assert payload_spy.call_count == len(wanted)


@pytest.mark.asyncio
async def test_async_plain_search_skips_discarded_hits(mocker):
    client = AsyncQdrantClient(":memory:")
    try:
        await client.create_collection(
            "docs", vectors_config=models.VectorParams(size=2, distance=models.Distance.DOT)
        )
        await client.upsert(
            "docs",
            points=[
                models.PointStruct(id=i, vector=[float(i), 1.0], payload={"n": i})
                for i in range(10)
            ],
        )
        reference = (
            await client.query_points(
                "docs", query=[1.0, 0.0], with_payload=True, with_vectors=True, limit=10
            )
        ).points

        vectors_spy = mocker.spy(LocalCollection, "_get_vectors")
        payload_spy = mocker.spy(LocalCollection, "_get_payload")

        actual = (
            await client.query_points(
                "docs",
                query=[1.0, 0.0],
                with_payload=True,
                with_vectors=True,
                limit=2,
                offset=6,
            )
        ).points

        assert actual == reference[6:8]
        assert vectors_spy.call_count == 2
        assert payload_spy.call_count == 2
    finally:
        await client.close()


def test_plain_search_early_skip_edge_cases_and_selector_validation(qdrant: QdrantClient, mocker):
    # Ascending Euclidean distance with a strict threshold tie and offset.
    qdrant.create_collection(
        "euclid", vectors_config=models.VectorParams(size=1, distance=models.Distance.EUCLID)
    )
    qdrant.upsert(
        "euclid",
        points=[models.PointStruct(id=i, vector=[float(i)], payload={"i": i}) for i in range(6)],
    )
    reference_euclid = qdrant.query_points(
        "euclid",
        query=[0.0],
        with_payload=True,
        with_vectors=True,
        score_threshold=4.0,
        limit=10,
    ).points
    vectors_spy = mocker.spy(LocalCollection, "_get_vectors")
    payload_spy = mocker.spy(LocalCollection, "_get_payload")
    actual_euclid = qdrant.query_points(
        "euclid",
        query=[0.0],
        with_payload=True,
        with_vectors=True,
        score_threshold=4.0,
        limit=2,
        offset=2,
    ).points
    assert actual_euclid == reference_euclid[2:4]
    assert [p.id for p in actual_euclid] == [2, 3]
    assert vectors_spy.call_count == 2
    assert payload_spy.call_count == 2

    # Sparse scoring skips unmatched (-inf) points without consuming offset slots.
    qdrant.create_collection(
        "sparse",
        vectors_config={},
        sparse_vectors_config={"text": models.SparseVectorParams()},
    )
    qdrant.upsert(
        "sparse",
        points=[
            models.PointStruct(
                id=1,
                vector={"text": models.SparseVector(indices=[9], values=[10.0])},
                payload={"k": 1},
            ),
            models.PointStruct(
                id=2,
                vector={"text": models.SparseVector(indices=[1], values=[5.0])},
                payload={"k": 2},
            ),
            models.PointStruct(
                id=3,
                vector={"text": models.SparseVector(indices=[1], values=[3.0])},
                payload={"k": 3},
            ),
            models.PointStruct(
                id=4,
                vector={"text": models.SparseVector(indices=[1], values=[1.0])},
                payload={"k": 4},
            ),
        ],
    )
    vectors_spy.reset_mock()
    payload_spy.reset_mock()
    sparse_page = qdrant.query_points(
        "sparse",
        using="text",
        query=models.SparseVector(indices=[1], values=[1.0]),
        with_payload=True,
        with_vectors=True,
        limit=1,
        offset=1,
    ).points
    assert [p.id for p in sparse_page] == [3]
    assert vectors_spy.call_count == 1
    assert payload_spy.call_count == 1

    # Non-Boolean selectors stay on the original path so unknown vector names still error even past offset.
    with pytest.raises(ValueError, match="missing"):
        qdrant.query_points("euclid", query=[0.0], limit=2, offset=10, with_vectors=["missing"])
