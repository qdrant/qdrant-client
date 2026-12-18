import math

import pytest

from qdrant_client import QdrantClient, models
from qdrant_client.async_qdrant_client import AsyncQdrantClient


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


def test_rejected_recreate_keeps_the_existing_collection(qdrant: QdrantClient):
    """A recreate that fails validation must not leave the caller without a collection."""
    qdrant.create_collection(
        collection_name="test_collection",
        vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
    )
    qdrant.upsert(
        collection_name="test_collection",
        points=[models.PointStruct(id=1, vector=[1.0, 0.0])],
    )

    with pytest.raises(ValueError):
        qdrant.recreate_collection(
            collection_name="test_collection",
            vectors_config=models.VectorParams(size=65537, distance=models.Distance.COSINE),
        )

    # the old collection is still there, with its points
    assert qdrant.collection_exists("test_collection")
    assert qdrant.count("test_collection").count == 1

    # a valid recreate still replaces it
    qdrant.recreate_collection(
        collection_name="test_collection",
        vectors_config=models.VectorParams(size=3, distance=models.Distance.COSINE),
    )
    assert qdrant.count("test_collection").count == 0


def test_empty_sparse_vector_name_is_rejected(qdrant: QdrantClient):
    """`create_collection` refuses an empty sparse vector name, and so must adding one."""
    qdrant.create_collection(
        collection_name="test_collection",
        vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
    )

    with pytest.raises(ValueError, match="Sparse vector name cannot be empty"):
        qdrant.create_vector_name(
            collection_name="test_collection",
            vector_name="",
            vector_name_config=models.SparseVectorNameConfig(sparse=models.SparseVectorConfig()),
        )

    # the unnamed dense vector stays allowed
    qdrant.create_vector_name(
        collection_name="test_collection",
        vector_name="sparse_name",
        vector_name_config=models.SparseVectorNameConfig(sparse=models.SparseVectorConfig()),
    )


def _legacy_empty_sparse_name_collection(client, create_collection):
    """Build the state an older client could leave behind: the empty sparse name, stored.

    Only a collection whose dense vectors are all named can hold it, since the empty name
    belongs to the unnamed dense vector otherwise.
    """
    create_collection(
        collection_name="test_collection",
        vectors_config={"dense": models.VectorParams(size=2, distance=models.Distance.COSINE)},
        sparse_vectors_config={"legacy": models.SparseVectorParams()},
    )
    collection = client._client._get_collection("test_collection")
    collection.sparse_vectors[""] = collection.sparse_vectors.pop("legacy")
    collection.config.sparse_vectors[""] = collection.config.sparse_vectors.pop("legacy")
    return collection


def test_legacy_empty_sparse_vector_name_recreate_is_a_no_op(qdrant: QdrantClient):
    """Re-creating an empty sparse name that an older collection already holds must not fail."""
    _legacy_empty_sparse_name_collection(qdrant, qdrant.create_collection)

    result = qdrant.create_vector_name(
        collection_name="test_collection",
        vector_name="",
        vector_name_config=models.SparseVectorNameConfig(sparse=models.SparseVectorConfig()),
    )

    assert result.status == models.UpdateStatus.COMPLETED
    assert "" in qdrant._client._get_collection("test_collection").sparse_vectors


@pytest.mark.asyncio
async def test_async_legacy_empty_sparse_vector_name_recreate_is_a_no_op():
    """The async client keeps the same no-op for a legacy empty sparse name."""
    client = AsyncQdrantClient(":memory:")
    await client.create_collection(
        collection_name="test_collection",
        vectors_config={"dense": models.VectorParams(size=2, distance=models.Distance.COSINE)},
        sparse_vectors_config={"legacy": models.SparseVectorParams()},
    )
    collection = client._client._get_collection("test_collection")
    collection.sparse_vectors[""] = collection.sparse_vectors.pop("legacy")
    collection.config.sparse_vectors[""] = collection.config.sparse_vectors.pop("legacy")

    result = await client.create_vector_name(
        collection_name="test_collection",
        vector_name="",
        vector_name_config=models.SparseVectorNameConfig(sparse=models.SparseVectorConfig()),
    )

    assert result.status == models.UpdateStatus.COMPLETED
    assert "" in client._client._get_collection("test_collection").sparse_vectors


@pytest.mark.asyncio
async def test_async_empty_sparse_vector_name_is_rejected():
    """A genuinely new empty sparse name is still refused by the async client."""
    client = AsyncQdrantClient(":memory:")
    await client.create_collection(
        collection_name="test_collection",
        vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
    )

    with pytest.raises(ValueError, match="Sparse vector name cannot be empty"):
        await client.create_vector_name(
            collection_name="test_collection",
            vector_name="",
            vector_name_config=models.SparseVectorNameConfig(sparse=models.SparseVectorConfig()),
        )
