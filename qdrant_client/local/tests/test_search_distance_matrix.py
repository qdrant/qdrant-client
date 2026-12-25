import pytest

from qdrant_client import AsyncQdrantClient, QdrantClient, models


def _create_named_collection(client: QdrantClient, collection_name: str = "named") -> None:
    client.create_collection(
        collection_name,
        vectors_config={"text": models.VectorParams(size=2, distance=models.Distance.COSINE)},
    )
    client.upsert(
        collection_name,
        points=[models.PointStruct(id=i, vector={"text": [1.0, float(i)]}) for i in range(1, 5)],
    )


@pytest.mark.parametrize("method", ["search_matrix_pairs", "search_matrix_offsets"])
def test_search_matrix_rejects_unknown_using_on_named_collection(method: str) -> None:
    client = QdrantClient(":memory:")
    _create_named_collection(client)

    with pytest.raises(ValueError, match="Not existing vector name error: nope"):
        getattr(client, method)("named", sample=4, limit=2, using="nope")

    # Unnamed default vector is absent when only named vectors are configured.
    with pytest.raises(ValueError, match="Not existing vector name error"):
        getattr(client, method)("named", sample=4, limit=2, using=None)


@pytest.mark.parametrize("method", ["search_matrix_pairs", "search_matrix_offsets"])
def test_search_matrix_rejects_unknown_using_on_unnamed_collection(method: str) -> None:
    client = QdrantClient(":memory:")
    client.create_collection(
        "unnamed",
        vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
    )
    client.upsert(
        "unnamed", points=[models.PointStruct(id=i, vector=[1.0, float(i)]) for i in range(1, 5)]
    )

    with pytest.raises(ValueError, match="Not existing vector name error: nope"):
        getattr(client, method)("unnamed", sample=4, limit=2, using="nope")

    result = getattr(client, method)("unnamed", sample=4, limit=2)
    assert result is not None


@pytest.mark.parametrize("method", ["search_matrix_pairs", "search_matrix_offsets"])
def test_search_matrix_rejects_unknown_using_before_sampling(method: str) -> None:
    client = QdrantClient(":memory:")
    client.create_collection(
        "empty",
        vectors_config={"text": models.VectorParams(size=2, distance=models.Distance.COSINE)},
    )
    with pytest.raises(ValueError, match="Not existing vector name error: nope"):
        getattr(client, method)("empty", sample=4, limit=2, using="nope")

    client.create_collection("no_vectors", vectors_config={})
    with pytest.raises(ValueError, match="Not existing vector name error"):
        getattr(client, method)("no_vectors", sample=4, limit=2)


def test_search_matrix_accepts_sparse_and_multivector_using() -> None:
    client = QdrantClient(":memory:")
    client.create_collection(
        "mixed",
        vectors_config={
            "mv": models.VectorParams(
                size=2,
                distance=models.Distance.COSINE,
                multivector_config=models.MultiVectorConfig(
                    comparator=models.MultiVectorComparator.MAX_SIM
                ),
            )
        },
        sparse_vectors_config={"sp": models.SparseVectorParams()},
    )
    client.upsert(
        "mixed",
        points=[
            models.PointStruct(
                id=i,
                vector={
                    "mv": [[1.0, float(i)]],
                    "sp": models.SparseVector(indices=[0, 1], values=[1.0, float(i)]),
                },
            )
            for i in range(1, 4)
        ],
    )

    assert len(client.search_matrix_pairs("mixed", sample=3, limit=1, using="mv").pairs) == 3
    assert len(client.search_matrix_pairs("mixed", sample=3, limit=1, using="sp").pairs) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["search_matrix_pairs", "search_matrix_offsets"])
async def test_async_search_matrix_rejects_unknown_using(method: str) -> None:
    client = AsyncQdrantClient(":memory:")
    await client.create_collection(
        "named",
        vectors_config={"text": models.VectorParams(size=2, distance=models.Distance.COSINE)},
    )
    await client.upsert(
        "named",
        points=[models.PointStruct(id=i, vector={"text": [1.0, float(i)]}) for i in range(1, 4)],
    )

    with pytest.raises(ValueError, match="Not existing vector name error: nope"):
        await getattr(client, method)("named", sample=3, limit=1, using="nope")
