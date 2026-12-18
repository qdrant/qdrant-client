import random

from qdrant_client import models
from qdrant_client.local.local_collection import LocalCollection, DEFAULT_VECTOR_NAME


def test_get_vectors():
    collection = LocalCollection(
        models.CreateCollection(
            vectors=models.VectorParams(size=2, distance=models.Distance.MANHATTAN)
        )
    )
    collection.upsert(
        points=[
            models.PointStruct(id=i, vector=[random.random(), random.random()]) for i in range(10)
        ]
    )

    assert collection._get_vectors(idx=1, with_vectors=[DEFAULT_VECTOR_NAME])
    assert collection._get_vectors(idx=2, with_vectors=True)
    assert collection._get_vectors(idx=3, with_vectors=False) is None


def test_search_matrix_unknown_using_raises():
    """Regression for #1659: search_matrix_* must reject an unknown `using=` name."""
    import pytest

    from qdrant_client import QdrantClient

    client = QdrantClient(":memory:")
    client.create_collection(
        "named",
        vectors_config={
            "text": models.VectorParams(size=2, distance=models.Distance.COSINE)
        },
    )
    client.upsert(
        "named",
        points=[
            models.PointStruct(id=i, vector={"text": [1.0, float(i)]})
            for i in range(1, 6)
        ],
    )

    with pytest.raises(ValueError, match="nope is not found in the collection"):
        client.search_matrix_pairs("named", sample=5, limit=2, using="nope")

    with pytest.raises(ValueError, match="nope is not found in the collection"):
        client.search_matrix_offsets("named", sample=5, limit=2, using="nope")

    # Valid `using` still works
    pairs = client.search_matrix_pairs("named", sample=5, limit=2, using="text")
    assert pairs.pairs
