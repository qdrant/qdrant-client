import random

import pytest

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


def test_get_vectors_unknown_name_raises():
    collection = LocalCollection(
        models.CreateCollection(
            vectors={"a": models.VectorParams(size=2, distance=models.Distance.DOT)},
        )
    )
    collection.upsert(
        points=[models.PointStruct(id=1, vector={"a": [1.0, 0.0]})]
    )

    assert collection._get_vectors(idx=0, with_vectors=["a"])
    assert collection._get_vectors(idx=0, with_vectors=True)
    assert collection._get_vectors(idx=0, with_vectors=False) is None

    with pytest.raises(ValueError, match="Not existing vector name error: missing"):
        collection._get_vectors(idx=0, with_vectors=["missing"])

    with pytest.raises(ValueError, match="Not existing vector name error: x"):
        collection._get_vectors(idx=0, with_vectors=["x", "y", "z"])
