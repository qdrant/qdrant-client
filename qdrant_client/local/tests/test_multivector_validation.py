"""A dense vector given for a multivector name must be rejected, not crash.

`validate_multivector` only checked that sub-vectors were non-empty, so a plain
list of floats passed it and the caller's dimension check died with
`TypeError: object of type 'float' has no len()`. Ragged sub-vectors died in
numpy with an inhomogeneous-shape error instead of the dimension message.
"""

import pytest

from qdrant_client import models
from qdrant_client.local.local_collection import LocalCollection


def multi_params() -> models.VectorParams:
    return models.VectorParams(
        size=3,
        distance=models.Distance.DOT,
        multivector_config=models.MultiVectorConfig(
            comparator=models.MultiVectorComparator.MAX_SIM
        ),
    )


GOOD_MULTIVECTOR = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
DENSE_VECTOR = [1.0, 0.0, 0.0]


def named_collection() -> LocalCollection:
    return LocalCollection(models.CreateCollection(vectors={"m": multi_params()}))


def test_dense_vector_for_named_multivector_is_rejected() -> None:
    collection = named_collection()

    with pytest.raises(ValueError, match="Multivector must be a list of vectors for vector 'm'"):
        collection.upsert([models.PointStruct(id=1, vector={"m": DENSE_VECTOR})])

    assert len(collection.ids) == 0


def test_dense_vector_for_unnamed_multivector_is_rejected() -> None:
    collection = LocalCollection(models.CreateCollection(vectors=multi_params()))

    with pytest.raises(ValueError, match="Multivector must be a list of vectors for vector ''"):
        collection.upsert([models.PointStruct(id=1, vector=DENSE_VECTOR)])

    assert len(collection.ids) == 0


def test_dense_vector_in_update_vectors_is_rejected() -> None:
    collection = named_collection()
    collection.upsert([models.PointStruct(id=1, vector={"m": GOOD_MULTIVECTOR})])

    with pytest.raises(ValueError, match="Multivector must be a list of vectors for vector 'm'"):
        collection.update_vectors([models.PointVectors(id=1, vector={"m": DENSE_VECTOR})])

    assert collection._get_vectors(idx=0, with_vectors=True) == {"m": GOOD_MULTIVECTOR}


def test_ragged_multivector_gets_dimension_error() -> None:
    collection = named_collection()

    with pytest.raises(ValueError, match="expected dim: 3, got 2 for vector 'm'"):
        collection.upsert([models.PointStruct(id=1, vector={"m": [[1.0, 0.0, 0.0], [1.0, 0.0]]})])

    assert len(collection.ids) == 0


def test_valid_and_nan_multivectors_behave_as_before() -> None:
    collection = named_collection()
    collection.upsert([models.PointStruct(id=1, vector={"m": GOOD_MULTIVECTOR})])
    assert collection._get_vectors(idx=0, with_vectors=True) == {"m": GOOD_MULTIVECTOR}

    with pytest.raises(ValueError, match="Vector contains NaN values"):
        collection.upsert([models.PointStruct(id=2, vector={"m": [[1.0, float("nan"), 0.0]]})])

    assert len(collection.ids) == 1
