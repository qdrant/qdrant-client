import itertools
import uuid
from collections import defaultdict
import random
from copy import deepcopy

import numpy as np
import pytest

import qdrant_client.http.exceptions
from qdrant_client.client_base import QdrantBase
from qdrant_client.http import models
from tests.congruence_tests.settings import TIMEOUT
from tests.congruence_tests.test_common import (
    COLLECTION_NAME,
    compare_collections,
    generate_fixtures,
    init_local,
    init_remote,
    initialize_fixture_collection,
)
from tests.fixtures.payload import one_random_payload_please

UPLOAD_NUM_VECTORS = 100


def test_upsert(local_client, remote_client):
    # region upload data
    points = generate_fixtures(UPLOAD_NUM_VECTORS)
    ids, payload = [], []
    vectors = {}
    for point in points:
        ids.append(point.id)
        payload.append(point.payload)
        for vector_name, vector in point.vector.items():
            if vector_name not in vectors:
                vectors[vector_name] = []
            vectors[vector_name].append(vector)

    points_batch = models.Batch(
        ids=ids,
        vectors=vectors,
        payloads=payload,
    )

    local_client.upsert(COLLECTION_NAME, points_batch)
    remote_client.upsert(COLLECTION_NAME, points_batch)

    id_ = ids[0]
    vector = {k: v[0] for k, v in vectors.items()}
    old_payload = payload[0]

    id_filter = models.Filter(must=[models.HasIdCondition(has_id=[id_])])

    local_old_point = local_client.scroll(
        COLLECTION_NAME,
        scroll_filter=id_filter,
        limit=1,
    )[0][0]
    remote_old_point = remote_client.scroll(COLLECTION_NAME, scroll_filter=id_filter, limit=1)[0][
        0
    ]

    assert local_old_point == remote_old_point
    # endregion

    # region update point
    new_payload = one_random_payload_please(id_)
    assert old_payload != new_payload

    local_client.upsert(
        COLLECTION_NAME,
        [models.PointStruct(id=id_, vector=vector, payload=new_payload)],
    )
    remote_client.upsert(
        COLLECTION_NAME,
        [models.PointStruct(id=id_, vector=vector, payload=new_payload)],
    )

    local_new_point = local_client.scroll(COLLECTION_NAME, scroll_filter=id_filter, limit=1)[0][0]
    remote_new_point = remote_client.scroll(COLLECTION_NAME, scroll_filter=id_filter, limit=1)[0][
        0
    ]

    assert local_new_point == remote_new_point
    # endregion

    compare_collections(local_client, remote_client, UPLOAD_NUM_VECTORS)


def test_upload_collection(local_client, remote_client):
    points = generate_fixtures(UPLOAD_NUM_VECTORS)

    vectors = []
    payload = []
    ids = []
    for point in points:
        (ids.append(point.id),)
        vectors.append(point.vector)
        payload.append(point.payload)

    local_client.upload_collection(COLLECTION_NAME, vectors, payload, ids=ids)
    remote_client.upload_collection(COLLECTION_NAME, vectors, payload, ids=ids, wait=True)

    compare_collections(local_client, remote_client, UPLOAD_NUM_VECTORS)


@pytest.mark.timeout(60)  # normally takes less than a second
def test_upload_collection_generators(local_client, remote_client):
    points = generate_fixtures(UPLOAD_NUM_VECTORS)
    vectors = []
    payload = []

    for point in points:
        vectors.append(point.vector)
        payload.append(point.payload)

    payload = itertools.cycle(payload)
    local_client.upload_collection(COLLECTION_NAME, vectors, payload, ids=itertools.count())
    remote_client.upload_collection(
        COLLECTION_NAME, vectors, payload, ids=itertools.count(), wait=True
    )

    compare_collections(local_client, remote_client, UPLOAD_NUM_VECTORS)


def test_upload_points(local_client, remote_client):
    points = generate_fixtures(UPLOAD_NUM_VECTORS)

    local_client.upload_points(COLLECTION_NAME, points)
    remote_client.upload_points(COLLECTION_NAME, points, wait=True)

    compare_collections(local_client, remote_client, UPLOAD_NUM_VECTORS)


def test_upload_uuid_in_batches(local_client, remote_client):
    points = generate_fixtures(UPLOAD_NUM_VECTORS)
    vectors = defaultdict(list)

    for point in points:
        for vector_name, vector in point.vector.items():
            vectors[vector_name].append(vector)

    batch = models.Batch(
        ids=[str(uuid.uuid4()) for _ in points],
        vectors=vectors,
        payloads=[point.payload for point in points],
    )

    local_client.upsert(COLLECTION_NAME, batch)
    remote_client.upsert(COLLECTION_NAME, batch)

    compare_collections(local_client, remote_client, UPLOAD_NUM_VECTORS)


def test_upload_collection_float_list():
    vectors_dim = 50
    local_client = init_local()
    remote_client = init_remote()

    vectors = np.random.randn(UPLOAD_NUM_VECTORS, vectors_dim).tolist()
    vectors_config = models.VectorParams(size=vectors_dim, distance=models.Distance.EUCLID)

    local_client.create_collection(COLLECTION_NAME, vectors_config=vectors_config, timeout=TIMEOUT)
    if remote_client.collection_exists(COLLECTION_NAME):
        remote_client.delete_collection(COLLECTION_NAME, timeout=TIMEOUT)
    remote_client.create_collection(
        COLLECTION_NAME, vectors_config=vectors_config, timeout=TIMEOUT
    )

    ids = list(range(len(vectors)))
    local_client.upload_collection(COLLECTION_NAME, vectors, ids=ids)
    remote_client.upload_collection(COLLECTION_NAME, vectors, ids=ids, wait=True)

    compare_collections(local_client, remote_client, UPLOAD_NUM_VECTORS)
    local_client.delete_collection(COLLECTION_NAME)
    remote_client.delete_collection(COLLECTION_NAME)


def test_upload_collection_named_float_list_vectors(local_client, remote_client):
    points = generate_fixtures(UPLOAD_NUM_VECTORS)
    vectors = []  # list[dict[str, float]]
    for point in points:
        vectors.append(point.vector)
    ids = [point.id for point in points]
    local_client.upload_collection(COLLECTION_NAME, vectors, ids=ids)
    remote_client.upload_collection(COLLECTION_NAME, vectors, ids=ids, wait=True)
    compare_collections(local_client, remote_client, UPLOAD_NUM_VECTORS)


def test_upload_collection_np_array_2d():
    vectors_dim = 50
    local_client = init_local()
    remote_client = init_remote()

    vectors = np.random.randn(UPLOAD_NUM_VECTORS, vectors_dim)
    ids = list(range(len(vectors)))
    vectors_config = models.VectorParams(size=vectors_dim, distance=models.Distance.EUCLID)

    local_client.create_collection(
        COLLECTION_NAME,
        vectors_config=vectors_config,
        timeout=TIMEOUT,
    )
    if remote_client.collection_exists(COLLECTION_NAME):
        remote_client.delete_collection(COLLECTION_NAME, timeout=TIMEOUT)
    remote_client.create_collection(
        COLLECTION_NAME,
        vectors_config=vectors_config,
        timeout=TIMEOUT,
    )

    local_client.upload_collection(COLLECTION_NAME, vectors, ids=ids)
    remote_client.upload_collection(COLLECTION_NAME, vectors, ids=ids, wait=True)

    compare_collections(local_client, remote_client, UPLOAD_NUM_VECTORS)
    local_client.delete_collection(COLLECTION_NAME)
    remote_client.delete_collection(COLLECTION_NAME)


def test_upload_collection_list_np_arrays():
    vectors_dim = 50
    local_client = init_local()
    remote_client = init_remote()

    vectors = np.random.randn(UPLOAD_NUM_VECTORS, vectors_dim).tolist()
    vectors = [np.array(vector) for vector in vectors]
    vectors_config = models.VectorParams(size=vectors_dim, distance=models.Distance.EUCLID)
    ids = list(range(len(vectors)))

    local_client.create_collection(
        COLLECTION_NAME,
        vectors_config=vectors_config,
        timeout=TIMEOUT,
    )
    if remote_client.collection_exists(COLLECTION_NAME):
        remote_client.delete_collection(COLLECTION_NAME, timeout=TIMEOUT)
    remote_client.create_collection(
        COLLECTION_NAME,
        vectors_config=vectors_config,
        timeout=TIMEOUT,
    )

    local_client.upload_collection(COLLECTION_NAME, vectors, ids=ids)
    remote_client.upload_collection(COLLECTION_NAME, vectors, ids=ids, wait=True)

    compare_collections(local_client, remote_client, UPLOAD_NUM_VECTORS)
    local_client.delete_collection(COLLECTION_NAME)
    remote_client.delete_collection(COLLECTION_NAME)


def test_upload_collection_dict_np_arrays(local_client, remote_client):
    points = generate_fixtures(UPLOAD_NUM_VECTORS)
    intermediate_vectors: dict[str, list[float]] = defaultdict(list)
    vectors: dict[str, np.ndarray] = {}
    ids = [point.id for point in points]
    for point in points:
        for key, vector in point.vector.items():
            intermediate_vectors[key].append(point.vector[key])

    for key in intermediate_vectors:
        vectors[key] = np.array(intermediate_vectors[key])

    local_client.upload_collection(COLLECTION_NAME, vectors, ids=ids)
    remote_client.upload_collection(COLLECTION_NAME, vectors, ids=ids, wait=True)
    compare_collections(local_client, remote_client, UPLOAD_NUM_VECTORS)


def test_upload_wrong_vectors():
    local_client = init_local()
    remote_client = init_remote()

    vector_size = 2
    wrong_vectors_collection = "test_collection"
    vectors_config = {
        "text": models.VectorParams(size=vector_size, distance=models.Distance.COSINE)
    }
    sparse_vectors_config = {"text-sparse": models.SparseVectorParams()}

    local_client.create_collection(
        collection_name=wrong_vectors_collection,
        vectors_config=vectors_config,
        sparse_vectors_config=sparse_vectors_config,
    )
    if remote_client.collection_exists(collection_name=wrong_vectors_collection):
        remote_client.delete_collection(collection_name=wrong_vectors_collection)
    remote_client.create_collection(
        collection_name=wrong_vectors_collection,
        vectors_config=vectors_config,
        sparse_vectors_config=sparse_vectors_config,
    )

    dense_vector = {"why_am_I_so_dense": [0.1, 0.3]}
    dense_vectors = {"why_am_I_so_dense": [[0.1, 0.3]]}
    sparse_vector = {"why_am_I_so_sparse": models.SparseVector(indices=[0, 1], values=[0.5, 0.6])}
    sparse_vectors = {
        "why_am_I_so_sparse": [models.SparseVector(indices=[0, 2], values=[0.3, 0.4])]
    }

    list_points = [models.PointStruct(id=1, vector=dense_vector)]
    batch = models.Batch(ids=[2], vectors=dense_vectors)
    list_points_sparse = [models.PointStruct(id=1, vector=sparse_vector)]
    batch_sparse = models.Batch(ids=[2], vectors=sparse_vectors)

    for points in (list_points, list_points_sparse, batch, batch_sparse):
        with pytest.raises(qdrant_client.http.exceptions.UnexpectedResponse):
            remote_client.upsert(wrong_vectors_collection, points)

        with pytest.raises(ValueError):
            local_client.upsert(wrong_vectors_collection, points)

    for vector in (dense_vector, sparse_vector):
        # does not raise without wait=True
        with pytest.raises(qdrant_client.http.exceptions.UnexpectedResponse):
            remote_client.upload_collection(wrong_vectors_collection, vectors=[vector], wait=True)

        with pytest.raises(ValueError):
            local_client.upload_collection(wrong_vectors_collection, vectors=[vector])

        # does not raise without wait=True
        with pytest.raises(qdrant_client.http.exceptions.UnexpectedResponse):
            remote_client.upload_points(
                wrong_vectors_collection,
                points=[models.PointStruct(id=3, vector=dense_vector)],
                wait=True,
            )

        with pytest.raises(ValueError):
            local_client.upload_points(
                wrong_vectors_collection, points=[models.PointStruct(id=3, vector=dense_vector)]
            )

    unnamed_vector = [0.1, 0.3]
    with pytest.raises(qdrant_client.http.exceptions.UnexpectedResponse):
        remote_client.upsert(
            wrong_vectors_collection,
            points=[models.PointStruct(id=1, vector=unnamed_vector)],
        )
    with pytest.raises(ValueError):
        local_client.upsert(
            wrong_vectors_collection,
            points=[models.PointStruct(id=1, vector=unnamed_vector)],
        )


def test_upsert_empty_dense_vector():
    """Both clients must reject an empty dense vector on every write path.

    An empty *sparse* vector, on the other hand, is legitimate and must stay accepted.
    """
    local_client = init_local()
    remote_client = init_remote()

    vectors_config = {"text": models.VectorParams(size=2, distance=models.Distance.COSINE)}
    sparse_vectors_config = {"text-sparse": models.SparseVectorParams()}

    local_client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=vectors_config,
        sparse_vectors_config=sparse_vectors_config,
    )
    if remote_client.collection_exists(collection_name=COLLECTION_NAME):
        remote_client.delete_collection(collection_name=COLLECTION_NAME)
    remote_client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=vectors_config,
        sparse_vectors_config=sparse_vectors_config,
    )

    # a valid point to overwrite later
    valid_points = [models.PointStruct(id=1, vector={"text": [0.1, 0.3]})]
    local_client.upsert(COLLECTION_NAME, valid_points)
    remote_client.upsert(COLLECTION_NAME, valid_points)

    empty_points = [models.PointStruct(id=2, vector={"text": []})]
    overwrite_points = [models.PointStruct(id=1, vector={"text": []})]
    empty_batch = models.Batch(ids=[3], vectors={"text": [[]]})

    for points in (empty_points, overwrite_points, empty_batch):
        with pytest.raises(ValueError, match="Dense vector must not be empty"):
            local_client.upsert(COLLECTION_NAME, points)

        with pytest.raises(qdrant_client.http.exceptions.UnexpectedResponse):
            remote_client.upsert(COLLECTION_NAME, points)

    empty_point_vectors = [models.PointVectors(id=1, vector={"text": []})]
    with pytest.raises(ValueError, match="Dense vector must not be empty"):
        local_client.update_vectors(COLLECTION_NAME, points=empty_point_vectors)

    with pytest.raises(qdrant_client.http.exceptions.UnexpectedResponse):
        remote_client.update_vectors(COLLECTION_NAME, points=empty_point_vectors)

    # an empty sparse vector is valid input for both clients
    empty_sparse_points = [
        models.PointStruct(
            id=4, vector={"text-sparse": models.SparseVector(indices=[], values=[])}
        )
    ]
    local_client.upsert(COLLECTION_NAME, empty_sparse_points)
    remote_client.upsert(COLLECTION_NAME, empty_sparse_points, wait=True)

    compare_collections(local_client, remote_client, UPLOAD_NUM_VECTORS)


def test_rejected_empty_vector_update_leaves_point_untouched():
    """A rejected update_vectors request must not change the point in any way.

    Regression: validation used to run after `deleted_per_vector` was cleared, so rejecting
    an empty vector still made an absent vector's placeholder visible to search, and a valid
    vector supplied alongside the rejected one was written anyway.
    """
    local_client = init_local()
    remote_client = init_remote()

    vectors_config = {
        "a": models.VectorParams(size=4, distance=models.Distance.COSINE),
        "b": models.VectorParams(size=4, distance=models.Distance.COSINE),
    }
    local_client.create_collection(COLLECTION_NAME, vectors_config=vectors_config)
    if remote_client.collection_exists(collection_name=COLLECTION_NAME):
        remote_client.delete_collection(collection_name=COLLECTION_NAME)
    remote_client.create_collection(COLLECTION_NAME, vectors_config=vectors_config)

    orig = [1.0, 0.0, 0.0, 0.0]
    other = [0.0, 1.0, 0.0, 0.0]

    # point 1 has no "a" at all, so "a" is backed by a placeholder marked deleted
    absent_a = [models.PointStruct(id=1, vector={"b": orig})]
    local_client.upsert(COLLECTION_NAME, absent_a)
    remote_client.upsert(COLLECTION_NAME, absent_a, wait=True)

    empty_a = [models.PointVectors(id=1, vector={"a": []})]
    with pytest.raises(ValueError, match="Dense vector must not be empty"):
        local_client.update_vectors(COLLECTION_NAME, points=empty_a)
    with pytest.raises(qdrant_client.http.exceptions.UnexpectedResponse):
        remote_client.update_vectors(COLLECTION_NAME, points=empty_a, wait=True)

    # "a" must still be absent for both clients, and must not be searchable
    for client in (local_client, remote_client):
        assert "a" not in client.retrieve(COLLECTION_NAME, ids=[1], with_vectors=True)[0].vector
        assert client.query_points(COLLECTION_NAME, query=orig, using="a", limit=5).points == []

    # a valid vector supplied next to the rejected one must not be written either
    mixed = [models.PointVectors(id=1, vector={"b": other, "a": []})]
    with pytest.raises(ValueError, match="Dense vector must not be empty"):
        local_client.update_vectors(COLLECTION_NAME, points=mixed)
    with pytest.raises(qdrant_client.http.exceptions.UnexpectedResponse):
        remote_client.update_vectors(COLLECTION_NAME, points=mixed, wait=True)

    for client in (local_client, remote_client):
        assert client.retrieve(COLLECTION_NAME, ids=[1], with_vectors=True)[0].vector["b"] == orig

    compare_collections(local_client, remote_client, UPLOAD_NUM_VECTORS)


def test_upsert_without_vector_name():
    local_client = init_local()
    remote_client = init_remote()

    local_client.create_collection(collection_name=COLLECTION_NAME, vectors_config={})
    if remote_client.collection_exists(collection_name=COLLECTION_NAME):
        remote_client.delete_collection(collection_name=COLLECTION_NAME)
    remote_client.create_collection(collection_name=COLLECTION_NAME, vectors_config={})

    with pytest.raises(ValueError, match="Not existing vector name error"):
        local_client.upsert(
            COLLECTION_NAME, points=[models.PointStruct(id=1, vector=[0.1, 0.2, 0.3])]
        )
    with pytest.raises(
        qdrant_client.http.exceptions.UnexpectedResponse, match="Not existing vector name error"
    ):
        remote_client.upsert(
            COLLECTION_NAME, points=[models.PointStruct(id=1, vector=[0.1, 0.2, 0.3])]
        )


def test_update_vectors():
    local_client = init_local()
    remote_client = init_remote()

    # region unnamed vector in an empty collection
    vectors_config = models.VectorParams(size=2, distance=models.Distance.DOT)
    local_client.create_collection(collection_name=COLLECTION_NAME, vectors_config=vectors_config)
    if remote_client.collection_exists(collection_name=COLLECTION_NAME):
        remote_client.delete_collection(collection_name=COLLECTION_NAME)
    remote_client.create_collection(collection_name=COLLECTION_NAME, vectors_config=vectors_config)

    points = [models.PointStruct(id=1, vector={})]

    local_client.upsert(COLLECTION_NAME, points=points)
    remote_client.upsert(COLLECTION_NAME, points=points, wait=True)

    local_client.update_vectors(
        COLLECTION_NAME, points=[models.PointVectors(id=1, vector=[0.2, 0.3])]
    )
    remote_client.update_vectors(
        COLLECTION_NAME,
        points=[models.PointVectors(id=1, vector=[0.2, 0.3])],
    )

    compare_collections(
        local_client,
        remote_client,
        10,
        collection_name=COLLECTION_NAME,
    )
    local_client.delete_collection(collection_name=COLLECTION_NAME)
    remote_client.delete_collection(collection_name=COLLECTION_NAME)
    # endregion

    # region sparse vector in an empty collection
    sparse_vectors_config = {"sparse": models.SparseVectorParams()}
    local_client.create_collection(
        collection_name=COLLECTION_NAME, sparse_vectors_config=sparse_vectors_config
    )
    remote_client.create_collection(
        collection_name=COLLECTION_NAME, sparse_vectors_config=sparse_vectors_config
    )

    points = [models.PointStruct(id=1, vector={})]
    local_client.upsert(COLLECTION_NAME, points=points)
    remote_client.upsert(
        COLLECTION_NAME,
        points=points,
    )

    sparse_points = [
        models.PointVectors(
            id=1,
            vector={"sparse": models.SparseVector(indices=[0, 1], values=[0.2, 0.3])},
        )
    ]
    local_client.update_vectors(COLLECTION_NAME, points=sparse_points)
    remote_client.update_vectors(COLLECTION_NAME, points=sparse_points)

    compare_collections(
        local_client,
        remote_client,
        10,
        collection_name=COLLECTION_NAME,
    )
    local_client.delete_collection(collection_name=COLLECTION_NAME)
    remote_client.delete_collection(collection_name=COLLECTION_NAME)
    # endregion

    # region multivector in an empty collection
    local_client.delete_collection(collection_name=COLLECTION_NAME)
    remote_client.delete_collection(collection_name=COLLECTION_NAME)

    multivectors_config = models.VectorParams(
        size=2,
        distance=models.Distance.DOT,
        multivector_config=models.MultiVectorConfig(
            comparator=models.MultiVectorComparator.MAX_SIM
        ),
    )

    local_client.create_collection(
        collection_name=COLLECTION_NAME, vectors_config=multivectors_config
    )
    remote_client.create_collection(
        collection_name=COLLECTION_NAME, vectors_config=multivectors_config
    )

    points = [models.PointStruct(id=1, vector={})]
    local_client.upsert(COLLECTION_NAME, points=points)
    remote_client.upsert(
        COLLECTION_NAME,
        points=points,
    )
    multivector_points = [models.PointVectors(id=1, vector=[[0.2, 0.3], [0.4, 0.5]])]
    local_client.update_vectors(COLLECTION_NAME, points=multivector_points)
    remote_client.update_vectors(COLLECTION_NAME, points=multivector_points)
    compare_collections(
        local_client,
        remote_client,
        10,
        collection_name=COLLECTION_NAME,
    )
    local_client.delete_collection(collection_name=COLLECTION_NAME)
    remote_client.delete_collection(collection_name=COLLECTION_NAME)
    # endregion

    # region named vectors
    named_vectors_config = {"text": models.VectorParams(size=2, distance=models.Distance.DOT)}
    local_client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=named_vectors_config,
    )
    remote_client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=named_vectors_config,
    )
    points = [models.PointStruct(id=1, vector={})]

    local_client.upsert(COLLECTION_NAME, points=points)
    remote_client.upsert(
        COLLECTION_NAME,
        points=points,
    )
    named_vector_points = [
        models.PointVectors(
            id=1,
            vector={"text": [0.2, 0.3]},
        )
    ]

    local_client.update_vectors(COLLECTION_NAME, points=named_vector_points)
    remote_client.update_vectors(COLLECTION_NAME, points=named_vector_points)
    compare_collections(
        local_client,
        remote_client,
        10,
        collection_name=COLLECTION_NAME,
    )
    local_client.delete_collection(collection_name=COLLECTION_NAME)
    remote_client.delete_collection(collection_name=COLLECTION_NAME)
    # endregion


@pytest.mark.parametrize("prefer_grpc", [False, True])
def test_update_filter(prefer_grpc):
    local_client = init_local()
    remote_client = init_remote(prefer_grpc=prefer_grpc)

    vectors_config = models.VectorParams(size=2, distance=models.Distance.DOT)
    local_client.create_collection(collection_name=COLLECTION_NAME, vectors_config=vectors_config)
    if remote_client.collection_exists(collection_name=COLLECTION_NAME):
        remote_client.delete_collection(collection_name=COLLECTION_NAME)
    remote_client.create_collection(collection_name=COLLECTION_NAME, vectors_config=vectors_config)

    original_vector = [random.random(), random.random()]
    original_points = [
        models.PointStruct(id=1, vector=original_vector[:], payload={"digit": 1}),
        models.PointStruct(id=2, vector=original_vector[:], payload={"digit": 2}),
    ]

    local_client.upsert(COLLECTION_NAME, points=original_points)
    remote_client.upsert(COLLECTION_NAME, points=original_points)
    # collection points:
    # id=1, vector=original_vector, payload={digit: 1}
    # id=2, vector=original_vector, payload={digit: 2}

    new_points = [
        models.PointStruct(id=1, vector=original_vector[:], payload={"digit": 3}),
        models.PointStruct(id=2, vector=original_vector[:], payload={"digit": 4}),
        models.PointStruct(id=3, vector=original_vector[:], payload={"digit": 5}),
    ]

    update_filter = models.Filter(
        must=models.FieldCondition(key="digit", match=models.MatchValue(value=1))
    )
    local_client.upsert(COLLECTION_NAME, points=new_points, update_filter=update_filter)
    remote_client.upsert(COLLECTION_NAME, points=new_points, update_filter=update_filter)
    # collection points:
    # id=1, vector=original_vector, payload={digit: 3}
    # id=2, vector=original_vector, payload={digit: 2}
    # id=3, vector=original_vector, payload={digit: 5}
    compare_collections(local_client, remote_client, 10, collection_name=COLLECTION_NAME)

    retrieved_points = local_client.retrieve(collection_name=COLLECTION_NAME, ids=[1, 2, 3])
    assert retrieved_points[0].payload["digit"] == 3
    assert retrieved_points[1].payload["digit"] == 2
    assert len(retrieved_points) == 3

    update_filter = models.Filter(
        must=models.FieldCondition(key="digit", match=models.MatchValue(value=3))
    )
    new_vector = (-np.array(original_vector[:])).tolist()
    new_point_vectors = [
        models.PointVectors(id=1, vector=new_vector[:]),
        models.PointVectors(id=2, vector=new_vector[:]),
    ]
    local_client.update_vectors(
        COLLECTION_NAME, points=new_point_vectors, update_filter=update_filter
    )
    remote_client.update_vectors(
        COLLECTION_NAME, points=new_point_vectors, update_filter=update_filter
    )
    # collection points:
    # id=1, vector=-original_vector, payload={digit: 3}
    # id=2, vector=original_vector, payload={digit: 2}
    # id=3, vector=original_vector, payload={digit: 5}
    compare_collections(local_client, remote_client, 10, collection_name=COLLECTION_NAME)

    retrieved_points = local_client.retrieve(
        collection_name=COLLECTION_NAME, ids=[1, 2], with_vectors=True
    )
    assert np.allclose(retrieved_points[0].vector, new_vector)
    assert np.allclose(retrieved_points[1].vector, original_vector)

    new_points_2 = [
        models.PointStruct(id=1, vector=original_vector[:], payload={"digit": 1}),
        models.PointStruct(id=2, vector=new_vector, payload={"digit": 99}),
    ]

    update_filter = models.Filter(
        must=models.FieldCondition(key="digit", match=models.MatchValue(value=3))
    )

    local_client.upload_points(COLLECTION_NAME, points=new_points_2, update_filter=update_filter)
    remote_client.upload_points(COLLECTION_NAME, points=new_points_2, update_filter=update_filter)
    # collection points:
    # id=1, vector=original_vector, payload={digit: 1}
    # id=2, vector=original_vector, payload={digit: 2}
    # id=3, vector=original_vector, payload={digit: 5}
    compare_collections(local_client, remote_client, 10, collection_name=COLLECTION_NAME)

    retrieved_points = local_client.retrieve(collection_name=COLLECTION_NAME, ids=[1, 2])
    assert retrieved_points[0].payload["digit"] == 1
    assert retrieved_points[1].payload["digit"] == 2

    new_points_3 = [
        models.PointStruct(id=1, vector=original_vector[:], payload={"digit": 3}),
        models.PointStruct(id=2, vector=original_vector[:], payload={"digit": 99}),
    ]
    update_filter = models.Filter(
        must=models.FieldCondition(key="digit", match=models.MatchValue(value=1))
    )

    local_client.upload_points(
        COLLECTION_NAME, points=new_points_3, update_filter=update_filter, batch_size=1, parallel=2
    )
    remote_client.upload_points(
        COLLECTION_NAME, points=new_points_3, update_filter=update_filter, batch_size=1, parallel=2
    )
    # collection points:
    # id=1, vector=original_vector, payload={digit: 3}
    # id=2, vector=original_vector, payload={digit: 2}
    # id=3, vector=original_vector, payload={digit: 5}
    compare_collections(local_client, remote_client, 10, collection_name=COLLECTION_NAME)

    retrieved_points = local_client.retrieve(collection_name=COLLECTION_NAME, ids=[1, 2])
    assert retrieved_points[0].payload["digit"] == 3
    assert retrieved_points[1].payload["digit"] == 2

    vectors = [original_vector[:], original_vector[:]]
    ids = [1, 2]
    payload = [
        {"digit": 1},
        {"digit": 99},
    ]
    update_filter = models.Filter(
        must=models.FieldCondition(key="digit", match=models.MatchValue(value=3))
    )

    # not testing MP upload_collection, since upload_points uses _upload_collection under the hood
    local_client.upload_collection(
        COLLECTION_NAME, vectors=vectors, ids=ids, payload=payload, update_filter=update_filter
    )
    remote_client.upload_collection(
        COLLECTION_NAME, vectors=vectors, ids=ids, payload=payload, update_filter=update_filter
    )
    # collection points:
    # id=1, vector=original_vector, payload={digit: 1}
    # id=2, vector=original_vector, payload={digit: 2}
    # id=3, vector=original_vector, payload={digit: 5}
    compare_collections(local_client, remote_client, 10, collection_name=COLLECTION_NAME)

    retrieved_points = local_client.retrieve(collection_name=COLLECTION_NAME, ids=[1, 2])
    assert retrieved_points[0].payload["digit"] == 1
    assert retrieved_points[1].payload["digit"] == 2

    ids = [1, 2, 4]
    vectors = [original_vector[:], original_vector[:], original_vector[:]]
    payload = [{"digit": 3}, {"digit": 0}, {"digit": 4}]
    points_batch = models.PointsBatch(
        batch=models.Batch(ids=ids, vectors=vectors, payloads=payload),
        update_filter=models.Filter(must=models.HasIdCondition(has_id=[1])),
    )

    point_vectors = [
        models.PointVectors(
            id=3,
            vector=new_vector[:],
        ),
        models.PointVectors(id=1, vector=new_vector[:]),
    ]

    upsert_batch = models.UpsertOperation(upsert=points_batch)
    update_vectors = models.UpdateVectorsOperation(
        update_vectors=models.UpdateVectors(
            points=point_vectors,
            update_filter=models.Filter(must=models.HasIdCondition(has_id=[3])),
        )
    )

    local_client.batch_update_points(
        COLLECTION_NAME, update_operations=[upsert_batch, update_vectors]
    )
    remote_client.batch_update_points(
        COLLECTION_NAME, update_operations=[upsert_batch, update_vectors]
    )

    compare_collections(local_client, remote_client, 10, collection_name=COLLECTION_NAME)
    retrieved_points = local_client.retrieve(
        collection_name=COLLECTION_NAME, ids=[1, 2, 3, 4], with_vectors=True
    )
    assert retrieved_points[0].payload["digit"] == 3  # payload updated
    assert retrieved_points[1].payload["digit"] == 2  # payload stays unchanged
    assert np.allclose(retrieved_points[0].vector, original_vector)  # vector stays unchanged
    assert np.allclose(retrieved_points[2].vector, new_vector)  # vector updated
    assert len(retrieved_points) == 4  # not existing point inserted

    points_list = models.PointsList(
        points=[
            models.PointStruct(id=1, vector=original_vector[:], payload={"digit": 1}),
            models.PointStruct(id=2, vector=original_vector[:], payload={"digit": 99}),
            models.PointStruct(id=5, vector=original_vector[:], payload={"digit": 5}),
        ],
        update_filter=models.Filter(must=models.HasIdCondition(has_id=[2])),
    )
    upsert_points_list = models.UpsertOperation(upsert=points_list)

    local_client.batch_update_points(COLLECTION_NAME, update_operations=[upsert_points_list])
    remote_client.batch_update_points(COLLECTION_NAME, update_operations=[upsert_points_list])
    compare_collections(local_client, remote_client, 10, collection_name=COLLECTION_NAME)

    retrieved_points = local_client.retrieve(collection_name=COLLECTION_NAME, ids=[1, 2, 5])
    assert retrieved_points[0].payload["digit"] == 3
    assert retrieved_points[1].payload["digit"] == 99
    assert len(retrieved_points) == 3


@pytest.mark.parametrize("prefer_grpc", [False, True])
def test_update_vectors_filter_skips_non_matching_points(prefer_grpc):
    # a non-matching point must not abort processing of the
    # whole batch. A point that does not satisfy `update_filter` should be
    # skipped, while subsequent matching points must still be updated.
    local_client = init_local()
    remote_client = init_remote(prefer_grpc=prefer_grpc)

    vectors_config = models.VectorParams(size=2, distance=models.Distance.DOT)
    local_client.create_collection(collection_name=COLLECTION_NAME, vectors_config=vectors_config)
    if remote_client.collection_exists(collection_name=COLLECTION_NAME):
        remote_client.delete_collection(collection_name=COLLECTION_NAME)
    remote_client.create_collection(collection_name=COLLECTION_NAME, vectors_config=vectors_config)

    original_vector = [random.random(), random.random()]
    original_points = [
        models.PointStruct(id=1, vector=original_vector[:], payload={"digit": 1}),
        models.PointStruct(id=2, vector=original_vector[:], payload={"digit": 2}),
    ]
    local_client.upsert(COLLECTION_NAME, points=original_points)
    remote_client.upsert(COLLECTION_NAME, points=original_points)

    new_vector = (-np.array(original_vector[:])).tolist()
    # id=1 does NOT match the filter and comes first, id=2 matches and comes after.
    new_point_vectors = [
        models.PointVectors(id=1, vector=new_vector[:]),
        models.PointVectors(id=2, vector=new_vector[:]),
    ]
    update_filter = models.Filter(
        must=models.FieldCondition(key="digit", match=models.MatchValue(value=2))
    )
    local_client.update_vectors(
        COLLECTION_NAME, points=new_point_vectors, update_filter=update_filter
    )
    remote_client.update_vectors(
        COLLECTION_NAME, points=new_point_vectors, update_filter=update_filter
    )
    # collection points:
    # id=1, vector=original_vector (skipped, does not match filter)
    # id=2, vector=-original_vector (updated, matches filter)
    compare_collections(local_client, remote_client, 10, collection_name=COLLECTION_NAME)

    retrieved_points = local_client.retrieve(
        collection_name=COLLECTION_NAME, ids=[1, 2], with_vectors=True
    )
    assert np.allclose(retrieved_points[0].vector, original_vector)  # not updated
    assert np.allclose(retrieved_points[1].vector, new_vector)  # updated


@pytest.mark.parametrize("prefer_grpc", [False, True])
def test_update_mode(prefer_grpc: bool) -> None:
    def upload(
        client: QdrantBase,
        collection_name: str,
        points: list[models.PointStruct],
        update_mode: models.UpdateMode,
        method: str = "upsert",
    ) -> None:
        if method == "upsert":
            client.upsert(collection_name, points, update_mode=update_mode)
        elif method == "upload_points":
            client.upload_points(collection_name, points, update_mode=update_mode)
        elif method == "upload_collection":
            ids = []
            payloads = []
            vectors = []
            for point in points:
                ids.append(point.id)
                payloads.append(point.payload)
                vectors.append(point.vector)
            client.upload_collection(
                collection_name,
                vectors=vectors,
                ids=ids,
                payload=payloads,
                update_mode=update_mode,
            )
        elif method == "batch_update_points_list":
            client.batch_update_points(
                collection_name,
                update_operations=[
                    models.UpsertOperation(
                        upsert=models.PointsList(points=points, update_mode=update_mode)
                    )
                ],
            )
        elif method == "batch_update_points_batch":
            client.batch_update_points(
                collection_name,
                update_operations=[
                    models.UpsertOperation(
                        upsert=models.PointsBatch(
                            batch=models.Batch(
                                ids=[p.id for p in points],
                                vectors=[p.vector for p in points],
                                payloads=[p.payload for p in points],
                            ),
                            update_mode=update_mode,
                        )
                    )
                ],
            )

    for method in (
        "upsert",
        "upload_points",
        "upload_collection",
        "batch_update_points_list",
        "batch_update_points_batch",
    ):
        local_client = init_local()
        remote_client = init_remote()
        vector_params = models.VectorParams(size=50, distance=models.Distance.DOT)
        fixture_points = generate_fixtures(UPLOAD_NUM_VECTORS, vectors_sizes=50)
        initialize_fixture_collection(local_client, COLLECTION_NAME, vectors_config=vector_params)
        initialize_fixture_collection(remote_client, COLLECTION_NAME, vectors_config=vector_params)

        first_point = fixture_points[0]
        second_point = fixture_points[1]
        new_point = fixture_points[-1]
        new_point.id += 1

        upload(
            client=local_client,
            collection_name=COLLECTION_NAME,
            points=fixture_points,
            update_mode=models.UpdateMode.UPSERT,
            method=method,
        )
        upload(
            client=remote_client,
            collection_name=COLLECTION_NAME,
            points=fixture_points,
            update_mode=models.UpdateMode.UPSERT,
            method=method,
        )
        modified_second_point = deepcopy(second_point)
        modified_second_point.vector = first_point.vector

        upload(
            client=local_client,
            collection_name=COLLECTION_NAME,
            points=[modified_second_point, new_point],
            update_mode=models.UpdateMode.INSERT_ONLY,
            method=method,
        )
        upload(
            client=remote_client,
            collection_name=COLLECTION_NAME,
            points=[modified_second_point, new_point],
            update_mode=models.UpdateMode.INSERT_ONLY,
            method=method,
        )

        local_points = local_client.retrieve(
            COLLECTION_NAME, ids=[second_point.id, new_point.id], with_vectors=True
        )
        remote_points = remote_client.retrieve(
            COLLECTION_NAME, ids=[second_point.id, new_point.id], with_vectors=True
        )

        assert np.allclose(local_points[0].vector, remote_points[0].vector)
        assert np.allclose(local_points[0].vector, second_point.vector)
        assert len(local_points) == len(remote_points) == 2

        not_existing_point = deepcopy(new_point)
        not_existing_point.id += 1

        upload(
            client=local_client,
            collection_name=COLLECTION_NAME,
            points=[modified_second_point, not_existing_point],
            update_mode=models.UpdateMode.UPDATE_ONLY,
            method=method,
        )
        upload(
            client=remote_client,
            collection_name=COLLECTION_NAME,
            points=[modified_second_point, not_existing_point],
            update_mode=models.UpdateMode.UPDATE_ONLY,
            method=method,
        )
        local_points = local_client.retrieve(
            COLLECTION_NAME, ids=[second_point.id, not_existing_point.id], with_vectors=True
        )
        remote_points = remote_client.retrieve(
            COLLECTION_NAME, ids=[second_point.id, not_existing_point.id], with_vectors=True
        )

        assert np.allclose(local_points[0].vector, remote_points[0].vector)
        assert np.allclose(local_points[0].vector, first_point.vector)
        assert len(local_points) == len(remote_points) == 1

        # Deleted points must behave like non-existent points for UPDATE_ONLY and INSERT_ONLY
        local_client.delete(COLLECTION_NAME, points_selector=[first_point.id, second_point.id])
        remote_client.delete(COLLECTION_NAME, points_selector=[first_point.id, second_point.id])

        upload(
            client=local_client,
            collection_name=COLLECTION_NAME,
            points=[first_point],
            update_mode=models.UpdateMode.UPDATE_ONLY,
            method=method,
        )
        upload(
            client=remote_client,
            collection_name=COLLECTION_NAME,
            points=[first_point],
            update_mode=models.UpdateMode.UPDATE_ONLY,
            method=method,
        )
        assert local_client.retrieve(COLLECTION_NAME, ids=[first_point.id]) == []
        assert remote_client.retrieve(COLLECTION_NAME, ids=[first_point.id]) == []

        upload(
            client=local_client,
            collection_name=COLLECTION_NAME,
            points=[second_point],
            update_mode=models.UpdateMode.INSERT_ONLY,
            method=method,
        )
        upload(
            client=remote_client,
            collection_name=COLLECTION_NAME,
            points=[second_point],
            update_mode=models.UpdateMode.INSERT_ONLY,
            method=method,
        )
        assert len(local_client.retrieve(COLLECTION_NAME, ids=[second_point.id])) == 1
        assert len(remote_client.retrieve(COLLECTION_NAME, ids=[second_point.id])) == 1


def nan_vectors(point: models.PointStruct) -> dict:
    """A copy of the point's vectors with one NaN slipped into the dense 'text' vector."""
    vectors = deepcopy(point.vector)
    vectors["text"] = list(vectors["text"])
    vectors["text"][0] = float("nan")
    return vectors


def test_rejected_upsert_leaves_the_collection_untouched(local_client, remote_client):
    """A write the client refuses must not change anything, the way the server does.

    Local mode used to validate after mutating, so a NaN vector left a half-added point
    behind and skewed the per-vector arrays, which broke every later query.
    """
    points = generate_fixtures(UPLOAD_NUM_VECTORS)
    local_client.upload_points(COLLECTION_NAME, points, wait=True)
    remote_client.upload_points(COLLECTION_NAME, points, wait=True)

    new_point = models.PointStruct(
        id=UPLOAD_NUM_VECTORS + 1, vector=nan_vectors(points[0]), payload={"a": "new"}
    )
    existing_point = models.PointStruct(
        id=points[0].id, vector=nan_vectors(points[0]), payload={"a": "clobbered"}
    )
    healthy_point = models.PointStruct(
        id=UPLOAD_NUM_VECTORS + 2, vector=deepcopy(points[1].vector)
    )

    for batch in (
        [new_point],  # rejected insert
        [existing_point],  # rejected update
        [healthy_point, new_point],  # rejected batch, healthy point first
    ):
        with pytest.raises(ValueError):
            local_client.upsert(COLLECTION_NAME, batch)
        with pytest.raises(qdrant_client.http.exceptions.UnexpectedResponse):
            remote_client.upsert(COLLECTION_NAME, batch, wait=True)

        compare_collections(local_client, remote_client, UPLOAD_NUM_VECTORS)


@pytest.mark.parametrize(
    "bad_value", [float("inf"), float("-inf"), 1e39], ids=["inf", "-inf", "beyond_float32"]
)
def test_upsert_rejects_infinite_vector_values(local_client, remote_client, bad_value):
    """The server rejects non-finite vector values; local mode used to store them.

    A cosine vector with an infinite value was normalised to NaN and stored, which made
    every later score for that point NaN.
    """
    collection_name = f"{COLLECTION_NAME}_infinite"
    for client in (local_client, remote_client):
        if client.collection_exists(collection_name):
            client.delete_collection(collection_name)
        client.create_collection(
            collection_name,
            vectors_config={
                "cosine": models.VectorParams(size=3, distance=models.Distance.COSINE),
                "multi": models.VectorParams(
                    size=2,
                    distance=models.Distance.DOT,
                    multivector_config=models.MultiVectorConfig(
                        comparator=models.MultiVectorComparator.MAX_SIM
                    ),
                ),
            },
            sparse_vectors_config={"sparse": models.SparseVectorParams()},
        )

    for vector in (
        {"cosine": [bad_value, 0.0, 0.0]},
        {"multi": [[1.0, 0.0], [bad_value, 0.0]]},
        {"sparse": models.SparseVector(indices=[0], values=[bad_value])},
    ):
        point = models.PointStruct(id=1, vector=vector)
        with pytest.raises(ValueError, match="infinite"):
            local_client.upsert(collection_name, [point])
        with pytest.raises(qdrant_client.http.exceptions.UnexpectedResponse):
            remote_client.upsert(collection_name, [point], wait=True)
        assert local_client.count(collection_name).count == 0
        assert remote_client.count(collection_name).count == 0

    for client in (local_client, remote_client):
        client.delete_collection(collection_name)


def test_upsert_rejects_point_ids_outside_uint64(local_client, remote_client):
    """Point ids are u64 on the server, an id outside that range rejects the whole batch."""
    points = generate_fixtures(10)
    local_client.upload_points(COLLECTION_NAME, points, wait=True)
    remote_client.upload_points(COLLECTION_NAME, points, wait=True)

    vector = deepcopy(points[0].vector)
    # goes first, so a write applied before the bad id would show up
    healthy_point = models.PointStruct(id=len(points), vector=vector)
    for point_id in (-1, 2**64):
        batch = [healthy_point, models.PointStruct(id=point_id, vector=vector)]
        with pytest.raises(ValueError, match="unsigned 64-bit integer"):
            local_client.upsert(COLLECTION_NAME, batch)
        with pytest.raises(qdrant_client.http.exceptions.UnexpectedResponse):
            remote_client.upsert(COLLECTION_NAME, batch, wait=True)

    compare_collections(local_client, remote_client, len(points))


def test_rejected_update_vectors_leaves_the_collection_untouched(local_client, remote_client):
    """A rejected point must not take the valid points sent alongside it down with it."""
    points = generate_fixtures(UPLOAD_NUM_VECTORS)
    local_client.upload_points(COLLECTION_NAME, points, wait=True)
    remote_client.upload_points(COLLECTION_NAME, points, wait=True)

    replacement = list(points[1].vector["text"])
    for bad_vector in (nan_vectors(points[0])["text"], []):
        batch = [
            models.PointVectors(id=points[0].id, vector={"text": replacement}),  # valid, first
            models.PointVectors(id=points[1].id, vector={"text": bad_vector}),  # rejected
        ]
        with pytest.raises(ValueError):
            local_client.update_vectors(COLLECTION_NAME, points=batch)
        with pytest.raises(qdrant_client.http.exceptions.UnexpectedResponse):
            remote_client.update_vectors(COLLECTION_NAME, points=batch, wait=True)

        compare_collections(local_client, remote_client, UPLOAD_NUM_VECTORS)


def test_rejected_batch_update_leaves_the_collection_untouched(local_client, remote_client):
    """One bad operation must not leave the operations before it applied."""
    points = generate_fixtures(UPLOAD_NUM_VECTORS)
    local_client.upload_points(COLLECTION_NAME, points, wait=True)
    remote_client.upload_points(COLLECTION_NAME, points, wait=True)

    operations = [
        models.SetPayloadOperation(
            set_payload=models.SetPayload(payload={"a": "changed"}, points=[points[0].id])
        ),
        models.UpsertOperation(
            upsert=models.PointsList(
                points=[
                    models.PointStruct(id=UPLOAD_NUM_VECTORS + 1, vector=nan_vectors(points[0]))
                ]
            )
        ),
    ]

    with pytest.raises(ValueError):
        local_client.batch_update_points(COLLECTION_NAME, update_operations=operations)
    with pytest.raises(qdrant_client.http.exceptions.UnexpectedResponse):
        remote_client.batch_update_points(COLLECTION_NAME, update_operations=operations, wait=True)

    compare_collections(local_client, remote_client, UPLOAD_NUM_VECTORS)


@pytest.mark.parametrize("prefer_grpc", [False, True])
def test_rejected_mismatched_batch_leaves_the_collection_untouched(prefer_grpc):
    """A batch column longer or shorter than its ids must be rejected, not cut to fit.

    The server validates this for REST only. Over gRPC the client splits the batch into points
    itself, and used to drop a short named column's vectors, or extra payloads, without an error.
    """
    local_client = init_local()
    remote_client = init_remote(prefer_grpc=prefer_grpc)
    initialize_fixture_collection(local_client)
    initialize_fixture_collection(remote_client)

    points = generate_fixtures(UPLOAD_NUM_VECTORS)
    local_client.upload_points(COLLECTION_NAME, points, wait=True)
    remote_client.upload_points(COLLECTION_NAME, points, wait=True)

    ids = [points[0].id, UPLOAD_NUM_VECTORS + 1]  # an update and an insert
    vectors = {name: [vector, vector] for name, vector in points[1].vector.items()}
    remote_error = ValueError if prefer_grpc else qdrant_client.http.exceptions.UnexpectedResponse

    for batch in (
        models.Batch(ids=ids, vectors={**vectors, "image": vectors["image"][:1]}),
        models.Batch(ids=ids, vectors=vectors, payloads=[{"a": 1}, {"a": 2}, {"a": 3}]),
    ):
        with pytest.raises(ValueError, match="number of ids and"):
            local_client.upsert(COLLECTION_NAME, batch)
        with pytest.raises(remote_error, match="number of ids and"):
            remote_client.upsert(COLLECTION_NAME, batch, wait=True)

        compare_collections(local_client, remote_client, UPLOAD_NUM_VECTORS)


@pytest.mark.parametrize("prefer_grpc", [False, True])
def test_upsert_batch_with_none_payload(prefer_grpc):
    """A None payload in a batch, `null` on the server, stores the point with an empty payload.

    Over gRPC the client splits the batch into points itself, and used to fail on it.
    """
    local_client = init_local()
    remote_client = init_remote(prefer_grpc=prefer_grpc)
    initialize_fixture_collection(local_client)
    initialize_fixture_collection(remote_client)

    point = generate_fixtures(1)[0]
    vectors = {name: [vector, vector] for name, vector in point.vector.items()}

    def batch(ids):
        return models.Batch(ids=ids, vectors=vectors, payloads=[{"a": 1}, None])

    for client in (local_client, remote_client):
        client.upsert(COLLECTION_NAME, batch([1, 2]), wait=True)
        client.batch_update_points(
            COLLECTION_NAME,
            [models.UpsertOperation(upsert=models.PointsBatch(batch=batch([3, 4])))],
        )
        payloads = [p.payload for p in client.retrieve(COLLECTION_NAME, [1, 2, 3, 4])]
        assert payloads == [{"a": 1}, {}, {"a": 1}, {}]

    compare_collections(local_client, remote_client, 4)


def test_batch_update_rejects_empty_operation(local_client, remote_client):
    """The writes around the rejected operation show how much of the batch was applied."""
    points = generate_fixtures(10)
    ahead = models.SetPayloadOperation(
        set_payload=models.SetPayload(payload={"ahead": 1}, points=[0])
    )
    behind = models.SetPayloadOperation(
        set_payload=models.SetPayload(payload={"behind": 1}, points=[1])
    )
    id_filter = models.Filter(must=[models.HasIdCondition(has_id=[0])])
    operations = [
        models.SetPayloadOperation(set_payload=models.SetPayload(payload={"a": 1}, points=[])),
        models.SetPayloadOperation(
            set_payload=models.SetPayload(payload={"a": 1}, points=[], filter=id_filter)
        ),
        models.SetPayloadOperation(set_payload=models.SetPayload(payload={"a": 1})),
        models.OverwritePayloadOperation(
            overwrite_payload=models.SetPayload(payload={"a": 1}, points=[])
        ),
        models.OverwritePayloadOperation(overwrite_payload=models.SetPayload(payload={"a": 1})),
        models.DeletePayloadOperation(delete_payload=models.DeletePayload(keys=["a"], points=[])),
        models.DeletePayloadOperation(delete_payload=models.DeletePayload(keys=["a"])),
        models.ClearPayloadOperation(clear_payload=models.PointIdsList(points=[])),
        models.DeleteOperation(delete=models.PointIdsList(points=[])),
        models.UpsertOperation(upsert=models.PointsList(points=[])),
        models.UpsertOperation(upsert=models.PointsBatch(batch=models.Batch(ids=[], vectors={}))),
        models.UpdateVectorsOperation(update_vectors=models.UpdateVectors(points=[])),
        models.DeleteVectorsOperation(
            delete_vectors=models.DeleteVectors(points=[], vector=["text"])
        ),
        models.DeleteVectorsOperation(delete_vectors=models.DeleteVectors(vector=["text"])),
        models.DeleteVectorsOperation(delete_vectors=models.DeleteVectors(points=[0], vector=[])),
        models.DeleteVectorsOperation(
            delete_vectors=models.DeleteVectors(points=[0], vector=["missing"])
        ),
        models.DeleteVectorsOperation(
            delete_vectors=models.DeleteVectors(points=[], vector=["missing"])
        ),
    ]
    for operation in operations:
        # undo whatever the previous batch applied
        local_client.upload_points(COLLECTION_NAME, points, wait=True)
        remote_client.upload_points(COLLECTION_NAME, points, wait=True)

        batch = [ahead, operation, behind]
        with pytest.raises(ValueError):
            local_client.batch_update_points(COLLECTION_NAME, update_operations=batch)
        with pytest.raises(qdrant_client.http.exceptions.UnexpectedResponse):
            remote_client.batch_update_points(COLLECTION_NAME, update_operations=batch, wait=True)
        compare_collections(local_client, remote_client, len(points))


def test_update_rejects_empty_operation(local_client, remote_client):
    """Outside a batch, the same empty operations are rejected and nothing is written."""
    points = generate_fixtures(10)
    for client, error in (
        (local_client, ValueError),
        (remote_client, qdrant_client.http.exceptions.UnexpectedResponse),
    ):
        client.upload_points(COLLECTION_NAME, points, wait=True)
        with pytest.raises(error):
            client.set_payload(COLLECTION_NAME, {"a": 1}, points=[])
        with pytest.raises(error):
            client.overwrite_payload(COLLECTION_NAME, {"a": 1}, points=[])
        with pytest.raises(error):
            client.delete_payload(COLLECTION_NAME, ["a"], points=[])
        with pytest.raises(error):
            client.clear_payload(COLLECTION_NAME, points_selector=[])
        with pytest.raises(error):
            client.delete(COLLECTION_NAME, points_selector=models.PointIdsList(points=[]))
        with pytest.raises(error):
            client.upsert(COLLECTION_NAME, points=[])
        with pytest.raises(error):
            client.upsert(COLLECTION_NAME, points=models.Batch(ids=[], vectors={}))
        with pytest.raises(error):
            client.update_vectors(COLLECTION_NAME, points=[])
        with pytest.raises(error):
            client.delete_vectors(COLLECTION_NAME, vectors=["text"], points=[])
        with pytest.raises(error):
            client.delete_vectors(COLLECTION_NAME, vectors=[], points=[0])

    compare_collections(local_client, remote_client, len(points))


def test_upload_nothing(local_client, remote_client):
    """Remote mode sends no request for an empty upload, so it is not an empty upsert."""
    points = generate_fixtures(10)
    for client in (local_client, remote_client):
        client.upload_points(COLLECTION_NAME, points, wait=True)
        client.upload_points(COLLECTION_NAME, [], wait=True)
        client.upload_collection(COLLECTION_NAME, vectors=[], ids=[], wait=True)

    compare_collections(local_client, remote_client, len(points))


@pytest.mark.parametrize("prefer_grpc", [False, True])
def test_upload_collection_rejects_short_ids_and_payload(prefer_grpc):
    """ids or payload ending before vectors with a length used to cut the upload short silently."""
    local_client = init_local()
    remote_client = init_remote(prefer_grpc=prefer_grpc)
    initialize_fixture_collection(local_client)
    initialize_fixture_collection(remote_client)

    points = generate_fixtures(10)
    vectors = [point.vector for point in points]
    numpy_vectors = {name: np.array([vector[name] for vector in vectors]) for name in vectors[0]}
    ids = [point.id for point in points]
    payload = [point.payload for point in points]

    for client in (local_client, remote_client):
        # the vectors fit in one batch, so remote mode raises before it sends anything
        with pytest.raises(ValueError, match="ids iterable is shorter"):
            client.upload_collection(COLLECTION_NAME, vectors, ids=ids[:9], wait=True)
        with pytest.raises(ValueError, match="ids iterable is shorter"):
            client.upload_collection(COLLECTION_NAME, numpy_vectors, ids=iter(ids[:9]), wait=True)
        with pytest.raises(ValueError, match="ids iterable is shorter"):
            client.upload_collection(COLLECTION_NAME, vectors, ids=[], wait=True)
        with pytest.raises(ValueError, match="payload iterable is shorter"):
            client.upload_collection(COLLECTION_NAME, vectors, payload[:9], ids=ids, wait=True)
        with pytest.raises(ValueError, match="payload iterable is shorter"):
            client.upload_collection(COLLECTION_NAME, numpy_vectors, payload=[], wait=True)

    compare_collections(local_client, remote_client, len(points))


@pytest.mark.parametrize("prefer_grpc", [False, True])
def test_upload_collection_generator_of_empty_vectors(prefer_grpc):
    """A generator of vectors has no length, so ids or payload ending first end the upload."""
    local_client = init_local()
    remote_client = init_remote(prefer_grpc=prefer_grpc)
    initialize_fixture_collection(local_client)
    initialize_fixture_collection(remote_client)

    points = generate_fixtures(10)
    ids = [point.id for point in points]
    payload = [point.payload for point in points]

    for client in (local_client, remote_client):
        client.upload_collection(COLLECTION_NAME, itertools.repeat({}, 100), ids=ids, wait=True)
    compare_collections(local_client, remote_client, len(points))

    for client in (local_client, remote_client):
        # ids are generated, as many as there are payloads
        client.upload_collection(COLLECTION_NAME, itertools.repeat({}, 100), payload, wait=True)
        assert client.count(COLLECTION_NAME).count == 2 * len(points)


@pytest.mark.parametrize("prefer_grpc", [False, True])
def test_upload_collection_streams(prefer_grpc):
    """tqdm(generator) has `__len__` but no length, and streams are read only as far as needed."""
    tqdm = pytest.importorskip("tqdm").tqdm
    local_client = init_local()
    remote_client = init_remote(prefer_grpc=prefer_grpc)
    initialize_fixture_collection(local_client)
    initialize_fixture_collection(remote_client)

    points = generate_fixtures(10)
    vectors = [point.vector for point in points]
    ids = [point.id for point in points]
    payload = [point.payload for point in points]

    for client in (local_client, remote_client):
        vectors_stream = tqdm((vector for vector in vectors), disable=True)
        client.upload_collection(COLLECTION_NAME, vectors_stream, payload, ids=ids, wait=True)

        ids_stream = itertools.chain(ids, [UPLOAD_NUM_VECTORS])
        payload_stream = tqdm((item for item in payload), disable=True)
        client.upload_collection(
            COLLECTION_NAME, vectors, payload_stream, ids=ids_stream, wait=True
        )
        assert next(ids_stream) == UPLOAD_NUM_VECTORS

    compare_collections(local_client, remote_client, len(points))
