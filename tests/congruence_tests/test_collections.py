from time import sleep
from typing import Callable

import grpc
import pytest

from qdrant_client.http import models
from qdrant_client.http.exceptions import UnexpectedResponse
from tests.congruence_tests.test_common import (
    generate_fixtures,
    init_client,
    init_local,
    init_remote,
)
from tests.utils import read_version


COLLECTION_NAME = "test_collection"


def test_get_collection():
    fixture_points = generate_fixtures()

    remote_client = init_remote()

    remote_collections = remote_client.get_collections()

    for collection in remote_collections.collections:
        remote_client.delete_collection(collection.name)

    local_client = init_local()
    init_client(local_client, fixture_points)

    init_client(remote_client, fixture_points)

    local_collections = local_client.get_collections()

    remote_collections = remote_client.get_collections()

    assert len(local_collections.collections) == len(remote_collections.collections)

    local_collection = local_collections.collections[0].name
    remote_collection = remote_collections.collections[0].name

    assert local_collection == remote_collection

    local_collection_info = local_client.get_collection(local_collection)

    remote_collection_info = remote_client.get_collection(remote_collection)

    assert local_collection_info.points_count == remote_collection_info.points_count

    assert (
        local_collection_info.config.params.vectors == remote_collection_info.config.params.vectors
    )


def test_recreate_collection():
    # this method has been marked as deprecated and should be removed in qdrant-client v1.12
    local_client = init_local()
    http_client = init_remote()
    grpc_client = init_remote(prefer_grpc=True)

    vector_params = models.VectorParams(size=20, distance=models.Distance.COSINE)

    local_client.recreate_collection(COLLECTION_NAME, vectors_config=vector_params)
    http_client.recreate_collection(COLLECTION_NAME, vectors_config=vector_params)

    assert local_client.collection_exists(COLLECTION_NAME)
    assert http_client.collection_exists(COLLECTION_NAME)

    http_client.delete_collection(COLLECTION_NAME)
    grpc_client.recreate_collection(COLLECTION_NAME, vectors_config=vector_params)
    assert grpc_client.collection_exists(COLLECTION_NAME)


def test_collection_exists():
    remote_client = init_remote()
    local_client = init_local()

    assert not remote_client.collection_exists(COLLECTION_NAME + "_not_exists")
    assert not local_client.collection_exists(COLLECTION_NAME + "_not_exists")

    vector_params = models.VectorParams(size=2, distance=models.Distance.COSINE)

    try:
        remote_client.delete_collection(COLLECTION_NAME)
    except UnexpectedResponse:
        pass  # collection does not exist

    remote_client.create_collection(COLLECTION_NAME, vectors_config=vector_params)

    try:
        local_client.delete_collection(COLLECTION_NAME)
    except ValueError:
        pass  # collection does not exist

    local_client.create_collection(COLLECTION_NAME, vectors_config=vector_params)

    assert remote_client.collection_exists(COLLECTION_NAME)
    assert local_client.collection_exists(COLLECTION_NAME)

    with pytest.raises(ValueError, match="Collection name must not be empty"):
        local_client.collection_exists("")

    with pytest.raises(ValueError, match="Collection name must not be empty"):
        remote_client.collection_exists("")


def test_config_variations():
    def check_variation(vectors_config, sparse_vectors_config):
        if remote_client.collection_exists(COLLECTION_NAME):
            remote_client.delete_collection(COLLECTION_NAME)
        if local_client.collection_exists(COLLECTION_NAME):
            local_client.delete_collection(COLLECTION_NAME)

        remote_client.create_collection(
            COLLECTION_NAME,
            vectors_config=vectors_config,
            sparse_vectors_config=sparse_vectors_config,
        )
        local_client.create_collection(
            COLLECTION_NAME,
            vectors_config=vectors_config,
            sparse_vectors_config=sparse_vectors_config,
        )

        remote_client_config_params = remote_client.get_collection(COLLECTION_NAME).config.params
        local_client_config_params = local_client.get_collection(COLLECTION_NAME).config.params

        assert remote_client_config_params.vectors == local_client_config_params.vectors
        assert (
            remote_client_config_params.sparse_vectors == local_client_config_params.sparse_vectors
        )

        remote_grpc_client.delete_collection(COLLECTION_NAME)
        remote_grpc_client.create_collection(
            COLLECTION_NAME,
            vectors_config=vectors_config,
            sparse_vectors_config=sparse_vectors_config,
        )

        assert remote_client_config_params.vectors == local_client_config_params.vectors
        assert (
            remote_client_config_params.sparse_vectors == local_client_config_params.sparse_vectors
        )

    remote_client = init_remote()
    remote_grpc_client = init_remote(prefer_grpc=True)
    local_client = init_local()

    vectors_config = models.VectorParams(size=2, distance=models.Distance.COSINE)

    sparse_vectors_config = {"sparse": models.SparseVectorParams()}

    check_variation(vectors_config, sparse_vectors_config)
    check_variation(vectors_config, None)
    check_variation(None, sparse_vectors_config)
    check_variation({"text": vectors_config}, sparse_vectors_config)
    check_variation({"text": vectors_config}, None)
    check_variation(None, None)


def test_create_collection_empty_sparse_vector_name():
    collection_name = "test_empty_sparse_vector_name"
    error_message = "Sparse vector name cannot be empty"

    local_client = init_local()
    http_client = init_remote()
    grpc_client = init_remote(prefer_grpc=True)

    if http_client.collection_exists(collection_name):
        http_client.delete_collection(collection_name)

    dense_params = models.VectorParams(size=2, distance=models.Distance.COSINE)
    configs = [
        (None, {"": models.SparseVectorParams()}),
        (None, {"sparse": models.SparseVectorParams(), "": models.SparseVectorParams()}),
        (dense_params, {"": models.SparseVectorParams()}),
        ({"text": dense_params}, {"": models.SparseVectorParams()}),
    ]

    for vectors_config, sparse_vectors_config in configs:
        with pytest.raises(ValueError, match=error_message):
            local_client.create_collection(
                collection_name,
                vectors_config=vectors_config,
                sparse_vectors_config=sparse_vectors_config,
            )
        assert not local_client.collection_exists(collection_name)

        with pytest.raises(UnexpectedResponse, match=error_message):
            http_client.create_collection(
                collection_name,
                vectors_config=vectors_config,
                sparse_vectors_config=sparse_vectors_config,
            )

        with pytest.raises(grpc.RpcError, match=error_message):
            grpc_client.create_collection(
                collection_name,
                vectors_config=vectors_config,
                sparse_vectors_config=sparse_vectors_config,
            )
        assert not http_client.collection_exists(collection_name)


def test_create_collection_invalid_vectors():
    collection_name = "test_invalid_vectors"

    local_client = init_local()
    http_client = init_remote()
    grpc_client = init_remote(prefer_grpc=True)

    if http_client.collection_exists(collection_name):
        http_client.delete_collection(collection_name)

    def dense(size: int = 2) -> models.VectorParams:
        return models.VectorParams(size=size, distance=models.Distance.COSINE)

    sparse = models.SparseVectorParams()
    configs = [
        ({"..": dense()}, None),
        ({"a/b": dense()}, None),
        ({"é" * 101: dense()}, None),  # 101 chars, but 202 bytes
        (None, {"a/b": sparse}),
        (dense(0), None),
        ({"text": dense(65537)}, None),
        ({"shared": dense()}, {"shared": sparse}),
    ]
    for vectors_config, sparse_vectors_config in configs:
        for client in (local_client, http_client, grpc_client):
            with pytest.raises((ValueError, UnexpectedResponse, grpc.RpcError)):
                client.create_collection(
                    collection_name,
                    vectors_config=vectors_config,
                    sparse_vectors_config=sparse_vectors_config,
                )
        assert not local_client.collection_exists(collection_name)
        assert not http_client.collection_exists(collection_name)

    # servers before qdrant#11290 accept `.`, so it is only checked against local mode
    for vectors_config, sparse_vectors_config in (({".": dense()}, None), (None, {".": sparse})):
        with pytest.raises(ValueError):
            local_client.create_collection(
                collection_name,
                vectors_config=vectors_config,
                sparse_vectors_config=sparse_vectors_config,
            )

    # names and sizes at the bounds are fine
    for vectors_config in ({"v" * 200: dense(65536)}, {"...": dense(1), ".hidden": dense()}):
        for client in (local_client, http_client):
            client.create_collection(collection_name, vectors_config=vectors_config)
            client.delete_collection(collection_name)


def test_create_vector_name_invalid():
    collection_name = "test_invalid_vector_name"

    local_client = init_local()
    http_client = init_remote()
    grpc_client = init_remote(prefer_grpc=True)

    for client in (local_client, http_client):
        if client.collection_exists(collection_name):
            client.delete_collection(collection_name)
        client.create_collection(collection_name, vectors_config={})

    def dense(size: int = 2) -> models.DenseVectorNameConfig:
        return models.DenseVectorNameConfig(
            dense=models.DenseVectorConfig(size=size, distance=models.Distance.COSINE)
        )

    sparse = models.SparseVectorNameConfig(sparse=models.SparseVectorConfig())
    requests = [("a/b", dense()), ("a/b", sparse), ("zero", dense(0)), ("", sparse)]
    for vector_name, config in requests:
        for client in (local_client, http_client, grpc_client):
            with pytest.raises((ValueError, UnexpectedResponse, grpc.RpcError)):
                client.create_vector_name(collection_name, vector_name, config)

    # servers before qdrant#11290 accept `.`, and reject `..` but keep it in the collection
    # config, which breaks snapshots of the whole storage, so these only go to local mode
    for vector_name in (".", ".."):
        with pytest.raises(ValueError):
            local_client.create_vector_name(collection_name, vector_name, dense())

    http_client.delete_collection(collection_name)


def test_update_collection_rejected_without_changes():
    collection_name = "test_rejected_update"

    local_client = init_local()
    http_client = init_remote()
    grpc_client = init_remote(prefer_grpc=True)

    for client in (local_client, http_client):
        if client.collection_exists(collection_name):
            client.delete_collection(collection_name)
        client.create_collection(
            collection_name,
            vectors_config={"dense": models.VectorParams(size=2, distance=models.Distance.DOT)},
            sparse_vectors_config={"sparse": models.SparseVectorParams()},
        )

    idf = models.SparseVectorParams(modifier=models.Modifier.IDF)
    updates = [
        dict(vectors_config={"missing": models.VectorParamsDiff(on_disk=True)}),
        # a diff naming a missing vector rejects the diffs before it too
        dict(sparse_vectors_config={"sparse": idf, "missing": models.SparseVectorParams()}),
    ]
    for update in updates:
        for client in (local_client, http_client, grpc_client):
            with pytest.raises((ValueError, UnexpectedResponse, grpc.RpcError)):
                client.update_collection(collection_name, **update)

        for client in (local_client, http_client):
            config = client.get_collection(collection_name).config
            assert config.params.sparse_vectors["sparse"].modifier is None
            assert config.metadata is None


@pytest.mark.parametrize("prefer_grpc", [False, True])
def test_update_collection_metadata_null_removes_key(prefer_grpc):
    local_client = init_local()
    remote_client = init_remote(prefer_grpc=prefer_grpc)
    vector_params = models.VectorParams(size=2, distance=models.Distance.COSINE)

    # top-level nulls remove keys, nested nulls are stored as is;
    # since qdrant 1.20.3 this applies to a collection without metadata too
    new_metadata = {"a": None, "missing": None, "b": {"c": None}}
    initial_metadatas = [{"a": 1, "keep": 1, "kept": None}]
    major, minor, patch, dev = read_version()
    if dev or None in (major, minor, patch) or (major, minor, patch) >= (1, 20, 3):
        initial_metadatas.append(None)
    for initial_metadata in initial_metadatas:
        for client in (local_client, remote_client):
            if client.collection_exists(COLLECTION_NAME):
                client.delete_collection(COLLECTION_NAME)
            client.create_collection(
                COLLECTION_NAME, vectors_config=vector_params, metadata=initial_metadata
            )
            client.update_collection(COLLECTION_NAME, metadata=new_metadata)

        assert (
            local_client.get_collection(COLLECTION_NAME).config.metadata
            == remote_client.get_collection(COLLECTION_NAME).config.metadata
        )


@pytest.mark.parametrize("prefer_grpc", [False, True])
def test_create_collection_indexing_options(prefer_grpc):
    major, minor, patch, dev = read_version()
    if not dev and None not in (major, minor, patch) and (major, minor, patch) < (1, 20, 5):
        pytest.skip("Indexing algorithm and effort are not in qdrant 1.20.4")

    # local mode doesn't build indexes and reports a fixed hnsw config
    remote_client = init_remote(prefer_grpc=prefer_grpc)
    if remote_client.collection_exists(COLLECTION_NAME):
        remote_client.delete_collection(COLLECTION_NAME)
    remote_client.create_collection(
        COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=2,
            distance=models.Distance.DOT,
            hnsw_config=models.HnswConfigDiff(indexing_effort=models.IndexingEffort.LOW),
        ),
        hnsw_config=models.HnswConfigDiff(
            indexing_algorithm=models.IndexingAlgorithm.HNSW,
            indexing_effort=models.IndexingEffort.HIGH,
        ),
    )

    config = remote_client.get_collection(COLLECTION_NAME).config
    assert config.hnsw_config.indexing_algorithm == models.IndexingAlgorithm.HNSW
    assert config.hnsw_config.indexing_effort == models.IndexingEffort.HIGH
    assert config.params.vectors.hnsw_config.indexing_effort == models.IndexingEffort.LOW


def wait_for(condition: Callable, *args, **kwargs):
    for i in range(0, 10):
        try:
            condition(*args, **kwargs)
        except AssertionError:
            sleep(0.5)
            continue
        break
