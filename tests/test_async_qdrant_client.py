import asyncio
import random
import time
import warnings

import grpc.aio._call
import numpy as np
import pytest

import qdrant_client.http.exceptions
from qdrant_client import models
from qdrant_client.async_qdrant_client import AsyncQdrantClient
from tests.utils import read_version

NUM_VECTORS = 100
NUM_QUERIES = 100
DIM = 32
COLLECTION_NAME = "async_test_collection"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"host": "localhost", "prefix": "//api"},
        {"host": "localhost", "prefix": "///api/v1"},
        {"url": "http://localhost:6333//api"},
    ],
)
def test_async_client_init_double_slash_prefix(kwargs):
    # A prefix starting with "//" is a path, not a host: the client must keep
    # talking to the configured host instead of e.g. http://api.
    client = AsyncQdrantClient(check_compatibility=False, **kwargs)
    expected_prefix = "/api/v1" if "v1" in str(kwargs) else "/api"
    assert client._client._prefix == expected_prefix
    assert client._client.rest_uri == f"http://localhost:6333{expected_prefix}"


@pytest.mark.parametrize("prefix", ["//\t/other.example", "/\t/api", "/api\n", "/api\x7f"])
def test_async_client_init_control_character_prefix(prefix):
    with pytest.raises(ValueError, match="control characters"):
        AsyncQdrantClient(host="localhost", prefix=prefix, check_compatibility=False)


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:6333/api\tfoo",
        "http://localhost:6333//\t/other.example",
        "http://localhost:6333/api\n",
        "http://localhost:6333/api\x7f",
        "localhost:6333/api\tfoo",
        # A "://" in the path is not a scheme delimiter, so the tab after it
        # is still a raw control character in the path.
        "localhost:6333/a/http://b\tc",
    ],
)
def test_async_client_init_control_character_url_path(url):
    # parse_url percent-encodes control characters in the path ("/api\tfoo"
    # -> "/api%09foo"), so the raw url path is checked before parsing, same
    # as a prefix passed directly.
    with pytest.raises(ValueError, match="control characters"):
        AsyncQdrantClient(url=url, check_compatibility=False)


def test_async_client_init_percent_encoded_url_path():
    # Only raw control characters are rejected; an encoded path is fine.
    client = AsyncQdrantClient(url="http://localhost:6333/api%09foo", check_compatibility=False)
    assert client._client._prefix == "/api%09foo"
    assert client._client.rest_uri == "http://localhost:6333/api%09foo"


@pytest.mark.asyncio
@pytest.mark.parametrize("prefer_grpc", [True, False])
async def test_async_qdrant_client(prefer_grpc):
    client = AsyncQdrantClient(prefer_grpc=prefer_grpc, timeout=60)
    collection_params = dict(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(size=10, distance=models.Distance.EUCLID),
    )
    try:
        await client.create_collection(**collection_params)
    except (
        qdrant_client.http.exceptions.UnexpectedResponse,
        grpc.aio._call.AioRpcError,
    ):
        await client.delete_collection(COLLECTION_NAME)
        await client.create_collection(**collection_params)

    await client.get_collection(COLLECTION_NAME)
    await client.get_collections()

    await client.collection_exists(COLLECTION_NAME)

    await client.update_collection(
        COLLECTION_NAME, hnsw_config=models.HnswConfigDiff(m=32, ef_construct=120)
    )

    alias_name = COLLECTION_NAME + "_alias"
    await client.update_collection_aliases(
        change_aliases_operations=[
            models.CreateAliasOperation(
                create_alias=models.CreateAlias(
                    collection_name=COLLECTION_NAME, alias_name=alias_name
                )
            )
        ]
    )
    await client.get_aliases()
    await client.get_collection_aliases(COLLECTION_NAME)
    await client.update_collection_aliases(
        change_aliases_operations=[
            models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=alias_name))
        ]
    )
    assert (await client.get_aliases()).aliases == []

    await client.upsert(
        collection_name=COLLECTION_NAME,
        points=[
            models.PointStruct(
                id=i,
                vector=np.random.rand(10).tolist(),
                payload={"random_dig": random.randint(1, 100)},
            )
            for i in range(100)
        ],
    )
    assert (await client.count(COLLECTION_NAME)).count == 100

    assert len((await client.scroll(COLLECTION_NAME, limit=2))[0]) == 2

    assert (
        len(
            (
                await client.query_points(
                    COLLECTION_NAME,
                    query=np.random.rand(10).tolist(),  # type: ignore
                    limit=10,
                )
            ).points
        )
        == 10
    )

    assert (
        len(
            await client.query_batch_points(
                COLLECTION_NAME,
                requests=[
                    models.QueryRequest(query=np.random.rand(10).tolist(), limit=10)
                    for _ in range(3)
                ],
            )
        )
        == 3
    )

    assert (
        len(
            (
                await client.query_points_groups(
                    COLLECTION_NAME,
                    query=np.random.rand(10).tolist(),  # type: ignore
                    limit=4,
                    group_by="random_dig",
                )
            ).groups
        )
        == 4
    )

    assert (
        len(
            (
                await client.query_points(
                    COLLECTION_NAME,
                    query=models.RecommendQuery(recommend=models.RecommendInput(positive=[0])),
                    limit=5,
                )
            ).points
        )
        == 5
    )
    assert (
        len(
            (
                await client.query_points_groups(
                    COLLECTION_NAME,
                    query=models.RecommendQuery(recommend=models.RecommendInput(positive=[1])),
                    group_by="random_dig",
                    limit=6,
                )
            ).groups
        )
        == 6
    )
    assert (
        len(
            (
                await client.query_batch_points(
                    COLLECTION_NAME,
                    requests=[
                        models.QueryRequest(
                            query=models.RecommendQuery(
                                recommend=models.RecommendInput(positive=[2])
                            ),
                            limit=7,
                        )
                    ],
                )
            )[0].points
        )
        == 7
    )

    assert len(await client.retrieve(COLLECTION_NAME, ids=[3, 5])) == 2

    await client.create_payload_index(
        COLLECTION_NAME,
        field_name="random_dig",
        field_schema=models.PayloadSchemaType.INTEGER,
    )
    assert "random_dig" in (await client.get_collection(COLLECTION_NAME)).payload_schema

    await client.delete_payload_index(COLLECTION_NAME, field_name="random_dig")
    assert "random_dig" not in (await client.get_collection(COLLECTION_NAME)).payload_schema

    # Clean up any stale snapshots left by previous failed runs
    for snap in await client.list_snapshots(COLLECTION_NAME):
        await client.delete_snapshot(COLLECTION_NAME, snapshot_name=snap.name, wait=True)
    for snap in await client.list_full_snapshots():
        await client.delete_full_snapshot(snapshot_name=snap.name, wait=True)
    for snap in await client.list_shard_snapshots(COLLECTION_NAME, shard_id=0):
        await client.delete_shard_snapshot(COLLECTION_NAME, snapshot_name=snap.name, shard_id=0)
    time.sleep(0.5)  # https://github.com/qdrant/qdrant-client/issues/254

    assert isinstance(await client.create_snapshot(COLLECTION_NAME), models.SnapshotDescription)
    snapshots = await client.list_snapshots(COLLECTION_NAME)
    assert len(snapshots) == 1

    await client.delete_snapshot(COLLECTION_NAME, snapshot_name=snapshots[0].name, wait=True)

    assert len(await client.list_snapshots(COLLECTION_NAME)) == 0

    assert isinstance(await client.create_full_snapshot(), models.SnapshotDescription)
    snapshots = await client.list_full_snapshots()
    assert len(snapshots) == 1

    await client.delete_full_snapshot(snapshot_name=snapshots[0].name, wait=True)

    assert len(await client.list_full_snapshots()) == 0

    assert isinstance(
        await client.create_shard_snapshot(COLLECTION_NAME, shard_id=0),
        models.SnapshotDescription,
    )
    snapshots = await client.list_shard_snapshots(COLLECTION_NAME, shard_id=0)
    assert len(snapshots) == 1

    await client.delete_shard_snapshot(
        COLLECTION_NAME, snapshot_name=snapshots[0].name, shard_id=0
    )
    time.sleep(
        0.5
    )  # wait param is not propagated https://github.com/qdrant/qdrant-client/issues/254
    assert len(await client.list_shard_snapshots(COLLECTION_NAME, shard_id=0)) == 0

    await client.delete_vectors(COLLECTION_NAME, vectors=[""], points=[0])
    assert (await client.retrieve(COLLECTION_NAME, ids=[0]))[0].vector is None

    await client.update_vectors(
        COLLECTION_NAME,
        points=[models.PointVectors(id=0, vector=[1.0] * 10)],
    )
    assert (await client.retrieve(COLLECTION_NAME, ids=[0], with_vectors=True))[0].vector == [
        1.0
    ] * 10

    await client.delete(COLLECTION_NAME, points_selector=[0])
    assert (await client.count(COLLECTION_NAME)).count == 99

    await client.batch_update_points(
        COLLECTION_NAME,
        update_operations=[
            models.UpsertOperation(
                upsert=models.PointsList(points=[models.PointStruct(id=0, vector=[1.0] * 10)])
            )
        ],
    )
    assert (await client.count(COLLECTION_NAME)).count == 100

    await client.set_payload(COLLECTION_NAME, payload={"added_payload": "zero"}, points=[0])
    assert (await client.retrieve(COLLECTION_NAME, ids=[0], with_payload=["added_payload"]))[
        0
    ].payload == {"added_payload": "zero"}
    await client.overwrite_payload(
        COLLECTION_NAME, payload={"overwritten": True, "rand_digit": 2023}, points=[1]
    )
    assert (await client.retrieve(COLLECTION_NAME, ids=[1]))[0].payload == {
        "overwritten": True,
        "rand_digit": 2023,
    }

    await client.delete_payload(COLLECTION_NAME, keys=["added_payload"], points=[0])
    assert (await client.retrieve(COLLECTION_NAME, ids=[0], with_payload=["added_payload"]))[
        0
    ].payload == {}
    await client.clear_payload(COLLECTION_NAME, points_selector=[1])
    assert (await client.retrieve(COLLECTION_NAME, ids=[1]))[0].payload == {}

    # region teardown
    await client.delete_collection(COLLECTION_NAME)
    collections = await client.get_collections()

    assert all(collection.name != COLLECTION_NAME for collection in collections.collections)
    await client.close()
    # endregion


@pytest.mark.asyncio
async def test_async_qdrant_client_local():
    major, minor, patch, dev = read_version()
    client = AsyncQdrantClient(":memory:")

    collection_params = dict(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(size=10, distance=models.Distance.EUCLID),
    )
    if await client.collection_exists(COLLECTION_NAME):
        await client.delete_collection(COLLECTION_NAME)
    await client.create_collection(**collection_params)

    await client.get_collection(COLLECTION_NAME)
    await client.get_collections()
    if dev or None in (major, minor, patch) or (major, minor, patch) >= (1, 8, 0):
        await client.collection_exists(COLLECTION_NAME)
    await client.update_collection(
        COLLECTION_NAME, hnsw_config=models.HnswConfigDiff(m=32, ef_construct=120)
    )

    alias_name = COLLECTION_NAME + "_alias"
    await client.update_collection_aliases(
        change_aliases_operations=[
            models.CreateAliasOperation(
                create_alias=models.CreateAlias(
                    collection_name=COLLECTION_NAME, alias_name=alias_name
                )
            )
        ]
    )
    await client.get_aliases()
    await client.get_collection_aliases(COLLECTION_NAME)
    await client.update_collection_aliases(
        change_aliases_operations=[
            models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=alias_name))
        ]
    )
    assert await client.get_aliases()

    await client.upsert(
        collection_name=COLLECTION_NAME,
        points=[
            models.PointStruct(
                id=i,
                vector=np.random.rand(10).tolist(),
                payload={"random_dig": random.randint(1, 100)},
            )
            for i in range(100)
        ],
    )
    assert (await client.count(COLLECTION_NAME)).count == 100

    assert len((await client.scroll(COLLECTION_NAME, limit=2))[0]) == 2

    assert (
        len(
            (
                await client.query_points(
                    COLLECTION_NAME,
                    query=np.random.rand(10).tolist(),  # type: ignore
                    limit=10,
                )
            ).points
        )
        == 10
    )

    assert (
        len(
            await client.query_batch_points(
                COLLECTION_NAME,
                requests=[
                    models.QueryRequest(query=np.random.rand(10).tolist(), limit=10)
                    for _ in range(3)
                ],
            )
        )
        == 3
    )

    assert (
        len(
            (
                await client.query_points_groups(
                    COLLECTION_NAME,
                    query=np.random.rand(10).tolist(),  # type: ignore
                    limit=4,
                    group_by="random_dig",
                )
            ).groups
        )
        == 4
    )

    assert (
        len(
            (
                await client.query_points(
                    COLLECTION_NAME,
                    query=models.RecommendQuery(recommend=models.RecommendInput(positive=[0])),
                    limit=5,
                )
            ).points
        )
        == 5
    )
    assert (
        len(
            (
                await client.query_points_groups(
                    COLLECTION_NAME,
                    query=models.RecommendQuery(recommend=models.RecommendInput(positive=[1])),
                    group_by="random_dig",
                    limit=6,
                )
            ).groups
        )
        == 6
    )
    assert (
        len(
            (
                await client.query_batch_points(
                    COLLECTION_NAME,
                    requests=[
                        models.QueryRequest(
                            query=models.RecommendQuery(
                                recommend=models.RecommendInput(positive=[2])
                            ),
                            limit=7,
                        )
                    ],
                )
            )[0].points
        )
        == 7
    )

    assert len(await client.retrieve(COLLECTION_NAME, ids=[3, 5])) == 2

    await client.create_payload_index(
        COLLECTION_NAME,
        field_name="random_dig",
        field_schema=models.PayloadSchemaType.INTEGER,
    )

    await client.delete_payload_index(COLLECTION_NAME, field_name="random_dig")

    assert len(await client.list_snapshots(COLLECTION_NAME)) == 0
    assert len(await client.list_full_snapshots()) == 0

    snapshots = await client.list_shard_snapshots(COLLECTION_NAME, shard_id=0)
    assert len(snapshots) == 0

    assert (await client.retrieve(COLLECTION_NAME, ids=[0]))[0].vector is None

    await client.update_vectors(
        COLLECTION_NAME,
        points=[models.PointVectors(id=0, vector=[1.0] * 10)],
    )
    assert (await client.retrieve(COLLECTION_NAME, ids=[0], with_vectors=True))[0].vector == [
        1.0
    ] * 10

    await client.delete(COLLECTION_NAME, points_selector=[0])
    assert (await client.count(COLLECTION_NAME)).count == 99

    await client.batch_update_points(
        COLLECTION_NAME,
        update_operations=[
            models.UpsertOperation(
                upsert=models.PointsList(points=[models.PointStruct(id=0, vector=[1.0] * 10)])
            )
        ],
    )
    assert (await client.count(COLLECTION_NAME)).count == 100

    await client.set_payload(COLLECTION_NAME, payload={"added_payload": "zero"}, points=[0])
    assert (await client.retrieve(COLLECTION_NAME, ids=[0], with_payload=["added_payload"]))[
        0
    ].payload == {"added_payload": "zero"}
    await client.overwrite_payload(
        COLLECTION_NAME, payload={"overwritten": True, "rand_digit": 2023}, points=[1]
    )
    assert (await client.retrieve(COLLECTION_NAME, ids=[1]))[0].payload == {
        "overwritten": True,
        "rand_digit": 2023,
    }

    await client.delete_payload(COLLECTION_NAME, keys=["added_payload"], points=[0])
    assert (await client.retrieve(COLLECTION_NAME, ids=[0], with_payload=["added_payload"]))[
        0
    ].payload == {}
    await client.clear_payload(COLLECTION_NAME, points_selector=[1])
    assert (await client.retrieve(COLLECTION_NAME, ids=[1]))[0].payload == {}

    # region teardown
    if await client.collection_exists(COLLECTION_NAME):
        await client.delete_collection(COLLECTION_NAME)
    collections = await client.get_collections()

    assert all(collection.name != COLLECTION_NAME for collection in collections.collections)
    await client.close()
    # endregion


@pytest.mark.asyncio
async def test_async_auth():
    """Test that the auth token provider is called and the token in all modes."""
    token = ""
    call_num = 0

    async def async_auth_token_provider():
        nonlocal token
        nonlocal call_num
        await asyncio.sleep(0.3)
        token = f"token_{call_num}"
        call_num += 1
        return token

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        client = AsyncQdrantClient(timeout=3, auth_token_provider=async_auth_token_provider)
        await asyncio.sleep(0.5)  # the version check is sent from a thread
    # the check can't await the provider's token, it's sent without it
    assert not any("Failed to obtain server version" in str(w.message) for w in caught)

    await client.get_collections()
    assert token == "token_0"

    await client.get_collections()
    assert token == "token_1"

    token = ""
    call_num = 0

    client = AsyncQdrantClient(
        prefer_grpc=True, timeout=3, auth_token_provider=async_auth_token_provider
    )
    await client.get_collections()
    assert token == "token_0"

    await client.get_collections()
    assert token == "token_1"

    await client.get_collections()
    assert token == "token_2"

    sync_token = ""
    call_num = 0

    def auth_token_provider():
        nonlocal sync_token
        nonlocal call_num

        sync_token = f"token_{call_num}"
        call_num += 1
        return sync_token

    # Additional sync request is sent during client init to check compatibility
    client = AsyncQdrantClient(
        timeout=3, check_compatibility=False, auth_token_provider=auth_token_provider
    )
    await client.get_collections()
    assert sync_token == "token_0"

    await client.get_collections()
    assert sync_token == "token_1"

    sync_token = ""
    call_num = 0

    # Additional sync request is sent during client init to check compatibility
    client = AsyncQdrantClient(timeout=3, auth_token_provider=auth_token_provider)
    time.sleep(0.5)  # sync request is sent in a thread, need some time to send the request
    await client.get_collections()

    assert sync_token == "token_1"

    await client.get_collections()
    assert sync_token == "token_2"

    sync_token = ""
    call_num = 0

    client = AsyncQdrantClient(
        prefer_grpc=True,
        timeout=3,
        check_compatibility=False,
        auth_token_provider=auth_token_provider,
    )
    await client.get_collections()
    assert sync_token == "token_0"

    await client.get_collections()
    assert sync_token == "token_1"

    await client.get_collections()
    assert sync_token == "token_2"


@pytest.mark.asyncio
@pytest.mark.parametrize("prefer_grpc", [False, True])
async def test_auth_token_provider_upload(prefer_grpc):
    """Check that upload_points authenticates with the token provider."""
    call_num = 0

    def auth_token_provider():
        nonlocal call_num
        call_num += 1
        return f"token_{call_num}"

    client = AsyncQdrantClient(
        prefer_grpc=prefer_grpc,
        timeout=3,
        check_compatibility=False,
        auth_token_provider=auth_token_provider,
    )
    if await client.collection_exists(COLLECTION_NAME):
        await client.delete_collection(COLLECTION_NAME)
    await client.create_collection(
        COLLECTION_NAME,
        vectors_config=models.VectorParams(size=DIM, distance=models.Distance.DOT),
    )

    calls_before = call_num
    client.upload_points(
        COLLECTION_NAME,
        points=[
            models.PointStruct(id=idx, vector=np.random.rand(DIM).tolist()) for idx in range(10)
        ],
        wait=True,
    )
    assert call_num > calls_before

    await client.delete_collection(COLLECTION_NAME)


@pytest.mark.asyncio
@pytest.mark.parametrize("prefer_grpc", [False, True])
async def test_async_auth_token_provider_upload(prefer_grpc):
    """Check that uploads reject an async token provider before sending any batch."""
    call_num = 0

    async def auth_token_provider():
        nonlocal call_num
        call_num += 1
        return f"token_{call_num}"

    client = AsyncQdrantClient(
        prefer_grpc=prefer_grpc,
        timeout=3,
        check_compatibility=False,
        auth_token_provider=auth_token_provider,
    )
    with pytest.raises(ValueError, match="require a synchronous auth_token_provider"):
        client.upload_points(
            COLLECTION_NAME, points=[models.PointStruct(id=0, vector=np.random.rand(DIM).tolist())]
        )
    with pytest.raises(ValueError, match="require a synchronous auth_token_provider"):
        client.upload_collection(COLLECTION_NAME, vectors=np.random.rand(2, DIM), ids=[0, 1])
    assert call_num == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("prefer_grpc", [False, True])
async def test_custom_sharding(prefer_grpc):
    client = AsyncQdrantClient(prefer_grpc=prefer_grpc)
    if (await client.cluster_status()).status == "disabled":
        pytest.skip("Requires distributed mode")

    if await client.collection_exists(COLLECTION_NAME):
        await client.delete_collection(collection_name=COLLECTION_NAME)
    await client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(size=DIM, distance=models.Distance.DOT),
        sharding_method=models.ShardingMethod.CUSTOM,
    )

    await client.create_shard_key(collection_name=COLLECTION_NAME, shard_key="cats")
    await client.create_shard_key(collection_name=COLLECTION_NAME, shard_key="dogs")

    collection_info = await client.get_collection(COLLECTION_NAME)

    assert collection_info.config.params.shard_number == 1
    assert collection_info.config.params.sharding_method == models.ShardingMethod.CUSTOM
