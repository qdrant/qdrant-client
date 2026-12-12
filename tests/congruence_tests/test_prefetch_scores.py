from uuid import uuid4

import pytest
from grpc import RpcError

from qdrant_client import AsyncQdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse
from tests.congruence_tests.test_common import init_local, init_remote
from tests.utils import read_version

major, minor, patch, dev = read_version()
pytestmark = pytest.mark.skipif(
    not dev and None not in (major, minor, patch) and (major, minor, patch) < (1, 20, 4),
    reason="prefetch scores and shared indexing are not in qdrant 1.20.3",
)


@pytest.fixture(params=["local", "rest", "grpc"])
def collection(request):
    client = (
        init_local()
        if request.param == "local"
        else init_remote(prefer_grpc=request.param == "grpc")
    )
    name = f"prefetch-{uuid4().hex}"
    client.create_collection(
        name, vectors_config=models.VectorParams(size=2, distance=models.Distance.DOT)
    )
    try:
        client.upsert(
            name,
            [
                models.PointStruct(id=1, vector=[2.0, 0.0]),
                models.PointStruct(id=2, vector=[0.0, 3.0]),
            ],
        )
        yield client, name
    finally:
        client.delete_collection(name)
        client.close()


def test_weighted_dbsf_with_nested_scores(collection):
    client, name = collection
    prefetch = [
        models.Prefetch(
            prefetch=models.Prefetch(query=[0.0, 1.0], limit=2),
            query=[1.0, 0.0],
            limit=1,
        ),
        models.Prefetch(query=[0.0, 1.0], limit=1),
    ]
    query = models.DbsfQuery(dbsf=models.Dbsf(weights=[2.0, 0.5]))
    points = client.query_points(
        name, query=query, prefetch=prefetch, with_prefetch_scores=True
    ).points
    assert [(p.id, p.score) for p in points] == [(1, 1.0), (2, 0.25)]
    assert points[0].prefetch == [
        models.PrefetchResult(score=2.0, prefetch=[models.PrefetchResult(score=0.0)]),
        None,
    ]
    assert points[1].prefetch == [None, models.PrefetchResult(score=3.0)]

    for unweighted in [models.DbsfQuery(dbsf=models.Dbsf()), models.FusionQuery(fusion="dbsf")]:
        points = client.query_points(name, query=unweighted, prefetch=prefetch).points
        assert {p.id: p.score for p in points} == {1: 0.5, 2: 0.5}
        assert all(p.prefetch is None for p in points)


def test_weighted_dbsf_overlapping_sources(collection):
    client, name = collection
    prefetch = [models.Prefetch(query=[1.0, 0.0]), models.Prefetch(query=[0.0, 1.0])]
    points = client.query_points(
        name,
        query=models.DbsfQuery(dbsf=models.Dbsf(weights=[0.0, 2.0])),
        prefetch=prefetch,
        with_prefetch_scores=True,
    ).points
    assert [p.id for p in points] == [2, 1]
    assert [p.score for p in points] == pytest.approx([1 + 2**0.5 / 6, 1 - 2**0.5 / 6])
    assert [r.score for r in points[0].prefetch] == [0.0, 3.0]

    for weights in ([], [1.0], [-1.0, 1.0]):
        with pytest.raises((ValueError, UnexpectedResponse, RpcError)):
            client.query_points(
                name, query=models.DbsfQuery(dbsf=models.Dbsf(weights=weights)), prefetch=prefetch
            )


def test_batch_errors_and_unscored_prefetch(collection):
    client, name = collection
    query = models.FusionQuery(fusion="rrf")
    requests = [
        models.QueryRequest(query=99),
        models.QueryRequest(
            prefetch=[
                models.Prefetch(query=[1.0, 0.0], limit=1),
                models.Prefetch(query=models.SampleQuery(sample="random"), limit=2),
            ],
            query=query,
            with_prefetch_scores=True,
        ),
        models.QueryRequest(query=query, prefetch=models.Prefetch(query=99)),
        models.QueryRequest(query=[1.0, 0.0], limit=1),
        models.QueryRequest(query=models.TextQuery(text="query"), using="unindexed"),
        models.QueryRequest(prefetch=models.Prefetch(query=[1.0, 0.0])),
    ]
    results = client.query_batch_points(name, requests, on_error="fail_query")
    assert len(results) == 6
    for idx in [0, 2]:
        assert results[idx].points == []
        assert results[idx].error == models.QueryBatchError(
            code=models.QueryBatchErrorCode.POINT_NOT_FOUND,
            message="No point with id 99 found",
            point_id=99,
        )
    assert results[1].error is None
    assert results[1].points[0].prefetch == [
        models.PrefetchResult(score=2.0),
        models.PrefetchResult(score=None),
    ]
    assert results[1].points[1].prefetch == [None, models.PrefetchResult(score=None)]
    assert results[3].error is None
    assert results[3].points[0].prefetch is None
    for idx in [4, 5]:
        assert results[idx].error.code == models.QueryBatchErrorCode.BAD_REQUEST
        assert results[idx].error.point_id is None

    for mode in (None, "fail_batch"):
        with pytest.raises((ValueError, UnexpectedResponse, RpcError)):
            client.query_batch_points(name, requests, on_error=mode)
    with pytest.raises((ValueError, UnexpectedResponse, RpcError)):
        client.query_batch_points(name, [models.QueryRequest(query=[1.0])], on_error="fail_query")


@pytest.mark.parametrize("prefer_grpc", [False, True])
@pytest.mark.asyncio
async def test_async_query_and_indexing_options(prefer_grpc):
    client = AsyncQdrantClient(host="localhost", prefer_grpc=prefer_grpc)
    name = f"indexing-{uuid4().hex}"
    await client.create_collection(
        name,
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
    try:
        config = (await client.get_collection(name)).config
        assert config.hnsw_config.indexing_algorithm == models.IndexingAlgorithm.HNSW
        assert config.hnsw_config.indexing_effort == models.IndexingEffort.HIGH
        assert config.hnsw_config.ef_construct == 200
        assert config.params.vectors.hnsw_config.indexing_effort == models.IndexingEffort.LOW
        assert isinstance(await client.get_shared_indexing(), models.SharedIndexingStatus)
        await client.upsert(name, [models.PointStruct(id=1, vector=[2.0, 0.0])])
        result = await client.query_points(
            name,
            prefetch=models.Prefetch(query=[1.0, 0.0]),
            query=models.DbsfQuery(dbsf=models.Dbsf(weights=[2.0])),
            with_prefetch_scores=True,
        )
        assert result.points[0].prefetch == [models.PrefetchResult(score=2.0)]
        batch = await client.query_batch_points(
            name, [models.QueryRequest(query=99)], on_error=models.BatchErrorMode.QUERY
        )
        assert batch[0].error.point_id == 99
    finally:
        await client.delete_collection(name)
        await client.close()
