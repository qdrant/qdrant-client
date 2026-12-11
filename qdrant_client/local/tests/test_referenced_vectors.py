import copy

import pytest


from qdrant_client.local.async_qdrant_local import AsyncQdrantLocal
from qdrant_client.local.qdrant_local import QdrantLocal
from qdrant_client import models


@pytest.fixture(scope="module", autouse=True)
def client():
    """
    Sets up multiple collections with a bunch of points
    """
    client = QdrantLocal(":memory:")
    client.create_collection(
        "collection_default",
        vectors_config=models.VectorParams(
            size=4,
            distance=models.Distance.DOT,
        ),
    )

    client.create_collection(
        "collection_multiple_vectors",
        vectors_config={
            "": models.VectorParams(
                size=4,
                distance=models.Distance.DOT,
            ),
            "byte": models.VectorParams(
                size=4, distance=models.Distance.DOT, datatype=models.Datatype.UINT8
            ),
            "colbert": models.VectorParams(
                size=4,
                distance=models.Distance.DOT,
                multivector_config=models.MultiVectorConfig(
                    comparator=models.MultiVectorComparator.MAX_SIM
                ),
            ),
        },
        sparse_vectors_config={"sparse": models.SparseVectorParams()},
    )

    client.upsert(
        "collection_default",
        [
            models.PointStruct(id=1, vector=[0.25, 0.0, 0.0, 0.0]),
        ],
    )

    client.upsert(
        "collection_multiple_vectors",
        [
            models.PointStruct(
                id=1,
                vector={
                    "": [0.0, 0.25, 0.0, 0.0],
                    "byte": [0, 25, 0, 0],
                    "colbert": [[0.0, 0.25, 0.0, 0.0], [0.0, 0.25, 0.0, 0.0]],
                    "sparse": models.SparseVector(indices=[1], values=[0.25]),
                },
            ),
        ],
    )

    return client


@pytest.mark.parametrize(
    "query",
    [
        models.NearestQuery(nearest=1),
        models.RecommendQuery(recommend=models.RecommendInput(positive=[1], negative=[1])),
        models.DiscoverQuery(
            discover=models.DiscoverInput(
                target=1, context=[models.ContextPair(**{"positive": 1, "negative": 1})]
            )
        ),
        models.ContextQuery(context=[models.ContextPair(**{"positive": 1, "negative": 1})]),
        models.OrderByQuery(order_by=models.OrderBy(key="price", direction=models.Direction.ASC)),
        models.FusionQuery(fusion=models.Fusion.RRF),
    ],
)
@pytest.mark.parametrize(
    "using, lookup_from, expected, mentioned",
    [
        (None, None, [0.25, 0.0, 0.0, 0.0], True),
        ("", None, [0.25, 0.0, 0.0, 0.0], True),
        (
            "byte",
            models.LookupLocation(collection="collection_multiple_vectors"),
            [0, 25, 0, 0],
            False,
        ),
        (
            "",
            models.LookupLocation(collection="collection_multiple_vectors", vector="colbert"),
            [[0.0, 0.25, 0.0, 0.0], [0.0, 0.25, 0.0, 0.0]],
            False,
        ),
        (
            None,
            models.LookupLocation(collection="collection_multiple_vectors", vector="sparse"),
            models.SparseVector(indices=[1], values=[0.25]),
            False,
        ),
    ],
)
def test_vector_dereferencing(client, query, using, lookup_from, expected, mentioned):
    resolved, mentioned_ids = client._resolve_query_input(
        collection_name="collection_default",
        query=copy.deepcopy(query),
        using=using,
        lookup_from=lookup_from,
    )

    if isinstance(resolved, models.NearestQuery):
        assert resolved.nearest == expected
    elif isinstance(resolved, models.RecommendQuery):
        assert resolved.recommend.positive == [expected]
        assert resolved.recommend.negative == [expected]
    elif isinstance(resolved, models.DiscoverQuery):
        assert resolved.discover.target == expected
        assert resolved.discover.context[0].positive == expected
        assert resolved.discover.context[0].negative == expected
    elif isinstance(resolved, models.ContextQuery):
        assert resolved.context[0].positive == expected
        assert resolved.context[0].negative == expected
    else:
        mentioned = False
        assert resolved == query

    if mentioned:
        assert mentioned_ids == {1}


def _listing_client():
    client = QdrantLocal(":memory:")
    client.create_collection(
        "collection_default",
        vectors_config=models.VectorParams(size=4, distance=models.Distance.DOT),
    )
    client.upsert(
        "collection_default",
        [models.PointStruct(id=1, vector=[0.25, 0.0, 0.0, 0.0], payload={"group": "a"})],
    )
    return client


def test_listing_query_missing_lookup_from_raises():
    client = _listing_client()
    lookup_from = models.LookupLocation(collection="missing_lookup")

    with pytest.raises(ValueError, match="Collection missing_lookup not found"):
        client.query_points("collection_default", lookup_from=lookup_from)

    with pytest.raises(ValueError, match="Collection missing_lookup not found"):
        client.query_points_groups("collection_default", group_by="group", lookup_from=lookup_from)

    with pytest.raises(ValueError, match="Collection missing_lookup not found"):
        client.query_batch_points(
            "collection_default", [models.QueryRequest(lookup_from=lookup_from)]
        )


def test_listing_query_existing_or_no_lookup_from():
    client = _listing_client()

    response = client.query_points(
        "collection_default",
        lookup_from=models.LookupLocation(collection="collection_default"),
    )
    assert [point.id for point in response.points] == [1]

    response = client.query_points("collection_default")
    assert [point.id for point in response.points] == [1]


@pytest.mark.asyncio
async def test_async_listing_query_missing_lookup_from_raises():
    client = AsyncQdrantLocal(":memory:")
    await client.create_collection(
        "collection_default",
        vectors_config=models.VectorParams(size=4, distance=models.Distance.DOT),
    )
    await client.upsert(
        "collection_default",
        [models.PointStruct(id=1, vector=[0.25, 0.0, 0.0, 0.0])],
    )

    with pytest.raises(ValueError, match="Collection missing_lookup not found"):
        await client.query_points(
            "collection_default",
            lookup_from=models.LookupLocation(collection="missing_lookup"),
        )

    response = await client.query_points(
        "collection_default",
        lookup_from=models.LookupLocation(collection="collection_default"),
    )
    assert [point.id for point in response.points] == [1]
