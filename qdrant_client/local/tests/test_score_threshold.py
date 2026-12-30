import math

import numpy as np
import pytest

from qdrant_client import AsyncQdrantClient, QdrantClient, models
from qdrant_client.local.local_collection import (
    DEFAULT_VECTOR_NAME,
    LocalCollection,
    validate_score_threshold,
)

NAN = float("nan")
COLLECTION = "test_collection"


def _cosine_client() -> QdrantClient:
    client = QdrantClient(":memory:")
    client.create_collection(
        COLLECTION,
        vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
    )
    client.upsert(
        COLLECTION,
        points=[
            models.PointStruct(id=1, vector=[1.0, 0.0], payload={"group": "a"}),
            models.PointStruct(id=2, vector=[0.0, 1.0], payload={"group": "b"}),
            models.PointStruct(id=3, vector=[-1.0, 0.0], payload={"group": "a"}),
        ],
    )
    return client


def _euclid_client() -> QdrantClient:
    client = QdrantClient(":memory:")
    client.create_collection(
        COLLECTION,
        vectors_config=models.VectorParams(size=2, distance=models.Distance.EUCLID),
    )
    client.upsert(
        COLLECTION,
        points=[
            models.PointStruct(id=1, vector=[1.0, 0.0]),
            models.PointStruct(id=2, vector=[0.0, 1.0]),
            models.PointStruct(id=3, vector=[3.0, 0.0]),
        ],
    )
    return client


def _local_collection() -> LocalCollection:
    collection = LocalCollection(
        models.CreateCollection(
            vectors=models.VectorParams(size=2, distance=models.Distance.COSINE)
        )
    )
    collection.upsert(
        [
            models.PointStruct(id=1, vector=[1.0, 0.0], payload={"group": "a"}),
            models.PointStruct(id=2, vector=[0.0, 1.0], payload={"group": "b"}),
            models.PointStruct(id=3, vector=[-1.0, 0.0], payload={"group": "a"}),
        ]
    )
    return collection


def test_validate_score_threshold_accepts_finite_none_and_inf() -> None:
    validate_score_threshold(None)
    validate_score_threshold(0.5)
    validate_score_threshold(0)
    validate_score_threshold(math.inf)
    validate_score_threshold(-math.inf)
    # math.isnan() converts to float first, so a large int must stay accepted
    validate_score_threshold(10**400)


@pytest.mark.parametrize("threshold", [NAN, np.float64("nan"), np.float32("nan")])
def test_validate_score_threshold_rejects_nan(threshold: float) -> None:
    with pytest.raises(ValueError, match="Must not be NaN"):
        validate_score_threshold(threshold)


def test_dense_query_points_rejects_nan_score_threshold() -> None:
    client = _cosine_client()
    with pytest.raises(ValueError, match="Must not be NaN"):
        client.query_points(COLLECTION, query=[1.0, 0.0], score_threshold=NAN)


def test_euclid_query_points_rejects_nan_score_threshold() -> None:
    client = _euclid_client()
    with pytest.raises(ValueError, match="Must not be NaN"):
        client.query_points(COLLECTION, query=[1.0, 0.0], score_threshold=NAN)


def test_fusion_query_points_rejects_nan_score_threshold() -> None:
    client = _cosine_client()
    with pytest.raises(ValueError, match="Must not be NaN"):
        client.query_points(
            COLLECTION,
            prefetch=models.Prefetch(query=[1.0, 0.0], limit=10),
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            score_threshold=NAN,
        )


def test_formula_query_points_rejects_nan_score_threshold() -> None:
    client = _cosine_client()
    with pytest.raises(ValueError, match="Must not be NaN"):
        client.query_points(
            COLLECTION,
            prefetch=models.Prefetch(query=[1.0, 0.0], limit=10),
            query=models.FormulaQuery(formula=models.SumExpression(sum=["$score"])),
            score_threshold=NAN,
        )


def test_prefetch_nan_score_threshold_is_rejected() -> None:
    client = _cosine_client()
    with pytest.raises(ValueError, match="Must not be NaN"):
        client.query_points(
            COLLECTION,
            prefetch=models.Prefetch(query=[1.0, 0.0], limit=10, score_threshold=NAN),
            query=models.FusionQuery(fusion=models.Fusion.RRF),
        )


def test_nested_prefetch_nan_score_threshold_is_rejected() -> None:
    client = _cosine_client()
    with pytest.raises(ValueError, match="Must not be NaN"):
        client.query_points(
            COLLECTION,
            prefetch=models.Prefetch(
                prefetch=models.Prefetch(query=[1.0, 0.0], limit=10, score_threshold=NAN),
                query=[1.0, 0.0],
                limit=10,
            ),
            query=[1.0, 0.0],
        )


def test_query_points_groups_rejects_nan_score_threshold() -> None:
    client = _cosine_client()
    with pytest.raises(ValueError, match="Must not be NaN"):
        client.query_points_groups(
            COLLECTION,
            group_by="group",
            query=[1.0, 0.0],
            score_threshold=NAN,
        )


def test_query_batch_points_rejects_nan_score_threshold() -> None:
    client = _cosine_client()
    with pytest.raises(ValueError, match="Must not be NaN"):
        client.query_batch_points(
            COLLECTION,
            requests=[
                models.QueryRequest(query=[1.0, 0.0], score_threshold=NAN),
            ],
        )


def _batch_with_nan_score_thresholds() -> list[models.QueryRequest]:
    return [
        models.QueryRequest(query=[1.0, 0.0], limit=1),
        models.QueryRequest(query=[1.0, 0.0], score_threshold=NAN),
        models.QueryRequest(
            prefetch=models.Prefetch(query=[1.0, 0.0], score_threshold=NAN),
            query=models.FusionQuery(fusion=models.Fusion.RRF),
        ),
        models.QueryRequest(query=[0.0, 1.0], limit=1),
    ]


def _check_only_nan_queries_failed(responses: list[models.QueryResponse]) -> None:
    assert [[point.id for point in response.points] for response in responses] == [
        [1],
        [],
        [],
        [2],
    ]
    assert responses[0].error is None
    assert responses[3].error is None
    for response in responses[1:3]:
        assert response.error is not None
        assert response.error.code == models.QueryBatchErrorCode.BAD_REQUEST
        assert "Must not be NaN" in response.error.message


def test_query_batch_points_reports_nan_score_threshold_per_query() -> None:
    client = _cosine_client()
    _check_only_nan_queries_failed(
        client.query_batch_points(
            COLLECTION,
            requests=_batch_with_nan_score_thresholds(),
            on_error=models.BatchErrorMode.QUERY,
        )
    )


@pytest.mark.asyncio
async def test_async_query_batch_points_reports_nan_score_threshold_per_query() -> None:
    client = AsyncQdrantClient(":memory:")
    await client.create_collection(
        COLLECTION,
        vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
    )
    await client.upsert(
        COLLECTION,
        points=[
            models.PointStruct(id=1, vector=[1.0, 0.0]),
            models.PointStruct(id=2, vector=[0.0, 1.0]),
        ],
    )
    _check_only_nan_queries_failed(
        await client.query_batch_points(
            COLLECTION,
            requests=_batch_with_nan_score_thresholds(),
            on_error=models.BatchErrorMode.QUERY,
        )
    )


def test_recommend_and_discover_queries_reject_nan_score_threshold() -> None:
    client = _cosine_client()
    with pytest.raises(ValueError, match="Must not be NaN"):
        client.query_points(
            COLLECTION,
            query=models.RecommendQuery(recommend=models.RecommendInput(positive=[1])),
            score_threshold=NAN,
        )
    with pytest.raises(ValueError, match="Must not be NaN"):
        client.query_points(
            COLLECTION,
            query=models.DiscoverQuery(
                discover=models.DiscoverInput(
                    target=[1.0, 0.0],
                    context=models.ContextPair(positive=[1.0, 0.0], negative=[0.0, 1.0]),
                )
            ),
            score_threshold=NAN,
        )


def test_text_query_rejects_nan_score_threshold() -> None:
    client = QdrantClient(":memory:")
    client.create_collection(COLLECTION, vectors_config={})
    client.upsert(
        COLLECTION,
        points=[
            models.PointStruct(id=1, vector={}, payload={"document": "wolf ape"}),
            models.PointStruct(id=2, vector={}, payload={"document": "wolf bear"}),
        ],
    )
    client.create_payload_index(COLLECTION, "document", models.PayloadSchemaType.TEXT)

    with pytest.raises(ValueError, match="Must not be NaN"):
        client.query_points(
            COLLECTION,
            query=models.TextQuery(text="wolf"),
            using="document",
            score_threshold=NAN,
        )


def test_sparse_query_points_rejects_nan_score_threshold() -> None:
    client = QdrantClient(":memory:")
    client.create_collection(
        COLLECTION,
        vectors_config={},
        sparse_vectors_config={"text": models.SparseVectorParams()},
    )
    client.upsert(
        COLLECTION,
        points=[
            models.PointStruct(
                id=1,
                vector={"text": models.SparseVector(indices=[0, 1], values=[1.0, 0.5])},
            ),
            models.PointStruct(
                id=2,
                vector={"text": models.SparseVector(indices=[1, 2], values=[0.2, 1.0])},
            ),
        ],
    )
    with pytest.raises(ValueError, match="Must not be NaN"):
        client.query_points(
            COLLECTION,
            using="text",
            query=models.SparseVector(indices=[0, 1], values=[1.0, 0.5]),
            score_threshold=NAN,
        )


def test_local_collection_search_recommend_discover_reject_nan() -> None:
    collection = _local_collection()
    nan = NAN

    with pytest.raises(ValueError, match="Must not be NaN"):
        collection.search(query_vector=[1.0, 0.0], score_threshold=nan)

    with pytest.raises(ValueError, match="Must not be NaN"):
        collection.search_groups(
            query_vector=[1.0, 0.0],
            group_by="group",
            score_threshold=nan,
        )

    with pytest.raises(ValueError, match="Must not be NaN"):
        collection.recommend(positive=[1], score_threshold=nan)

    with pytest.raises(ValueError, match="Must not be NaN"):
        collection.recommend_groups(
            group_by="group",
            positive=[1],
            score_threshold=nan,
        )

    with pytest.raises(ValueError, match="Must not be NaN"):
        collection.discover(
            target=[1.0, 0.0],
            context=[models.ContextPair(positive=[1.0, 0.0], negative=[0.0, 1.0])],
            score_threshold=nan,
        )

    with pytest.raises(ValueError, match="Must not be NaN"):
        collection.query_points(query=[1.0, 0.0], score_threshold=nan)


def test_finite_score_threshold_still_filters() -> None:
    client = _cosine_client()

    cosine_hits = client.query_points(
        COLLECTION, query=[1.0, 0.0], score_threshold=0.5, limit=10
    ).points
    assert [point.id for point in cosine_hits] == [1]

    unfiltered = client.query_points(COLLECTION, query=[1.0, 0.0], limit=10).points
    assert [point.id for point in unfiltered] == [1, 2, 3]

    none_threshold = client.query_points(
        COLLECTION, query=[1.0, 0.0], score_threshold=None, limit=10
    ).points
    assert [point.id for point in none_threshold] == [1, 2, 3]

    fusion_hits = client.query_points(
        COLLECTION,
        prefetch=models.Prefetch(query=[1.0, 0.0], limit=10),
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        score_threshold=0.0,
        limit=10,
    ).points
    assert len(fusion_hits) == 3

    euclid = _euclid_client()
    euclid_hits = euclid.query_points(
        COLLECTION, query=[1.0, 0.0], score_threshold=0.5, limit=10
    ).points
    # Euclid is smaller-is-better, and local search stops at score >= threshold
    assert [point.id for point in euclid_hits] == [1]


def test_infinite_score_threshold_keeps_current_meaning() -> None:
    client = _cosine_client()

    minus_inf = client.query_points(
        COLLECTION, query=[1.0, 0.0], score_threshold=-math.inf, limit=10
    ).points
    assert [point.id for point in minus_inf] == [1, 2, 3]

    plus_inf = client.query_points(
        COLLECTION, query=[1.0, 0.0], score_threshold=math.inf, limit=10
    ).points
    assert plus_inf == []


def test_local_collection_finite_threshold_and_none() -> None:
    collection = _local_collection()

    filtered = collection.search(
        query_vector=(DEFAULT_VECTOR_NAME, [1.0, 0.0]),
        score_threshold=0.5,
        limit=10,
    )
    assert [point.id for point in filtered] == [1]

    unfiltered = collection.search(query_vector=[1.0, 0.0], score_threshold=None, limit=10)
    assert [point.id for point in unfiltered] == [1, 2, 3]

    recommended = collection.recommend(positive=[1], score_threshold=-1.0, limit=10)
    assert 1 not in [point.id for point in recommended]
    assert recommended
