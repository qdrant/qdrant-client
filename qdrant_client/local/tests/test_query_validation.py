import math

import pytest

from qdrant_client import AsyncQdrantClient, QdrantClient
from qdrant_client.http import models

COLLECTION_NAME = "test_query_validation"


def _make_client() -> QdrantClient:
    client = QdrantClient(":memory:")
    client.create_collection(
        COLLECTION_NAME,
        vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
    )
    client.upsert(
        COLLECTION_NAME,
        points=[
            models.PointStruct(id=1, vector=[1.0, 0.0]),
            models.PointStruct(id=2, vector=[0.99, 0.14]),
            models.PointStruct(id=3, vector=[0.0, 1.0]),
        ],
    )
    return client


async def _make_async_client() -> AsyncQdrantClient:
    client = AsyncQdrantClient(":memory:")
    await client.create_collection(
        COLLECTION_NAME,
        vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
    )
    await client.upsert(
        COLLECTION_NAME,
        points=[
            models.PointStruct(id=1, vector=[1.0, 0.0]),
            models.PointStruct(id=2, vector=[0.99, 0.14]),
            models.PointStruct(id=3, vector=[0.0, 1.0]),
        ],
    )
    return client


@pytest.mark.parametrize("diversity", [math.nan, math.inf, -math.inf, -0.1, 1.1])
def test_mmr_rejects_invalid_or_non_finite_diversity(diversity: float) -> None:
    client = _make_client()
    query = models.NearestQuery(nearest=[1.0, 0.0], mmr=models.Mmr(diversity=diversity))

    with pytest.raises(ValueError, match="mmr diversity"):
        client.query_points(COLLECTION_NAME, query=query, limit=2)

    with pytest.raises(ValueError, match="mmr diversity"):
        client.query_points(
            COLLECTION_NAME,
            prefetch=models.Prefetch(query=query, limit=2),
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=2,
        )


@pytest.mark.parametrize("diversity", [0.0, 0.5, 1.0])
def test_mmr_accepts_valid_diversity_bounds(diversity: float) -> None:
    client = _make_client()
    query = models.NearestQuery(nearest=[1.0, 0.0], mmr=models.Mmr(diversity=diversity))
    res = client.query_points(COLLECTION_NAME, query=query, limit=2)
    assert len(res.points) == 2


@pytest.mark.asyncio
async def test_async_mmr_rejects_nan_diversity() -> None:
    client = await _make_async_client()
    query = models.NearestQuery(nearest=[1.0, 0.0], mmr=models.Mmr(diversity=math.nan))

    with pytest.raises(ValueError, match="mmr diversity"):
        await client.query_points(COLLECTION_NAME, query=query, limit=2)


@pytest.mark.parametrize(
    ("a", "b", "c", "match"),
    [
        (math.nan, 1.0, 1.0, "naive feedback a"),
        (math.inf, 1.0, 1.0, "naive feedback a"),
        (-math.inf, 1.0, 1.0, "naive feedback a"),
        (1.0, math.nan, 1.0, "naive feedback b"),
        (1.0, math.inf, 1.0, "naive feedback b"),
        (1.0, -math.inf, 1.0, "naive feedback b"),
        (1.0, -1.0, 1.0, "naive feedback b"),
        (1.0, 1.0, math.nan, "naive feedback c"),
        (1.0, 1.0, math.inf, "naive feedback c"),
        (1.0, 1.0, -math.inf, "naive feedback c"),
    ],
)
def test_naive_feedback_rejects_invalid_or_non_finite_params(
    a: float, b: float, c: float, match: str
) -> None:
    client = _make_client()
    query = models.RelevanceFeedbackQuery(
        relevance_feedback=models.RelevanceFeedbackInput(
            target=[1.0, 0.0],
            feedback=[
                models.FeedbackItem(example=[1.0, 0.0], score=1.0),
                models.FeedbackItem(example=[0.0, 1.0], score=0.1),
            ],
            strategy=models.NaiveFeedbackStrategy(
                naive=models.NaiveFeedbackStrategyParams(a=a, b=b, c=c)
            ),
        )
    )

    with pytest.raises(ValueError, match=match):
        client.query_points(COLLECTION_NAME, query=query, limit=2)


def test_naive_feedback_accepts_valid_boundary_params() -> None:
    client = _make_client()
    query = models.RelevanceFeedbackQuery(
        relevance_feedback=models.RelevanceFeedbackInput(
            target=[1.0, 0.0],
            feedback=[
                models.FeedbackItem(example=[1.0, 0.0], score=1.0),
                models.FeedbackItem(example=[0.0, 1.0], score=0.1),
            ],
            strategy=models.NaiveFeedbackStrategy(
                naive=models.NaiveFeedbackStrategyParams(a=-0.5, b=0.0, c=-0.5)
            ),
        )
    )
    res = client.query_points(COLLECTION_NAME, query=query, limit=2)
    assert len(res.points) == 2
    assert all(math.isfinite(p.score) for p in res.points)


@pytest.mark.asyncio
async def test_async_naive_feedback_rejects_non_finite_b() -> None:
    client = await _make_async_client()
    query = models.RelevanceFeedbackQuery(
        relevance_feedback=models.RelevanceFeedbackInput(
            target=[1.0, 0.0],
            feedback=[
                models.FeedbackItem(example=[1.0, 0.0], score=1.0),
                models.FeedbackItem(example=[0.0, 1.0], score=0.1),
            ],
            strategy=models.NaiveFeedbackStrategy(
                naive=models.NaiveFeedbackStrategyParams(a=1.0, b=math.nan, c=1.0)
            ),
        )
    )

    with pytest.raises(ValueError, match="naive feedback b"):
        await client.query_points(COLLECTION_NAME, query=query, limit=2)
