"""Offline regression tests for NaN score_threshold validation in local mode (#1789)."""

import math

import pytest

from qdrant_client import AsyncQdrantClient, QdrantClient, models


def _setup_sync_client() -> QdrantClient:
    client = QdrantClient(":memory:")
    client.create_collection(
        "t",
        vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
    )
    client.upsert(
        "t",
        points=[
            models.PointStruct(id=1, vector=[1.0, 0.0]),
            models.PointStruct(id=2, vector=[0.0, 1.0]),
            models.PointStruct(id=3, vector=[-1.0, 0.0]),
        ],
    )
    return client


def test_local_nan_score_threshold_rejected() -> None:
    client = _setup_sync_client()
    nan = float("nan")

    with pytest.raises(ValueError, match="Must not be NaN"):
        client.query_points("t", query=[1.0, 0.0], score_threshold=nan)

    with pytest.raises(ValueError, match="Must not be NaN"):
        client.query_points(
            "t",
            prefetch=models.Prefetch(query=[1.0, 0.0], limit=10),
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            score_threshold=nan,
        )

    with pytest.raises(ValueError, match="Must not be NaN"):
        client.query_points(
            "t",
            prefetch=models.Prefetch(query=[1.0, 0.0], score_threshold=nan, limit=10),
            query=models.FusionQuery(fusion=models.Fusion.RRF),
        )

    with pytest.raises(ValueError, match="Must not be NaN"):
        client.query_points_groups("t", group_by="k", query=[1.0, 0.0], score_threshold=nan)

    with pytest.raises(ValueError, match="Must not be NaN"):
        client.query_batch_points(
            "t",
            requests=[models.QueryRequest(query=[1.0, 0.0], score_threshold=nan)],
        )


def test_local_infinite_score_threshold_still_allowed() -> None:
    client = _setup_sync_client()

    neg_inf = client.query_points("t", query=[1.0, 0.0], score_threshold=-math.inf).points
    pos_inf = client.query_points("t", query=[1.0, 0.0], score_threshold=math.inf).points

    assert [p.id for p in neg_inf] == [1, 2, 3]
    assert pos_inf == []


@pytest.mark.asyncio
async def test_async_local_nan_score_threshold_rejected() -> None:
    client = AsyncQdrantClient(":memory:")
    await client.create_collection(
        "t",
        vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
    )
    await client.upsert(
        "t",
        points=[models.PointStruct(id=1, vector=[1.0, 0.0])],
    )
    nan = float("nan")

    with pytest.raises(ValueError, match="Must not be NaN"):
        await client.query_points("t", query=[1.0, 0.0], score_threshold=nan)

    with pytest.raises(ValueError, match="Must not be NaN"):
        await client.query_points(
            "t",
            prefetch=models.Prefetch(query=[1.0, 0.0], score_threshold=nan, limit=10),
            query=models.FusionQuery(fusion=models.Fusion.RRF),
        )
