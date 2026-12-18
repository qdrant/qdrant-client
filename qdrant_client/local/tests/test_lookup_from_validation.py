import pytest

from qdrant_client import models
from qdrant_client.local.async_qdrant_local import AsyncQdrantLocal
from qdrant_client.local.qdrant_local import QdrantLocal


def _create_local_client(client: QdrantLocal) -> None:
    client.create_collection("docs", vectors_config={})
    client.create_collection("lookup", vectors_config={})
    client.upsert("docs", points=[models.PointStruct(id=7, vector={})])


async def _create_async_local_client(client: AsyncQdrantLocal) -> None:
    await client.create_collection("docs", vectors_config={})
    await client.create_collection("lookup", vectors_config={})
    await client.upsert("docs", points=[models.PointStruct(id=7, vector={})])


def test_listing_queries_validate_lookup_from_collection() -> None:
    client = QdrantLocal(":memory:")
    _create_local_client(client)

    assert [point.id for point in client.query_points("docs").points] == [7]
    assert [
        point.id
        for point in client.query_points(
            "docs", lookup_from=models.LookupLocation(collection="lookup")
        ).points
    ] == [7]

    missing_lookup = models.LookupLocation(collection="missing_lookup")
    with pytest.raises(ValueError, match="Collection missing_lookup not found"):
        client.query_points("docs", lookup_from=missing_lookup)
    with pytest.raises(ValueError, match="Collection missing_lookup not found"):
        client.query_batch_points(
            "docs", requests=[models.QueryRequest(lookup_from=missing_lookup)]
        )
    with pytest.raises(ValueError, match="Collection missing_lookup not found"):
        client.query_points_groups("docs", group_by="category", lookup_from=missing_lookup)

    client.close()


@pytest.mark.asyncio
async def test_async_listing_queries_validate_lookup_from_collection() -> None:
    client = AsyncQdrantLocal(":memory:")
    await _create_async_local_client(client)

    assert [point.id for point in (await client.query_points("docs")).points] == [7]
    assert [
        point.id
        for point in (
            await client.query_points(
                "docs", lookup_from=models.LookupLocation(collection="lookup")
            )
        ).points
    ] == [7]

    missing_lookup = models.LookupLocation(collection="missing_lookup")
    with pytest.raises(ValueError, match="Collection missing_lookup not found"):
        await client.query_points("docs", lookup_from=missing_lookup)
    with pytest.raises(ValueError, match="Collection missing_lookup not found"):
        await client.query_batch_points(
            "docs", requests=[models.QueryRequest(lookup_from=missing_lookup)]
        )
    with pytest.raises(ValueError, match="Collection missing_lookup not found"):
        await client.query_points_groups("docs", group_by="category", lookup_from=missing_lookup)

    await client.close()
