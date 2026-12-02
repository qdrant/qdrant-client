import inspect

import pytest

from qdrant_client import AsyncQdrantClient, QdrantClient, models


@pytest.mark.asyncio
@pytest.mark.parametrize("client_type", [QdrantClient, AsyncQdrantClient])
@pytest.mark.parametrize("request_type", ["direct", "grouped", "batch"])
async def test_listing_validates_lookup_collection(client_type, request_type):
    client = client_type(":memory:")

    async def call(method, *args, **kwargs):
        result = method(*args, **kwargs)
        return await result if inspect.isawaitable(result) else result

    async def point_ids(lookup_from):
        if request_type == "direct":
            result = await call(client.query_points, "docs", lookup_from=lookup_from)
            return [point.id for point in result.points]
        if request_type == "grouped":
            result = await call(
                client.query_points_groups, "docs", group_by="section", lookup_from=lookup_from
            )
            return [point.id for group in result.groups for point in group.hits]
        (result,) = await call(
            client.query_batch_points, "docs", [models.QueryRequest(lookup_from=lookup_from)]
        )
        return [point.id for point in result.points]

    try:
        await call(client.create_collection, "docs", vectors_config={})
        await call(client.create_collection, "lookup", vectors_config={})
        await call(
            client.upsert, "docs", [models.PointStruct(id=7, vector={}, payload={"section": "a"})]
        )
        assert await point_ids(None) == [7]
        assert await point_ids(models.LookupLocation(collection="lookup")) == [7]
        with pytest.raises(ValueError, match="Collection missing_lookup not found"):
            await point_ids(models.LookupLocation(collection="missing_lookup"))
    finally:
        await call(client.close)
