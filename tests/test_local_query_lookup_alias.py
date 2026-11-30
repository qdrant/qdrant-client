import asyncio
import inspect

import pytest

from qdrant_client import AsyncQdrantClient, QdrantClient, models


@pytest.mark.parametrize("client_type", [QdrantClient, AsyncQdrantClient])
@pytest.mark.parametrize(
    ("search_collection", "lookup_collection", "expected"),
    [
        ("live", "documents", [2]),
        ("documents", "live", [2]),
        ("documents", "documents", [2]),
        ("live", "external", [1, 2]),
    ],
)
def test_query_by_id_excludes_source_point_through_collection_alias(
    client_type, search_collection, lookup_collection, expected
):
    async def run():
        client = client_type(":memory:")

        async def call(method, *args, **kwargs):
            result = method(*args, **kwargs)
            return await result if inspect.isawaitable(result) else result

        config = models.VectorParams(size=2, distance=models.Distance.DOT)
        try:
            for name in ("documents", "external"):
                await call(client.create_collection, name, vectors_config=config)
            await call(
                client.update_collection_aliases,
                [
                    models.CreateAliasOperation(
                        create_alias=models.CreateAlias(
                            collection_name="documents", alias_name="live"
                        )
                    )
                ],
            )
            await call(
                client.upsert,
                "documents",
                [
                    models.PointStruct(id=1, vector=[1.0, 0.0]),
                    models.PointStruct(id=2, vector=[0.5, 0.0]),
                ],
            )
            await call(client.upsert, "external", [models.PointStruct(id=1, vector=[1.0, 0.0])])
            result = await call(
                client.query_points,
                search_collection,
                query=1,
                lookup_from=models.LookupLocation(collection=lookup_collection),
            )
            assert [point.id for point in result.points] == expected
        finally:
            await call(client.close)

    asyncio.run(run())
