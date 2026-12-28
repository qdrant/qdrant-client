import pytest

from qdrant_client import AsyncQdrantClient, QdrantClient, grpc, models


def test_grpc_alias_operations() -> None:
    client = QdrantClient(":memory:")
    client.create_collection("docs", vectors_config={})
    client.update_collection_aliases(
        [
            grpc.AliasOperations(
                create_alias=grpc.CreateAlias(collection_name="docs", alias_name="draft")
            ),
            grpc.AliasOperations(
                rename_alias=grpc.RenameAlias(old_alias_name="draft", new_alias_name="live")
            ),
        ]
    )
    assert client.get_aliases().aliases == [
        models.AliasDescription(collection_name="docs", alias_name="live")
    ]

    client.update_collection_aliases(
        [grpc.AliasOperations(delete_alias=grpc.DeleteAlias(alias_name="live"))]
    )
    assert client.get_aliases().aliases == []


@pytest.mark.asyncio
async def test_mixed_alias_batch_rejects_missing_collection_atomically() -> None:
    client = AsyncQdrantClient(":memory:")
    await client.create_collection("docs", vectors_config={})
    with pytest.raises(ValueError, match="Collection missing not found"):
        await client.update_collection_aliases(
            [
                models.CreateAliasOperation(
                    create_alias=models.CreateAlias(collection_name="docs", alias_name="live")
                ),
                grpc.AliasOperations(
                    create_alias=grpc.CreateAlias(collection_name="missing", alias_name="next")
                ),
            ]
        )
    assert (await client.get_aliases()).aliases == []
