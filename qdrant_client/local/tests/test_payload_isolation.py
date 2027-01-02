import pytest

from qdrant_client import QdrantClient, models
from qdrant_client.local.local_collection import LocalCollection


def test_set_payload_keeps_array_elements_independent() -> None:
    client = QdrantClient(":memory:")
    client.create_collection("test", vectors_config={})
    client.upsert(
        "test",
        [models.PointStruct(id=1, vector={}, payload={"items": [{"id": 1}, {"id": 2}]})],
    )
    client.set_payload("test", payload={"metadata": {"color": "blue"}}, points=[1], key="items[]")
    client.set_payload("test", payload={"color": "red"}, points=[1], key="items[0].metadata")

    assert client.retrieve("test", [1])[0].payload == {
        "items": [
            {"id": 1, "metadata": {"color": "red"}},
            {"id": 2, "metadata": {"color": "blue"}},
        ]
    }


@pytest.mark.parametrize("method", ["query_groups", "search_groups"])
def test_grouped_hits_do_not_share_payload_or_vectors(method: str) -> None:
    collection = LocalCollection(
        models.CreateCollection(vectors=models.VectorParams(size=2, distance=models.Distance.DOT))
    )
    collection.upsert(
        [
            models.PointStruct(
                id=1,
                vector=[1.0, 0.0],
                payload={"tags": ["a", "b"], "info": {"title": "original"}},
            )
        ]
    )

    if method == "query_groups":
        result = collection.query_groups(query=[1.0, 0.0], group_by="tags", with_vectors=True)
    else:
        result = collection.search_groups(
            query_vector=[1.0, 0.0], group_by="tags", with_vectors=True
        )
    first, second = [group.hits[0] for group in result.groups]
    assert first.payload is not None and isinstance(first.vector, list)
    first.payload["info"]["title"] = "edited"
    first.vector[0] = 0.0

    assert second.payload == {"tags": ["a", "b"], "info": {"title": "original"}}
    assert second.vector == [1.0, 0.0]
