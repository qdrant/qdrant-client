from collections.abc import Iterator
from pathlib import Path

import pytest

from qdrant_client import QdrantClient, models


@pytest.fixture(params=[False, True], ids=["memory", "persistent"])
def client(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[QdrantClient]:
    instance = (
        QdrantClient(path=str(tmp_path / "storage")) if request.param else QdrantClient(":memory:")
    )
    try:
        instance.create_collection("test", vectors_config={})
        yield instance
    finally:
        instance.close()


@pytest.mark.parametrize("key", ["עִבְרִית", "a\u0345b", "group_2", "名称"])
def test_unquoted_alphabetic_payload_path(client: QdrantClient, key: str) -> None:
    client.upsert("test", [models.PointStruct(id=1, vector={}, payload={key: 9, "keep": 2})])

    assert client.retrieve("test", [1], with_payload=[f'"{key}"'])[0].payload == {key: 9}
    assert client.retrieve("test", [1], with_payload=[key])[0].payload == {key: 9}


@pytest.mark.parametrize("key", ["עִבְרִית", "a\u0345b"])
def test_nested_alphabetic_payload_path(client: QdrantClient, key: str) -> None:
    client.upsert(
        "test",
        [models.PointStruct(id=1, vector={}, payload={"items": [{key: {"value": 1}, "keep": 2}]})],
    )
    path = f"items[].{key}"
    client.set_payload("test", {"value": 9}, [1], key=path)

    assert client.retrieve("test", [1], with_payload=[f"{path}.value"])[0].payload == {
        "items": [{key: {"value": 9}}]
    }
    assert (
        client.count(
            "test",
            count_filter=models.Filter(
                must=[models.FieldCondition(key=f"{path}.value", match=models.MatchValue(value=9))]
            ),
        ).count
        == 1
    )

    client.delete_payload("test", [f"{path}.value"], [1])
    assert client.retrieve("test", [1])[0].payload == {"items": [{key: {}, "keep": 2}]}


def test_non_alphabetic_combining_mark_still_requires_quotes(client: QdrantClient) -> None:
    key = "cafe\u0301"
    client.upsert("test", [models.PointStruct(id=1, vector={}, payload={key: 9})])

    assert client.retrieve("test", [1], with_payload=[f'"{key}"'])[0].payload == {key: 9}
    with pytest.raises(ValueError, match="Invalid path"):
        client.retrieve("test", [1], with_payload=[key])
