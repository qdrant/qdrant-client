import pytest

from qdrant_client import models
from qdrant_client.local.qdrant_local import QdrantLocal


@pytest.mark.parametrize("empty_prefetch", [False, True])
def test_order_by_query_without_index_fails_before_prefetch_resolution(empty_prefetch: bool):
    client = QdrantLocal(":memory:")
    client.create_collection(
        "test",
        vectors_config=models.VectorParams(size=2, distance=models.Distance.DOT),
    )
    client.upsert("test", [models.PointStruct(id=1, vector=[1.0, 0.0])])
    query_filter = (
        models.Filter(
            must=[models.FieldCondition(key="missing", match=models.MatchValue(value="x"))]
        )
        if empty_prefetch
        else None
    )

    with pytest.raises(ValueError, match="No range index for 'order_by' key: 'price'"):
        client.query_points(
            "test",
            query=models.OrderByQuery(order_by=models.OrderBy(key="price")),
            prefetch=[models.Prefetch(query=[1.0, 0.0], filter=query_filter)],
        )


def test_nested_order_by_query_without_index_fails_before_prefetch_resolution():
    client = QdrantLocal(":memory:")
    client.create_collection(
        "test",
        vectors_config=models.VectorParams(size=2, distance=models.Distance.DOT),
    )
    client.upsert("test", [models.PointStruct(id=1, vector=[1.0, 0.0])])

    with pytest.raises(ValueError, match="No range index for 'order_by' key: 'price'"):
        client.query_points(
            "test",
            query=[1.0, 0.0],
            prefetch=[
                models.Prefetch(
                    query=[1.0, 0.0],
                    prefetch=models.Prefetch(
                        query=models.OrderByQuery(order_by=models.OrderBy(key="price")),
                        filter=models.Filter(
                            must=[
                                models.FieldCondition(
                                    key="missing",
                                    match=models.MatchValue(value="x"),
                                )
                            ]
                        ),
                    ),
                )
            ],
        )
