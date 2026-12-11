import pytest

from qdrant_client import grpc
from qdrant_client.http import models
from qdrant_client.local.qdrant_local import QdrantLocal

COLLECTION_NAME = "test_facet"


def facet_of(points: list[models.PointStruct]) -> list[tuple[type, models.FacetValue, int]]:
    client = QdrantLocal(":memory:")
    client.create_collection(COLLECTION_NAME, vectors_config={})
    client.create_payload_index(COLLECTION_NAME, field_name="a", field_schema=models.PayloadSchemaType.KEYWORD)
    client.upsert(COLLECTION_NAME, points=points)

    hits = client.facet(COLLECTION_NAME, key="a").hits

    return [(type(hit.value), hit.value, hit.count) for hit in hits]


def test_facet_keeps_scalar_types_distinct():
    """`False == 0` and `True == 1` in python, but they are distinct facet values.

    A facet on the server reads a single payload index, so a bool index only ever
    returns bools and an integer index only ever returns ints. Local mode facets the
    raw payload, so it has to keep the types apart on its own.
    """
    # every bucket ties at one point, so this also pins the tie-break order
    assert facet_of(
        [
            models.PointStruct(id=1, vector={}, payload={"a": [False, 0]}),
            models.PointStruct(id=2, vector={}, payload={"a": True}),
            models.PointStruct(id=3, vector={}, payload={"a": 1}),
            models.PointStruct(id=4, vector={}, payload={"a": "0"}),
        ]
    ) == [
        (bool, False, 1),
        (bool, True, 1),
        (int, 0, 1),
        (int, 1, 1),
        (str, "0", 1),
    ]


def test_facet_does_not_compare_values_of_different_types():
    """Ties on count fall through to the value, and `"a" < 1` raises in python."""
    assert facet_of(
        [
            models.PointStruct(id=1, vector={}, payload={"a": 1}),
            models.PointStruct(id=2, vector={}, payload={"a": "a"}),
        ]
    ) == [
        (int, 1, 1),
        (str, "a", 1),
    ]


def test_facet_normalizes_uuids_before_deduplicating():
    """Both spellings of one uuid are a single value, counted once for the point.

    This matches a uuid index on the server. Local mode has no index awareness, so it
    normalizes unconditionally; a keyword index on the server would instead keep the
    two spellings as two separate values.
    """
    assert facet_of(
        [
            models.PointStruct(
                id=1,
                vector={},
                payload={
                    "a": [
                        "550e8400e29b41d4a716446655440000",
                        "550e8400-e29b-41d4-a716-446655440000",
                    ]
                },
            ),
        ]
    ) == [(str, "550e8400-e29b-41d4-a716-446655440000", 1)]


def test_facet_and_order_by_require_appropriate_payload_index(tmp_path):
    import pytest

    path = str(tmp_path / "qdrant_local")
    client = QdrantLocal(path)
    client.create_collection(COLLECTION_NAME, vectors_config={})
    client.upsert(
        COLLECTION_NAME,
        points=[
            models.PointStruct(id=1, vector={}, payload={"grp": "x", "n": 3}),
            models.PointStruct(id=2, vector={}, payload={"grp": "y", "n": 1}),
        ],
    )

    with pytest.raises(ValueError, match="No appropriate index for faceting: 'grp'"):
        client.facet(COLLECTION_NAME, key="grp")

    with pytest.raises(ValueError, match="No range index for 'order_by' key: 'n'"):
        client.scroll(COLLECTION_NAME, order_by=models.OrderBy(key="n"))

    client.create_payload_index(
        COLLECTION_NAME,
        field_name="n",
        field_schema=models.IntegerIndexParams(type="integer", range=False),
    )
    with pytest.raises(ValueError, match="No range index for 'order_by' key: 'n'"):
        client.scroll(COLLECTION_NAME, order_by=models.OrderBy(key="n"))

    client.create_payload_index(
        COLLECTION_NAME,
        field_name="n",
        field_schema=grpc.PayloadIndexParams(
            integer_index_params=grpc.IntegerIndexParams(range=False)
        ),
    )
    with pytest.raises(ValueError, match="No range index for 'order_by' key: 'n'"):
        client.scroll(COLLECTION_NAME, order_by=models.OrderBy(key="n"))

    # Incompatible index types are rejected as well.
    client.create_payload_index(COLLECTION_NAME, field_name="grp", field_schema=models.PayloadSchemaType.FLOAT)
    client.create_payload_index(COLLECTION_NAME, field_name="n", field_schema=models.PayloadSchemaType.KEYWORD)

    with pytest.raises(ValueError, match="No appropriate index for faceting: 'grp'"):
        client.facet(COLLECTION_NAME, key="grp")

    with pytest.raises(ValueError, match="No range index for 'order_by' key: 'n'"):
        client.scroll(COLLECTION_NAME, order_by=models.OrderBy(key="n"))

    # Creating the required index types enables both operations and persists across reload.
    client.create_payload_index(COLLECTION_NAME, field_name="grp", field_schema=models.PayloadSchemaType.KEYWORD)
    client.create_payload_index(COLLECTION_NAME, field_name="n", field_schema=models.PayloadSchemaType.INTEGER)
    client.close()

    reloaded = QdrantLocal(path)
    hits = reloaded.facet(COLLECTION_NAME, key="grp").hits
    assert {(h.value, h.count) for h in hits} == {("x", 1), ("y", 1)}

    records, _ = reloaded.scroll(COLLECTION_NAME, order_by=models.OrderBy(key="n"))
    assert [r.id for r in records] == [2, 1]

    reloaded.delete_payload_index(COLLECTION_NAME, field_name="n")
    with pytest.raises(ValueError, match="No range index for 'order_by' key: 'n'"):
        reloaded.scroll(COLLECTION_NAME, order_by=models.OrderBy(key="n"))
    reloaded.close()


def test_scroll_order_by_empty_collection_requires_index():
    client = QdrantLocal(":memory:")
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(size=4, distance=models.Distance.COSINE),
    )

    with pytest.raises(ValueError, match="No range index for 'order_by' key: 'n'"):
        client.scroll(COLLECTION_NAME, order_by="n")

    client.create_payload_index(
        COLLECTION_NAME, field_name="n", field_schema=models.PayloadSchemaType.INTEGER
    )
    records, next_offset = client.scroll(COLLECTION_NAME, order_by="n")
    assert records == []
    assert next_offset is None
    client.close()


def test_facet_requires_lookup_enabled_integer_index():
    import pytest

    client = QdrantLocal(":memory:")
    client.create_collection(COLLECTION_NAME, vectors_config={})
    client.upsert(
        COLLECTION_NAME,
        points=[models.PointStruct(id=1, vector={}, payload={"n": 3})],
    )
    client.create_payload_index(
        COLLECTION_NAME,
        field_name="n",
        field_schema=models.IntegerIndexParams(type="integer", lookup=False),
    )

    with pytest.raises(ValueError, match="No appropriate index for faceting: 'n'"):
        client.facet(COLLECTION_NAME, key="n")
