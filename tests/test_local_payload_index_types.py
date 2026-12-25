"""Offline regression cases for issue #1848; no server required."""

import json
from contextlib import closing
from datetime import date, datetime, timezone

import pytest

from qdrant_client import AsyncQdrantClient, QdrantClient, grpc, models
from qdrant_client.local.order_by import value_to_integer

COLLECTION_NAME = "payload_index_types"
CANONICAL_UUID = "936da01f-9abd-4d9d-80c7-02af85c822a8"
UPPER_UUID = CANONICAL_UUID.upper()
HEX_UUID = CANONICAL_UUID.replace("-", "")


def _create_collection(client: QdrantClient, name: str = COLLECTION_NAME) -> None:
    client.create_collection(
        name,
        vectors_config=models.VectorParams(size=2, distance=models.Distance.DOT),
    )


def test_issue_1848_repro():
    with closing(QdrantClient(":memory:")) as client:
        _create_collection(client)
        client.upsert(
            COLLECTION_NAME,
            wait=True,
            points=[
                models.PointStruct(
                    id=1,
                    vector=[1.0, 0.0],
                    payload={"tag": "1", "flag": True, "when": "2024-01-01T00:00:00Z"},
                ),
                models.PointStruct(
                    id=2,
                    vector=[1.0, 0.0],
                    payload={"tag": 1, "flag": 1, "when": 1704067200},
                ),
                models.PointStruct(
                    id=3,
                    vector=[1.0, 0.0],
                    payload={"tag": True, "flag": "true", "when": "2024-06-01T00:00:00Z"},
                ),
            ],
        )
        client.create_payload_index(COLLECTION_NAME, "tag", field_schema="keyword", wait=True)
        client.create_payload_index(COLLECTION_NAME, "flag", field_schema="bool", wait=True)
        client.create_payload_index(COLLECTION_NAME, "when", field_schema="datetime", wait=True)

        tag_hits = client.facet(COLLECTION_NAME, key="tag").hits
        assert [(type(h.value), h.value, h.count) for h in tag_hits] == [(str, "1", 1)]

        flag_hits = client.facet(COLLECTION_NAME, key="flag").hits
        assert [(type(h.value), h.value, h.count) for h in flag_hits] == [(bool, True, 1)]

        points, _ = client.scroll(COLLECTION_NAME, order_by="when", with_payload=False)
        assert [(p.id, p.order_value) for p in points] == [
            (1, 1704067200000000),
            (3, 1717200000000000),
        ]


def test_facet_respects_index_type():
    mixed_values = [
        "1",
        1,
        1.0,
        1.5,
        True,
        False,
        0,
        "0",
        "true",
        HEX_UUID,
        [UPPER_UUID, HEX_UUID],
        ["1", 1, True],
        {"nested": "ignored"},
        None,
    ]
    fields = [
        ("kw", models.PayloadSchemaType.KEYWORD),
        ("uid", models.PayloadSchemaType.UUID),
        ("num", models.PayloadSchemaType.INTEGER),
        ("flag", models.PayloadSchemaType.BOOL),
        ("flt", models.PayloadSchemaType.FLOAT),
        ("dt", models.PayloadSchemaType.DATETIME),
        ("geo", models.PayloadSchemaType.GEO),
        ("txt", models.PayloadSchemaType.TEXT),
    ]

    with closing(QdrantClient(":memory:")) as client:
        _create_collection(client)
        client.upsert(
            COLLECTION_NAME,
            points=[
                models.PointStruct(
                    id=idx,
                    vector=[1.0, 0.0],
                    payload={field: value for field, _ in fields},
                )
                for idx, value in enumerate(mixed_values)
            ],
        )
        for field, schema in fields:
            client.create_payload_index(COLLECTION_NAME, field, field_schema=schema)

        def facet_summary(key: str) -> list[tuple[type, object, int]]:
            hits = client.facet(COLLECTION_NAME, key=key, limit=100).hits
            return [(type(h.value), h.value, h.count) for h in hits]

        # Keyword index keeps strings verbatim without rewriting UUID-shaped strings
        assert facet_summary("kw") == [
            (str, "1", 2),
            (str, HEX_UUID, 2),
            (str, "0", 1),
            (str, UPPER_UUID, 1),
            (str, "true", 1),
        ]

        # UUID index accepts only valid UUID strings and normalizes/deduplicates per point
        assert facet_summary("uid") == [(str, CANONICAL_UUID, 2)]

        # Integer index accepts ints and exact integer-valued floats (1.0 -> 1), not bools/1.5
        assert facet_summary("num") == [
            (int, 1, 3),
            (int, 0, 1),
        ]

        # Bool index accepts only booleans, not 0/1 or "true"
        assert facet_summary("flag") == [
            (bool, True, 2),
            (bool, False, 1),
        ]

        # Non-facetable index types yield no hits
        for non_facetable in ("flt", "dt", "geo", "txt"):
            assert facet_summary(non_facetable) == []


def test_order_by_respects_index_type():
    points = [
        models.PointStruct(
            id=1,
            vector=[1.0, 0.0],
            payload={"val": "2024-01-01T00:00:00Z"},
        ),
        models.PointStruct(
            id=2,
            vector=[1.0, 0.0],
            payload={"val": 10},
        ),
        models.PointStruct(
            id=3,
            vector=[1.0, 0.0],
            payload={"val": 10.5},
        ),
        models.PointStruct(
            id=4,
            vector=[1.0, 0.0],
            payload={"val": 20.0},
        ),
        models.PointStruct(
            id=5,
            vector=[1.0, 0.0],
            payload={"val": True},
        ),
        models.PointStruct(
            id=6,
            vector=[1.0, 0.0],
            payload={"val": "2024-06-01T00:00:00Z"},
        ),
        models.PointStruct(
            id=7,
            vector=[1.0, 0.0],
            payload={"val": ["2024-03-01T00:00:00Z", 5, 5.5, False]},
        ),
    ]

    with closing(QdrantClient(":memory:")) as client:
        _create_collection(client)
        client.upsert(COLLECTION_NAME, points=points)

        # DATETIME index: only datetime strings (and date/datetime objects), never int/float/bool
        client.create_payload_index(COLLECTION_NAME, "val", models.PayloadSchemaType.DATETIME)
        scrolled, _ = client.scroll(COLLECTION_NAME, order_by="val", limit=20)
        assert [(p.id, type(p.order_value), p.order_value) for p in scrolled] == [
            (1, int, 1704067200000000),
            (7, int, 1709251200000000),
            (6, int, 1717200000000000),
        ]
        # OrderByQuery uses the same path
        queried = client.query_points(
            COLLECTION_NAME,
            query=models.OrderByQuery(order_by="val"),
            limit=20,
        ).points
        assert [p.id for p in queried] == [1, 7, 6]

        # start_from accepts date, datetime, ISO string, and integer microseconds (for pagination)
        from_date, _ = client.scroll(
            COLLECTION_NAME,
            order_by=models.OrderBy(key="val", start_from=date(2024, 3, 1)),
            limit=20,
        )
        assert [p.id for p in from_date] == [7, 6]

        from_dt, _ = client.scroll(
            COLLECTION_NAME,
            order_by=models.OrderBy(
                key="val",
                start_from=datetime(2024, 3, 1, 0, 0, 1, tzinfo=timezone.utc),
            ),
            limit=20,
        )
        assert [p.id for p in from_dt] == [6]

        from_micros, _ = client.scroll(
            COLLECTION_NAME,
            order_by=models.OrderBy(key="val", start_from=scrolled[1].order_value),
            limit=20,
        )
        assert [p.id for p in from_micros] == [7, 6]

        # INTEGER index: ints and exact integer-valued floats (20.0 -> 20), not 10.5/bool/datetime
        client.create_payload_index(COLLECTION_NAME, "val", models.PayloadSchemaType.INTEGER)
        int_records, _ = client.scroll(COLLECTION_NAME, order_by="val", limit=20)
        assert [(p.id, type(p.order_value), p.order_value) for p in int_records] == [
            (7, int, 5),
            (2, int, 10),
            (4, int, 20),
        ]
        int_desc, _ = client.scroll(
            COLLECTION_NAME,
            order_by=models.OrderBy(key="val", direction=models.Direction.DESC, start_from=15.5),
            limit=20,
        )
        assert [p.id for p in int_desc] == [2, 7]

        # FLOAT index: ints and floats (returned as float), not bools/datetime strings
        client.create_payload_index(COLLECTION_NAME, "val", models.PayloadSchemaType.FLOAT)
        float_records, _ = client.scroll(COLLECTION_NAME, order_by="val", limit=20)
        assert [(p.id, type(p.order_value), p.order_value) for p in float_records] == [
            (7, float, 5.0),
            (7, float, 5.5),
            (2, float, 10.0),
            (3, float, 10.5),
            (4, float, 20.0),
        ]

        # Non-orderable index types yield no records
        for non_orderable in (
            models.PayloadSchemaType.KEYWORD,
            models.PayloadSchemaType.BOOL,
            models.PayloadSchemaType.UUID,
            models.PayloadSchemaType.GEO,
            models.PayloadSchemaType.TEXT,
        ):
            client.create_payload_index(COLLECTION_NAME, "val", non_orderable)
            records, _ = client.scroll(COLLECTION_NAME, order_by="val", limit=20)
            assert records == []


@pytest.mark.parametrize(
    "schema_input",
    [
        models.PayloadSchemaType.KEYWORD,
        "keyword",
        models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD),
        grpc.PayloadSchemaType.Keyword,
        grpc.PayloadIndexParams(keyword_index_params=grpc.KeywordIndexParams()),
        {"type": "keyword"},
    ],
)
def test_create_payload_index_accepts_all_schema_forms(schema_input):
    with closing(QdrantClient(":memory:")) as client:
        _create_collection(client)
        client.upsert(
            COLLECTION_NAME,
            points=[
                models.PointStruct(id=1, vector=[1.0, 0.0], payload={"k": "1"}),
                models.PointStruct(id=2, vector=[1.0, 0.0], payload={"k": 1}),
                models.PointStruct(id=3, vector=[1.0, 0.0], payload={"k": True}),
            ],
        )
        client.create_payload_index(COLLECTION_NAME, "k", field_schema=schema_input)
        hits = client.facet(COLLECTION_NAME, key="k").hits
        assert [(type(h.value), h.value, h.count) for h in hits] == [(str, "1", 1)]


def test_create_payload_index_grpc_text_scoring_and_invalid_schema():
    with closing(QdrantClient(":memory:")) as client:
        _create_collection(client)
        client.upsert(
            COLLECTION_NAME,
            points=[models.PointStruct(id=1, vector=[1.0, 0.0], payload={"doc": "wolf bear"})],
        )
        grpc_text = grpc.PayloadIndexParams(
            text_index_params=grpc.TextIndexParams(
                tokenizer=grpc.TokenizerType.Word,
                scoring=grpc.TextScoringParams(type=grpc.TextScoringType.Bm25),
            )
        )
        client.create_payload_index(COLLECTION_NAME, "doc", field_schema=grpc_text)
        res = client.query_points(
            COLLECTION_NAME, query=models.TextQuery(text="wolf"), using="doc"
        )
        assert [p.id for p in res.points] == [1]
        assert client.facet(COLLECTION_NAME, key="doc").hits == []

        with pytest.raises(ValueError):
            client.create_payload_index(COLLECTION_NAME, "doc", field_schema="not_a_schema")


def test_index_replacement_deletion_and_unindexed_fallback():
    with closing(QdrantClient(":memory:")) as client:
        _create_collection(client)
        client.upsert(
            COLLECTION_NAME,
            points=[
                models.PointStruct(id=1, vector=[1.0, 0.0], payload={"f": "wolf"}),
                models.PointStruct(id=2, vector=[1.0, 0.0], payload={"f": 1}),
                models.PointStruct(id=3, vector=[1.0, 0.0], payload={"f": True}),
                models.PointStruct(id=4, vector=[1.0, 0.0], payload={"f": HEX_UUID}),
            ],
        )

        # Unindexed fallback returns all scalar types and normalizes UUID strings
        unindexed = [
            (type(h.value), h.value, h.count)
            for h in client.facet(COLLECTION_NAME, key="f", limit=20).hits
        ]
        assert unindexed == [
            (bool, True, 1),
            (int, 1, 1),
            (str, CANONICAL_UUID, 1),
            (str, "wolf", 1),
        ]

        # Index as text with scoring: text query works, facet returns no hits
        client.create_payload_index(
            COLLECTION_NAME,
            "f",
            models.TextIndexParams(type=models.TextIndexType.TEXT, scoring=True),
        )
        assert (
            len(
                client.query_points(
                    COLLECTION_NAME, query=models.TextQuery(text="wolf"), using="f"
                ).points
            )
            == 1
        )
        assert client.facet(COLLECTION_NAME, key="f").hits == []

        # Replace with bool index: text index removed, facet returns only bools
        client.create_payload_index(COLLECTION_NAME, "f", field_schema="bool")
        with pytest.raises(ValueError, match="needs a text index with `scoring`"):
            client.query_points(COLLECTION_NAME, query=models.TextQuery(text="wolf"), using="f")
        assert [
            (type(h.value), h.value, h.count) for h in client.facet(COLLECTION_NAME, key="f").hits
        ] == [(bool, True, 1)]

        # Delete index: reverts to unindexed fallback
        client.delete_payload_index(COLLECTION_NAME, "f")
        after_delete = [
            (type(h.value), h.value, h.count)
            for h in client.facet(COLLECTION_NAME, key="f", limit=20).hits
        ]
        assert after_delete == unindexed


def test_value_to_integer_bounds():
    i64_max = (1 << 63) - 1
    i64_min = -(1 << 63)
    assert value_to_integer(0) == 0
    assert value_to_integer(-42) == -42
    assert value_to_integer(2.0) == 2
    assert value_to_integer(-0.0) == 0
    assert value_to_integer(i64_max) == i64_max
    assert value_to_integer(i64_min) == i64_min
    # Core's f64 fallback saturates 2^63 to i64::MAX whose f64 round-trip equals 2.0^63
    assert value_to_integer(1 << 63) == i64_max
    assert value_to_integer(float(1 << 63)) == i64_max
    assert value_to_integer(1.5) is None
    assert value_to_integer(True) is None
    assert value_to_integer(False) is None
    assert value_to_integer("1") is None
    assert value_to_integer(float("inf")) is None
    assert value_to_integer(float("-inf")) is None
    assert value_to_integer(float("nan")) is None
    assert value_to_integer(10**20) is None
    assert value_to_integer(-(10**20)) is None
    assert value_to_integer(10**400) is None


def test_quoted_payload_paths_share_schema_identity(tmp_path):
    storage_dir = str(tmp_path)
    with closing(QdrantClient(path=storage_dir)) as client:
        _create_collection(client)
        client.upsert(
            COLLECTION_NAME,
            points=[
                models.PointStruct(id=1, vector=[1.0, 0.0], payload={"x": ["1", 1]}),
                models.PointStruct(id=2, vector=[1.0, 0.0], payload={"x": "2024-01-01T00:00:00Z"}),
                models.PointStruct(id=3, vector=[1.0, 0.0], payload={"x": 1704067200}),
            ],
        )
        client.create_payload_index(COLLECTION_NAME, "x", "keyword")
        # Quoted lookup resolves to the same canonical field path as unquoted `x`
        hits = client.facet(COLLECTION_NAME, key='"x"').hits
        assert [(type(h.value), h.value, h.count) for h in hits] == [
            (str, "1", 1),
            (str, "2024-01-01T00:00:00Z", 1),
        ]

        # Replacing via quoted spelling updates the same schema entry
        client.create_payload_index(COLLECTION_NAME, '"x"', "datetime")
        records, _ = client.scroll(COLLECTION_NAME, order_by="x")
        assert [p.id for p in records] == [2]

    # Legacy/quoted key in meta.json normalizes on load
    meta_path = tmp_path / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["payload_schema"][COLLECTION_NAME] = {'"x"': "datetime"}
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    with closing(QdrantClient(path=storage_dir)) as client:
        records, _ = client.scroll(COLLECTION_NAME, order_by="x")
        assert [p.id for p in records] == [2]
        client.delete_payload_index(COLLECTION_NAME, '"x"')
        records_unindexed, _ = client.scroll(COLLECTION_NAME, order_by="x")
        assert [p.id for p in records_unindexed] == [1, 3, 2]

        # Scoring text indexes use the same canonical path across create, query, and delete
        client.upsert(
            COLLECTION_NAME,
            points=[models.PointStruct(id=4, vector=[1.0, 0.0], payload={"doc": "wolf bear"})],
        )
        client.create_payload_index(
            COLLECTION_NAME,
            "doc",
            models.TextIndexParams(type=models.TextIndexType.TEXT, scoring=True),
        )
        res = client.query_points(
            COLLECTION_NAME, query=models.TextQuery(text="wolf"), using='"doc"'
        )
        assert [p.id for p in res.points] == [4]
        client.delete_payload_index(COLLECTION_NAME, '"doc"')
        with pytest.raises(ValueError, match="needs a text index with `scoring`"):
            client.query_points(COLLECTION_NAME, query=models.TextQuery(text="wolf"), using="doc")

    # An unparseable legacy index key in meta.json must not prevent reopening the storage
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["text_indexes"] = {COLLECTION_NAME: {"a b": {"type": "text", "scoring": True}}}
    meta["payload_schema"] = {COLLECTION_NAME: {"a b": "keyword", '"x"': "keyword"}}
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    with closing(QdrantClient(path=storage_dir)) as client:
        local_collection = client._client.collections[COLLECTION_NAME]
        assert "a b" in local_collection.text_indexes
        assert local_collection.payload_schema["a b"] == models.PayloadSchemaType.KEYWORD
        hits = client.facet(COLLECTION_NAME, key="x").hits
        assert [(type(h.value), h.value, h.count) for h in hits] == [
            (str, "1", 1),
            (str, "2024-01-01T00:00:00Z", 1),
        ]
        client.delete_payload_index(COLLECTION_NAME, "a b")
        assert "a b" not in local_collection.text_indexes
        assert "a b" not in local_collection.payload_schema

    # Legacy storage with a scoring text index and no payload_schema entry derives TEXT schema
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["text_indexes"] = {COLLECTION_NAME: {'"x"': {"type": "text", "scoring": True}}}
    meta.pop("payload_schema", None)
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    with closing(QdrantClient(path=storage_dir)) as client:
        local_collection = client._client.collections[COLLECTION_NAME]
        assert local_collection.payload_schema["x"] == models.PayloadSchemaType.TEXT
        assert client.facet(COLLECTION_NAME, key="x").hits == []
        records, _ = client.scroll(COLLECTION_NAME, order_by="x")
        assert records == []


def test_float_order_by_skips_oversized_int():
    with closing(QdrantClient(":memory:")) as client:
        _create_collection(client)
        client.upsert(
            COLLECTION_NAME,
            points=[
                models.PointStruct(id=1, vector=[1.0, 0.0], payload={"f": 10**400}),
                models.PointStruct(id=2, vector=[1.0, 0.0], payload={"f": 2}),
                models.PointStruct(id=3, vector=[1.0, 0.0], payload={"f": 1.5}),
            ],
        )
        client.create_payload_index(COLLECTION_NAME, "f", models.PayloadSchemaType.FLOAT)
        records, _ = client.scroll(COLLECTION_NAME, order_by="f", limit=10)
        assert [(p.id, type(p.order_value), p.order_value) for p in records] == [
            (3, float, 1.5),
            (2, float, 2.0),
        ]


def test_failed_metadata_save_rolls_back_payload_schema(tmp_path, monkeypatch):
    with closing(QdrantClient(path=str(tmp_path))) as client:
        _create_collection(client)
        client.upsert(
            COLLECTION_NAME,
            points=[
                models.PointStruct(id=1, vector=[1.0, 0.0], payload={"tag": "1"}),
                models.PointStruct(id=2, vector=[1.0, 0.0], payload={"tag": 1}),
            ],
        )

        def fail_save(*args, **kwargs):
            raise OSError("disk full")

        monkeypatch.setattr(client._client, "_save", fail_save)
        with pytest.raises(OSError, match="disk full"):
            client.create_payload_index(COLLECTION_NAME, "tag", "keyword")

        # In-memory behavior remains unindexed because persistence failed
        hits = client.facet(COLLECTION_NAME, key="tag").hits
        assert [(type(h.value), h.value) for h in hits] == [(int, 1), (str, "1")]


def test_payload_schema_persistence(tmp_path):
    storage_dir = str(tmp_path)
    with closing(QdrantClient(path=storage_dir)) as client:
        _create_collection(client)
        client.upsert(
            COLLECTION_NAME,
            points=[
                models.PointStruct(
                    id=1,
                    vector=[1.0, 0.0],
                    payload={"tag": "1", "when": "2024-01-01T00:00:00Z"},
                ),
                models.PointStruct(
                    id=2,
                    vector=[1.0, 0.0],
                    payload={"tag": 1, "when": 1704067200},
                ),
            ],
        )
        client.create_payload_index(COLLECTION_NAME, "tag", "keyword")
        client.create_payload_index(COLLECTION_NAME, "when", "datetime")

    # Reopen and verify persisted schemas are still applied
    with closing(QdrantClient(path=storage_dir)) as client:
        assert [
            (type(h.value), h.value) for h in client.facet(COLLECTION_NAME, key="tag").hits
        ] == [(str, "1")]
        records, _ = client.scroll(COLLECTION_NAME, order_by="when")
        assert [p.id for p in records] == [1]

        # Replace one and delete the other, then reopen
        client.create_payload_index(COLLECTION_NAME, "tag", "integer")
        client.delete_payload_index(COLLECTION_NAME, "when")

    with closing(QdrantClient(path=storage_dir)) as client:
        assert [
            (type(h.value), h.value) for h in client.facet(COLLECTION_NAME, key="tag").hits
        ] == [(int, 1)]
        records, _ = client.scroll(COLLECTION_NAME, order_by="when")
        assert [p.id for p in records] == [2, 1]

    # Simulate an older meta.json that has no payload_schema key
    meta_path = tmp_path / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.pop("payload_schema", None)
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    with closing(QdrantClient(path=storage_dir)) as client:
        assert [
            (type(h.value), h.value) for h in client.facet(COLLECTION_NAME, key="tag").hits
        ] == [(int, 1), (str, "1")]


@pytest.mark.asyncio
async def test_async_local_payload_index_types(tmp_path):
    storage_dir = str(tmp_path)
    client = AsyncQdrantClient(path=storage_dir)
    try:
        await client.create_collection(
            COLLECTION_NAME,
            vectors_config=models.VectorParams(size=2, distance=models.Distance.DOT),
        )
        await client.upsert(
            COLLECTION_NAME,
            points=[
                models.PointStruct(
                    id=1,
                    vector=[1.0, 0.0],
                    payload={"tag": "1", "when": "2024-01-01T00:00:00Z"},
                ),
                models.PointStruct(
                    id=2,
                    vector=[1.0, 0.0],
                    payload={"tag": 1, "when": 1704067200},
                ),
            ],
        )
        await client.create_payload_index(COLLECTION_NAME, "tag", field_schema="keyword")
        await client.create_payload_index(COLLECTION_NAME, "when", field_schema="datetime")
    finally:
        await client.close()

    reopened = AsyncQdrantClient(path=storage_dir)
    try:
        hits = (await reopened.facet(COLLECTION_NAME, key="tag")).hits
        assert [(type(h.value), h.value, h.count) for h in hits] == [(str, "1", 1)]
        records, _ = await reopened.scroll(COLLECTION_NAME, order_by="when")
        assert [(p.id, p.order_value) for p in records] == [(1, 1704067200000000)]
    finally:
        await reopened.close()


def test_failed_concurrent_init_does_not_overwrite_meta_json(tmp_path):
    storage_dir = str(tmp_path)
    with closing(QdrantClient(path=storage_dir)) as owner:
        _create_collection(owner)
        owner.create_payload_index(COLLECTION_NAME, "tag", "keyword")
        expected_meta = json.loads((tmp_path / "meta.json").read_text(encoding="utf-8"))

        # Even if a second constructor races before seeing meta.json, lock acquisition
        # happens first and fails without touching committed metadata.
        with pytest.raises(RuntimeError, match="already accessed by another instance"):
            QdrantClient(path=storage_dir)

        assert json.loads((tmp_path / "meta.json").read_text(encoding="utf-8")) == expected_meta


def test_interrupted_delete_collection_preserves_consistency(tmp_path, monkeypatch):
    storage_dir = str(tmp_path)
    with closing(QdrantClient(path=storage_dir)) as client:
        _create_collection(client)
        client.upsert(
            COLLECTION_NAME,
            points=[
                models.PointStruct(id=1, vector=[1.0, 0.0], payload={"tag": "1"}),
                models.PointStruct(id=2, vector=[1.0, 0.0], payload={"tag": 1}),
            ],
        )
        client.create_payload_index(COLLECTION_NAME, "tag", "keyword")

        # 1. If persisting meta.json fails during delete_collection, on-disk data and
        # in-memory state stay intact instead of leaving an empty store with stale schemas.
        def fail_save(*args, **kwargs):
            raise OSError("disk full")

        monkeypatch.setattr(client._client, "_save", fail_save)
        with pytest.raises(OSError, match="disk full"):
            client.delete_collection(COLLECTION_NAME)

        assert client.collection_exists(COLLECTION_NAME)
        assert client.count(COLLECTION_NAME).count == 2
        assert [
            (type(h.value), h.value) for h in client.facet(COLLECTION_NAME, key="tag").hits
        ] == [(str, "1")]

        # 2. If metadata save succeeds and directory removal is skipped/interrupted,
        # reopening does not resurrect the deleted collection or its stale schema, and
        # recreating the same collection starts with a clean store and no stale schema.
        monkeypatch.undo()
        monkeypatch.setattr("qdrant_client.local.qdrant_local.shutil.rmtree", lambda *a, **k: None)
        assert client.delete_collection(COLLECTION_NAME) is True
        monkeypatch.undo()
        assert (tmp_path / "collection" / COLLECTION_NAME).exists()

    with closing(QdrantClient(path=storage_dir)) as reopened:
        assert not reopened.collection_exists(COLLECTION_NAME)
        _create_collection(reopened)
        assert reopened.count(COLLECTION_NAME).count == 0
        reopened.upsert(
            COLLECTION_NAME,
            points=[
                models.PointStruct(id=1, vector=[1.0, 0.0], payload={"tag": "1"}),
                models.PointStruct(id=2, vector=[1.0, 0.0], payload={"tag": 1}),
            ],
        )
        assert [
            (type(h.value), h.value) for h in reopened.facet(COLLECTION_NAME, key="tag").hits
        ] == [
            (int, 1),
            (str, "1"),
        ]
