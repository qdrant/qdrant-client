"""Offline regression tests for bounded group aggregation."""

from contextlib import closing
from unittest.mock import patch

from qdrant_client import QdrantClient, models
from qdrant_client.local.local_collection import LocalCollection


def test_group_limit_keeps_late_hits_and_stops_when_full():
    # The first two groups fill only after unrelated and multi-valued points.
    tags = [["a"], ["b"], ["c"], ["c", "b"], ["a"], ["d"]]
    with closing(QdrantClient(":memory:")) as client:
        client.create_collection(
            "docs", vectors_config=models.VectorParams(size=1, distance=models.Distance.DOT)
        )
        client.upsert(
            "docs",
            [
                models.PointStruct(id=i, vector=[float(len(tags) - i)], payload={"tags": values})
                for i, values in enumerate(tags)
            ],
        )
        with patch.object(
            LocalCollection, "_group_ids", autospec=True, side_effect=LocalCollection._group_ids
        ) as group_ids:
            result = client.query_points_groups(
                "docs", query=[1.0], group_by="tags", limit=2, group_size=2, with_payload=False
            )
        assert [(g.id, [p.id for p in g.hits]) for g in result.groups] == [
            ("a", [0, 4]),
            ("b", [1, 3]),
        ]
        assert all(p.payload is None for g in result.groups for p in g.hits)
        assert group_ids.call_count == 5
