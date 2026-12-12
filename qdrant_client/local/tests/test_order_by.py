from unittest.mock import patch

import pytest

from qdrant_client.http import models
from qdrant_client.local.datetime_utils import parse
from qdrant_client.local.qdrant_local import QdrantLocal


def test_order_by_only_parses_matching_live_points() -> None:
    client = QdrantLocal(":memory:")
    client.create_collection("docs", vectors_config={})
    client.upsert(
        "docs",
        points=[
            models.PointStruct(id=i, vector={}, payload={"created": f"2026-01-0{i}"})
            for i in range(1, 5)
        ],
    )
    client.delete("docs", points_selector=[2])
    selected = models.Filter(must=[models.HasIdCondition(has_id=[1, 2, 4])])

    with patch("qdrant_client.local.order_by.parse", wraps=parse) as parse_date:
        points, _ = client.scroll(
            "docs",
            scroll_filter=selected,
            order_by=models.OrderBy(key="created", direction=models.Direction.DESC),
        )

    assert [point.id for point in points] == [4, 1]
    assert parse_date.call_count == 2


def test_order_by_validates_path_even_when_filter_matches_nothing() -> None:
    client = QdrantLocal(":memory:")
    client.create_collection("docs", vectors_config={})
    client.upsert("docs", points=[models.PointStruct(id=1, vector={})])

    with pytest.raises(ValueError, match="Invalid path"):
        client.scroll(
            "docs",
            scroll_filter=models.Filter(must=[models.HasIdCondition(has_id=[2])]),
            order_by="created[",
        )
