import pytest

from qdrant_client import models
from qdrant_client.local.local_collection import LocalCollection


@pytest.mark.parametrize("empty", [True, False])
def test_invalid_paths_are_rejected_even_without_hits(empty: bool) -> None:
    collection = LocalCollection(
        models.CreateCollection(vectors=models.VectorParams(size=2, distance=models.Distance.DOT))
    )
    if not empty:
        collection.upsert(
            [models.PointStruct(id=1, vector=[1.0, 0.0], payload={"city": {"name": "Rome"}})]
        )
    no_hits = models.Filter(must=[models.HasIdCondition(has_id=[2])])

    with pytest.raises(ValueError, match="Invalid path"):
        collection.facet(key="city..name", facet_filter=no_hits)
    with pytest.raises(ValueError, match="Invalid path"):
        collection.query_groups(group_by="city..name", query_filter=no_hits)
    with pytest.raises(ValueError, match="Invalid path"):
        collection.search_groups(
            query_vector=[1.0, 0.0], group_by="city..name", query_filter=no_hits
        )
    with pytest.raises(ValueError, match="Invalid path"):
        collection.scroll(order_by="city..name", scroll_filter=no_hits)

    assert collection.facet(key="city.name", facet_filter=no_hits).hits == []
    assert collection.query_groups(group_by="city.name", query_filter=no_hits).groups == []
    assert collection.scroll(order_by="city.name", scroll_filter=no_hits) == ([], None)
