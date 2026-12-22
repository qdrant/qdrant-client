from contextlib import closing

from qdrant_client import QdrantClient, models


def test_text_query_breaks_equal_score_ties_by_point_order() -> None:
    # Each term has the same document frequency and each document has
    # frequencies 1, 2 and 3. Only the summation order changes.
    terms = ("fox", "owl", "hare")
    points = [
        models.PointStruct(
            id=idx,
            vector={},
            payload={"body": " ".join(term for term, n in zip(terms, counts) for _ in range(n))},
        )
        for idx, counts in enumerate([(1, 2, 3), (2, 3, 1), (3, 1, 2)] * 2)
    ]
    with closing(QdrantClient(":memory:")) as client:
        client.create_collection("docs", vectors_config={})
        client.upsert("docs", points)
        client.create_payload_index(
            "docs",
            "body",
            models.TextIndexParams(type=models.TextIndexType.TEXT, scoring=True),
        )
        query = models.TextQuery(text="fox owl hare")
        hits = client.query_points("docs", query=query, using="body").points
        assert len({hit.score for hit in hits}) == 1
        assert [hit.id for hit in hits] == list(range(6))
