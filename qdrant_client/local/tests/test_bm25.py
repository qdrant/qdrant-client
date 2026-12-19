import pytest

from qdrant_client import QdrantClient, models


def _client_with_text_index() -> QdrantClient:
    client = QdrantClient(":memory:")
    client.create_collection("docs", vectors_config={})
    client.create_payload_index(
        "docs",
        field_name="body",
        field_schema=models.TextIndexParams(
            type=models.TextIndexType.TEXT, scoring=True
        ),
    )
    client.upsert(
        "docs", [models.PointStruct(id=1, vector={}, payload={"body": "wolf bear"})]
    )
    return client


@pytest.mark.parametrize("k", [float("nan"), float("inf"), float("-inf"), -0.1])
def test_bm25_rejects_invalid_k(k: float) -> None:
    client = _client_with_text_index()
    query = models.TextQuery(
        text=models.TextQueryInput(
            query="wolf",
            scoring=models.Bm25Scoring(bm25=models.Bm25Params(k=k)),
        )
    )
    with pytest.raises(ValueError, match="BM25 k value"):
        client.query_points("docs", query=query, using="body")


def test_bm25_accepts_zero_and_positive_k() -> None:
    client = _client_with_text_index()
    for k in (0.0, 1.2):
        query = models.TextQuery(
            text=models.TextQueryInput(
                query="wolf",
                scoring=models.Bm25Scoring(bm25=models.Bm25Params(k=k)),
            )
        )
        res = client.query_points("docs", query=query, using="body")
        assert [p.id for p in res.points] == [1]
