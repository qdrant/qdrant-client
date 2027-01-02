import math
from contextlib import closing

import pytest

from qdrant_client import QdrantClient, models
from qdrant_client.local.bm25 import bm25_scores


def test_text_query_breaks_equal_score_ties_by_point_order() -> None:
    # Each term has the same document frequency and each document has
    # frequencies 1, 2 and 3. Only the summation order changes.
    terms = ("fox", "owl", "hare")
    points = [
        models.PointStruct(
            id=idx,
            vector={},
            payload={
                "body": " ".join(
                    term for term, n in zip(terms, counts) for _ in range(n)
                )
            },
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


def test_bm25_scores_for_a_document_without_tokens() -> None:
    assert bm25_scores({1: []}, "hello", k1=1.5, b=0.75) == {}


def test_bm25_keeps_the_whole_corpus_for_length_and_idf() -> None:
    documents = {0: ["owl", "owl", "fox"], 1: ["fox"], 2: ["cat"] * 8}
    scores = bm25_scores(documents, "owl owl missing", k1=1.2, b=0.75)
    # Three documents averaging four tokens, with two hits in one document.
    idf = math.log(1 + 2.5 / 1.5)
    norm = 1.2 * (0.25 + 0.75 * 3 / 4)
    assert scores == pytest.approx({0: idf * 2 * 2.2 / (2 + norm)})
    assert bm25_scores(documents, "missing", k1=1.2, b=0.75) == {}
