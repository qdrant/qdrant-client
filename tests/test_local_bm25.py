from qdrant_client.local.bm25 import bm25_scores


def test_bm25_scores_all_empty_documents():
    assert bm25_scores({1: [], 2: []}, "hello world", 1.2, 0.75) == {}
