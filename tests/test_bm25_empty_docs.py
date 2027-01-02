from qdrant_client.local.bm25 import bm25_scores


def test_bm25_scores_empty_token_lists():
    assert bm25_scores({0: []}, "hello", 1.2, 0.75) == {}
    assert bm25_scores({0: [], 1: []}, "hello world", 1.2, 0.75) == {}
    assert bm25_scores({}, "hello", 1.2, 0.75) == {}


def test_bm25_scores_mixed_empty_and_nonempty_docs():
    scores = bm25_scores({0: [], 1: ["hello", "world"]}, "hello", 1.2, 0.75)
    assert list(scores.keys()) == [1]
    assert scores[1] > 0
