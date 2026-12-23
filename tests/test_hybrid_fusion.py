import pytest

from qdrant_client.hybrid.fusion import distribution_based_score_fusion as dbsf
from qdrant_client.models import ScoredPoint


def points(start, scores):
    return [ScoredPoint(id=start + i, version=0, score=s) for i, s in enumerate(scores)]


@pytest.mark.parametrize("value", [0.1, 0.5, 0.7])
def test_dbsf_identical_scores_normalize_to_half(value):
    tied = points(1, [value] * 3)
    other = points(4, [0.9, 0.9, 0.9, 0.3])
    results = dbsf([tied, other], limit=7)
    by_id = {p.id: p.score for p in results}
    assert [by_id[i] for i in (1, 2, 3)] == [0.5, 0.5, 0.5]
    assert [p.id for p in results[:3]] == [4, 5, 6]


def test_dbsf_very_large_scores_do_not_divide_by_zero():
    # mean +/- 3*std rounds back to mean in float64 here, so scaling via
    # (score - low) / (high - low) would raise ZeroDivisionError.
    scores = [1e15] * 200 + [1e15 + 0.125]
    results = dbsf([points(1, scores)], limit=len(scores))
    assert results[0].id == len(scores)
    assert results[0].score > 0.5
    assert all(p.score == p.score for p in results)  # no NaNs


def test_dbsf_distinct_scores_still_rank_by_score():
    results = dbsf([points(1, [0.1, 0.5, 0.9])], limit=3)
    assert [p.id for p in results] == [3, 2, 1]
    assert results[0].score > results[1].score > results[2].score
