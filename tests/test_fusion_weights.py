import pytest

from qdrant_client.http import models
from qdrant_client.hybrid.fusion import reciprocal_rank_fusion


@pytest.mark.parametrize("bad_weight", [float("nan"), float("inf"), float("-inf")])
def test_rrf_rejects_non_finite_weights(bad_weight: float):
    point = models.ScoredPoint(id=1, version=0, score=0.5)
    with pytest.raises(ValueError, match="finite"):
        reciprocal_rank_fusion([[point]], weights=[bad_weight])


def test_rrf_accepts_finite_weights():
    point = models.ScoredPoint(id=1, version=0, score=0.5)
    result = reciprocal_rank_fusion([[point]], weights=[1.0])
    assert len(result) == 1
    assert result[0].score == pytest.approx(0.5)

    zero_result = reciprocal_rank_fusion([[point]], weights=[0.0])
    assert len(zero_result) == 1
    assert zero_result[0].score == 0.0

    neg_result = reciprocal_rank_fusion([[point]], weights=[-1.0])
    assert len(neg_result) == 1
    assert neg_result[0].score == 0.0
