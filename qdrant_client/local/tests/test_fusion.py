import pytest

from qdrant_client.http import models
from qdrant_client.hybrid.fusion import reciprocal_rank_fusion


@pytest.mark.parametrize("k", [0, -1, -5, False, True])
def test_reciprocal_rank_fusion_rejects_invalid_k(k: int) -> None:
    point = models.ScoredPoint(id=1, version=0, score=1.0)
    with pytest.raises(ValueError, match=f"rrf k value {k} is invalid. Must be 1 or larger."):
        reciprocal_rank_fusion([[point]], limit=5, ranking_constant_k=k)


def test_reciprocal_rank_fusion_accepts_positive_k() -> None:
    point = models.ScoredPoint(id=1, version=0, score=1.0)
    result = reciprocal_rank_fusion([[point]], limit=5, ranking_constant_k=1)
    assert len(result) == 1
    assert result[0].score == pytest.approx(1.0)
