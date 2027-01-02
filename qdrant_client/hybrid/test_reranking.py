import numpy as np

from qdrant_client.http import models
from qdrant_client.hybrid.fusion import reciprocal_rank_fusion, distribution_based_score_fusion


def test_reciprocal_rank_fusion() -> None:
    responses = [
        [
            models.ScoredPoint(id="1", score=0.1, version=1),
            models.ScoredPoint(id="2", score=0.2, version=1),
            models.ScoredPoint(id="3", score=0.3, version=1),
        ],
        [
            models.ScoredPoint(id="5", score=12.0, version=1),
            models.ScoredPoint(id="6", score=8.0, version=1),
            models.ScoredPoint(id="7", score=5.0, version=1),
            models.ScoredPoint(id="2", score=3.0, version=1),
        ],
    ]

    fused = reciprocal_rank_fusion(responses)

    assert fused[0].id == "2"
    assert fused[1].id in ["1", "5"]
    assert np.isclose(fused[1].score, 1 / 2)
    assert fused[2].id in ["1", "5"]
    assert np.isclose(fused[2].score, 1 / 2)


def test_distribution_based_score_fusion() -> None:
    responses = [
        [
            models.ScoredPoint(id=1, version=0, score=85.0),
            models.ScoredPoint(id=0, version=0, score=76.0),
            models.ScoredPoint(id=5, version=0, score=68.0),
        ],
        [
            models.ScoredPoint(id=1, version=0, score=62.0),
            models.ScoredPoint(id=0, version=0, score=61.0),
            models.ScoredPoint(id=4, version=0, score=57.0),
            models.ScoredPoint(id=3, version=0, score=51.0),
            models.ScoredPoint(id=2, version=0, score=44.0),
        ],
    ]

    fused = distribution_based_score_fusion(responses, limit=3)

    assert fused[0].id == 1
    assert fused[1].id == 0
    assert fused[2].id == 4


def test_reciprocal_rank_fusion_empty_responses() -> None:
    responses: list[list[models.ScoredPoint]] = [[]]
    fused = reciprocal_rank_fusion(responses)
    assert fused == []

    responses = [
        [
            models.ScoredPoint(id="1", score=0.1, version=1),
            models.ScoredPoint(id="2", score=0.2, version=1),
            models.ScoredPoint(id="3", score=0.3, version=1),
        ],
        [],
    ]

    fused = reciprocal_rank_fusion(responses)

    assert fused[0].id == "1"
    assert np.isclose(fused[0].score, 1 / 2)
    assert fused[1].id == "2"
    assert np.isclose(fused[1].score, 1 / 3)
    assert fused[2].id == "3"
    assert np.isclose(fused[2].score, 1 / 4)


def test_distribution_based_score_fusion_empty_response() -> None:
    responses: list[list[models.ScoredPoint]] = [[]]
    fused = distribution_based_score_fusion(responses, limit=3)
    assert fused == []

    responses = [
        [
            models.ScoredPoint(id=1, version=0, score=85.0),
            models.ScoredPoint(id=0, version=0, score=76.0),
            models.ScoredPoint(id=5, version=0, score=68.0),
        ],
        [],
    ]

    fused = distribution_based_score_fusion(responses, limit=3)

    assert fused[0].id == 1
    assert fused[1].id == 0
    assert fused[2].id == 5


def test_distribution_based_score_fusion_zero_variance() -> None:
    score = 85.0
    responses = [
        [
            models.ScoredPoint(id=1, version=0, score=score),
            models.ScoredPoint(id=0, version=0, score=score),
            models.ScoredPoint(id=5, version=0, score=score),
        ],
        [],
    ]
    fused = distribution_based_score_fusion(
        [[models.ScoredPoint(id=1, version=0, score=score)]], limit=3
    )
    assert fused[0].id == 1
    assert fused[0].score == 0.5

    fused = distribution_based_score_fusion(responses, limit=3)
    assert len(fused) == 3
    assert all([p.score == 0.5 for p in fused])


def test_distribution_based_score_fusion_collapsed_range() -> None:
    # Finite, non-identical scores where mean +/- 3 * std_dev collapses in float64.
    # Centering relative to the first score keeps normalization translation-invariant.
    disjoint = [
        models.ScoredPoint(id=1000, version=0, score=1.0),
        models.ScoredPoint(id=1001, version=0, score=0.0),
    ]

    def fuse_with_shift(shift: float) -> list[models.ScoredPoint]:
        primary = [models.ScoredPoint(id=0, version=0, score=shift + 2.0)] + [
            models.ScoredPoint(id=i, version=0, score=shift) for i in range(1, 501)
        ]
        return distribution_based_score_fusion([primary, disjoint], limit=5)

    baseline = fuse_with_shift(0.0)
    assert baseline[0].id == 0
    for shift in (1e16, -1e16):
        shifted = fuse_with_shift(shift)
        assert [p.id for p in shifted] == [p.id for p in baseline]
        assert np.allclose([p.score for p in shifted], [p.score for p in baseline])


def test_distribution_based_score_fusion_identical_non_dyadic_scores() -> None:
    # 0.3 cannot be represented exactly in binary float64; anchoring prevents spurious variance.
    score = 0.3
    responses = [
        [models.ScoredPoint(id=i, version=0, score=score) for i in range(3)],
    ]

    fused = distribution_based_score_fusion(responses, limit=3)
    assert len(fused) == 3
    assert all(p.score == 0.5 for p in fused)
