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


def test_distribution_based_score_fusion_identical_float_scores() -> None:
    # Repeated floats such as 0.1 and 0.7 can leave a tiny positive variance,
    # so identical scores must still normalize to 0.5. Changing the constant
    # must not flip the fused ranking against a second list.
    constant_scores = (0.1, 0.3, 0.5, 0.7, 1.2, -0.4, -1.2, 0.0, 85.0)

    for score in constant_scores:
        fused = distribution_based_score_fusion(
            [[models.ScoredPoint(id=1, version=0, score=score)]], limit=3
        )
        assert fused[0].id == 1
        assert fused[0].score == 0.5

        for length in (2, 3, 5):
            tied = [models.ScoredPoint(id=i, version=0, score=score) for i in range(1, length + 1)]
            fused = distribution_based_score_fusion([tied], limit=length)
            assert len(fused) == length
            assert all(point.score == 0.5 for point in fused)

    rankings = []
    for tied_score in constant_scores:
        tied = [models.ScoredPoint(id=i, version=0, score=tied_score) for i in (1, 2, 3)]
        other = [
            models.ScoredPoint(id=4, version=0, score=0.9),
            models.ScoredPoint(id=5, version=0, score=0.9),
            models.ScoredPoint(id=6, version=0, score=0.9),
            models.ScoredPoint(id=7, version=0, score=0.3),
        ]
        fused = distribution_based_score_fusion([tied, other], limit=7)
        assert all(point.score == 0.5 for point in fused if point.id in (1, 2, 3))
        rankings.append([point.id for point in fused[:3]])

    assert rankings
    assert all(ranking == [4, 5, 6] for ranking in rankings)

    # Genuinely distinct scores, including a tiny gap, stay on the DBSF scale.
    distinct = [
        [
            models.ScoredPoint(id=1, version=0, score=0.7),
            models.ScoredPoint(id=2, version=0, score=0.7),
            models.ScoredPoint(id=3, version=0, score=0.71),
        ]
    ]
    fused = distribution_based_score_fusion(distinct, limit=3)
    assert fused[0].id == 3
    assert fused[0].score > 0.5
    assert all(point.score < 0.5 for point in fused[1:])

    near = [
        models.ScoredPoint(id=1, version=0, score=1.0),
        models.ScoredPoint(id=2, version=0, score=1.0 + 1e-12),
    ]
    fused = distribution_based_score_fusion([near], limit=2)
    assert fused[0].id == 2
    assert fused[0].score != fused[1].score
    assert fused[0].score != 0.5
    assert fused[1].score != 0.5
