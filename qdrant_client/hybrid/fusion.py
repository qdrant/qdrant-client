import math

from qdrant_client._pydantic_compat import model_copy
from qdrant_client.http import models


DEFAULT_RANKING_CONSTANT_K = 2


def _top_scored_points(
    scores: dict[models.ExtendedPointId, float],
    points: dict[models.ExtendedPointId, models.ScoredPoint],
    limit: int,
) -> list[models.ScoredPoint]:
    # Sort IDs in first-seen order for ties and copy only points that survive the limit.
    ranked_ids = sorted(scores, key=scores.__getitem__, reverse=True)
    return [
        model_copy(points[point_id], update={"score": scores[point_id]})
        for point_id in ranked_ids[:limit]
    ]


def reciprocal_rank_fusion(
    responses: list[list[models.ScoredPoint]],
    limit: int = 10,
    ranking_constant_k: int | None = None,
    weights: list[float] | None = None,
) -> list[models.ScoredPoint]:
    if weights is not None and len(weights) != len(responses):
        raise ValueError("Length of weights must match the number of responses in RRF")

    ranking_constant = (
        ranking_constant_k if ranking_constant_k is not None else DEFAULT_RANKING_CONSTANT_K
    )  # mitigates the impact of high rankings by outlier systems

    def compute_score(pos: int, score_weight: float = 1.0) -> float:
        if score_weight <= 0:
            return 0.0
        return 1 / ((pos + 1.0) / score_weight + ranking_constant - 1.0)

    scores: dict[models.ExtendedPointId, float] = {}
    point_pile = {}
    for response_idx, response in enumerate(responses):
        weight = weights[response_idx] if weights is not None else 1.0
        for i, scored_point in enumerate(response):
            if scored_point.id in scores:
                scores[scored_point.id] += compute_score(i, weight)
            else:
                point_pile[scored_point.id] = scored_point
                scores[scored_point.id] = compute_score(i, weight)

    return _top_scored_points(scores, point_pile, limit)


def distribution_based_score_fusion(
    responses: list[list[models.ScoredPoint]], limit: int, weights: list[float] | None = None
) -> list[models.ScoredPoint]:
    if weights is not None:
        if len(weights) != len(responses):
            raise ValueError("Length of weights must match the number of responses in DBSF")
        if not all(math.isfinite(weight) and weight >= 0 for weight in weights):
            raise ValueError("DBSF weights must be finite and non-negative")

    def normalize(response: list[models.ScoredPoint]) -> list[float]:
        if len(response) == 1:
            return [0.5]

        mean = sum(point.score for point in response) / len(response)
        variance = sum((point.score - mean) ** 2 for point in response) / (len(response) - 1)
        if variance == 0:
            return [0.5] * len(response)

        std_dev = variance**0.5
        low = mean - 3 * std_dev
        high = mean + 3 * std_dev
        return [(point.score - low) / (high - low) for point in response]

    scores: dict[models.ExtendedPointId, float] = {}
    points_map: dict[models.ExtendedPointId, models.ScoredPoint] = {}
    for i, response in enumerate(responses):
        if not response:
            continue
        weight = weights[i] if weights is not None else 1.0
        for point, normalized in zip(response, normalize(response)):
            score = normalized * weight
            if point.id in scores:
                scores[point.id] += score
            else:
                points_map[point.id] = point
                scores[point.id] = score

    return _top_scored_points(scores, points_map, limit)
