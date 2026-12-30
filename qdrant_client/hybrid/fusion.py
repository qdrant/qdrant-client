import math

from qdrant_client._pydantic_compat import model_copy
from qdrant_client.http import models


DEFAULT_RANKING_CONSTANT_K = 2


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

    sorted_scores = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    sorted_points = []
    for point_id, score in sorted_scores[:limit]:
        sorted_points.append(model_copy(point_pile[point_id], update={"score": score}))
    return sorted_points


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

        anchor = response[0].score
        shifted = [point.score - anchor for point in response]
        shifted_mean = sum(shifted) / len(shifted)
        centered = [score - shifted_mean for score in shifted]
        variance = sum(score**2 for score in centered) / (len(centered) - 1)
        if variance == 0:
            return [0.5] * len(response)

        std_dev = variance**0.5
        # Centering before normalizing keeps DBSF translation-invariant when mean +/- 3 * std_dev
        # would otherwise collapse to the same float64.
        denom = 6 * std_dev
        if denom == 0:
            return [0.5] * len(response)
        return [0.5 + score / denom for score in centered]

    points_map: dict[models.ExtendedPointId, models.ScoredPoint] = {}
    for i, response in enumerate(responses):
        if not response:
            continue
        weight = weights[i] if weights is not None else 1.0
        for point, normalized in zip(response, normalize(response)):
            score = normalized * weight
            entry = points_map.get(point.id)
            if entry is None:
                points_map[point.id] = model_copy(point, update={"score": score})
            else:
                entry.score += score

    sorted_points = sorted(points_map.values(), key=lambda item: item.score, reverse=True)

    return sorted_points[:limit]
