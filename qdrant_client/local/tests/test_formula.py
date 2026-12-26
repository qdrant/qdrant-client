import math
import re
from typing import Any

import pytest

from qdrant_client import QdrantClient
from qdrant_client.local.local_collection import LocalCollection
from qdrant_client.http import models
from qdrant_client.hybrid.formula import (
    evaluate_expression,
    evaluate_variable,
    parse_variable,
    try_extract_payload_value,
)


def test_parse_variable_score_index() -> None:
    assert parse_variable("$score") == 0
    assert parse_variable("$score[0]") == 0
    assert parse_variable("$score[1]") == 1
    assert parse_variable("$score[2]") == 2
    assert parse_variable("$score[10]") == 10

    # qdrant core resolves the index through the json path grammar into a usize, so anything
    # that is not a plain run of ascii digits is not a valid score pattern
    for var in (
        "$score[-1]",
        "$score[+1]",
        "$score[1_0]",
        "$score[ 1 ]",
        "$score[²]",
        "$score[invalid]",
        "$score[]",
        "$score[1][2]",
        "$score[10].other",
        "$score.invalid",
    ):
        with pytest.raises(ValueError, match=f"Invalid score pattern: {re.escape(var)}"):
            parse_variable(var)


def test_evaluate_variable_rejects_negative_score_index() -> None:
    scores = [{1: 10.0}, {1: 20.0}, {1: 30.0}]

    assert evaluate_variable("$score[0]", 1, scores, {}, {}) == 10.0
    assert evaluate_variable("$score[2]", 1, scores, {}, {}) == 30.0
    # an index past the end falls back to the default score
    assert evaluate_variable("$score[3]", 1, scores, {}, {}) == 0.0

    # a negative index must not wrap around to the last prefetch, nor leak an IndexError
    with pytest.raises(ValueError):
        evaluate_variable("$score[-1]", 1, scores, {}, {})
    with pytest.raises(ValueError):
        evaluate_variable("$score[-9]", 1, scores, {}, {})


def _pow(
    base: models.Expression, exponent: models.Expression, payload: models.Payload | None = None
) -> float:
    expression = models.PowExpression(pow=models.PowParams(base=base, exponent=exponent))
    return evaluate_expression(expression, 1, [], payload or {}, {}, {})


def test_pow_expression() -> None:
    assert _pow(2.0, 3.0) == 8.0
    assert _pow(-2.0, 3.0) == -8.0
    assert _pow(-2.0, 4.0) == 16.0
    assert _pow(0.0, 0.0) == 1.0
    assert _pow(0.0, 3.0) == 0.0

    # qdrant core computes `base.powf(exponent)` and rejects anything non-finite,
    # so every case below must surface as the same non-finite error

    # a negative base with a non-integer exponent is undefined
    with pytest.raises(ValueError, match="non-finite"):
        _pow(-2.0, 2.5)

    # 0 raised to a negative exponent is a pole (division by zero)
    with pytest.raises(ValueError, match="non-finite"):
        _pow(0.0, -1.0)
    with pytest.raises(ValueError, match="non-finite"):
        _pow(0.0, -2.5)

    # the result overflows a float
    with pytest.raises(ValueError, match="non-finite"):
        _pow(10.0, 400.0)

    # an infinite operand, reachable through a sum/product that overflowed
    with pytest.raises(ValueError, match="non-finite"):
        _pow(2.0, math.inf)

    # an integer payload value too large to be converted to a float
    with pytest.raises(ValueError, match="non-finite"):
        _pow(-2.0, "exponent", payload={"exponent": 10**400})


def test_try_extract_payload_value() -> None:
    for payload_value, expected in [(1.2, 1.2), ([1.2], 1.2), ([1.2, 2.3], [1.2, 2.3])]:
        empty_defaults: dict[str, Any] = {}

        payload = {"key": payload_value}
        assert try_extract_payload_value("key", payload, empty_defaults) == expected

        defaults = {"key": payload_value}
        empty_payload: dict[str, Any] = {}
        assert try_extract_payload_value("key", empty_payload, defaults) == expected


@pytest.mark.parametrize(
    "total,index,reported", [(0, 0, "total"), (2, 5, "index")], ids=["zero_total", "big_index"]
)
@pytest.mark.parametrize("nested", [False, True], ids=["condition", "filter"])
def test_formula_rejects_invalid_slice(
    total: int, index: int, reported: str, nested: bool
) -> None:
    """A slice condition inside a formula is validated the same way as one in a filter."""
    client = QdrantClient(":memory:")
    client.create_collection(
        "test_collection",
        vectors_config=models.VectorParams(size=2, distance=models.Distance.DOT),
    )
    client.upsert(
        "test_collection",
        points=[models.PointStruct(id=i, vector=[0.1 * i, 0.2]) for i in range(1, 6)],
    )

    condition: models.Expression = models.SliceCondition(
        slice=models.Slice(total=total, index=index)
    )
    if nested:
        condition = models.NegExpression(neg=models.Filter(must=[condition]))

    with pytest.raises(ValueError, match=reported):
        client.query_points(
            "test_collection",
            prefetch=models.Prefetch(query=[1.0, 1.0]),
            query=models.FormulaQuery(formula=models.SumExpression(sum=["$score", condition])),
        )


@pytest.mark.parametrize(
    "offset, threshold, expected",
    [
        (0, None, [(1, 2.0), (7, 1.0)]),
        (1, None, [(7, 1.0), (3, 1.0)]),
        (3, None, [(9, 1.0)]),
        (4, None, []),
        (0, 1.0, [(1, 2.0)]),
        (1, 1.0, []),
        (1, 2.0, []),
    ],
)
def test_formula_rerank_keeps_prefetch_order_and_projects_only_selected_vectors(
    monkeypatch: pytest.MonkeyPatch,
    offset: int,
    threshold: float | None,
    expected: list[tuple[int, float]],
) -> None:
    client = QdrantClient(":memory:")
    client.create_collection(
        "chunks", vectors_config=models.VectorParams(size=2, distance=models.Distance.DOT)
    )
    client.upsert(
        "chunks",
        points=[
            models.PointStruct(
                id=i,
                vector=[float(x), float(y)],
                payload={"boost": boost, "source": {"line": i}},
            )
            for i, x, y, boost in [(7, 4, 1, 1), (3, 3, 2, 1), (9, 2, 3, 1), (1, 1, 4, 2)]
        ],
    )

    # Count vector conversions, ignoring the prefetch reads that request no vectors.
    projected: list[models.ExtendedPointId] = []
    get_vectors = LocalCollection._get_vectors

    def track_vectors(
        self: LocalCollection, idx: int, with_vectors: models.WithVector | None = False
    ) -> models.VectorStruct | None:
        if with_vectors:
            projected.append(self.ids_inv[idx])
        return get_vectors(self, idx, with_vectors)

    monkeypatch.setattr(LocalCollection, "_get_vectors", track_vectors)
    hits = client.query_points(
        "chunks",
        prefetch=[
            models.Prefetch(query=[1.0, 0.0], limit=3),
            models.Prefetch(query=[0.0, 1.0], limit=3),
        ],
        query=models.FormulaQuery(formula="boost"),
        limit=2,
        offset=offset,
        score_threshold=threshold,
        with_payload=["source"],
        with_vectors=True,
    ).points
    # The last candidate wins. Tied points keep their prefetch order across pages.
    assert [(hit.id, hit.score) for hit in hits] == expected
    assert projected == [point_id for point_id, _ in expected]
    if offset == 0:
        assert hits[0].vector == [1.0, 4.0]
        assert hits[0].payload == {"source": {"line": 1}}
        hits[0].payload["source"]["line"] = 99
        assert client.retrieve("chunks", [1])[0].payload == {"boost": 2, "source": {"line": 1}}
