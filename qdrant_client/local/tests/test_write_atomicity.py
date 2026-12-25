"""A rejected write must not leave the collection's internal arrays skewed.

The observable half of this — local and remote agreeing after a refused write — lives in
`tests/congruence_tests/test_updates.py`. What can only be checked from the inside is that
`payload`, `deleted` and `deleted_per_vector` stay aligned with `ids_inv`. They used to
drift whenever validation ran after the point had already been added, and the next
successful upsert then broke every query with a shape mismatch.
"""

import pytest

from qdrant_client import models
from qdrant_client.local.local_collection import LocalCollection

NAN_VECTOR = [1.0, float("nan"), 3.0]
GOOD_VECTOR = [1.0, 2.0, 3.0]


def assert_internally_consistent(collection: LocalCollection) -> None:
    assert len(collection.ids) == len(collection.ids_inv)
    assert len(collection.payload) == len(collection.ids_inv)
    assert len(collection.deleted) == len(collection.ids_inv)
    for vector_name, deleted in collection.deleted_per_vector.items():
        assert len(deleted) == len(collection.ids_inv), vector_name


def test_rejected_add_keeps_internal_arrays_aligned() -> None:
    collection = LocalCollection(
        models.CreateCollection(
            vectors={"d": models.VectorParams(size=3, distance=models.Distance.DOT)}
        )
    )
    collection.upsert([models.PointStruct(id=1, vector={"d": GOOD_VECTOR})])

    with pytest.raises(ValueError, match="Vector contains NaN or infinite values"):
        collection.upsert([models.PointStruct(id=2, vector={"d": NAN_VECTOR})])

    assert_internally_consistent(collection)

    # the skew used to surface only here, once a healthy point arrived
    collection.upsert([models.PointStruct(id=3, vector={"d": [1.0, 1.0, 1.0]})])
    assert len(collection.search(query_vector=("d", GOOD_VECTOR), limit=10)) == 2


def test_rejected_multivector_add_keeps_internal_arrays_aligned() -> None:
    collection = LocalCollection(
        models.CreateCollection(
            vectors={
                "m": models.VectorParams(
                    size=3,
                    distance=models.Distance.DOT,
                    multivector_config=models.MultiVectorConfig(
                        comparator=models.MultiVectorComparator.MAX_SIM
                    ),
                )
            }
        )
    )
    collection.upsert([models.PointStruct(id=1, vector={"m": [GOOD_VECTOR]})])

    with pytest.raises(ValueError, match="Vector contains NaN or infinite values"):
        collection.upsert([models.PointStruct(id=2, vector={"m": [NAN_VECTOR]})])

    assert_internally_consistent(collection)

    collection.upsert([models.PointStruct(id=3, vector={"m": [[1.0, 1.0, 1.0]]})])
    assert len(collection.search(query_vector=("m", [GOOD_VECTOR]), limit=10)) == 2


def test_rejected_delete_vectors_deletes_nothing() -> None:
    """An unknown vector name must not take the recognized names down with it.

    This one stays local-only: the server always rejects the request, but whether it
    deletes the name it recognized before noticing the unknown one varies from run to run,
    so there is no server behavior for a congruence test to pin down.
    """
    collection = LocalCollection(
        models.CreateCollection(
            vectors={
                "a": models.VectorParams(size=3, distance=models.Distance.DOT),
                "b": models.VectorParams(size=3, distance=models.Distance.DOT),
            }
        )
    )
    collection.upsert([models.PointStruct(id=1, vector={"a": GOOD_VECTOR, "b": GOOD_VECTOR})])

    with pytest.raises(ValueError, match="Not existing vector name error: nope"):
        collection.delete_vectors(vectors=["a", "nope"], selector=[1])

    assert sorted(collection._get_vectors(idx=0, with_vectors=True)) == ["a", "b"]


def batch_collection() -> LocalCollection:
    collection = LocalCollection(
        models.CreateCollection(
            vectors={
                "a": models.VectorParams(size=3, distance=models.Distance.DOT),
                "b": models.VectorParams(size=3, distance=models.Distance.DOT),
            }
        )
    )
    collection.upsert(
        [
            models.PointStruct(
                id=1, vector={"a": GOOD_VECTOR, "b": GOOD_VECTOR}, payload={"p": "orig"}
            )
        ]
    )
    return collection


def touch_payload() -> models.SetPayloadOperation:
    return models.SetPayloadOperation(
        set_payload=models.SetPayload(payload={"p": "changed"}, points=[1])
    )


def test_rejected_batch_operation_keeps_earlier_operations() -> None:
    """An unknown vector name stops its operation, the ones ahead of it stay applied.

    The server keeps them too, but whether it deletes the name it recognized varies run
    to run, so this is asserted here rather than in the congruence tests.
    """
    collection = batch_collection()
    bad_operation = models.DeleteVectorsOperation(
        delete_vectors=models.DeleteVectors(points=[1], vector=["a", "nope"])
    )

    with pytest.raises(ValueError, match="Not existing vector name error: nope"):
        collection.batch_update_points([touch_payload(), bad_operation])

    assert collection.payload[0] == {"p": "changed"}
    assert sorted(collection._get_vectors(idx=0, with_vectors=True)) == ["a", "b"]


@pytest.mark.parametrize(
    ("vectors_config", "good", "bad"),
    [
        (
            {"d": models.VectorParams(size=3, distance=models.Distance.DOT)},
            {"d": GOOD_VECTOR},
            {"d": [1.0, 2.0, 3.0, 4.0, 5.0]},
        ),
        (
            {
                "m": models.VectorParams(
                    size=3,
                    distance=models.Distance.DOT,
                    multivector_config=models.MultiVectorConfig(
                        comparator=models.MultiVectorComparator.MAX_SIM
                    ),
                )
            },
            {"m": [GOOD_VECTOR]},
            {"m": [[1.0, 2.0, 3.0, 4.0, 5.0]]},
        ),
    ],
    ids=["dense", "multivector"],
)
def test_wrong_vector_dimension_is_rejected_before_writing(vectors_config, good, bad) -> None:
    """A wrong-size vector used to reach numpy: dense died mid-write, multivector was stored."""
    collection = LocalCollection(models.CreateCollection(vectors=vectors_config))
    collection.upsert([models.PointStruct(id=1, vector=good)])

    with pytest.raises(ValueError, match="expected dim: 3, got 5"):
        collection.upsert([models.PointStruct(id=2, vector=bad)])

    assert len(collection.ids) == 1
    assert_internally_consistent(collection)

    with pytest.raises(ValueError, match="expected dim: 3, got 5"):
        collection.update_vectors([models.PointVectors(id=1, vector=bad)])

    assert collection._get_vectors(idx=0, with_vectors=True) == good


@pytest.mark.parametrize("bad_value", [float("inf"), float("-inf")])
def test_infinite_dense_vector_rejected(bad_value: float) -> None:
    # an infinite cosine vector used to be stored as NaNs after normalization
    collection = LocalCollection(
        models.CreateCollection(
            vectors={"d": models.VectorParams(size=3, distance=models.Distance.COSINE)}
        )
    )
    with pytest.raises(ValueError, match="Vector contains NaN or infinite values"):
        collection.upsert([models.PointStruct(id=1, vector={"d": [bad_value, 2.0, 3.0]})])
    assert_internally_consistent(collection)
    assert len(collection.search(query_vector=("d", GOOD_VECTOR), limit=10)) == 0

    multivector_collection = LocalCollection(
        models.CreateCollection(
            vectors={
                "m": models.VectorParams(
                    size=3,
                    distance=models.Distance.DOT,
                    multivector_config=models.MultiVectorConfig(
                        comparator=models.MultiVectorComparator.MAX_SIM
                    ),
                )
            }
        )
    )
    with pytest.raises(ValueError, match="Vector contains NaN or infinite values"):
        multivector_collection.upsert(
            [models.PointStruct(id=1, vector={"m": [[bad_value, 2.0, 3.0]]})]
        )


def test_non_finite_outer_query_rejected_when_prefetch_empty() -> None:
    # the empty-candidate shortcut used to return [] without validating the query
    collection = LocalCollection(
        models.CreateCollection(
            vectors={"d": models.VectorParams(size=3, distance=models.Distance.COSINE)}
        )
    )
    collection.upsert([models.PointStruct(id=1, vector={"d": GOOD_VECTOR})])
    empty_prefetch = models.Prefetch(
        query=GOOD_VECTOR,
        using="d",
        filter=models.Filter(
            must=[models.FieldCondition(key="x", match=models.MatchValue(value="nope"))]
        ),
    )
    with pytest.raises(ValueError, match="Vector contains NaN or infinite values"):
        collection.query_points(
            query=[float("inf"), 2.0, 3.0], using="d", prefetch=empty_prefetch, limit=5
        )
    # a valid query still gets the empty result
    result = collection.query_points(query=GOOD_VECTOR, using="d", prefetch=empty_prefetch, limit=5)
    assert result.points == []
    # a large but finite query is valid too: it must not overflow to
    # infinity in the validation check
    result = collection.query_points(
        query=[1e40, 2.0, 3.0], using="d", prefetch=empty_prefetch, limit=5
    )
    assert result.points == []
    # a ragged query is rejected instead of silently returning []
    with pytest.raises(ValueError, match="query vector has an invalid shape"):
        collection.query_points(
            query=[[float("inf")], [1.0, 2.0]], using="d", prefetch=empty_prefetch, limit=5
        )
    # structured outer queries are validated too, not just plain vectors
    bad_vector = [float("inf"), 2.0, 3.0]
    structured_queries = [
        models.RecommendQuery(recommend=models.RecommendInput(positive=[bad_vector])),
        models.DiscoverQuery(
            discover=models.DiscoverInput(target=bad_vector, context=[])
        ),
        models.ContextQuery(
            context=models.ContextPair(positive=bad_vector, negative=GOOD_VECTOR)
        ),
        models.RelevanceFeedbackQuery(
            relevance_feedback=models.RelevanceFeedbackInput(
                target=GOOD_VECTOR,
                feedback=[models.FeedbackItem(example=bad_vector, score=1.0)],
                strategy=models.NaiveFeedbackStrategy(
                    naive=models.NaiveFeedbackStrategyParams(a=0.5, b=1.0, c=0.7)
                ),
            )
        ),
    ]
    for structured_query in structured_queries:
        with pytest.raises(ValueError, match="Vector contains NaN or infinite values"):
            collection.query_points(
                query=structured_query, using="d", prefetch=empty_prefetch, limit=5
            )
