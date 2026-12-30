import pytest

from qdrant_client import QdrantClient, models

DENSE = [1.0, 0.0]
MULTI = [[1.0, 0.0]]
SPARSE = models.SparseVector(indices=[1], values=[1.0])


def make_client() -> QdrantClient:
    client = QdrantClient(":memory:")
    client.create_collection(
        "test",
        vectors_config={
            "dense": models.VectorParams(size=2, distance=models.Distance.DOT),
            "multi": models.VectorParams(
                size=2,
                distance=models.Distance.DOT,
                multivector_config=models.MultiVectorConfig(
                    comparator=models.MultiVectorComparator.MAX_SIM
                ),
            ),
        },
        sparse_vectors_config={"sparse": models.SparseVectorParams()},
    )
    client.upsert(
        "test",
        points=[
            models.PointStruct(
                id=1, vector={"dense": DENSE, "multi": MULTI, "sparse": SPARSE}
            )
        ],
    )
    return client


@pytest.mark.parametrize(
    "strategy",
    [
        None,
        models.RecommendStrategy.AVERAGE_VECTOR,
        models.RecommendStrategy.BEST_SCORE,
        models.RecommendStrategy.SUM_SCORES,
    ],
)
@pytest.mark.parametrize(
    ("using", "example"),
    [
        ("dense", SPARSE),
        ("multi", SPARSE),
        ("sparse", DENSE),
        ("sparse", MULTI),
    ],
)
def test_recommend_rejects_sparse_mismatch(strategy, using, example) -> None:
    # a sparse example for a dense/multivector field (or the other way around) used to
    # crash with TypeError/AttributeError while building the query vector, instead of
    # being rejected like the server rejects it
    client = make_client()
    query = models.RecommendQuery(
        recommend=models.RecommendInput(positive=[example], strategy=strategy)
    )
    with pytest.raises(ValueError, match="Conversion between sparse and regular vectors"):
        client.query_points("test", query=query, using=using)


@pytest.mark.parametrize(
    ("positive", "negative", "using"),
    [
        ([DENSE], [SPARSE], "dense"),
        ([SPARSE], [DENSE], "sparse"),
        ([DENSE, SPARSE], None, "dense"),
        ([SPARSE, DENSE], None, "sparse"),
    ],
)
def test_recommend_rejects_sparse_mismatch_in_any_example(positive, negative, using) -> None:
    client = make_client()
    query = models.RecommendQuery(
        recommend=models.RecommendInput(
            positive=positive,
            negative=negative,
            strategy=models.RecommendStrategy.BEST_SCORE,
        )
    )
    with pytest.raises(ValueError, match="Conversion between sparse and regular vectors"):
        client.query_points("test", query=query, using=using)


@pytest.mark.parametrize(
    ("using", "example"),
    [("dense", DENSE), ("multi", MULTI), ("sparse", SPARSE)],
)
def test_recommend_accepts_matching_example(using, example) -> None:
    client = make_client()
    query = models.RecommendQuery(recommend=models.RecommendInput(positive=[example]))
    result = client.query_points("test", query=query, using=using)
    assert [point.id for point in result.points] == [1]
