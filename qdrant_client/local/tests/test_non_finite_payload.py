import pytest

from qdrant_client import QdrantClient, models

COLLECTION = "test"
NON_FINITE = [float("nan"), float("inf"), -float("inf")]


@pytest.fixture
def client():
    client = QdrantClient(":memory:")
    client.create_collection(COLLECTION, vectors_config={})
    client.upsert(COLLECTION, [models.PointStruct(id=1, vector={}, payload={"a": 1, "b": 2})])
    return client


def get_payload(client):
    return client.retrieve(COLLECTION, [1])[0].payload


@pytest.mark.parametrize("value", NON_FINITE)
def test_upsert_stores_non_finite_values_as_null(client, value):
    payload = {"price": value, "nested": {"list": [1.5, value]}, "text": "NaN"}
    client.upsert(COLLECTION, [models.PointStruct(id=1, vector={}, payload=payload)])

    assert get_payload(client) == {"price": None, "nested": {"list": [1.5, None]}, "text": "NaN"}


@pytest.mark.parametrize("value", NON_FINITE)
def test_is_null_and_is_empty_match_non_finite_values(client, value):
    client.upsert(COLLECTION, [models.PointStruct(id=2, vector={}, payload={"a": value})])
    key = models.PayloadField(key="a")

    for condition in (models.IsNullCondition(is_null=key), models.IsEmptyCondition(is_empty=key)):
        points, _ = client.scroll(COLLECTION, scroll_filter=models.Filter(must=[condition]))
        assert [point.id for point in points] == [2]


@pytest.mark.parametrize("value", NON_FINITE)
def test_payload_updates_treat_non_finite_values_as_null(client, value):
    # set_payload removes a key that is set to null, overwrite_payload keeps it
    client.set_payload(COLLECTION, payload={"a": value}, points=[1])
    assert get_payload(client) == {"b": 2}

    client.overwrite_payload(COLLECTION, payload={"a": value}, points=[1])
    assert get_payload(client) == {"a": None}
