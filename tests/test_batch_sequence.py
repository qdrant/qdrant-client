from qdrant_client.http.models import Batch


def test_batch_accepts_homogeneous_lists() -> None:
    ids: list[int] = [1, 2]
    payloads: list[dict[str, int]] = [{"value": 1}, {"value": 2}]
    batch = Batch(ids=ids, vectors=[[0.1, 0.2], [0.3, 0.4]], payloads=payloads)
    assert list(batch.ids) == [1, 2]
    assert batch.payloads is not None
    assert list(batch.payloads) == payloads


def test_batch_accepts_generator_and_map() -> None:
    batch = Batch(
        ids=(i for i in [1, 2]),
        vectors=[[0.1], [0.2]],
        payloads=map(lambda value: {"value": value}, [1, 2]),  # noqa: C417
    )
    assert list(batch.ids) == [1, 2]
    assert batch.payloads is not None
    assert list(batch.payloads) == [{"value": 1}, {"value": 2}]


def test_batch_accepts_set_ids() -> None:
    batch = Batch(ids={1, 2}, vectors=[[0.1], [0.2]], payloads=[{"a": 1}, None])
    assert isinstance(batch.ids, list)
    assert sorted(batch.ids) == [1, 2]
    assert batch.ids[0] in (1, 2)
