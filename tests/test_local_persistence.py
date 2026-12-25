import os
import pickle
import random
import shutil
import sqlite3
import sys
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal

import numpy as np
import pytest

from qdrant_client import QdrantClient
import qdrant_client.http.models as rest
from qdrant_client._pydantic_compat import construct
from qdrant_client.local.persistence import CollectionPersistence
from tests.fixtures.points import generate_random_sparse_vector_list

default_collection_name = "example"


def ingest_dense_vector_data(
    vector_size: int = 1500,
    path: str | None = None,
    collection_name: str = default_collection_name,
):
    lines = [x for x in range(10)]

    embeddings = np.random.randn(len(lines), vector_size).tolist()
    client = QdrantClient(path=path)

    if client.collection_exists(collection_name):
        client.delete_collection(collection_name)
    client.create_collection(
        collection_name,
        vectors_config=rest.VectorParams(
            size=vector_size,
            distance=rest.Distance.COSINE,
        ),
    )

    client.upsert(
        collection_name=collection_name,
        points=construct(
            rest.Batch,
            ids=random.sample(range(100), len(lines)),
            vectors=embeddings,
        ),
    )
    return client


def ingest_sparse_vector_data(
    vector_count: int = 10,
    max_vector_size: int = 100,
    path: str | None = None,
    collection_name: str = default_collection_name,
    add_dense_to_config: bool = False,
):
    sparse_vectors = generate_random_sparse_vector_list(vector_count, max_vector_size, 0.2)
    client = QdrantClient(path=path)

    if client.collection_exists(collection_name):
        client.delete_collection(collection_name)
    client.create_collection(
        collection_name,
        vectors_config={}
        if not add_dense_to_config
        else rest.VectorParams(size=1500, distance=rest.Distance.COSINE),
        sparse_vectors_config={
            "text": rest.SparseVectorParams(),
        },
    )

    batch = construct(
        rest.Batch,
        ids=random.sample(range(100), vector_count),
        vectors={"text": sparse_vectors},
    )

    client.upsert(
        collection_name=collection_name,
        points=batch,
    )

    return client


def test_prevent_parallel_access():
    with tempfile.TemporaryDirectory() as tmpdir:
        _client = QdrantClient(path=tmpdir)

        with pytest.raises(Exception) as e:
            _client2 = QdrantClient(path=tmpdir)

        assert "already accessed by another instance" in str(e)


def test_local_dense_persistence():
    with tempfile.TemporaryDirectory() as tmpdir:
        client = ingest_dense_vector_data(path=tmpdir)
        assert client.count(default_collection_name).count == 10
        client.close()

        client = ingest_dense_vector_data(path=tmpdir)
        assert client.count(default_collection_name).count == 10
        client.close()

        client = ingest_dense_vector_data(path=tmpdir)
        client.close()

        client = ingest_dense_vector_data(path=tmpdir, collection_name="example_2")
        assert client.count(default_collection_name).count == 10
        assert client.count("example_2").count == 10

        client.close()


@pytest.mark.parametrize("add_dense_to_config", [True, False])
def test_local_sparse_persistence(add_dense_to_config):
    with tempfile.TemporaryDirectory() as tmpdir:
        client = ingest_sparse_vector_data(path=tmpdir, add_dense_to_config=add_dense_to_config)
        assert client.count(default_collection_name).count == 10

        (post_result, _) = client.scroll(
            collection_name=default_collection_name,
            limit=10,
            with_vectors=True,
        )
        client.close()

        client = QdrantClient(path=tmpdir)

        (pre_result, _) = client.scroll(
            collection_name=default_collection_name,
            limit=10,
            with_vectors=True,
        )

        for i in range(len(pre_result)):
            assert pre_result[i].vector["text"] == post_result[i].vector["text"]
            assert len(pre_result[i].vector["text"].indices) > 0
            assert len(pre_result[i].vector["text"].values) > 0
            assert len(pre_result[i].vector["text"].indices) == len(
                pre_result[i].vector["text"].values
            )
        client.close()

        client = ingest_sparse_vector_data(path=tmpdir)
        assert client.count(default_collection_name).count == 10
        client.close()

        client = ingest_sparse_vector_data(path=tmpdir)
        client.close()
        client = ingest_sparse_vector_data(path=tmpdir, collection_name="example_2")
        assert client.count(default_collection_name).count == 10
        assert client.count("example_2").count == 10
        client.close()


def test_update_persistence():
    collection_name = "update_persistence"
    with tempfile.TemporaryDirectory() as tmpdir:
        client = QdrantClient(path=tmpdir)

        if client.collection_exists(collection_name):
            client.delete_collection(collection_name)

        client.create_collection(
            collection_name,
            vectors_config={"dense": rest.VectorParams(size=20, distance=rest.Distance.COSINE)},
            sparse_vectors_config={
                "text": rest.SparseVectorParams(),
            },
            metadata={"important": "meta information"},
        )

        original_collection_info = client.get_collection(collection_name)

        assert original_collection_info.config.params.sparse_vectors["text"].modifier is None
        assert original_collection_info.config.metadata == {"important": "meta information"}

        client.update_collection(
            collection_name,
            sparse_vectors_config={"text": rest.SparseVectorParams(modifier=rest.Modifier.IDF)},
            metadata={"not_important": "missing"},
        )
        updated_collection_info = client.get_collection(collection_name)
        assert (
            updated_collection_info.config.params.sparse_vectors["text"].modifier
            == rest.Modifier.IDF
        )
        assert updated_collection_info.config.metadata == {
            "important": "meta information",
            "not_important": "missing",
        }

        client.close()

        client = QdrantClient(path=tmpdir)
        persisted_collection_info = client.get_collection(collection_name)
        assert (
            persisted_collection_info.config.params.sparse_vectors["text"].modifier
            == rest.Modifier.IDF
        )
        assert persisted_collection_info.config.metadata == {
            "important": "meta information",
            "not_important": "missing",
        }
        client.close()


def test_payload_index_persistence():
    collection_name = "payload_index_persistence"
    query = rest.TextQuery(text="wolf")
    with tempfile.TemporaryDirectory() as tmpdir:
        client = QdrantClient(path=tmpdir)
        client.create_collection(collection_name, vectors_config={})
        client.upsert(
            collection_name,
            [
                rest.PointStruct(id=idx, vector={}, payload={"text": text})
                for idx, text in enumerate(["wolf ape", "wolf wolf bear", "cat"])
            ],
        )
        client.create_payload_index(
            collection_name,
            "text",
            rest.TextIndexParams(type=rest.TextIndexType.TEXT, scoring=True),
        )
        points = client.query_points(collection_name, query=query, using="text").points
        assert len(points) == 2
        client.close()

        client = QdrantClient(path=tmpdir)
        assert client.query_points(collection_name, query=query, using="text").points == points
        client.delete_payload_index(collection_name, "text")
        client.close()

        client = QdrantClient(path=tmpdir)
        with pytest.raises(ValueError, match="needs a text index with `scoring`"):
            client.query_points(collection_name, query=query, using="text")
        client.close()


@pytest.mark.parametrize("operation", ["points", "vectors"])
def test_idf_persistence_after_deletion(operation: str):
    """Reopening a collection must not move the scores a deletion left behind.

    IDF statistics are maintained incrementally while the client is open and rebuilt from the
    stored points when it reopens. A deletion that misses the live statistics therefore scores
    one way before a restart and another way after.
    """
    collection_name = "idf_persistence"
    vector = rest.SparseVector(indices=[0], values=[1.0])

    def scores(client: QdrantClient) -> list[float]:
        collected = []
        for idf in (rest.IdfScope.GLOBAL, rest.IdfCorpusParams(corpus=rest.Filter())):
            points = client.query_points(
                collection_name,
                using="text",
                query=vector,
                search_params=rest.SearchParams(idf=idf),
            ).points
            collected.append([point.score for point in points])
        assert collected[0] == pytest.approx(collected[1]), (
            "the global scope disagrees with a corpus of every live point"
        )
        return collected[0]

    with tempfile.TemporaryDirectory() as tmpdir:
        client = QdrantClient(path=tmpdir)
        client.create_collection(
            collection_name,
            vectors_config={},
            sparse_vectors_config={"text": rest.SparseVectorParams(modifier=rest.Modifier.IDF)},
        )
        client.upsert(
            collection_name,
            [rest.PointStruct(id=i, vector={"text": vector}) for i in range(4)],
        )

        if operation == "points":
            client.delete(collection_name, points_selector=[1, 2, 3])
        else:
            client.delete_vectors(collection_name, vectors=["text"], points=[1, 2, 3])

        before_reopen = scores(client)
        assert len(before_reopen) == 1
        client.close()

        client = QdrantClient(path=tmpdir)
        assert scores(client) == pytest.approx(before_reopen), (
            "reopening the collection changed the IDF scores"
        )
        # deleting the vectors leaves the points themselves in place
        surviving = [0] if operation == "points" else [0, 1, 2, 3]
        assert [point.id for point in client.scroll(collection_name, limit=10)[0]] == surviving
        client.close()


def test_alias_persistence():
    """Alias changes must survive a restart, and a rejected batch of them must leave no trace.

    Regression: a rejected batch kept the operations before the rejected one in memory, so the
    next save of any kind wrote them to disk.
    """

    def aliases(client: QdrantClient) -> list[tuple[str, str]]:
        return [
            (alias.alias_name, alias.collection_name) for alias in client.get_aliases().aliases
        ]

    def create_alias(collection_name: str, alias_name: str) -> rest.CreateAliasOperation:
        return rest.CreateAliasOperation(
            create_alias=rest.CreateAlias(collection_name=collection_name, alias_name=alias_name)
        )

    missing_rename = rest.RenameAliasOperation(
        rename_alias=rest.RenameAlias(old_alias_name="missing", new_alias_name="other")
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        client = QdrantClient(path=tmpdir)
        client.create_collection("docs_v1", vectors_config={})
        client.create_collection("docs_v2", vectors_config={})
        client.update_collection_aliases([create_alias("docs_v1", "live")])

        # the rename is rejected, so `live` must not switch to docs_v2 either
        with pytest.raises(ValueError):
            client.update_collection_aliases([create_alias("docs_v2", "live"), missing_rename])
        # any successful write saves the aliases along with the collections
        client.create_collection("unrelated", vectors_config={})
        client.close()

        client = QdrantClient(path=tmpdir)
        assert aliases(client) == [("live", "docs_v1")]
        client.update_collection_aliases([create_alias("docs_v2", "live")])
        client.close()

        client = QdrantClient(path=tmpdir)
        assert aliases(client) == [("live", "docs_v2")]
        client.close()


def test_failed_alias_save_keeps_aliases():
    """A batch whose save fails must not change the aliases in memory either."""
    with tempfile.TemporaryDirectory() as tmpdir:
        client = QdrantClient(path=tmpdir)
        client.create_collection("docs", vectors_config={})

        # a directory in place of meta.json makes the next save fail
        meta_path = os.path.join(tmpdir, "meta.json")
        os.remove(meta_path)
        os.mkdir(meta_path)

        with pytest.raises(OSError):
            client.update_collection_aliases(
                [
                    rest.CreateAliasOperation(
                        create_alias=rest.CreateAlias(collection_name="docs", alias_name="live")
                    )
                ]
            )

        assert client.get_aliases().aliases == []
        client.close()


@pytest.mark.parametrize(
    "commit_before_error", [True, False], ids=["after-commit", "before-commit"]
)
def test_failed_point_deletion_keeps_unreached_points(
    monkeypatch: pytest.MonkeyPatch, tmp_path, commit_before_error: bool
):
    """A deletion that fails partway must leave the points it did not reach visible.

    Regression: every selected point was hidden in memory before the first one was removed from
    disk. After a failure the same filter could no longer select the points that were still
    stored, so a retry returned normally and they came back when the collection was reopened.
    """
    collection_name = "failed_deletion"
    targets = rest.Filter(
        must=[rest.FieldCondition(key="target", match=rest.MatchValue(value=True))]
    )

    def visible_ids(client: QdrantClient) -> list[int]:
        return sorted(point.id for point in client.scroll(collection_name, limit=10)[0])

    real_delete = CollectionPersistence.delete
    failures: list[rest.ExtendedPointId] = []

    def failing_delete(self: CollectionPersistence, point_id: rest.ExtendedPointId) -> None:
        if point_id == 2 and not failures:
            failures.append(point_id)
            if commit_before_error:
                real_delete(self, point_id)
            raise sqlite3.OperationalError("injected failure")
        real_delete(self, point_id)

    client = QdrantClient(path=str(tmp_path))
    client.create_collection(
        collection_name, vectors_config=rest.VectorParams(size=2, distance=rest.Distance.DOT)
    )
    client.upsert(
        collection_name,
        [
            rest.PointStruct(id=i, vector=[1.0, 0.0], payload={"target": i != 9})
            for i in (1, 2, 3, 9)
        ],
    )

    with monkeypatch.context() as patch:
        patch.setattr(CollectionPersistence, "delete", failing_delete)
        with pytest.raises(sqlite3.OperationalError):
            client.delete(collection_name, points_selector=targets)

        # the points the failed deletion did not reach are still stored, so they must be visible
        assert {3, 9} <= set(visible_ids(client))

        client.delete(collection_name, points_selector=targets)

    assert visible_ids(client) == [9]
    client.close()

    client = QdrantClient(path=str(tmp_path))
    assert visible_ids(client) == [9]
    client.close()


def test_failed_collection_deletion_can_be_retried(monkeypatch: pytest.MonkeyPatch, tmp_path):
    """A collection whose storage can't be removed must stay listed until a retry removes it.

    Regression: the error was ignored and the collection dropped from `meta.json`, so a new
    collection with the same name got the deleted points back.
    """
    vectors = rest.VectorParams(size=2, distance=rest.Distance.DOT)
    create_alias = rest.CreateAliasOperation(
        create_alias=rest.CreateAlias(collection_name="docs", alias_name="live")
    )

    def fail(*args, **kwargs) -> None:
        raise PermissionError("injected failure")

    def fail_to_delete(client: QdrantClient) -> None:
        with monkeypatch.context() as patch:
            patch.setattr(os, "unlink", fail)
            with pytest.raises(PermissionError):
                client.delete_collection("docs")
        with pytest.raises(ValueError, match="already exists"):
            client.create_collection("docs", vectors_config=vectors)

    client = QdrantClient(path=str(tmp_path))
    client.create_collection("docs", vectors_config=vectors)
    client.upsert("docs", [rest.PointStruct(id=1, vector=[1.0, 0.0])])
    client.update_collection_aliases([create_alias])
    fail_to_delete(client)
    # saves the collections which are still listed
    client.create_collection("unrelated", vectors_config={})
    client.close()

    client = QdrantClient(path=str(tmp_path))
    assert client.count("live").count == 1
    fail_to_delete(client)
    assert client.delete_collection("docs")
    client.create_collection("docs", vectors_config=vectors)
    client.close()

    client = QdrantClient(path=str(tmp_path))
    assert client.count("docs").count == 0
    assert client.get_aliases().aliases == []
    client.close()


def test_deletion_succeeds_when_only_the_folder_is_left(monkeypatch: pytest.MonkeyPatch, tmp_path):
    """Windows can't remove a folder that is open in another program, but the points are gone."""

    def fail(*args, **kwargs) -> None:
        raise PermissionError("injected failure")

    client = QdrantClient(path=str(tmp_path))
    client.create_collection("docs", vectors_config={})
    with monkeypatch.context() as patch:
        patch.setattr(os, "rmdir", fail)
        assert client.delete_collection("docs")
    assert os.listdir(tmp_path / "collection" / "docs") == []
    client.close()

    client = QdrantClient(path=str(tmp_path))
    assert client.get_collections().collections == []
    client.close()


def test_failed_deletion_with_a_storage_that_cannot_be_checked(
    monkeypatch: pytest.MonkeyPatch, tmp_path
):
    """Without access to its folder nothing tells whether the points are gone."""

    def fail(*args, **kwargs) -> None:
        raise PermissionError("injected failure")

    client = QdrantClient(path=str(tmp_path))
    client.create_collection("docs", vectors_config={})
    with monkeypatch.context() as patch:
        patch.setattr(shutil, "rmtree", fail)
        patch.setattr(os, "stat", fail)
        with pytest.raises(PermissionError):
            client.delete_collection("docs")
    assert client.collection_exists("docs")
    assert client.delete_collection("docs")
    client.close()


def test_collection_is_closed_before_its_storage_is_removed(
    monkeypatch: pytest.MonkeyPatch, tmp_path
):
    """Windows refuses to remove an open file, so deleting any collection would fail there."""
    client = QdrantClient(path=str(tmp_path))
    client.create_collection("docs", vectors_config={})
    storage = client._client.collections["docs"].storage.storage
    real_unlink = os.unlink

    def unlink(*args, **kwargs) -> None:
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            storage.execute("SELECT 1")
        real_unlink(*args, **kwargs)

    monkeypatch.setattr(os, "unlink", unlink)
    assert client.delete_collection("docs")
    assert os.listdir(tmp_path / "collection") == []
    client.close()


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="Windows can't remove the file that the other thread keeps open",
)
def test_collection_can_be_deleted_from_another_thread(monkeypatch: pytest.MonkeyPatch, tmp_path):
    """Some SQLite builds, as on macOS, refuse to close a connection from another thread."""
    monkeypatch.setattr(sqlite3, "threadsafety", 1)
    client = QdrantClient(path=str(tmp_path))
    client.create_collection("docs", vectors_config={})
    with ThreadPoolExecutor(max_workers=1) as executor:
        assert executor.submit(client.delete_collection, "docs").result()
    assert os.listdir(tmp_path / "collection") == []
    client.close()


failed_write_collection = "failed_write"
pending = rest.Filter(must=[rest.FieldCondition(key="done", match=rest.MatchValue(value=False))])


# Each write changes what selects its points, so a retry only reaches the point it failed on if
# that point was left unchanged in memory.
@pytest.mark.parametrize(
    "write",
    [
        lambda client: client.upsert(
            failed_write_collection,
            [rest.PointStruct(id=i, vector={}, payload={"done": True}) for i in (1, 2, 3)],
            update_filter=pending,
        ),
        lambda client: client.upsert(
            failed_write_collection,
            [rest.PointStruct(id=i, vector={}) for i in (4, 5, 6)],
            update_mode=rest.UpdateMode.INSERT_ONLY,
        ),
        lambda client: client.update_vectors(
            failed_write_collection,
            [
                rest.PointVectors(
                    id=i, vector={"sparse": rest.SparseVector(indices=[0], values=[1.0])}
                )
                for i in (1, 2, 3)
            ],
            update_filter=rest.Filter(must_not=[rest.HasVectorCondition(has_vector="sparse")]),
        ),
        lambda client: client.delete_vectors(
            failed_write_collection,
            ["dense"],
            points=rest.Filter(must=[rest.HasVectorCondition(has_vector="dense")]),
        ),
        lambda client: client.set_payload(failed_write_collection, {"done": True}, points=pending),
        lambda client: client.overwrite_payload(failed_write_collection, {}, points=pending),
        lambda client: client.delete_payload(failed_write_collection, ["done"], points=pending),
        lambda client: client.clear_payload(failed_write_collection, points_selector=pending),
        # vectors left behind in storage would come back with the re-created vector
        lambda client: (
            client.delete_vector_name(failed_write_collection, "dense"),
            client.create_vector_name(
                failed_write_collection,
                "dense",
                rest.DenseVectorNameConfig(
                    dense=rest.DenseVectorConfig(size=2, distance=rest.Distance.DOT)
                ),
            ),
        ),
    ],
    ids=[
        "upsert-update-filter",
        "upsert-insert-only",
        "update-vectors",
        "delete-vectors",
        "set-payload",
        "overwrite-payload",
        "delete-payload",
        "clear-payload",
        "delete-vector-name",
    ],
)
def test_failed_point_write_can_be_retried(monkeypatch: pytest.MonkeyPatch, tmp_path, write):
    """A write that fails partway must leave memory matching the storage, so it can be retried."""
    client = QdrantClient(path=str(tmp_path))
    client.create_collection(
        failed_write_collection,
        vectors_config={"dense": rest.VectorParams(size=2, distance=rest.Distance.DOT)},
        sparse_vectors_config={"sparse": rest.SparseVectorParams()},
    )
    client.upsert(
        failed_write_collection,
        [
            rest.PointStruct(id=i, vector={"dense": [1.0, 0.0]}, payload={"done": False})
            for i in (1, 2, 3)
        ],
    )

    real_persist = CollectionPersistence.persist
    calls: list[rest.PointStruct] = []

    def failing_persist(self: CollectionPersistence, point: rest.PointStruct) -> None:
        calls.append(point)
        if len(calls) == 2:
            raise sqlite3.OperationalError("injected failure")
        real_persist(self, point)

    monkeypatch.setattr(CollectionPersistence, "persist", failing_persist)
    with pytest.raises(sqlite3.OperationalError):
        write(client)
    write(client)

    points = client.scroll(failed_write_collection, with_vectors=True)[0]
    client.close()

    client = QdrantClient(path=str(tmp_path))
    assert client.scroll(failed_write_collection, with_vectors=True)[0] == points
    client.close()


def test_rejected_upsert_is_not_stored(tmp_path):
    """A point that upsert rejects must not reach the storage.

    Regression: points were stored before they were applied, so a point that failed to apply
    stayed on disk, and the next client could not open the storage folder.
    """
    collection_name = "rejected_upsert"
    client = QdrantClient(path=str(tmp_path))
    client.create_collection(
        collection_name, vectors_config=rest.VectorParams(size=2, distance=rest.Distance.DOT)
    )
    client.upsert(collection_name, [rest.PointStruct(id=1, vector=[1.0, 2.0], payload={"v": 1})])

    for point_id in (1, 2):  # an existing point and a new one
        # numpy scalars can't be converted to JSON, pydantic v1 raises a TypeError
        with pytest.raises((ValueError, TypeError)):
            client.upsert(
                collection_name,
                [rest.PointStruct(id=point_id, vector=[1.0, 2.0], payload={"v": np.float32(0.5)})],
            )
        with pytest.raises(ValueError, match="Wrong input"):
            client.upsert(
                collection_name, [rest.PointStruct(id=point_id, vector=[[1.0, 2.0], [3.0, 4.0]])]
            )

    points = client.scroll(collection_name, with_vectors=True)[0]
    assert [(point.id, point.payload, point.vector) for point in points] == [
        (1, {"v": 1}, [1.0, 2.0])
    ]
    client.close()

    client = QdrantClient(path=str(tmp_path))
    assert client.scroll(collection_name, with_vectors=True)[0] == points
    client.close()


def test_reopened_collection_holds_the_same_vectors(tmp_path):
    """Regression: a reopened collection returned upserted vectors raw and as float64."""
    collection_name = "reopened_vectors"
    multivector_config = rest.MultiVectorConfig(comparator=rest.MultiVectorComparator.MAX_SIM)
    client = QdrantClient(path=str(tmp_path))
    client.create_collection(
        collection_name,
        vectors_config={
            "cosine": rest.VectorParams(size=4, distance=rest.Distance.COSINE),
            "multi": rest.VectorParams(
                size=4, distance=rest.Distance.COSINE, multivector_config=multivector_config
            ),
            "dot": rest.VectorParams(size=4, distance=rest.Distance.DOT),
        },
    )
    vector = [1.0, 2.0, 3.0, 4.0]  # normalizing it twice changes its last bits
    inexact_vector = [0.1, 0.2, 0.3, 0.4]  # not exact in float32
    vectors = {"cosine": vector, "multi": [vector, inexact_vector], "dot": inexact_vector}
    client.upsert(
        collection_name,
        [rest.PointStruct(id=1, vector=vectors), rest.PointStruct(id=2, vector=vectors)],
    )
    # stores point 2 again, with its vectors already normalized
    client.set_payload(collection_name, {"a": 1}, points=[2])
    points = client.retrieve(collection_name, [1, 2], with_vectors=True)
    client.close()

    client = QdrantClient(path=str(tmp_path))
    assert client.retrieve(collection_name, [1, 2], with_vectors=True) == points
    client.close()


def test_collection_metadata_is_stored_as_json(tmp_path):
    """Datetimes in metadata used to break saving `meta.json`, the server stores them as strings."""
    client = QdrantClient(path=str(tmp_path))
    client.create_collection(
        "c",
        vectors_config=rest.VectorParams(size=2, distance=rest.Distance.DOT),
        metadata={"created": datetime(2020, 1, 1)},
    )
    client.update_collection("c", metadata={"updated": datetime(2021, 1, 1)})
    client.close()

    client = QdrantClient(path=str(tmp_path))
    assert client.get_collection("c").config.metadata == {
        "created": "2020-01-01T00:00:00",
        "updated": "2021-01-01T00:00:00",
    }
    client.close()


def insert_raw_point(collection_dir, point_id: int, value: bytes) -> None:
    with closing(sqlite3.connect(collection_dir / "storage.sqlite")) as storage, storage:
        storage.execute(
            "INSERT INTO points VALUES (?, ?)",
            (CollectionPersistence.encode_key(point_id), value),
        )


class RunsCode:
    """Pickles as a call to `os.mkdir`, which unpickling it would run"""

    def __init__(self, path) -> None:
        self.path = str(path)

    def __reduce__(self):
        return os.mkdir, (self.path,)


def test_stored_point_cannot_run_code(tmp_path):
    path = tmp_path / "storage"
    marker = tmp_path / "marker"
    with closing(QdrantClient(path=str(path))) as client:
        client.create_collection(
            "points", vectors_config=rest.VectorParams(size=2, distance=rest.Distance.DOT)
        )
    insert_raw_point(path / "collection" / "points", 1, pickle.dumps(RunsCode(marker)))

    with pytest.raises(pickle.UnpicklingError, match="mkdir"):
        QdrantClient(path=str(path))
    assert not marker.exists()


@pytest.mark.parametrize("protocol", [3, pickle.HIGHEST_PROTOCOL])
def test_stored_point_with_legacy_payload_values_loads(tmp_path, protocol):
    """Older versions stored payload values as given, and Python < 3.8 pickled with protocol 3"""
    payload = {
        "datetime": datetime(2020, 1, 1, 12, 30, tzinfo=timezone(timedelta(hours=2))),
        "date": date(2020, 1, 1),
        "time": time(12, 30),
        "uuid": uuid.UUID("936da01f-9abd-4d9d-80c7-02af85c822a8"),
        "decimal": Decimal("1.5"),
        "set": {1, 2},
        "frozenset": frozenset([3]),
        "nested": {"list": [1, "a", None, True, 1.5]},
    }
    sparse_vector = rest.SparseVector(indices=[1, 5], values=[0.5, 0.1])
    point = construct(rest.PointStruct, id=1, vector={"sparse": sparse_vector}, payload=payload)
    persistence = CollectionPersistence(str(tmp_path))
    insert_raw_point(tmp_path, 1, pickle.dumps(point, protocol=protocol))

    try:
        assert list(persistence.load()) == [point]
    finally:
        persistence.close()
