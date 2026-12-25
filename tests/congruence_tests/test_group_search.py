from typing import Sequence

import numpy as np

from qdrant_client.client_base import QdrantBase
from qdrant_client.conversions import common_types as types
from qdrant_client.http.models import models
from tests.congruence_tests.test_common import (
    COLLECTION_NAME,
    code_vector_size,
    compare_client_results,
    delete_fixture_collection,
    generate_fixtures,
    image_vector_size,
    init_client,
    init_local,
    init_remote,
    text_vector_size,
)
from tests.fixtures.filters import one_random_filter_please
from tests.utils import read_version

LOOKUP_COLLECTION_NAME = "lookup_collection"


class TestGroupSearcher:
    __test__ = False

    def __init__(self):
        self.query_text = np.random.random(text_vector_size).tolist()
        self.query_image = np.random.random(image_vector_size).tolist()
        self.query_code = np.random.random(code_vector_size).tolist()
        self.group_by = "rand_digit"
        self.group_size = 1
        self.limit = 10

    def group_search(
        self,
        client: QdrantBase,
        query_vector: types.NumpyArray | Sequence[float] | tuple[str, list[float]],
    ) -> models.GroupsResult:
        using = None
        if isinstance(query_vector, tuple):
            using, query_vector = query_vector
        return client.query_points_groups(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            using=using,
            with_payload=models.PayloadSelectorExclude(exclude=["city.geo", "rand_number"]),
            group_by=self.group_by,
            limit=self.limit,
            group_size=self.group_size,
        )

    def group_search_text(self, client: QdrantBase) -> models.GroupsResult:
        return client.query_points_groups(
            collection_name=COLLECTION_NAME,
            using="text",
            query=self.query_text,
            with_payload=models.PayloadSelectorExclude(exclude=["city.geo", "rand_number"]),
            group_by=self.group_by,
            limit=self.limit,
            group_size=self.group_size,
        )

    def group_search_text_single(self, client: QdrantBase) -> models.GroupsResult:
        return client.query_points_groups(
            collection_name=COLLECTION_NAME,
            query=self.query_text,
            with_payload=models.PayloadSelectorExclude(exclude=["city.geo", "rand_number"]),
            group_by=self.group_by,
            limit=self.limit,
            group_size=self.group_size,
        )

    def group_search_image(self, client: QdrantBase) -> models.GroupsResult:
        return client.query_points_groups(
            collection_name=COLLECTION_NAME,
            using="image",
            query=self.query_image,
            with_payload=models.PayloadSelectorExclude(exclude=["city.geo", "rand_number"]),
            group_by=self.group_by,
            limit=self.limit,
            group_size=self.group_size,
        )

    def group_search_image_with_lookup(self, client: QdrantBase) -> models.GroupsResult:
        return client.query_points_groups(
            collection_name=COLLECTION_NAME,
            query=self.query_image,
            using="image",
            with_payload=models.PayloadSelectorExclude(exclude=["city.geo", "rand_number"]),
            group_by=self.group_by,
            limit=self.limit,
            group_size=self.group_size,
            with_lookup=LOOKUP_COLLECTION_NAME,
        )

    def group_search_image_with_lookup_2(self, client: QdrantBase) -> models.GroupsResult:
        return client.query_points_groups(
            collection_name=COLLECTION_NAME,
            using="image",
            query=self.query_image,
            with_payload=models.PayloadSelectorExclude(exclude=["city.geo", "rand_number"]),
            group_by=self.group_by,
            limit=self.limit,
            group_size=self.group_size,
            with_lookup=models.WithLookup(
                collection=LOOKUP_COLLECTION_NAME,
                with_payload=models.PayloadSelectorExclude(exclude=["city.geo", "rand_number"]),
                with_vectors=["image"],
            ),
        )

    def group_search_code(self, client: QdrantBase) -> models.GroupsResult:
        return client.query_points_groups(
            collection_name=COLLECTION_NAME,
            using="code",
            query=self.query_code,
            with_payload=models.PayloadSelectorExclude(exclude=["city.geo", "rand_number"]),
            group_by=self.group_by,
            limit=self.limit,
            group_size=self.group_size,
        )

    def group_search_score_threshold(
        self, client: QdrantBase, score_threshold: float
    ) -> models.GroupsResult:
        return client.query_points_groups(
            collection_name=COLLECTION_NAME,
            using="text",
            query=self.query_text,
            with_payload=models.PayloadSelectorExclude(exclude=["city.geo", "rand_number"]),
            limit=self.limit,
            group_by=self.group_by,
            score_threshold=score_threshold,
            group_size=self.group_size,
        )

    def group_search_text_select_payload(self, client: QdrantBase) -> models.GroupsResult:
        return client.query_points_groups(
            collection_name=COLLECTION_NAME,
            using="text",
            query=self.query_text,
            with_payload=["text_array", "nested.id"],
            limit=self.limit,
            group_by=self.group_by,
            group_size=self.group_size,
        )

    def group_search_payload_exclude(self, client: QdrantBase) -> models.GroupsResult:
        return client.query_points_groups(
            collection_name=COLLECTION_NAME,
            using="text",
            query=self.query_text,
            with_payload=models.PayloadSelectorExclude(
                exclude=["text_array", "nested.id", "city.geo", "rand_number"]
            ),
            limit=self.limit,
            group_by=self.group_by,
            group_size=self.group_size,
        )

    def group_search_image_select_vector(self, client: QdrantBase) -> models.GroupsResult:
        return client.query_points_groups(
            collection_name=COLLECTION_NAME,
            using="image",
            query=self.query_image,
            with_payload=False,
            with_vectors=["image", "code"],
            limit=self.limit,
            group_by=self.group_by,
            group_size=self.group_size,
        )

    def filter_group_search_text(
        self, client: QdrantBase, query_filter: models.Filter
    ) -> models.GroupsResult:
        return client.query_points_groups(
            collection_name=COLLECTION_NAME,
            using="text",
            query=self.query_text,
            query_filter=query_filter,
            with_payload=models.PayloadSelectorExclude(exclude=["city.geo", "rand_number"]),
            limit=self.limit,
            group_by=self.group_by,
            group_size=self.group_size,
        )

    def filter_group_search_text_single(
        self, client: QdrantBase, query_filter: models.Filter
    ) -> models.GroupsResult:
        return client.query_points_groups(
            collection_name=COLLECTION_NAME,
            query=self.query_text,
            query_filter=query_filter,
            with_payload=models.PayloadSelectorExclude(exclude=["city.geo", "rand_number"]),
            with_vectors=True,
            limit=self.limit,
            group_by=self.group_by,
            group_size=self.group_size,
        )


def group_by_keys():
    keys = [
        "id",
        "rand_digit",
        "two_words",
        "city.name",
        "maybe",
        "maybe_null",
        "nested_array[]",
    ]
    major, minor, patch, dev = read_version()
    if not dev and None not in (major, minor, patch) and (major, minor, patch) < (1, 19, 2):
        return keys  # group_by on a path with an array index finds no groups before 1.19.2
    return keys + ["two_words[0]", "nested.array[0].word", "nested_array[0]"]


def test_group_search_types():
    fixture_points = generate_fixtures(vectors_sizes=50)
    vectors_config = models.VectorParams(size=50, distance=models.Distance.EUCLID)

    searcher = TestGroupSearcher()

    local_client = init_local()
    init_client(local_client, fixture_points, vectors_config=vectors_config)

    remote_client = init_remote()
    init_client(remote_client, fixture_points, vectors_config=vectors_config)

    query_vector_np = np.random.random(text_vector_size)
    compare_client_results(
        local_client,
        remote_client,
        searcher.group_search,
        query_vector=query_vector_np,
    )

    query_vector_list = query_vector_np.tolist()
    compare_client_results(
        local_client, remote_client, searcher.group_search, query_vector=query_vector_list
    )

    delete_fixture_collection(local_client)
    delete_fixture_collection(remote_client)


def test_simple_group_search():
    fixture_points = generate_fixtures()

    lookup_points = generate_fixtures(
        num=7,
        random_ids=False,  # Less that group ids to test the empty lookups
    )

    searcher = TestGroupSearcher()

    local_client = init_local()
    init_client(local_client, fixture_points)
    init_client(local_client, lookup_points, collection_name=LOOKUP_COLLECTION_NAME)

    remote_client = init_remote()
    init_client(remote_client, fixture_points)
    init_client(remote_client, lookup_points, collection_name=LOOKUP_COLLECTION_NAME)

    searcher.group_size = 1
    searcher.limit = 2
    for key in group_by_keys():
        searcher.group_by = key
        compare_client_results(local_client, remote_client, searcher.group_search_text)

    searcher.group_size = 3
    compare_client_results(local_client, remote_client, searcher.group_search_text)
    compare_client_results(local_client, remote_client, searcher.group_search_image)
    compare_client_results(local_client, remote_client, searcher.group_search_code)
    # one comparison per response: a point in several groups (e.g. by `nested_array[]`) can tie
    # them on score, the tied groups may differ between local and remote, and in merged responses
    # the shifted pairing would compare a group with the same id from another threshold
    for score_threshold in (0.9, 0.95, 0.1):
        compare_client_results(
            local_client,
            remote_client,
            searcher.group_search_score_threshold,
            score_threshold=score_threshold,
        )
    compare_client_results(local_client, remote_client, searcher.group_search_text_select_payload)
    compare_client_results(local_client, remote_client, searcher.group_search_image_select_vector)
    compare_client_results(local_client, remote_client, searcher.group_search_payload_exclude)

    for i in range(100):
        query_filter = one_random_filter_please()
        try:
            compare_client_results(
                local_client,
                remote_client,
                searcher.filter_group_search_text,
                query_filter=query_filter,
            )
        except AssertionError as e:
            print(f"\nFailed with filter {query_filter}")
            raise e

    # lookup points have ids 0..6: group by all 10 digits so most groups have a lookup
    searcher.group_by = "rand_digit"
    searcher.limit = 10
    compare_client_results(local_client, remote_client, searcher.group_search_image_with_lookup)
    compare_client_results(local_client, remote_client, searcher.group_search_image_with_lookup_2)


def test_single_vector():
    fixture_points = generate_fixtures(num=200, vectors_sizes=text_vector_size)

    searcher = TestGroupSearcher()

    vectors_config = models.VectorParams(
        size=text_vector_size,
        distance=models.Distance.DOT,
    )

    local_client = init_local()
    init_client(local_client, fixture_points, vectors_config=vectors_config)

    remote_client = init_remote()
    init_client(remote_client, fixture_points, vectors_config=vectors_config)

    for group_size in (1, 5):
        searcher.group_size = group_size

        for i in range(100):
            query_filter = one_random_filter_please()

            try:
                compare_client_results(
                    local_client,
                    remote_client,
                    searcher.filter_group_search_text_single,
                    query_filter=query_filter,
                )
            except AssertionError as e:
                print(f"\nFailed with filter {query_filter}")
                raise e


def test_search_with_persistence():
    import tempfile

    fixture_points = generate_fixtures()
    searcher = TestGroupSearcher()
    with tempfile.TemporaryDirectory() as tmpdir:
        local_client = init_local(tmpdir)
        init_client(local_client, fixture_points)

        payload_update_filter = one_random_filter_please()
        local_client.set_payload(COLLECTION_NAME, {"test": f"test"}, payload_update_filter)

        local_client.close()
        local_client_2 = init_local(tmpdir)

        remote_client = init_remote()
        init_client(remote_client, fixture_points)

        remote_client.set_payload(COLLECTION_NAME, {"test": f"test"}, payload_update_filter)

        payload_update_filter = one_random_filter_please()
        local_client_2.set_payload(COLLECTION_NAME, {"test": "test2"}, payload_update_filter)
        remote_client.set_payload(COLLECTION_NAME, {"test": "test2"}, payload_update_filter)

        for i in range(10):
            query_filter = one_random_filter_please()
            try:
                compare_client_results(
                    local_client_2,
                    remote_client,
                    searcher.filter_group_search_text,
                    query_filter=query_filter,
                )
            except AssertionError as e:
                print(f"\nFailed with filter {query_filter}")
                raise e


def test_group_search_value_types():
    """Only strings and integers can become a group id, and a bad value drops the whole point.

    `GroupId::try_from` accepts nothing else, and the aggregator ignores a point as soon as one
    of its `group_by` values fails to convert. `search_groups` goes through the same code.
    """
    points = [
        models.PointStruct(id=1, vector=[1.0, 0.0], payload={"a": True}),
        models.PointStruct(id=2, vector=[2.0, 0.0], payload={"a": 1}),
        models.PointStruct(id=3, vector=[3.0, 0.0], payload={"a": False}),
        models.PointStruct(id=4, vector=[4.0, 0.0], payload={"a": 0}),
        models.PointStruct(id=5, vector=[5.0, 0.0], payload={"a": "1"}),
        models.PointStruct(id=6, vector=[6.0, 0.0], payload={"a": 1.5}),
        models.PointStruct(id=7, vector=[7.0, 0.0], payload={"a": None}),
        models.PointStruct(id=8, vector=[8.0, 0.0], payload={"b": "no such key"}),
        models.PointStruct(id=9, vector=[9.0, 0.0], payload={"a": [2, True]}),
        models.PointStruct(id=10, vector=[10.0, 0.0], payload={"a": [3, None]}),
        models.PointStruct(id=11, vector=[11.0, 0.0], payload={"a": [4, 5]}),
    ]
    # bools (1, 3), a float (6), a null (7) and a missing key (8) form no group. Points 9 and
    # 10 are dropped as a whole, values 2 and 3 included, because one unsupported value in the
    # array is enough; only 11 spreads a point over several groups. The expected type of every
    # group id is spelled out, since `False`/`0` and `True`/`1` are equal in python and a
    # leaked bool would otherwise hide behind the integer group
    expected_groups = {
        (int, 0, (4,)),
        (int, 1, (2,)),
        (int, 4, (11,)),
        (int, 5, (11,)),
        (str, "1", (5,)),
    }

    vectors_config = models.VectorParams(size=2, distance=models.Distance.DOT)

    local_client = init_local()
    init_client(local_client, points, vectors_config=vectors_config)

    remote_client = init_remote()
    init_client(remote_client, points, vectors_config=vectors_config)

    for client in (local_client, remote_client):
        result = client.query_points_groups(
            COLLECTION_NAME, group_by="a", query=[1.0, 0.0], limit=10, group_size=10
        )
        assert {
            (type(group.id), group.id, tuple(hit.id for hit in group.hits))
            for group in result.groups
        } == expected_groups


def test_group_lookup_matches_the_original_group_id():
    # Point requests accept several spellings of a UUID. Group ids are payload values,
    # and only the exact id of the returned document gets the lookup.
    doc_id = "7fc74851-4d32-42c3-a273-3075a2f78901"
    group_ids = [doc_id.upper(), doc_id.replace("-", ""), doc_id, 7, "7"]
    chunks = [
        models.PointStruct(id=i, vector=[float(i), 1.0], payload={"doc": key})
        for i, key in enumerate(group_ids)
    ]
    documents = [
        models.PointStruct(id=doc_id, vector=[1.0, 0.0]),
        models.PointStruct(id=7, vector=[0.0, 1.0]),
    ]
    config = models.VectorParams(size=2, distance=models.Distance.DOT)

    for client in (init_local(), init_remote()):
        init_client(client, chunks, vectors_config=config)
        init_client(
            client, documents, collection_name=LOOKUP_COLLECTION_NAME, vectors_config=config
        )
        result = client.query_points_groups(
            COLLECTION_NAME, group_by="doc", query=[1.0, 0.0], with_lookup=LOOKUP_COLLECTION_NAME
        )
        assert {g.id: g.lookup.id if g.lookup else None for g in result.groups} == {
            doc_id.upper(): None,
            doc_id.replace("-", ""): None,
            doc_id: doc_id,
            7: 7,
            "7": None,
        }


def test_group_by_array_index():
    """`group_by` paths with an array index, and values which are arrays themselves.

    The server fetches the group candidates with the path's indices widened to `[]` and reads
    the values as from the full payload, then unwraps every value one level if it is an array.
    So `m[1]` groups `{"m": [[1, 2], [3, 4]]}` by 3 and 4, and `m[]` by all four numbers.
    """
    points = [
        models.PointStruct(
            id=1,
            vector=[1.0, 0.0],
            payload={"arr": [{"x": "a"}, {"x": "b"}], "m": [[1, 2], [3, 4]]},
        ),
        models.PointStruct(
            id=2,
            vector=[2.0, 0.0],
            payload={"arr": [{"x": "c"}, {"x": ["d", "e"]}], "m": [[5], [6, True]]},
        ),
        models.PointStruct(
            id=3, vector=[3.0, 0.0], payload={"arr": [7, {"x": "f"}, [{"x": "g"}]], "m": [8]}
        ),
    ]
    # point 3's `arr[1]` is not an object and `arr[2]` holds an array; a bool in point 2's
    # `m[1]` drops the whole point for `m[1]` and `m[]`, but not for `m[0]`
    expected = {
        "arr[0].x": {("a", (1,)), ("c", (2,))},
        "arr[1].x": {("b", (1,)), ("d", (2,)), ("e", (2,)), ("f", (3,))},
        "arr[].x": {("a", (1,)), ("b", (1,)), ("c", (2,)), ("d", (2,)), ("e", (2,)), ("f", (3,))},
        "arr[2][0].x": {("g", (3,))},
        "m[0]": {(1, (1,)), (2, (1,)), (5, (2,)), (8, (3,))},
        "m[1]": {(3, (1,)), (4, (1,))},
        "m[]": {(1, (1,)), (2, (1,)), (3, (1,)), (4, (1,)), (8, (3,))},
        "m[][0]": {(1, (1,)), (3, (1,)), (5, (2,)), (6, (2,))},
    }
    major, minor, patch, dev = read_version()
    if not dev and None not in (major, minor, patch) and (major, minor, patch) < (1, 19, 2):
        # group_by on a path with an array index finds no groups before 1.19.2
        expected = {key: expected[key] for key in ("arr[].x", "m[]")}

    vectors_config = models.VectorParams(size=2, distance=models.Distance.DOT)

    local_client = init_local()
    init_client(local_client, points, vectors_config=vectors_config)

    remote_client = init_remote()
    init_client(remote_client, points, vectors_config=vectors_config)

    for group_by, expected_groups in expected.items():
        for client in (local_client, remote_client):
            result = client.query_points_groups(
                COLLECTION_NAME, group_by=group_by, query=[1.0, 0.0], limit=10, group_size=10
            )
            assert {
                (group.id, tuple(sorted(hit.id for hit in group.hits))) for group in result.groups
            } == expected_groups, group_by
