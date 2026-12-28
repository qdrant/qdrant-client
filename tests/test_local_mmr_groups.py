"""Offline regressions for grouped MMR queries in local mode."""

from contextlib import closing

import pytest

from qdrant_client import QdrantClient, models


def _client_with_points(points: list[models.PointStruct], distance=models.Distance.DOT):
    client = QdrantClient(":memory:")
    client.create_collection(
        "docs",
        vectors_config=models.VectorParams(size=2, distance=distance),
    )
    client.upsert("docs", points)
    return client


def _group_hits(
    result: models.GroupsResult,
) -> list[tuple[models.GroupId, list[models.ExtendedPointId]]]:
    return [(group.id, [hit.id for hit in group.hits]) for group in result.groups]


UNIQUE_POINTS = [
    models.PointStruct(id=0, vector=[4.0, 0.0], payload={"doc": 0}),
    models.PointStruct(id=1, vector=[3.0, 0.0], payload={"doc": 1}),
    models.PointStruct(id=2, vector=[2.0, 0.0], payload={"doc": 2}),
    models.PointStruct(id=3, vector=[1.0, 0.0], payload={"doc": 3}),
]

MULTI_POINTS = [
    models.PointStruct(id=0, vector=[4.0, 0.0], payload={"doc": "A"}),
    models.PointStruct(id=1, vector=[3.0, 0.0], payload={"doc": "A"}),
    models.PointStruct(id=2, vector=[2.0, 0.0], payload={"doc": "B"}),
    models.PointStruct(id=3, vector=[1.0, 0.0], payload={"doc": "B"}),
]


def test_ungrouped_mmr_keeps_default_and_explicit_candidate_pools():
    with closing(_client_with_points(UNIQUE_POINTS)) as client:
        default_query = models.NearestQuery(
            nearest=[1.0, 0.0],
            mmr=models.Mmr(diversity=0.7),
        )
        explicit_query = models.NearestQuery(
            nearest=[1.0, 0.0],
            mmr=models.Mmr(diversity=0.7, candidates_limit=4),
        )

        default_ids = [
            point.id for point in client.query_points("docs", query=default_query, limit=2).points
        ]
        explicit_ids = [
            point.id for point in client.query_points("docs", query=explicit_query, limit=2).points
        ]

        assert default_ids == [0, 1]
        assert explicit_ids == [0, 3]


def test_grouped_mmr_default_candidates_limit_matches_group_limit():
    with closing(_client_with_points(UNIQUE_POINTS)) as client:
        query = models.NearestQuery(
            nearest=[1.0, 0.0],
            mmr=models.Mmr(diversity=0.7),
        )
        result = client.query_points_groups(
            "docs", query=query, group_by="doc", limit=2, group_size=1
        )

        assert _group_hits(result) == [(0, [0]), (1, [1])]


def test_grouped_mmr_explicit_candidates_limit_orders_groups_by_score():
    with closing(_client_with_points(UNIQUE_POINTS)) as client:
        query = models.NearestQuery(
            nearest=[1.0, 0.0],
            mmr=models.Mmr(diversity=0.7, candidates_limit=4),
        )
        result = client.query_points_groups(
            "docs", query=query, group_by="doc", limit=3, group_size=1
        )

        # MMR selects 0, then 3, then 2. Groups are returned by best hit score.
        assert _group_hits(result) == [(0, [0]), (2, [2]), (3, [3])]


def test_grouped_mmr_multi_point_groups_default_candidates_limit():
    with closing(_client_with_points(MULTI_POINTS)) as client:
        query = models.NearestQuery(
            nearest=[1.0, 0.0],
            mmr=models.Mmr(diversity=0.7),
        )
        result = client.query_points_groups(
            "docs", query=query, group_by="doc", limit=2, group_size=2
        )

        assert _group_hits(result) == [("A", [0, 1]), ("B", [2, 3])]


def test_grouped_mmr_multi_point_groups_explicit_candidates_limit():
    with closing(_client_with_points(MULTI_POINTS)) as client:
        query = models.NearestQuery(
            nearest=[1.0, 0.0],
            mmr=models.Mmr(diversity=0.7, candidates_limit=4),
        )
        result = client.query_points_groups(
            "docs", query=query, group_by="doc", limit=2, group_size=2
        )

        # Hits inside a group follow score order, not MMR selection order.
        assert _group_hits(result) == [("A", [0, 1]), ("B", [2, 3])]


def test_grouped_mmr_fills_groups_after_candidate_pool_is_exhausted():
    with closing(_client_with_points(MULTI_POINTS)) as client:
        query = models.NearestQuery(
            nearest=[1.0, 0.0],
            mmr=models.Mmr(diversity=0.7, candidates_limit=3),
        )
        result = client.query_points_groups(
            "docs", query=query, group_by="doc", limit=2, group_size=2
        )

        # The first nearest window is points 0, 1 and 2. Group B still needs
        # point 3, which the follow-up group fill has to pick up.
        assert _group_hits(result) == [("A", [0, 1]), ("B", [2, 3])]


def _points_by_doc(docs: list) -> list[models.PointStruct]:
    """Points ordered by decreasing similarity to [1, 0]."""
    return [
        models.PointStruct(id=i, vector=[float(len(docs) - i), 0.0], payload={"doc": doc})
        for i, doc in enumerate(docs)
    ]


# Expected groups in the three tests below were produced by a Qdrant v1.21.0 server.
@pytest.mark.parametrize(
    "docs, expected",
    [
        ([1, "A"], [(1, [0]), ("A", [1])]),
        # The server requires a point to match the ids of both types when it fills groups, so
        # points 10 and 11 are skipped, while points 12 and 13 are added to both groups.
        (
            [1, "A", *(f"x{i}" for i in range(8)), 1, "A", [1, "A"], [1, "A"]],
            [(1, [0, 12, 13]), ("A", [1, 12, 13])],
        ),
    ],
)
def test_grouped_mmr_fills_mixed_type_groups(docs, expected):
    with closing(_client_with_points(_points_by_doc(docs))) as client:
        query = models.NearestQuery(nearest=[1.0, 0.0], mmr=models.Mmr(diversity=0.7))
        result = client.query_points_groups(
            "docs", query=query, group_by="doc", limit=2, group_size=3
        )

        assert _group_hits(result) == expected


def test_grouped_mmr_excludes_full_groups_of_mixed_types():
    docs = [1, 1, "A", "A", [1, "A"], [1, "A"], [1, "B"], "B", "C"]
    with closing(_client_with_points(_points_by_doc(docs))) as client:
        query = models.NearestQuery(
            nearest=[1.0, 0.0],
            mmr=models.Mmr(diversity=0.7, candidates_limit=2),
        )
        result = client.query_points_groups(
            "docs", query=query, group_by="doc", limit=4, group_size=2
        )

        assert _group_hits(result) == [(1, [0, 1]), ("A", [2, 3]), ("B", [6, 7]), ("C", [8])]


def test_grouped_mmr_keeps_fetching_when_all_found_groups_are_full():
    with closing(_client_with_points(_points_by_doc(["A"] * 8))) as client:
        query = models.NearestQuery(
            nearest=[1.0, 0.0],
            mmr=models.Mmr(diversity=0.7, candidates_limit=8),
        )
        result = client.query_points_groups(
            "docs", query=query, group_by="doc", limit=2, group_size=2
        )

        # MMR selects 0 and 5 among the first hits, which already fill the only group. The
        # better scored point 1 is only found by the following requests.
        assert _group_hits(result) == [("A", [0, 1])]


def test_non_mmr_grouping_still_orders_by_score():
    with closing(_client_with_points(UNIQUE_POINTS)) as client:
        result = client.query_points_groups(
            "docs", query=[1.0, 0.0], group_by="doc", limit=2, group_size=1
        )

        assert _group_hits(result) == [(0, [0]), (1, [1])]
