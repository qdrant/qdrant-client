"""Offline regressions for grouped MMR queries in local mode."""

from contextlib import closing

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


def test_non_mmr_grouping_still_orders_by_score():
    with closing(_client_with_points(UNIQUE_POINTS)) as client:
        result = client.query_points_groups(
            "docs", query=[1.0, 0.0], group_by="doc", limit=2, group_size=1
        )

        assert _group_hits(result) == [(0, [0]), (1, [1])]
