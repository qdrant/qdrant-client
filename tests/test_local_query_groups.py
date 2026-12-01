"""Offline regressions for local grouped query prefetch limits."""

from contextlib import closing

import pytest

from qdrant_client import QdrantClient, models


def _create_client(points: list[models.PointStruct]) -> QdrantClient:
    client = QdrantClient(":memory:")
    client.create_collection(
        "points",
        vectors_config={
            name: models.VectorParams(size=2, distance=models.Distance.DOT)
            for name in ("a", "b")
        },
    )
    client.upsert("points", points)
    return client


def test_grouped_query_keeps_prefetch_limits_when_groups_are_sufficient():
    points = [
        models.PointStruct(
            id=i,
            vector={"a": [a, 0.0], "b": [b, 0.0]},
            payload={"group": str(i)},
        )
        for i, (a, b) in enumerate([(1.0, 5.0), (5.0, 0.0), (4.0, 4.0), (2.0, 3.0)])
    ]
    with closing(_create_client(points)) as client:
        prefetch = [
            models.Prefetch(query=[1.0, 0.0], using=name, limit=3)
            for name in ("a", "b")
        ]
        query = models.RrfQuery(rrf=models.Rrf(weights=[1.0, 0.75]))

        top_point = client.query_points(
            "points", query=query, prefetch=prefetch, limit=1
        ).points[0]
        top_group = (
            client.query_points_groups(
                "points",
                query=query,
                prefetch=prefetch,
                group_by="group",
                group_size=1,
                limit=1,
            )
            .groups[0]
            .hits[0]
        )

        assert top_group.id == top_point.id
        assert [item.limit for item in prefetch] == [3, 3]


def test_grouped_query_expands_prefetch_when_initial_groups_are_insufficient():
    points = [
        models.PointStruct(
            id=i,
            vector={"a": [a, 0.0], "b": [b, 0.0]},
            payload={"group": group},
        )
        for i, (a, b, group) in enumerate(
            [(5.0, 5.0, "g0"), (4.0, 4.0, "g1"), (3.0, 3.0, "g2")]
        )
    ]
    with closing(_create_client(points)) as client:
        result = client.query_points_groups(
            "points",
            query=models.RrfQuery(rrf=models.Rrf(weights=[1.0, 1.0])),
            prefetch=[
                models.Prefetch(query=[1.0, 0.0], using=name, limit=1)
                for name in ("a", "b")
            ],
            group_by="group",
            group_size=1,
            limit=2,
        )

        assert [group.id for group in result.groups] == ["g0", "g1"]
        assert [[hit.id for hit in group.hits] for group in result.groups] == [[0], [1]]


def test_grouped_query_scales_prefetch_limits_by_group_size():
    points = [
        models.PointStruct(
            id=i,
            vector={"a": [a, 0.0], "b": [b, 0.0]},
            payload={"group": "g"},
        )
        for i, (a, b) in enumerate([(1.0, 5.0), (5.0, 0.0), (4.0, 4.0), (2.0, 3.0)])
    ]
    with closing(_create_client(points)) as client:
        prefetch = [
            models.Prefetch(query=[1.0, 0.0], using=name, limit=3)
            for name in ("a", "b")
        ]

        result = client.query_points_groups(
            "points",
            query=models.RrfQuery(rrf=models.Rrf(weights=[1.0, 0.75])),
            prefetch=prefetch,
            group_by="group",
            group_size=2,
            limit=1,
        )

        assert [hit.id for hit in result.groups[0].hits] == [1, 0]
        assert [hit.score for hit in result.groups[0].hits] == pytest.approx(
            [0.657895, 0.628571], abs=1e-6
        )
        assert [item.limit for item in prefetch] == [3, 3]


def test_grouped_query_defaults_omitted_root_prefetch_limit():
    points = [
        models.PointStruct(
            id=i,
            vector={"a": [a, 0.0], "b": [b, 0.0]},
            payload={"group": "g"},
        )
        for i, (a, b) in enumerate([(1.0, 5.0), (5.0, 0.0), (4.0, 4.0), (2.0, 3.0)])
    ]
    with closing(_create_client(points)) as client:
        query = models.RrfQuery(rrf=models.Rrf(weights=[1.0, 0.75]))

        def grouped(prefetch):
            return client.query_points_groups(
                "points",
                query=query,
                prefetch=prefetch,
                group_by="group",
                group_size=2,
                limit=1,
            )

        implicit = [
            models.Prefetch(query=[1.0, 0.0], using=name) for name in ("a", "b")
        ]
        explicit = [
            models.Prefetch(query=[1.0, 0.0], using=name, limit=10)
            for name in ("a", "b")
        ]

        assert grouped(implicit) == grouped(explicit)
        assert [hit.id for hit in grouped(implicit).groups[0].hits] == [1, 0]
        assert [item.limit for item in implicit] == [None, None]


def test_grouped_query_defaults_omitted_nested_prefetch_limit():
    points = [
        models.PointStruct(
            id=i,
            vector={"a": [a, 0.0], "b": [b, 0.0]},
            payload={"group": "g"},
        )
        for i, (a, b) in enumerate([(1.0, 5.0), (5.0, 0.0), (4.0, 4.0), (2.0, 3.0)])
    ]
    with closing(_create_client(points)) as client:
        query = models.RrfQuery(rrf=models.Rrf(weights=[1.0]))

        def grouped(child_limit):
            return client.query_points_groups(
                "points",
                query=query,
                prefetch=models.Prefetch(
                    query=models.RrfQuery(rrf=models.Rrf(weights=[1.0])),
                    limit=10,
                    prefetch=[
                        models.Prefetch(
                            query=[1.0, 0.0], using="b", limit=child_limit
                        )
                    ],
                ),
                group_by="group",
                group_size=2,
                limit=1,
            )

        assert grouped(None) == grouped(10)
        assert [hit.id for hit in grouped(None).groups[0].hits] == [0, 2]
