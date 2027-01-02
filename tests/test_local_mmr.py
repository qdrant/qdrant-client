"""Offline regression tests for local maximal marginal relevance reranking."""

from contextlib import closing
from unittest.mock import patch

import pytest

from qdrant_client import QdrantClient, models
from qdrant_client.local import local_collection


@pytest.mark.parametrize("sparse", [False, True])
def test_mmr_keeps_maximum_over_all_selected_points(sparse):
    def vector(x, y):
        if sparse:
            return models.SparseVector(indices=[0, 1], values=[x, y])
        return [x, y]

    with closing(QdrantClient(":memory:")) as client:
        client.create_collection(
            "points",
            vectors_config={}
            if sparse
            else {"v": models.VectorParams(size=2, distance=models.Distance.DOT)},
            sparse_vectors_config={"v": models.SparseVectorParams()} if sparse else None,
        )
        vectors = [vector(1.0, 0.0), vector(0.2, 1.0), vector(0.9, -1.0), vector(0.4, 0.1)]
        client.upsert(
            "points", [models.PointStruct(id=i, vector={"v": v}) for i, v in enumerate(vectors)]
        )
        query = models.NearestQuery(
            nearest=vector(1.0, 0.0), mmr=models.Mmr(diversity=0.75, candidates_limit=4)
        )

        # After 0 and 1, point 2 is dissimilar to 1 but still very close to 0.
        # Comparing only to the latest selection would put 2 ahead of 3.
        hits = client.query_points("points", using="v", query=query, limit=4).points
        assert [p.id for p in hits] == [0, 1, 3, 2]
        assert [p.score for p in hits] == pytest.approx([1.0, 0.2, 0.4, 0.9])
        assert all(p.vector is None for p in hits)
        page = client.query_points("points", using="v", query=query, limit=2, offset=1)
        assert page.points == hits[1:3]


def test_mmr_maxsim_scores_candidate_against_selected_point():
    with closing(QdrantClient(":memory:")) as client:
        client.create_collection(
            "points",
            vectors_config=models.VectorParams(
                size=2,
                distance=models.Distance.DOT,
                multivector_config=models.MultiVectorConfig(
                    comparator=models.MultiVectorComparator.MAX_SIM
                ),
            ),
        )
        client.upsert(
            "points",
            [
                models.PointStruct(id=0, vector=[[1.0, 0.0]]),
                models.PointStruct(id=1, vector=[[0.9, 0.0], [0.9, 0.0]]),
                models.PointStruct(id=2, vector=[[0.5, 0.0]]),
            ],
        )
        # MaxSim(1, 0) is 1.8, whereas MaxSim(0, 1) is 0.9 and would favor point 1.
        query = models.NearestQuery(
            nearest=[[1.0, 0.0]], mmr=models.Mmr(diversity=0.4, candidates_limit=3)
        )
        hits = client.query_points("points", query=query, limit=2).points
        assert [p.id for p in hits] == [0, 2]


def test_mmr_does_not_score_all_candidate_pairs():
    with closing(QdrantClient(":memory:")) as client:
        client.create_collection(
            "points", vectors_config=models.VectorParams(size=2, distance=models.Distance.DOT)
        )
        client.upsert(
            "points", [models.PointStruct(id=i, vector=[float(i), 1.0]) for i in range(20)]
        )
        query = models.NearestQuery(
            nearest=[1.0, 0.0], mmr=models.Mmr(diversity=0.75, candidates_limit=20)
        )
        with patch.object(
            local_collection,
            "calculate_distance_core",
            wraps=local_collection.calculate_distance_core,
        ) as score:
            hits = client.query_points("points", query=query, limit=2).points
        assert [p.id for p in hits] == [19, 0]
        # At most one relevance score and one comparison to the seed per candidate.
        assert sum(len(call.args[1]) for call in score.call_args_list) <= 2 * 20
