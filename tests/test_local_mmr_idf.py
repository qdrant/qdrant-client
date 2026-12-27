"""Offline regression tests for sparse MMR reranking with Modifier.IDF."""

from contextlib import closing

from qdrant_client import QdrantClient, models


def test_mmr_sparse_idf_ranks_high_idf_point_first():
    with closing(QdrantClient(":memory:")) as client:
        client.create_collection(
            "c1",
            sparse_vectors_config={
                "sp": models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
        )
        # Index 1 appears in 9/10 docs (low IDF); index 2 appears in 1/10 docs (high IDF).
        points = [
            models.PointStruct(
                id=i, vector={"sp": models.SparseVector(indices=[1], values=[2.0])}
            )
            for i in range(1, 10)
        ]
        points.append(
            models.PointStruct(
                id=10, vector={"sp": models.SparseVector(indices=[2], values=[1.0])}
            )
        )
        client.upsert("c1", points)

        query_vec = models.SparseVector(indices=[1, 2], values=[1.0, 1.0])
        plain = client.query_points("c1", query=query_vec, using="sp", limit=3).points
        mmr_pure_relevance = client.query_points(
            "c1",
            query=models.NearestQuery(
                nearest=query_vec,
                mmr=models.Mmr(diversity=0.0, candidates_limit=10),
            ),
            using="sp",
            limit=3,
        ).points
        mmr_diverse = client.query_points(
            "c1",
            query=models.NearestQuery(
                nearest=query_vec,
                mmr=models.Mmr(diversity=0.5, candidates_limit=10),
            ),
            using="sp",
            limit=3,
        ).points

        assert plain[0].id == 10
        assert mmr_pure_relevance[0].id == 10
        assert mmr_diverse[0].id == 10


def test_mmr_sparse_idf_respects_idf_corpus_filter():
    with closing(QdrantClient(":memory:")) as client:
        client.create_collection(
            "c2",
            sparse_vectors_config={
                "sp": models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
        )
        # In the global collection, index 1 is common (10 docs) and index 2 is rare (2 docs).
        # Inside tenant="a", index 2 appears in 2/3 docs while index 1 appears in 1/3 docs,
        # flipping which term has higher IDF.
        points = [
            models.PointStruct(
                id=1,
                vector={"sp": models.SparseVector(indices=[1], values=[1.0])},
                payload={"tenant": "a"},
            ),
            models.PointStruct(
                id=2,
                vector={"sp": models.SparseVector(indices=[2], values=[1.0])},
                payload={"tenant": "a"},
            ),
            models.PointStruct(
                id=3,
                vector={"sp": models.SparseVector(indices=[2], values=[1.0])},
                payload={"tenant": "a"},
            ),
        ] + [
            models.PointStruct(
                id=i,
                vector={"sp": models.SparseVector(indices=[1], values=[1.0])},
                payload={"tenant": "b"},
            )
            for i in range(4, 13)
        ]
        client.upsert("c2", points)

        tenant_a = models.Filter(
            must=[
                models.FieldCondition(key="tenant", match=models.MatchValue(value="a"))
            ]
        )
        query_vec = models.SparseVector(indices=[1, 2], values=[1.0, 1.0])
        search_params = models.SearchParams(idf=models.IdfCorpusParams(corpus=tenant_a))

        plain = client.query_points(
            "c2",
            query=query_vec,
            using="sp",
            query_filter=tenant_a,
            search_params=search_params,
            limit=3,
        ).points
        mmr = client.query_points(
            "c2",
            query=models.NearestQuery(
                nearest=query_vec,
                mmr=models.Mmr(diversity=0.0, candidates_limit=3),
            ),
            using="sp",
            query_filter=tenant_a,
            search_params=search_params,
            limit=3,
        ).points

        assert plain[0].id == 1
        assert mmr[0].id == 1
