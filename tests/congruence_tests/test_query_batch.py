import numpy as np
import pytest
from grpc import RpcError

from qdrant_client.client_base import QdrantBase
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.http.models import models
from tests.congruence_tests.test_common import (
    COLLECTION_NAME,
    code_vector_size,
    compare_client_results,
    generate_fixtures,
    image_vector_size,
    init_client,
    init_local,
    init_remote,
    text_vector_size,
    sparse_text_vector_size,
    generate_sparse_fixtures,
    sparse_vectors_config,
    generate_multivector_fixtures,
    multi_vector_config,
)
from tests.fixtures.points import generate_random_sparse_vector, generate_random_multivector
from tests.utils import read_version


class TestQueryBatchSearcher:
    __test__ = False

    def __init__(self):
        self.dense_vector_query_batch_text = []
        self.dense_vector_query_batch_image = []
        self.dense_vector_query_batch_code = []

        self.sparse_vector_query_batch_text = []
        self.sparse_vector_query_batch_image = []
        self.sparse_vector_query_batch_code = []

        self.multivector_query_batch_text = []
        self.multivector_query_batch_image = []
        self.multivector_query_batch_code = []

        for _ in range(4):
            self.dense_vector_query_batch_text.append(
                models.QueryRequest(
                    query=np.random.random(text_vector_size).tolist(),
                    prefetch=models.Prefetch(
                        query=np.random.random(text_vector_size).tolist(), limit=5, using="text"
                    ),
                    limit=5,
                    using="text",
                    with_payload=True,
                )
            )
            self.dense_vector_query_batch_image.append(
                models.QueryRequest(
                    query=np.random.random(image_vector_size).tolist(),
                    limit=5,
                    using="image",
                    with_payload=True,
                )
            )
            self.dense_vector_query_batch_code.append(
                models.QueryRequest(
                    query=np.random.random(code_vector_size).tolist(),
                    limit=5,
                    using="code",
                    with_payload=True,
                )
            )

            self.sparse_vector_query_batch_text.append(
                models.QueryRequest(
                    query=generate_random_sparse_vector(sparse_text_vector_size, density=0.3),
                    limit=5,
                    using="sparse-text",
                    with_payload=True,
                )
            )

            self.multivector_query_batch_text.append(
                models.QueryRequest(
                    query=generate_random_multivector(text_vector_size, 3),
                    limit=5,
                    using="multi-text",
                    with_payload=True,
                )
            )
            self.multivector_query_batch_image.append(
                models.QueryRequest(
                    query=generate_random_multivector(text_vector_size, 3),
                    limit=5,
                    using="multi-image",
                    with_payload=True,
                )
            )
            self.multivector_query_batch_code.append(
                models.QueryRequest(
                    query=generate_random_multivector(text_vector_size, 3),
                    limit=5,
                    using="multi-code",
                    with_payload=True,
                )
            )

        self.dense_vector_query_batch_text_dbsf = [
            models.QueryRequest(
                query=models.FusionQuery(fusion=models.Fusion.DBSF),
                prefetch=[
                    models.Prefetch(
                        query=np.random.random(text_vector_size).tolist(), using="text"
                    ),
                    models.Prefetch(
                        query=np.random.random(text_vector_size).tolist(), using="text"
                    ),
                ],
                with_payload=True,
            )
        ]

    def sparse_query_batch_text(self, client: QdrantBase) -> models.QueryResponse:
        return client.query_batch_points(
            collection_name=COLLECTION_NAME, requests=self.sparse_vector_query_batch_text
        )

    def multivec_query_batch_text(self, client: QdrantBase) -> models.QueryResponse:
        return client.query_batch_points(
            collection_name=COLLECTION_NAME, requests=self.multivector_query_batch_text
        )

    def dense_query_batch_text(self, client: QdrantBase) -> models.QueryResponse:
        return client.query_batch_points(
            collection_name=COLLECTION_NAME, requests=self.dense_vector_query_batch_text
        )

    def dense_query_batch_image(self, client: QdrantBase) -> models.QueryResponse:
        return client.query_batch_points(
            collection_name=COLLECTION_NAME, requests=self.dense_vector_query_batch_image
        )

    def dense_query_batch_code(self, client: QdrantBase) -> models.QueryResponse:
        return client.query_batch_points(
            collection_name=COLLECTION_NAME, requests=self.dense_vector_query_batch_code
        )

    @staticmethod
    def dense_query_batch_empty(client: QdrantBase) -> models.QueryResponse:
        return client.query_batch_points(collection_name=COLLECTION_NAME, requests=[])

    def dense_query_batch_dbsf_without_limit(self, client: QdrantBase) -> models.QueryResponse:
        return client.query_batch_points(
            collection_name=COLLECTION_NAME, requests=self.dense_vector_query_batch_text_dbsf
        )


# ---- TESTS  ---- #


def test_sparse_query_batch():
    fixture_points = generate_sparse_fixtures()

    searcher = TestQueryBatchSearcher()

    local_client = init_local()
    init_client(local_client, fixture_points, sparse_vectors_config=sparse_vectors_config)

    remote_client = init_remote()
    init_client(remote_client, fixture_points, sparse_vectors_config=sparse_vectors_config)

    compare_client_results(local_client, remote_client, searcher.sparse_query_batch_text)


def test_multivec_query_batch():
    fixture_points = generate_multivector_fixtures()

    searcher = TestQueryBatchSearcher()

    local_client = init_local()
    init_client(local_client, fixture_points, vectors_config=multi_vector_config)

    remote_client = init_remote()
    init_client(remote_client, fixture_points, vectors_config=multi_vector_config)

    compare_client_results(local_client, remote_client, searcher.multivec_query_batch_text)


@pytest.mark.parametrize("prefer_grpc", (False, True))
def test_dense_query_batch(prefer_grpc):
    fixture_points = generate_fixtures()

    searcher = TestQueryBatchSearcher()

    local_client = init_local()
    init_client(local_client, fixture_points)

    remote_client = init_remote(prefer_grpc=prefer_grpc)
    init_client(remote_client, fixture_points)

    compare_client_results(local_client, remote_client, searcher.dense_query_batch_text)
    compare_client_results(local_client, remote_client, searcher.dense_query_batch_image)
    compare_client_results(local_client, remote_client, searcher.dense_query_batch_code)
    compare_client_results(local_client, remote_client, searcher.dense_query_batch_empty)

    compare_client_results(
        local_client, remote_client, searcher.dense_query_batch_dbsf_without_limit
    )


@pytest.mark.parametrize("prefer_grpc", (False, True))
def test_query_batch_per_query_errors(prefer_grpc):
    major, minor, patch, dev = read_version()
    if not dev and None not in (major, minor, patch) and (major, minor, patch) < (1, 20, 5):
        pytest.skip("Per-query batch errors and prefetch scores are not in qdrant 1.20.4")

    fixture_points = generate_fixtures(10)

    local_client = init_local()
    init_client(local_client, fixture_points)

    remote_client = init_remote(prefer_grpc=prefer_grpc)
    init_client(remote_client, fixture_points)

    query_vector = np.random.random(text_vector_size).tolist()
    missing_id = 99  # fixture ids go from 0 to 9
    requests = [
        models.QueryRequest(query=missing_id, using="text"),
        models.QueryRequest(
            prefetch=models.Prefetch(query=missing_id, using="text"),
            query=models.FusionQuery(fusion=models.Fusion.RRF),
        ),
        # the sample takes all 10 points, so the result doesn't depend on which it picks;
        # sampling doesn't score points, so their prefetch scores are None
        models.QueryRequest(
            prefetch=models.Prefetch(
                query=models.SampleQuery(sample=models.Sample.RANDOM), limit=10
            ),
            query=query_vector,
            using="text",
            limit=3,
            with_prefetch_scores=True,
        ),
        models.QueryRequest(query=models.TextQuery(text="query"), using="unindexed"),
        models.QueryRequest(prefetch=models.Prefetch(query=query_vector, using="text")),
    ]

    def query_batch(client: QdrantBase) -> list[models.QueryResponse]:
        return client.query_batch_points(
            COLLECTION_NAME, requests, on_error=models.BatchErrorMode.QUERY
        )

    compare_client_results(local_client, remote_client, query_batch)

    # without fail_query one failing query fails the whole batch,
    # and a wrong vector size fails it even with fail_query
    for client in (local_client, remote_client):
        for on_error in (None, models.BatchErrorMode.BATCH):
            with pytest.raises((ValueError, UnexpectedResponse, RpcError)):
                client.query_batch_points(COLLECTION_NAME, requests, on_error=on_error)

        with pytest.raises((ValueError, UnexpectedResponse, RpcError)):
            client.query_batch_points(
                COLLECTION_NAME,
                [models.QueryRequest(query=[1.0], using="text")],
                on_error=models.BatchErrorMode.QUERY,
            )
