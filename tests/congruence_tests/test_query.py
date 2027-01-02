from typing import Callable, Any

from grpc import RpcError
import numpy as np
import pytest

from qdrant_client import QdrantClient
from qdrant_client.client_base import QdrantBase
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.http.models import models, GroupsResult
from tests.congruence_tests.test_common import (
    NUM_VECTORS,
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
    sparse_image_vector_size,
    generate_sparse_fixtures,
    sparse_vectors_config,
    generate_multivector_fixtures,
    multi_vector_config,
    has_near_tie_at_limit,
)
from tests.fixtures.expressions import one_random_expression_please
from tests.fixtures.filters import one_random_filter_please
from tests.fixtures.payload import random_real_word
from tests.fixtures.points import (
    generate_random_sparse_vector,
    generate_random_multivector,
)
from tests.utils import read_version

SECONDARY_COLLECTION_NAME = "congruence_secondary_collection"


class TestSimpleSearcher:
    __test__ = False

    def __init__(self):
        # group by
        self.group_by = "city.geo"
        self.group_size = 3
        self.limit = 2  # number of groups

        # dense query vectors
        self.dense_vector_query_text = np.random.random(text_vector_size).tolist()
        self.dense_vector_query_text_bis = list(self.dense_vector_query_text)
        # keep the shift small: in grouped queries the server rescores only its top prefetch
        # candidates, while local mode rescores all points
        self.dense_vector_query_text_bis[0] += 0.1  # slightly different vector
        self.dense_vector_query_image = np.random.random(image_vector_size).tolist()
        self.dense_vector_query_code = np.random.random(code_vector_size).tolist()

        # sparse query vectors
        self.sparse_vector_query_text = generate_random_sparse_vector(
            sparse_text_vector_size, density=0.3
        )
        self.sparse_vector_query_image = generate_random_sparse_vector(
            sparse_image_vector_size, density=0.2
        )
        self.sparse_vector_feedback_text = generate_random_sparse_vector(
            sparse_text_vector_size, density=0.2
        )
        self.sparse_vector_feedback_image = generate_random_sparse_vector(
            sparse_image_vector_size, density=0.2
        )

        # multivector query vectors
        self.multivector_query_text = generate_random_multivector(text_vector_size, 3)
        self.multivector_query_image = generate_random_multivector(image_vector_size, 3)
        self.multivector_query_code = generate_random_multivector(code_vector_size, 3)

    def sparse_query_text(self, client: QdrantBase) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            query=self.sparse_vector_query_text,
            using="sparse-text",
            with_payload=True,
            limit=10,
        )

    def multivec_query_text(self, client: QdrantBase) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            query=self.multivector_query_text,
            using="multi-text",
            with_payload=True,
            limit=10,
        )

    def multivec_query_code(self, client: QdrantBase) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            query=self.multivector_query_code,
            using="multi-code",
            with_payload=True,
            limit=10,
        )

    def dense_query_text(self, client: QdrantBase) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            query=self.dense_vector_query_text,
            using="text",
            with_payload=True,
            limit=10,
        )

    def dense_query_text_np_array(self, client: QdrantBase) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            query=np.array(self.dense_vector_query_text),
            using="text",
            with_payload=True,
            limit=10,
        )

    @classmethod
    def dense_query_text_by_id(cls, client: QdrantBase) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            query=1,
            using="text",
            with_payload=True,
            limit=10,
        )

    def dense_query_image(self, client: QdrantBase) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            query=self.dense_vector_query_image,
            using="image",
            with_payload=True,
            limit=10,
        )

    def dense_query_code(self, client: QdrantBase) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            query=self.dense_vector_query_code,
            using="code",
            with_payload=True,
            limit=10,
        )

    def dense_query_text_offset(self, client: QdrantBase) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            query=self.dense_vector_query_text,
            using="text",
            with_payload=True,
            limit=10,
            offset=10,
        )

    def dense_query_text_with_vector(self, client: QdrantBase) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            query=self.dense_vector_query_text,
            using="text",
            with_payload=True,
            with_vectors=True,
            limit=10,
            offset=10,
        )

    def dense_query_score_threshold(self, client: QdrantBase) -> list[models.ScoredPoint]:
        res1 = client.query_points(
            collection_name=COLLECTION_NAME,
            query=self.dense_vector_query_text,
            using="text",
            with_payload=True,
            limit=10,
            score_threshold=0.9,
        ).points

        res2 = client.query_points(
            collection_name=COLLECTION_NAME,
            query=self.dense_vector_query_text,
            using="text",
            with_payload=True,
            limit=10,
            score_threshold=0.95,
        ).points

        res3 = client.query_points(
            collection_name=COLLECTION_NAME,
            query=self.dense_vector_query_text,
            using="text",
            with_payload=True,
            limit=10,
            score_threshold=0.1,
        ).points

        return res1 + res2 + res3

    def dense_query_text_select_payload(self, client: QdrantBase) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            query=self.dense_vector_query_text,
            using="text",
            with_payload=("text_array", "nested.id"),
            limit=10,
        )

    def dense_payload_exclude(self, client: QdrantBase) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            query=self.dense_vector_query_text,
            using="text",
            with_payload=models.PayloadSelectorExclude(exclude=["text_array", "nested.id"]),
            limit=10,
        )

    def dense_query_image_select_vector(self, client: QdrantBase) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            query=self.dense_vector_query_image,
            using="image",
            with_payload=False,
            with_vectors=("image", "code"),
            limit=10,
        )

    def dense_query_group(self, client: QdrantBase) -> GroupsResult:
        return client.query_points_groups(
            collection_name=COLLECTION_NAME,
            query=self.dense_vector_query_text,
            using="text",
            group_by=self.group_by,
            group_size=self.group_size,
            limit=self.limit,
            with_payload=models.PayloadSelectorInclude(include=[self.group_by]),
        )

    def dense_query_group_with_lookup(self, client: QdrantBase) -> GroupsResult:
        return client.query_points_groups(
            collection_name=COLLECTION_NAME,
            query=self.dense_vector_query_text,
            using="text",
            group_by=self.group_by,
            group_size=self.group_size,
            limit=self.limit,
            with_payload=models.PayloadSelectorInclude(include=[self.group_by]),
            with_lookup=SECONDARY_COLLECTION_NAME,
        )

    def dense_query_group_with_lookup_from(self, client: QdrantBase) -> GroupsResult:
        return client.query_points_groups(
            collection_name=COLLECTION_NAME,
            query=1,
            using="text",
            group_by=self.group_by,
            group_size=self.group_size,
            limit=self.limit,
            with_payload=models.PayloadSelectorInclude(include=[self.group_by]),
            lookup_from=models.LookupLocation(collection=SECONDARY_COLLECTION_NAME, vector="text"),
        )

    def filter_dense_query_group(
        self, client: QdrantBase, query_filter: models.Filter
    ) -> GroupsResult:
        return client.query_points_groups(
            collection_name=COLLECTION_NAME,
            query=self.dense_vector_query_text,
            query_filter=query_filter,
            using="text",
            group_by=self.group_by,
            group_size=self.group_size,
            limit=self.limit,
            with_payload=True,
        )

    def dense_queries_rescore_group(self, client: QdrantBase) -> GroupsResult:
        return client.query_points_groups(
            collection_name=COLLECTION_NAME,
            prefetch=[
                models.Prefetch(
                    query=self.dense_vector_query_text,
                    using="text",
                    limit=20,
                ),
            ],
            # slightly different vector for rescoring because group_by is not super accurate with rescoring
            query=self.dense_vector_query_text_bis,
            using="text",
            with_payload=models.PayloadSelectorInclude(include=[self.group_by]),
            group_by=self.group_by,
            group_size=self.group_size,
            limit=self.limit,
        )

    def dense_queries_rescore_group_single_prefetch(self, client: QdrantBase) -> GroupsResult:
        return client.query_points_groups(
            collection_name=COLLECTION_NAME,
            prefetch=models.Prefetch(
                query=self.dense_vector_query_text,
                prefetch=[
                    models.Prefetch(query=self.dense_vector_query_text, using="text", limit=30)
                ],
                using="text",
                limit=20,
            ),
            # slightly different vector for rescoring because group_by is not super accurate with rescoring
            query=self.dense_vector_query_text_bis,
            using="text",
            with_payload=models.PayloadSelectorInclude(include=[self.group_by]),
            group_by=self.group_by,
            group_size=self.group_size,
            limit=self.limit,
        )

    def dense_query_lookup_from_group(
        self, client: QdrantBase, lookup_from: models.LookupLocation
    ) -> GroupsResult:
        return client.query_points_groups(
            collection_name=COLLECTION_NAME,
            query=models.RecommendQuery(
                recommend=models.RecommendInput(positive=[1, 2], negative=[3, 4])
            ),
            using="text",
            lookup_from=lookup_from,
            group_by=self.group_by,
            group_size=self.group_size,
            limit=self.limit,
        )

    def dense_query_group_prefetch_by_id(self, client: QdrantBase) -> GroupsResult:
        # a bare point id is a valid prefetch query in grouped queries too
        # local mode lifts prefetch limits in grouped queries, the same query on every level
        # keeps the server's top prefetch candidates equal to local's full scan
        return client.query_points_groups(
            collection_name=COLLECTION_NAME,
            prefetch=models.Prefetch(query=1, using="text", limit=20),
            query=1,
            using="text",
            with_payload=models.PayloadSelectorInclude(include=[self.group_by]),
            group_by=self.group_by,
            group_size=self.group_size,
            limit=self.limit,
        )

    def dense_query_group_nested_prefetch_by_id(self, client: QdrantBase) -> GroupsResult:
        return client.query_points_groups(
            collection_name=COLLECTION_NAME,
            prefetch=models.Prefetch(
                prefetch=models.Prefetch(query=1, using="text", limit=30),
                query=1,
                using="text",
                limit=20,
            ),
            query=1,
            using="text",
            with_payload=models.PayloadSelectorInclude(include=[self.group_by]),
            group_by=self.group_by,
            group_size=self.group_size,
            limit=self.limit,
        )

    def dense_query_group_sibling_prefetch_by_id(self, client: QdrantBase) -> GroupsResult:
        # point 1's own vector makes it the top hit of the plain prefetch, unless the id mentioned
        # by its sibling excludes it there too
        vector = client.retrieve(COLLECTION_NAME, [1], with_vectors=["text"])[0].vector["text"]
        return client.query_points_groups(
            collection_name=COLLECTION_NAME,
            prefetch=[
                models.Prefetch(query=1, using="text", limit=20),
                models.Prefetch(query=vector, using="text", limit=20),
            ],
            query=vector,
            using="text",
            with_payload=models.PayloadSelectorInclude(include=[self.group_by]),
            group_by=self.group_by,
            group_size=self.group_size,
            limit=self.limit,
        )

    def dense_query_group_prefetch_by_id_lookup_from(
        self, client: QdrantBase, lookup_from: models.LookupLocation
    ) -> GroupsResult:
        # the id is looked up in another collection, so the point with the same id is not excluded
        return client.query_points_groups(
            collection_name=COLLECTION_NAME,
            prefetch=models.Prefetch(query=1, using="text", limit=20, lookup_from=lookup_from),
            query=1,
            using="text",
            lookup_from=lookup_from,
            with_payload=models.PayloadSelectorInclude(include=[self.group_by]),
            group_by=self.group_by,
            group_size=self.group_size,
            limit=self.limit,
        )

    def filter_dense_query_text(
        self, client: QdrantBase, query_filter: models.Filter
    ) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            query=self.dense_vector_query_text,
            using="text",
            query_filter=query_filter,
            with_payload=True,
            limit=10,
        )

    def filter_dense_query_text_single(
        self, client: QdrantBase, query_filter: models.Filter
    ) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            query=self.dense_vector_query_text,
            query_filter=query_filter,
            with_payload=True,
            with_vectors=True,
            limit=10,
        )

    @classmethod
    def filter_query_scroll(
        cls, client: QdrantBase, query_filter: models.Filter
    ) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            using="text",
            query_filter=query_filter,
            with_payload=True,
            with_vectors=True,
            limit=10,
        )

    def dense_query_rrf(self, client: QdrantBase) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=[
                models.Prefetch(
                    query=self.dense_vector_query_text,
                    using="text",
                )
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            with_payload=True,
            limit=10,
        )

    def dense_query_parametrized_rrf(self, client: QdrantBase) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=[
                models.Prefetch(
                    query=self.dense_vector_query_text,
                    using="text",
                )
            ],
            query=models.RrfQuery(rrf=models.Rrf(k=10)),
            with_payload=True,
            limit=10,
        )

    def dense_query_weighted_rrf(self, client: QdrantBase) -> models.QueryResponse:
        # with 3:1 weights, text rank 3 ties with code rank 1; limit=2 keeps all scores distinct
        return client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=[
                models.Prefetch(query=self.dense_vector_query_text, using="text", limit=2),
                models.Prefetch(query=self.dense_vector_query_code, using="code", limit=2),
            ],
            query=models.RrfQuery(rrf=models.Rrf(weights=[3.0, 1.0])),
            with_payload=True,
            limit=4,
        )

    def dense_query_rrf_plain_prefetch(self, client: QdrantBase) -> models.QueryResponse:
        # dense_query_rrf has a list of prefetches, here we have just a prefetch
        return client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=models.Prefetch(
                query=self.dense_vector_query_text,
                using="text",
            ),
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            with_payload=True,
            limit=10,
        )

    def dense_query_dbsf(self, client: QdrantBase) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=[
                models.Prefetch(
                    query=self.dense_vector_query_text,
                    using="text",
                ),
                models.Prefetch(query=self.dense_vector_query_code, using="code"),
            ],
            query=models.FusionQuery(fusion=models.Fusion.DBSF),
            with_payload=True,
            limit=10,
        )

    def dense_query_dbsf_query(self, client: QdrantBase) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=[
                models.Prefetch(query=self.dense_vector_query_text, using="text"),
                models.Prefetch(query=self.dense_vector_query_code, using="code"),
            ],
            query=models.DbsfQuery(dbsf=models.Dbsf()),
            with_payload=True,
            limit=10,
        )

    def dense_query_weighted_dbsf(self, client: QdrantBase) -> models.QueryResponse:
        # small prefetch limits leave points found by only one prefetch,
        # the nested prefetch adds a nested prefetch score
        return client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=[
                models.Prefetch(
                    query=self.dense_vector_query_code,
                    using="code",
                    limit=5,
                    prefetch=models.Prefetch(
                        query=self.dense_vector_query_text, using="text", limit=20
                    ),
                ),
                models.Prefetch(query=self.dense_vector_query_image, using="image", limit=5),
            ],
            query=models.DbsfQuery(dbsf=models.Dbsf(weights=[2.0, 0.5])),
            with_prefetch_scores=True,
            with_payload=True,
            limit=10,
        )

    def dense_query_rrf_score_threshold(self, client: QdrantBase) -> list[models.ScoredPoint]:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=[
                models.Prefetch(
                    query=self.dense_vector_query_text,
                    using="text",
                )
            ],
            query=models.RrfQuery(rrf=models.Rrf(k=1)),
            with_payload=True,
            limit=10,
            score_threshold=0.25,  # should return 3 results: 1.0, 0.5, 0.3(3)
        ).points

    def dense_query_formula_score_threshold(self, client: QdrantBase) -> list[models.ScoredPoint]:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=[
                models.Prefetch(
                    query=self.dense_vector_query_text,
                    using="text",
                )
            ],
            # 2.0 for the matching points, 1.0 for the others
            query=models.FormulaQuery(
                formula=models.SumExpression(
                    sum=[1.0, models.HasIdCondition(has_id=list(range(NUM_VECTORS // 2)))]
                )
            ),
            with_payload=True,
            limit=10,
            score_threshold=1.0,
        ).points

    def deep_dense_queries_rrf(self, client: QdrantBase) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=[
                models.Prefetch(
                    query=self.dense_vector_query_code,
                    using="code",
                    limit=30,
                    prefetch=[
                        models.Prefetch(
                            query=self.dense_vector_query_image,
                            using="image",
                            limit=40,
                            prefetch=[
                                models.Prefetch(
                                    query=self.dense_vector_query_text,
                                    using="text",
                                    limit=50,
                                )
                            ],
                        )
                    ],
                )
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            with_payload=True,
            limit=10,
        )

    def deep_dense_queries_dbsf(self, client: QdrantBase) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=[
                models.Prefetch(
                    query=self.dense_vector_query_code,
                    using="code",
                    limit=30,
                    prefetch=[
                        models.Prefetch(
                            query=self.dense_vector_query_image,
                            using="image",
                            limit=40,
                            prefetch=[
                                models.Prefetch(
                                    query=self.dense_vector_query_text,
                                    using="text",
                                    limit=50,
                                )
                            ],
                        )
                    ],
                )
            ],
            query=models.FusionQuery(fusion=models.Fusion.DBSF),
            with_payload=True,
            limit=10,
        )

    def dense_queries_rescore(self, client: QdrantBase) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=[
                models.Prefetch(
                    query=self.dense_vector_query_text,
                    using="text",
                ),
                models.Prefetch(
                    query=self.dense_vector_query_code,
                    using="code",
                ),
            ],
            query=self.dense_vector_query_image,
            using="image",
            with_payload=True,
            limit=10,
        )

    def dense_deep_queries_rescore(self, client: QdrantBase) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=[
                models.Prefetch(
                    query=self.dense_vector_query_code,
                    using="code",
                    limit=30,
                    prefetch=[
                        models.Prefetch(
                            query=self.dense_vector_query_image,
                            using="image",
                            limit=40,
                            prefetch=[
                                models.Prefetch(
                                    query=self.dense_vector_query_text,
                                    using="text",
                                    limit=50,
                                )
                            ],
                        )
                    ],
                )
            ],
            query=self.dense_vector_query_image,
            using="image",
            with_payload=True,
            limit=10,
        )

    def dense_queries_prefetch_filtered(
        self, client: QdrantBase, query_filter: models.Filter
    ) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=[
                models.Prefetch(
                    query=self.dense_vector_query_text,
                    using="text",
                    filter=query_filter,
                ),
                models.Prefetch(
                    query=self.dense_vector_query_code,
                    using="code",
                    filter=query_filter,
                ),
            ],
            query=self.dense_vector_query_image,
            using="image",
            with_payload=True,
            limit=10,
        )

    def dense_queries_root_filtered_prefetch(
        self, client: QdrantBase, query_filter: models.Filter
    ) -> models.QueryResponse:
        # prefetch limits are deliberately small: the filter has to be applied together with
        # each prefetch, not to the results of the fusion
        return client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=[
                models.Prefetch(
                    query=self.dense_vector_query_text,
                    using="text",
                    limit=5,
                ),
                models.Prefetch(
                    query=self.dense_vector_query_code,
                    using="code",
                    limit=5,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            query_filter=query_filter,
            with_payload=True,
            limit=10,
        )

    def dense_queries_root_filtered_prefetch_formula(
        self, client: QdrantBase, query_filter: models.Filter
    ) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=[
                models.Prefetch(
                    query=self.dense_vector_query_text,
                    using="text",
                    limit=5,
                ),
            ],
            query=models.FormulaQuery(formula=models.MultExpression(mult=["$score", 1.0])),
            query_filter=query_filter,
            with_payload=True,
            limit=10,
        )

    def dense_queries_root_and_prefetch_filtered(
        self,
        client: QdrantBase,
        query_filter: models.Filter,
        prefetch_filter: models.Filter,
    ) -> models.QueryResponse:
        # the root filter is merged into the one of the prefetch clause by clause
        return client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=[
                models.Prefetch(
                    query=self.dense_vector_query_text,
                    using="text",
                    filter=prefetch_filter,
                    limit=5,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            query_filter=query_filter,
            with_payload=True,
            limit=10,
        )

    def deep_dense_queries_root_filtered_prefetch(
        self, client: QdrantBase, query_filter: models.Filter
    ) -> models.QueryResponse:
        # the root filter has to reach the leaves of the prefetch tree
        return client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=[
                models.Prefetch(
                    query=self.dense_vector_query_code,
                    using="code",
                    limit=5,
                    prefetch=[
                        models.Prefetch(
                            query=self.dense_vector_query_text,
                            using="text",
                            limit=10,
                        )
                    ],
                )
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            query_filter=query_filter,
            with_payload=True,
            limit=10,
        )

    def dense_queries_prefetch_score_threshold(self, client: QdrantBase) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=[
                models.Prefetch(
                    query=self.dense_vector_query_text, using="text", score_threshold=0.9
                ),
                models.Prefetch(
                    query=self.dense_vector_query_code,
                    using="code",
                    score_threshold=0.1,
                ),
            ],
            query=self.dense_vector_query_image,
            using="image",
            with_payload=True,
            limit=10,
        )

    def dense_queries_prefetch_parametrized(
        self, client: QdrantBase, search_params: models.SearchParams
    ) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=[
                models.Prefetch(
                    query=self.dense_vector_query_text, using="text", params=search_params
                ),
            ],
            query=self.dense_vector_query_image,
            using="image",
            with_payload=True,
            limit=10,
        )

    def dense_queries_parametrized(
        self, client: QdrantBase, search_params: models.SearchParams
    ) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            query=self.dense_vector_query_image,
            using="image",
            limit=10,
            search_params=search_params,
        )

    @classmethod
    def query_scroll_offset(cls, client: QdrantBase) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            with_payload=True,
            limit=10,
            offset=10,
        )

    def dense_queries_orderby(self, client: QdrantBase) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=[
                models.Prefetch(
                    query=self.dense_vector_query_text,
                    using="text",
                ),
                models.Prefetch(
                    query=self.dense_vector_query_code,
                    using="code",
                ),
            ],
            query=models.OrderByQuery(
                order_by="rand_digit",
            ),
            with_payload=True,
            limit=10,
        )

    def deep_dense_queries_orderby(self, client: QdrantBase) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=[
                models.Prefetch(
                    query=self.dense_vector_query_code,
                    using="code",
                    limit=30,
                    prefetch=[
                        models.Prefetch(
                            query=self.dense_vector_query_image,
                            using="image",
                            limit=40,
                            prefetch=[
                                models.Prefetch(
                                    query=self.dense_vector_query_text,
                                    using="text",
                                    limit=50,
                                )
                            ],
                        )
                    ],
                )
            ],
            query=models.OrderByQuery(
                order_by="rand_digit",
            ),
            with_payload=True,
            limit=10,
        )

    def dense_queries_prefetch_offset(self, client: QdrantBase) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=[
                models.Prefetch(query=self.dense_vector_query_code, using="code", limit=30),
                models.Prefetch(query=self.dense_vector_query_text, using="text", limit=30),
            ],
            query=models.NearestQuery(nearest=self.dense_vector_query_image),
            using="image",
            with_payload=True,
            offset=10,
            limit=10,
        )

    def dense_query_prefetch_by_id(self, client: QdrantBase) -> models.QueryResponse:
        # a bare point id is a valid prefetch query, just like a bare vector
        return client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=models.Prefetch(query=1, using="text", limit=10),
            query=self.dense_vector_query_text,
            using="text",
            with_payload=True,
            limit=10,
        )

    def dense_query_nested_prefetch_by_id(self, client: QdrantBase) -> models.QueryResponse:
        # a bare point id has to be resolved at every level of the prefetch tree
        return client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=models.Prefetch(
                prefetch=models.Prefetch(query=2, using="text", limit=10),
                query=1,
                using="text",
                limit=5,
            ),
            query=self.dense_vector_query_text,
            using="text",
            with_payload=True,
            limit=10,
        )

    def dense_query_sibling_prefetch_by_id(self, client: QdrantBase) -> models.QueryResponse:
        # an id mentioned in one prefetch is excluded from its siblings too, here from a
        # prefetch without a query, which scrolls in id order and would return point 1
        return client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=[
                models.Prefetch(query=1, using="text", limit=10),
                models.Prefetch(limit=10),
            ],
            query=self.dense_vector_query_text,
            using="text",
            with_payload=True,
            limit=20,  # all prefetched points, so point 1 would show up if it got through
        )

    def dense_query_prefetch_by_id_lookup_from(
        self, client: QdrantBase, lookup_from: models.LookupLocation
    ) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=models.Prefetch(query=1, using="text", limit=10, lookup_from=lookup_from),
            query=self.dense_vector_query_text,
            using="text",
            with_payload=True,
            limit=10,
        )

    def dense_query_text_nested_prefetch(self, client: QdrantBase) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=[
                models.Prefetch(
                    prefetch=models.Prefetch(query=self.dense_vector_query_text, using="text"),
                    query=self.dense_vector_query_text,
                    using="text",
                ),
            ],
            query=self.dense_vector_query_text,
            using="text",
        )

    def dense_query_text_nested_single_prefetch(self, client: QdrantBase) -> models.QueryResponse:
        # a single prefetch object instead of a list of one: the nested prefetch must only feed
        # the prefetch it belongs to, it is not an extra source of the root query
        return client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=models.Prefetch(
                prefetch=models.Prefetch(
                    query=self.dense_vector_query_text,
                    using="text",
                    limit=10,
                ),
                query=self.dense_vector_query_code,
                using="code",
                limit=5,
            ),
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            with_payload=True,
            limit=10,
        )

    def dense_query_text_nested_single_prefetch_rescore(
        self, client: QdrantBase
    ) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=models.Prefetch(
                prefetch=models.Prefetch(
                    query=self.dense_vector_query_text,
                    using="text",
                    limit=10,
                ),
                query=self.dense_vector_query_code,
                using="code",
                limit=5,
            ),
            query=self.dense_vector_query_text,
            using="text",
            with_payload=True,
            limit=10,
        )

    @classmethod
    def dense_recommend_image(cls, client: QdrantBase) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            query=models.RecommendQuery(
                recommend=models.RecommendInput(
                    positive=[10],
                )
            ),
            with_payload=True,
            limit=10,
            using="image",
        )

    @classmethod
    def dense_many_recommend(cls, client: QdrantBase) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            query=models.RecommendQuery(
                recommend=models.RecommendInput(
                    positive=[10, 19],
                )
            ),
            with_payload=True,
            limit=10,
            using="image",
        )

    @classmethod
    def dense_discovery_image(cls, client: QdrantBase) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            query=models.DiscoverQuery(
                discover=models.DiscoverInput(
                    target=10,
                    context=models.ContextPair(positive=11, negative=19),
                )
            ),
            with_payload=True,
            limit=10,
            using="image",
        )

    @classmethod
    def dense_many_discover(cls, client: QdrantBase) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            query=models.DiscoverQuery(
                discover=models.DiscoverInput(
                    target=10,
                    context=[
                        models.ContextPair(positive=11, negative=19),
                        models.ContextPair(positive=12, negative=20),
                    ],
                )
            ),
            with_payload=True,
            limit=10,
            using="image",
        )

    @classmethod
    def dense_context_image(cls, client: QdrantBase, limit: int) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            query=models.ContextQuery(context=models.ContextPair(positive=11, negative=19)),
            with_payload=True,
            limit=limit,
            using="image",
        )

    @classmethod
    def dense_query_lookup_from(
        cls, client: QdrantBase, lookup_from: models.LookupLocation
    ) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            query=models.RecommendQuery(
                recommend=models.RecommendInput(positive=[1, 2], negative=[3, 4])
            ),
            using="text",
            limit=10,
            lookup_from=lookup_from,
        )

    @classmethod
    def relevance_feedback_query_lookup_from(
        cls, client: QdrantBase, lookup_from: models.LookupLocation
    ) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            query=models.RelevanceFeedbackQuery(
                relevance_feedback=models.RelevanceFeedbackInput(
                    target=1,
                    feedback=[
                        models.FeedbackItem(example=2, score=0.9),
                        models.FeedbackItem(example=3, score=0.1),
                    ],
                    strategy=models.NaiveFeedbackStrategy(
                        naive=models.NaiveFeedbackStrategyParams(a=0.5, b=1.0, c=0.7)
                    ),
                )
            ),
            using="text",
            limit=10,
            lookup_from=lookup_from,
        )

    @classmethod
    def no_query_no_prefetch(cls, client: QdrantBase) -> models.QueryResponse:
        return client.query_points(collection_name=COLLECTION_NAME, limit=10)

    @classmethod
    def random_query(cls, client: QdrantBase) -> models.QueryResponse:
        result = client.query_points(
            collection_name=COLLECTION_NAME,
            query=models.SampleQuery(sample=models.Sample.RANDOM),
            limit=100,
        )

        # sort to be able to compare
        result.points.sort(key=lambda point: point.id)

        return result

    @classmethod
    def random_query_offset(cls, client: QdrantBase) -> models.QueryResponse:
        result = client.query_points(
            collection_name=COLLECTION_NAME,
            query=models.SampleQuery(sample=models.Sample.RANDOM),
            limit=100,
            offset=10,
        )  # make sure that offset does not affect the number of points in the result

        # sort to be able to compare
        result.points.sort(key=lambda point: point.id)

        return result

    @classmethod
    def random_query_prefetch_offset(cls, client: QdrantBase) -> int:
        # with prefetches the offset applies: 15 of the 20 candidates are skipped, 5 are left.
        # The sample differs between clients, so only the number of points is comparable
        return len(
            client.query_points(
                collection_name=COLLECTION_NAME,
                prefetch=models.Prefetch(query=1, using="text", limit=20),
                query=models.SampleQuery(sample=models.Sample.RANDOM),
                limit=10,
                offset=15,
            ).points
        )

    @staticmethod
    def score_boosting(
        client: QdrantBase, formula: models.FormulaQuery, point_id: int
    ) -> models.QueryResponse | str:
        def comparable_error(exception: Exception):
            non_finite_message = "produced a non-finite number"
            too_long_non_finite_message_end = "...'"
            math_domain_error_message = "math domain error"
            unexpected_type_message = "in the payload and/or in the formula defaults"

            if (
                non_finite_message in str(exception)
                or math_domain_error_message in str(exception)  # local mode
                or str(exception).endswith(
                    too_long_non_finite_message_end
                )  # remote abrupt traceback
            ):
                # 0^-5 causes non-finite in core, math domain error in local mode
                return non_finite_message
            elif unexpected_type_message in str(exception):
                return unexpected_type_message
            raise exception

        prefetch = models.Prefetch(
            filter=models.Filter(must=[models.HasIdCondition(has_id=[point_id])]),
            limit=1,
            using="text",
        )

        try:
            result = client.query_points(
                collection_name=COLLECTION_NAME,
                prefetch=prefetch,
                query=formula,
                limit=1,
            )
        except ValueError as e:  # local mode error
            return comparable_error(e)
        except UnexpectedResponse as e:  # rest error
            return comparable_error(e)
        except RpcError as e:  # grpc error
            return comparable_error(e)

        return result

    def default_mmr_query(self, client: QdrantBase) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            query=models.NearestQuery(
                nearest=self.dense_vector_query_text,
                mmr=models.Mmr(),
            ),
            using="text",
            limit=10,
        )

    def mmr_query_parametrized(self, client: QdrantBase) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            query=models.NearestQuery(
                nearest=self.dense_vector_query_text,
                mmr=models.Mmr(diversity=0.3, candidates_limit=30),
            ),
            using="text",
            limit=10,
        )

    def mmr_query_parametrized_offset(
        self, client: QdrantBase, offset: int
    ) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            query=models.NearestQuery(
                nearest=self.dense_vector_query_text,
                mmr=models.Mmr(diversity=0.3, candidates_limit=30),
            ),
            using="text",
            limit=10,
            offset=offset,
        )

    def default_mmr_query_offset(self, client: QdrantBase, offset: int) -> models.QueryResponse:
        # `candidates_limit` defaults to `limit`, so the candidate pool runs out before
        # `limit + offset` picks are made and the page is short. Core behaves the same way.
        return client.query_points(
            collection_name=COLLECTION_NAME,
            query=models.NearestQuery(
                nearest=self.dense_vector_query_text,
                mmr=models.Mmr(),
            ),
            using="text",
            limit=10,
            offset=offset,
        )

    def mmr_query_parametrized_score_threshold(self, client: QdrantBase) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            query=models.NearestQuery(
                nearest=self.dense_vector_query_text,
                mmr=models.Mmr(diversity=0.3, candidates_limit=30),
            ),
            using="text",
            score_threshold=0.9,
            limit=10,
        )

    def mmr_query_parametrized_dot(self, client: QdrantBase) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            query=models.NearestQuery(
                nearest=self.dense_vector_query_image,
                mmr=models.Mmr(diversity=0.3, candidates_limit=30),
            ),
            using="image",
            limit=10,
        )

    def mmr_query_parametrized_dot_score_threshold(
        self, client: QdrantBase
    ) -> models.QueryResponse:
        result = client.query_points(
            collection_name=COLLECTION_NAME,
            query=models.NearestQuery(
                nearest=self.dense_vector_query_image,
                mmr=models.Mmr(diversity=0.3, candidates_limit=30),
            ),
            using="image",
            score_threshold=30.0,
            limit=10,
        )
        return result

    def mmr_query_parametrized_euclid(self, client: QdrantBase) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            query=models.NearestQuery(
                nearest=self.dense_vector_query_code,
                mmr=models.Mmr(diversity=0.3, candidates_limit=30),
            ),
            using="code",
            limit=10,
        )

    def mmr_query_parametrized_euclid_score_threshold(
        self, client: QdrantBase
    ) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            query=models.NearestQuery(
                nearest=self.dense_vector_query_code,
                mmr=models.Mmr(diversity=0.3, candidates_limit=30),
            ),
            score_threshold=3.0,
            using="code",
            limit=10,
        )

    def relevance_feedback_query(self, client: QdrantBase) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            query=models.RelevanceFeedbackQuery(
                relevance_feedback=models.RelevanceFeedbackInput(
                    target=self.dense_vector_query_text,
                    feedback=[
                        models.FeedbackItem(example=1, score=0.9),
                        models.FeedbackItem(example=2, score=0.8),
                        models.FeedbackItem(example=3, score=0.7),
                        models.FeedbackItem(example=4, score=0.6),
                    ],
                    strategy=models.NaiveFeedbackStrategy(
                        naive=models.NaiveFeedbackStrategyParams(a=0.5, b=1.0, c=0.7)
                    ),
                )
            ),
            using="text",
            with_payload=True,
            limit=10,
        )

    def relevance_feedback_query_euclid(self, client: QdrantBase) -> models.QueryResponse:
        # `code` is a euclid vector. Feedback scores come from the internal core
        # distance, which is oriented higher-is-better whatever the metric, so the
        # results still have to come back best-first instead of farthest-first.
        return client.query_points(
            collection_name=COLLECTION_NAME,
            query=models.RelevanceFeedbackQuery(
                relevance_feedback=models.RelevanceFeedbackInput(
                    target=self.dense_vector_query_code,
                    feedback=[
                        models.FeedbackItem(example=1, score=0.9),
                        models.FeedbackItem(example=2, score=0.8),
                        models.FeedbackItem(example=3, score=0.7),
                        models.FeedbackItem(example=4, score=0.6),
                    ],
                    strategy=models.NaiveFeedbackStrategy(
                        naive=models.NaiveFeedbackStrategyParams(a=0.5, b=1.0, c=0.7)
                    ),
                )
            ),
            using="code",
            with_payload=True,
            limit=10,
        )

    def sparse_relevance_feedback_query_text(self, client: QdrantBase) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            query=models.RelevanceFeedbackQuery(
                relevance_feedback=models.RelevanceFeedbackInput(
                    target=self.sparse_vector_query_text,
                    feedback=[
                        models.FeedbackItem(example=1, score=0.9),
                        models.FeedbackItem(example=self.sparse_vector_feedback_text, score=0.8),
                        models.FeedbackItem(example=3, score=0.7),
                        models.FeedbackItem(example=4, score=0.6),
                    ],
                    strategy=models.NaiveFeedbackStrategy(
                        naive=models.NaiveFeedbackStrategyParams(a=0.5, b=1.5, c=0.7)
                    ),
                )
            ),
            using="sparse-text",
            with_payload=True,
            limit=10,
        )

    def sparse_relevance_feedback_query_image(self, client: QdrantBase) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            query=models.RelevanceFeedbackQuery(
                relevance_feedback=models.RelevanceFeedbackInput(
                    target=self.sparse_vector_query_image,
                    feedback=[
                        models.FeedbackItem(example=1, score=0.9),
                        models.FeedbackItem(example=self.sparse_vector_feedback_image, score=0.8),
                        models.FeedbackItem(example=3, score=0.7),
                        models.FeedbackItem(example=4, score=0.6),
                    ],
                    strategy=models.NaiveFeedbackStrategy(
                        naive=models.NaiveFeedbackStrategyParams(a=0.5, b=1.5, c=0.7)
                    ),
                )
            ),
            using="sparse-image",
            with_payload=True,
            limit=10,
        )

    def multivec_relevance_feedback_query_text(self, client: QdrantBase) -> models.QueryResponse:
        # `multi-text` is a cosine MAX_SIM multivector, so the target and the feedback
        # examples are scored against the points with MaxSim instead of a dense similarity
        return client.query_points(
            collection_name=COLLECTION_NAME,
            query=models.RelevanceFeedbackQuery(
                relevance_feedback=models.RelevanceFeedbackInput(
                    target=self.multivector_query_text,
                    feedback=[
                        models.FeedbackItem(example=1, score=0.9),
                        models.FeedbackItem(example=2, score=0.8),
                        models.FeedbackItem(example=3, score=0.7),
                        models.FeedbackItem(example=4, score=0.6),
                    ],
                    strategy=models.NaiveFeedbackStrategy(
                        naive=models.NaiveFeedbackStrategyParams(a=0.5, b=1.0, c=0.7)
                    ),
                )
            ),
            using="multi-text",
            with_payload=True,
            limit=10,
        )

    def multivec_relevance_feedback_query_code(self, client: QdrantBase) -> models.QueryResponse:
        # `multi-code` is a euclid MAX_SIM multivector: the results have to come back
        # best-first, as for the dense euclid feedback query
        return client.query_points(
            collection_name=COLLECTION_NAME,
            query=models.RelevanceFeedbackQuery(
                relevance_feedback=models.RelevanceFeedbackInput(
                    target=self.multivector_query_code,
                    feedback=[
                        models.FeedbackItem(example=1, score=0.9),
                        models.FeedbackItem(example=2, score=0.8),
                        models.FeedbackItem(example=3, score=0.7),
                        models.FeedbackItem(example=4, score=0.6),
                    ],
                    strategy=models.NaiveFeedbackStrategy(
                        naive=models.NaiveFeedbackStrategyParams(a=0.5, b=1.0, c=0.7)
                    ),
                )
            ),
            using="multi-code",
            with_payload=True,
            limit=10,
        )


def group_by_keys():
    keys = [
        "maybe",
        "rand_digit",
        "two_words",
        "city.name",
        "maybe_null",
        "id",
        "nested_array[]",
    ]
    major, minor, patch, dev = read_version()
    if not dev and None not in (major, minor, patch) and (major, minor, patch) < (1, 19, 2):
        return keys  # group_by on a path with an array index finds no groups before 1.19.2
    return keys + ["two_words[0]", "nested.array[0].word", "nested_array[0]"]


def init_clients(fixture_points, **kwargs) -> tuple[QdrantClient, QdrantClient, QdrantClient]:
    local_client = init_local()
    http_client = init_remote()
    grpc_client = init_remote(prefer_grpc=True)

    init_client(local_client, fixture_points, **kwargs)
    init_client(http_client, fixture_points, **kwargs)

    return local_client, http_client, grpc_client


def compare_clients_results(
    local_client: QdrantClient,
    http_client: QdrantClient,
    grpc_client: QdrantClient,
    foo: Callable[[QdrantBase, Any], Any],
    **kwargs: Any,
):
    # Compare each transport against the local client: local mode is exact and always returns the
    # best answers, while server group-by is best-effort and its fill varies between identical
    # requests, so one remote result can't bound the other
    local_result = []

    def foo_local_once(client: QdrantBase, **kw: Any) -> Any:
        # local mode is the slow side, query it once for both comparisons
        if client is local_client:
            if not local_result:
                local_result.append(foo(client, **kw))
            return local_result[0]
        return foo(client, **kw)

    compare_client_results(local_client, http_client, foo_local_once, **kwargs)
    compare_client_results(local_client, grpc_client, foo_local_once, **kwargs)


# ---- TESTS  ---- #


def test_dense_query_lookup_from_another_collection():
    fixture_points = generate_fixtures(10)

    secondary_collection_points = generate_fixtures(10)

    searcher = TestSimpleSearcher()

    local_client, http_client, grpc_client = init_clients(fixture_points)

    init_client(local_client, secondary_collection_points, SECONDARY_COLLECTION_NAME)
    init_client(http_client, secondary_collection_points, SECONDARY_COLLECTION_NAME)

    lookup_from = models.LookupLocation(collection=SECONDARY_COLLECTION_NAME, vector="text")
    for query in (searcher.dense_query_lookup_from, searcher.relevance_feedback_query_lookup_from):
        compare_clients_results(
            local_client, http_client, grpc_client, query, lookup_from=lookup_from
        )


def test_dense_query_lookup_from_negative():
    fixture_points = generate_fixtures()

    secondary_collection_points = generate_fixtures(10)

    local_client = init_local()
    init_client(local_client, fixture_points)
    init_client(local_client, secondary_collection_points, SECONDARY_COLLECTION_NAME)

    remote_client = init_remote()
    init_client(remote_client, fixture_points)
    init_client(remote_client, secondary_collection_points, SECONDARY_COLLECTION_NAME)

    lookup_from = models.LookupLocation(collection="i-do-not-exist", vector="text")
    with pytest.raises(ValueError, match="Collection i-do-not-exist not found"):
        local_client.query_points(
            collection_name=COLLECTION_NAME,
            query=models.RecommendQuery(
                recommend=models.RecommendInput(positive=[1, 2], negative=[3, 4])
            ),
            using="text",
            limit=10,
            lookup_from=lookup_from,
        )
    with pytest.raises(UnexpectedResponse, match="Not found: Collection"):
        remote_client.query_points(
            collection_name=COLLECTION_NAME,
            query=models.RecommendQuery(
                recommend=models.RecommendInput(positive=[1, 2], negative=[3, 4])
            ),
            using="text",
            limit=10,
            lookup_from=lookup_from,
        )

    lookup_from = models.LookupLocation(
        collection=SECONDARY_COLLECTION_NAME, vector="i-do-not-exist"
    )
    with pytest.raises(ValueError, match="Vector i-do-not-exist not found"):
        local_client.query_points(
            collection_name=COLLECTION_NAME,
            query=models.RecommendQuery(
                recommend=models.RecommendInput(positive=[1, 2], negative=[3, 4])
            ),
            using="text",
            limit=10,
            lookup_from=lookup_from,
        )
    with pytest.raises(UnexpectedResponse, match="Not existing vector name error"):
        remote_client.query_points(
            collection_name=COLLECTION_NAME,
            query=models.RecommendQuery(
                recommend=models.RecommendInput(positive=[1, 2], negative=[3, 4])
            ),
            using="text",
            limit=10,
            lookup_from=lookup_from,
        )


def test_no_query_no_prefetch():
    major, minor, patch, dev = read_version()
    if not dev and None not in (major, minor, patch) and (major, minor, patch) < (1, 10, 1):
        pytest.skip("Works as of version 1.10.1")

    fixture_points = generate_fixtures()

    searcher = TestSimpleSearcher()

    local_client, http_client, grpc_client = init_clients(fixture_points)

    compare_clients_results(local_client, http_client, grpc_client, searcher.no_query_no_prefetch)
    compare_clients_results(http_client, grpc_client, grpc_client, searcher.no_query_no_prefetch)

    compare_clients_results(local_client, http_client, grpc_client, searcher.query_scroll_offset)
    compare_clients_results(http_client, grpc_client, grpc_client, searcher.query_scroll_offset)


def test_dense_query_prefetch_by_id():
    fixture_points = generate_fixtures()

    searcher = TestSimpleSearcher()

    local_client, http_client, grpc_client = init_clients(fixture_points)

    for query in (
        searcher.dense_query_prefetch_by_id,
        searcher.dense_query_nested_prefetch_by_id,
        searcher.dense_query_sibling_prefetch_by_id,
    ):
        compare_clients_results(local_client, http_client, grpc_client, query)


def test_dense_query_prefetch_by_id_lookup_from_another_collection():
    fixture_points = generate_fixtures(10)

    secondary_collection_points = generate_fixtures(10)

    searcher = TestSimpleSearcher()

    local_client, http_client, grpc_client = init_clients(fixture_points)

    init_client(local_client, secondary_collection_points, SECONDARY_COLLECTION_NAME)
    init_client(http_client, secondary_collection_points, SECONDARY_COLLECTION_NAME)

    compare_clients_results(
        local_client,
        http_client,
        grpc_client,
        searcher.dense_query_prefetch_by_id_lookup_from,
        lookup_from=models.LookupLocation(collection=SECONDARY_COLLECTION_NAME, vector="text"),
    )


def test_dense_query_nested_prefetch():
    fixture_points = generate_fixtures()

    searcher = TestSimpleSearcher()

    local_client, http_client, grpc_client = init_clients(fixture_points)

    compare_clients_results(
        local_client, http_client, grpc_client, searcher.dense_query_text_nested_prefetch
    )


def test_dense_query_nested_single_prefetch():
    fixture_points = generate_fixtures()

    searcher = TestSimpleSearcher()

    local_client, http_client, grpc_client = init_clients(fixture_points)

    for query in (
        searcher.dense_query_text_nested_single_prefetch,
        searcher.dense_query_text_nested_single_prefetch_rescore,
    ):
        compare_clients_results(local_client, http_client, grpc_client, query)


def test_dense_query_filtered_prefetch():
    fixture_points = generate_fixtures()

    searcher = TestSimpleSearcher()

    local_client, http_client, grpc_client = init_clients(fixture_points)

    for i in range(100):
        query_filter = one_random_filter_please()
        try:
            compare_clients_results(
                local_client,
                http_client,
                grpc_client,
                searcher.dense_queries_prefetch_filtered,
                query_filter=query_filter,
            )
        except AssertionError as e:
            # a near-tie at a prefetch's default limit of 10 can keep a different candidate on
            # each side, and rescoring by the image vector can rank it anywhere. Neither side is
            # wrong there, so skip the attempt; 100 of them make it a matter of time
            if any(
                has_near_tie_at_limit(local_client, query, using, 10, query_filter)
                for using, query in (
                    ("text", searcher.dense_vector_query_text),
                    ("code", searcher.dense_vector_query_code),
                )
            ):
                continue
            print(f"\nAttempt {i} failed with filter {query_filter}")
            raise e


def test_dense_query_root_filtered_prefetch():
    fixture_points = generate_fixtures()

    searcher = TestSimpleSearcher()

    local_client, http_client, grpc_client = init_clients(fixture_points)

    for i in range(10):
        query_filter = one_random_filter_please()
        prefetch_filter = one_random_filter_please()
        queries = [
            (searcher.dense_queries_root_filtered_prefetch, {}),
            (searcher.dense_queries_root_filtered_prefetch_formula, {}),
            (searcher.deep_dense_queries_root_filtered_prefetch, {}),
            (
                searcher.dense_queries_root_and_prefetch_filtered,
                {"prefetch_filter": prefetch_filter},
            ),
        ]
        for query, extra_kwargs in queries:
            try:
                compare_clients_results(
                    local_client,
                    http_client,
                    grpc_client,
                    query,
                    query_filter=query_filter,
                    **extra_kwargs,
                )
            except AssertionError as e:
                print(f"\nAttempt {i} of {query.__name__} failed with filter {query_filter}")
                raise e


def test_dense_query_prefetch_score_threshold():
    fixture_points = generate_fixtures()

    searcher = TestSimpleSearcher()

    local_client, http_client, grpc_client = init_clients(fixture_points)

    compare_clients_results(
        local_client, http_client, grpc_client, searcher.dense_queries_prefetch_score_threshold
    )


def test_dense_query_prefetch_parametrized():
    fixture_points = generate_fixtures()

    searcher = TestSimpleSearcher()

    local_client, http_client, grpc_client = init_clients(fixture_points)

    compare_clients_results(
        local_client,
        http_client,
        grpc_client,
        searcher.dense_queries_prefetch_parametrized,
        search_params={"exact": True},
    )
    compare_clients_results(
        local_client,
        http_client,
        grpc_client,
        searcher.dense_queries_prefetch_parametrized,
        search_params={"hnsw_ef": 128},
    )
    compare_clients_results(
        local_client,
        http_client,
        grpc_client,
        searcher.dense_queries_prefetch_parametrized,
        search_params={"indexed_only": True},
    )
    compare_clients_results(
        local_client,
        http_client,
        grpc_client,
        searcher.dense_queries_prefetch_parametrized,
        search_params={"quantization": {"ignore": True, "rescore": True, "oversampling": 2.0}},
    )


def test_dense_query_parametrized():
    fixture_points = generate_fixtures()

    searcher = TestSimpleSearcher()

    local_client, http_client, grpc_client = init_clients(fixture_points)

    compare_clients_results(
        local_client,
        http_client,
        grpc_client,
        searcher.dense_queries_parametrized,
        search_params={"exact": True},
    )
    compare_clients_results(
        local_client,
        http_client,
        grpc_client,
        searcher.dense_queries_parametrized,
        search_params={
            "hnsw_ef": 128,
            "indexed_only": True,
            "quantization": {"ignore": True, "rescore": True, "oversampling": 2.0},
        },
    )


def test_sparse_query():
    fixture_points = generate_sparse_fixtures()

    searcher = TestSimpleSearcher()

    local_client, http_client, grpc_client = init_clients(
        fixture_points, sparse_vectors_config=sparse_vectors_config
    )

    compare_clients_results(local_client, http_client, grpc_client, searcher.sparse_query_text)


def test_multivec_query():
    fixture_points = generate_multivector_fixtures()

    searcher = TestSimpleSearcher()

    local_client, http_client, grpc_client = init_clients(
        fixture_points, vectors_config=multi_vector_config
    )

    compare_clients_results(local_client, http_client, grpc_client, searcher.multivec_query_text)
    compare_clients_results(local_client, http_client, grpc_client, searcher.multivec_query_code)


def test_dense_query():
    fixture_points = generate_fixtures()

    searcher = TestSimpleSearcher()

    local_client, http_client, grpc_client = init_clients(fixture_points)
    compare_clients_results(local_client, http_client, grpc_client, searcher.dense_query_text)
    compare_clients_results(local_client, http_client, grpc_client, searcher.dense_query_image)
    compare_clients_results(local_client, http_client, grpc_client, searcher.dense_query_code)
    compare_clients_results(
        local_client, http_client, grpc_client, searcher.dense_query_text_offset
    )
    compare_clients_results(
        local_client, http_client, grpc_client, searcher.dense_query_text_with_vector
    )
    compare_clients_results(
        local_client, http_client, grpc_client, searcher.dense_query_score_threshold
    )
    compare_clients_results(
        local_client, http_client, grpc_client, searcher.dense_query_text_select_payload
    )
    compare_clients_results(
        local_client, http_client, grpc_client, searcher.dense_query_image_select_vector
    )
    compare_clients_results(local_client, http_client, grpc_client, searcher.dense_payload_exclude)
    compare_clients_results(
        local_client, http_client, grpc_client, searcher.dense_queries_prefetch_offset
    )

    for i in range(100):
        query_filter = one_random_filter_please()
        try:
            compare_clients_results(
                local_client,
                http_client,
                grpc_client,
                searcher.filter_dense_query_text,
                query_filter=query_filter,
            )
            compare_clients_results(
                local_client,
                http_client,
                grpc_client,
                searcher.filter_query_scroll,
                query_filter=query_filter,
            )
        except AssertionError as e:
            print(f"\nFailed with filter {query_filter}")
            raise e


def test_dense_query_score_threshold_boundary():
    def query_score_threshold(
        client: QdrantBase, query: models.Query, thresholds: list[float]
    ) -> list[list[models.ScoredPoint]]:
        return [
            client.query_points(
                collection_name=COLLECTION_NAME,
                query=query,
                limit=10,
                score_threshold=threshold,
                with_payload=False,
            ).points
            for threshold in thresholds
        ]

    recommend = models.RecommendQuery(
        recommend=models.RecommendInput(
            positive=[[0.5, 0.0]], strategy=models.RecommendStrategy.SUM_SCORES
        )
    )
    discover = models.DiscoverQuery(
        discover=models.DiscoverInput(
            target=[1.0, 0.0],
            context=[models.ContextPair(positive=[1.0, 0.0], negative=[-1.0, 0.0])],
        )
    )

    # Vectors are picked so that every score is exactly representable in float32,
    # which makes the equality boundary reproducible on both sides. Each threshold is
    # equal to the score of one of the points: that point must be dropped, since a
    # threshold keeps only strictly better scores.
    cases = [
        # distance, vectors, query, thresholds
        # nearest queries are scored by the metric itself
        (
            models.Distance.COSINE,
            [[1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [-1.0, 0.0]],
            [1.0, 0.0],
            [1.0, 0.0, -1.0],
        ),
        (models.Distance.DOT, [[2.0, 0.0], [1.0, 0.0], [0.5, 0.0]], [1.0, 0.0], [2.0, 1.0, 0.5]),
        (
            models.Distance.EUCLID,
            [[0.5, 0.0], [1.0, 0.0], [2.0, 0.0]],
            [0.0, 0.0],
            [0.5, 1.0, 2.0],
        ),
        (
            models.Distance.MANHATTAN,
            [[0.5, 0.0], [1.0, 0.0], [2.0, 0.0]],
            [0.0, 0.0],
            [0.5, 1.0, 2.0],
        ),
        # recommend and discovery score higher-is-better whatever the metric is, and
        # the threshold follows the direction of the scores, not the metric's one
        (
            models.Distance.DOT,
            [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]],
            recommend,
            [1.5, 1.0, 0.5, 0.0],
        ),
        (
            models.Distance.EUCLID,
            [[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]],
            recommend,
            [-0.25, -2.25],
        ),
        (
            models.Distance.COSINE,
            [[1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [-1.0, 0.0]],
            discover,
            [1.75, 0.5, -0.75],
        ),
    ]

    for distance, vectors, query, thresholds in cases:
        fixture_points = [
            models.PointStruct(id=idx, vector=vector)
            for idx, vector in enumerate(vectors, start=1)
        ]

        local_client, http_client, grpc_client = init_clients(
            fixture_points,
            vectors_config=models.VectorParams(size=len(vectors[0]), distance=distance),
        )

        try:
            compare_clients_results(
                local_client,
                http_client,
                grpc_client,
                query_score_threshold,
                query=query,
                thresholds=thresholds,
            )
        except AssertionError as e:
            print(f"\nFailed with distance {distance} and query {type(query).__name__}")
            raise e


def test_dense_query_orderby():
    fixture_points = generate_fixtures(200)

    searcher = TestSimpleSearcher()

    local_client, http_client, grpc_client = init_clients(fixture_points)

    http_client.create_payload_index(
        COLLECTION_NAME, "rand_digit", models.PayloadSchemaType.INTEGER, wait=True
    )

    compare_clients_results(local_client, http_client, grpc_client, searcher.dense_queries_orderby)
    compare_clients_results(
        local_client, http_client, grpc_client, searcher.deep_dense_queries_orderby
    )


def test_dense_query_recommend():
    fixture_points = generate_fixtures()

    searcher = TestSimpleSearcher()

    local_client, http_client, grpc_client = init_clients(fixture_points)

    compare_clients_results(local_client, http_client, grpc_client, searcher.dense_recommend_image)
    compare_clients_results(local_client, http_client, grpc_client, searcher.dense_many_recommend)


def test_dense_query_rescore():
    fixture_points = generate_fixtures()

    searcher = TestSimpleSearcher()

    local_client, http_client, grpc_client = init_clients(fixture_points)

    compare_clients_results(local_client, http_client, grpc_client, searcher.dense_queries_rescore)
    compare_clients_results(
        local_client, http_client, grpc_client, searcher.dense_deep_queries_rescore
    )


def test_dense_query_fusion():
    fixture_points = generate_fixtures()

    searcher = TestSimpleSearcher()

    local_client, http_client, grpc_client = init_clients(fixture_points)

    compare_clients_results(local_client, http_client, grpc_client, searcher.dense_query_rrf)
    compare_clients_results(
        local_client, http_client, grpc_client, searcher.dense_query_rrf_plain_prefetch
    )
    compare_clients_results(local_client, http_client, grpc_client, searcher.dense_query_dbsf)
    compare_clients_results(
        local_client, http_client, grpc_client, searcher.deep_dense_queries_rrf
    )
    compare_clients_results(
        local_client, http_client, grpc_client, searcher.deep_dense_queries_dbsf
    )
    compare_clients_results(
        local_client, http_client, grpc_client, searcher.dense_query_parametrized_rrf
    )
    compare_clients_results(
        local_client, http_client, grpc_client, searcher.dense_query_weighted_rrf
    )
    # rrf scores depend only on ranks, compare_clients_results doesn't check which ids got them
    local_points = searcher.dense_query_weighted_rrf(local_client).points
    for client in (http_client, grpc_client):
        remote_points = searcher.dense_query_weighted_rrf(client).points
        assert [p.id for p in remote_points] == [p.id for p in local_points]


def test_score_equal_to_threshold_is_dropped():
    major, minor, patch, dev = read_version()
    if not dev and None not in (major, minor, patch) and (major, minor, patch) < (1, 21, 1):
        pytest.skip("Fusion and formula queries keep scores equal to the threshold before 1.21.1")

    fixture_points = generate_fixtures()

    searcher = TestSimpleSearcher()

    local_client, http_client, grpc_client = init_clients(fixture_points)

    compare_clients_results(
        local_client, http_client, grpc_client, searcher.dense_query_rrf_score_threshold
    )
    compare_clients_results(
        local_client, http_client, grpc_client, searcher.dense_query_formula_score_threshold
    )


def test_dense_query_dbsf_with_prefetch_scores():
    major, minor, patch, dev = read_version()
    if not dev and None not in (major, minor, patch) and (major, minor, patch) < (1, 20, 5):
        pytest.skip("Dbsf queries and prefetch scores are not in qdrant 1.20.4")

    fixture_points = generate_fixtures()

    searcher = TestSimpleSearcher()

    local_client, http_client, grpc_client = init_clients(fixture_points)

    compare_clients_results(
        local_client, http_client, grpc_client, searcher.dense_query_dbsf_query
    )
    compare_clients_results(
        local_client, http_client, grpc_client, searcher.dense_query_weighted_dbsf
    )


def test_dense_query_discovery_context():
    n_vectors = 250
    fixture_points = generate_fixtures(n_vectors)

    searcher = TestSimpleSearcher()

    local_client, http_client, grpc_client = init_clients(fixture_points)

    compare_clients_results(local_client, http_client, grpc_client, searcher.dense_discovery_image)
    compare_clients_results(local_client, http_client, grpc_client, searcher.dense_many_discover)
    compare_clients_results(
        local_client,
        http_client,
        grpc_client,
        searcher.dense_context_image,
        is_context_search=True,
        limit=n_vectors,
    )


def test_simple_opt_vectors_query():
    fixture_points = generate_fixtures(skip_vectors=True)

    searcher = TestSimpleSearcher()

    local_client, http_client, grpc_client = init_clients(fixture_points)

    compare_clients_results(local_client, http_client, grpc_client, searcher.dense_query_text)
    compare_clients_results(local_client, http_client, grpc_client, searcher.dense_query_image)
    compare_clients_results(local_client, http_client, grpc_client, searcher.dense_query_code)
    compare_clients_results(
        local_client, http_client, grpc_client, searcher.dense_query_text_offset
    )
    compare_clients_results(
        local_client, http_client, grpc_client, searcher.dense_query_text_with_vector
    )
    compare_clients_results(
        local_client, http_client, grpc_client, searcher.dense_query_score_threshold
    )
    compare_clients_results(
        local_client, http_client, grpc_client, searcher.dense_query_text_select_payload
    )
    compare_clients_results(
        local_client, http_client, grpc_client, searcher.dense_query_image_select_vector
    )
    compare_clients_results(local_client, http_client, grpc_client, searcher.dense_payload_exclude)

    for i in range(100):
        query_filter = one_random_filter_please()
        try:
            compare_clients_results(
                local_client,
                http_client,
                grpc_client,
                searcher.filter_dense_query_text,
                query_filter=query_filter,
            )
            compare_clients_results(
                local_client,
                http_client,
                grpc_client,
                searcher.filter_query_scroll,
                query_filter=query_filter,
            )
        except AssertionError as e:
            print(f"\nFailed with filter {query_filter}")
            raise e


def test_single_dense_vector():
    fixture_points = generate_fixtures(num=200, vectors_sizes=text_vector_size)

    searcher = TestSimpleSearcher()

    vectors_config = models.VectorParams(
        size=text_vector_size,
        distance=models.Distance.DOT,
    )

    local_client, http_client, grpc_client = init_clients(
        fixture_points, vectors_config=vectors_config
    )

    for i in range(100):
        query_filter = one_random_filter_please()
        try:
            compare_clients_results(
                local_client,
                http_client,
                grpc_client,
                searcher.filter_dense_query_text_single,
                query_filter=query_filter,
            )
        except AssertionError as e:
            print(f"\nFailed with filter {query_filter}")
            raise e


def test_search_with_persistence():
    import tempfile

    fixture_points = generate_fixtures()
    searcher = TestSimpleSearcher()
    with tempfile.TemporaryDirectory() as tmpdir:
        local_client = init_local(tmpdir)
        init_client(local_client, fixture_points)

        payload_update_filter = one_random_filter_please()
        local_client.set_payload(COLLECTION_NAME, {"test": f"test"}, payload_update_filter)

        local_client.close()
        local_client_2 = init_local(tmpdir)

        http_client = init_remote()
        grpc_client = init_remote(prefer_grpc=True)
        init_client(http_client, fixture_points)

        http_client.set_payload(COLLECTION_NAME, {"test": f"test"}, payload_update_filter)

        payload_update_filter = one_random_filter_please()
        local_client_2.set_payload(COLLECTION_NAME, {"test": "test2"}, payload_update_filter)
        http_client.set_payload(COLLECTION_NAME, {"test": "test2"}, payload_update_filter)

        for i in range(10):
            query_filter = one_random_filter_please()
            try:
                compare_clients_results(
                    local_client_2,
                    http_client,
                    grpc_client,
                    searcher.filter_dense_query_text,
                    query_filter=query_filter,
                )
            except AssertionError as e:
                print(f"\nFailed with filter {query_filter}")
                local_client_2.close()
                raise e
        local_client_2.close()


def test_search_with_persistence_and_skipped_vectors():
    import tempfile

    fixture_points = generate_fixtures(skip_vectors=True)
    searcher = TestSimpleSearcher()
    with tempfile.TemporaryDirectory() as tmpdir:
        local_client = init_local(tmpdir)
        init_client(local_client, fixture_points)

        payload_update_filter = one_random_filter_please()
        local_client.set_payload(COLLECTION_NAME, {"test": f"test"}, payload_update_filter)

        count_before_load = local_client.count(COLLECTION_NAME)
        local_client.close()
        local_client_2 = init_local(tmpdir)

        count_after_load = local_client_2.count(COLLECTION_NAME)

        assert count_after_load == count_before_load

        http_client = init_remote()
        grpc_client = init_remote(prefer_grpc=True)
        init_client(http_client, fixture_points)

        http_client.set_payload(COLLECTION_NAME, {"test": f"test"}, payload_update_filter)

        payload_update_filter = one_random_filter_please()
        local_client_2.set_payload(COLLECTION_NAME, {"test": "test2"}, payload_update_filter)
        http_client.set_payload(COLLECTION_NAME, {"test": "test2"}, payload_update_filter)

        for i in range(10):
            query_filter = one_random_filter_please()
            try:
                compare_clients_results(
                    local_client_2,
                    http_client,
                    grpc_client,
                    searcher.filter_dense_query_text,
                    query_filter=query_filter,
                )
            except AssertionError as e:
                print(f"\nFailed with filter {query_filter}")
                local_client_2.close()
                raise e
        local_client_2.close()


def test_query_invalid_vector_type():
    import grpc

    fixture_points = generate_fixtures()

    local_client, http_client, grpc_client = init_clients(fixture_points)

    vector_invalid_type = [1, 2, 3, 4]
    with pytest.raises(ValueError):
        local_client.query_points(
            collection_name=COLLECTION_NAME, query=vector_invalid_type, using="text"
        )

    with pytest.raises(UnexpectedResponse):
        http_client.query_points(
            collection_name=COLLECTION_NAME, query=vector_invalid_type, using="text"
        )

    with pytest.raises(grpc.RpcError):
        grpc_client.query_points(
            collection_name=COLLECTION_NAME, query=vector_invalid_type, using="text"
        )


def test_query_invalid_offset():
    fixture_points = generate_fixtures(5)

    local_client, http_client, grpc_client = init_clients(fixture_points)

    query_vector = np.random.random(text_vector_size).tolist()

    with pytest.raises(ValueError, match="offset value -1 is invalid"):
        local_client.query_points(
            collection_name=COLLECTION_NAME, query=query_vector, using="text", offset=-1
        )

    with pytest.raises(UnexpectedResponse, match="expected usize"):
        http_client.query_points(
            collection_name=COLLECTION_NAME, query=query_vector, using="text", offset=-1
        )

    # grpc rejects the negative offset while encoding it into a uint64 field
    with pytest.raises(ValueError, match="out of range"):
        grpc_client.query_points(
            collection_name=COLLECTION_NAME, query=query_vector, using="text", offset=-1
        )

    requests = [
        models.QueryRequest(query=query_vector, using="text", limit=10, offset=-1),
    ]

    with pytest.raises(ValueError, match="offset value -1 is invalid"):
        local_client.query_batch_points(collection_name=COLLECTION_NAME, requests=requests)

    with pytest.raises(UnexpectedResponse, match="expected usize"):
        http_client.query_batch_points(collection_name=COLLECTION_NAME, requests=requests)

    with pytest.raises(ValueError, match="out of range"):
        grpc_client.query_batch_points(collection_name=COLLECTION_NAME, requests=requests)


def test_query_invalid_prefetch_limit():
    fixture_points = generate_fixtures(5)

    local_client, http_client, grpc_client = init_clients(fixture_points)

    query_vector = np.random.random(text_vector_size).tolist()

    valid_prefetch = models.Prefetch(query=query_vector, using="text", limit=10)
    invalid_prefetch = models.Prefetch(query=query_vector, using="text", limit=0)

    prefetches = [
        invalid_prefetch,
        # the invalid limit is not the first element, every element has to be checked
        [valid_prefetch, invalid_prefetch],
        models.Prefetch(query=query_vector, using="text", limit=10, prefetch=invalid_prefetch),
        models.Prefetch(
            query=query_vector,
            using="text",
            limit=10,
            prefetch=[valid_prefetch, invalid_prefetch],
        ),
    ]

    for prefetch in prefetches:
        with pytest.raises(ValueError, match="prefetch limit value 0 is invalid"):
            local_client.query_points(
                collection_name=COLLECTION_NAME,
                query=query_vector,
                using="text",
                prefetch=prefetch,
            )

        with pytest.raises(UnexpectedResponse, match="must be 1 or larger"):
            http_client.query_points(
                collection_name=COLLECTION_NAME,
                query=query_vector,
                using="text",
                prefetch=prefetch,
            )

        with pytest.raises(RpcError, match="must be 1 or larger"):
            grpc_client.query_points(
                collection_name=COLLECTION_NAME,
                query=query_vector,
                using="text",
                prefetch=prefetch,
            )


def test_query_groups_invalid_group_size():
    fixture_points = generate_fixtures(5)

    local_client, http_client, grpc_client = init_clients(fixture_points)

    query_vector = np.random.random(text_vector_size).tolist()

    with pytest.raises(ValueError, match="group_size value 0 is invalid"):
        local_client.query_points_groups(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            using="text",
            group_by="city.geo",
            group_size=0,
        )

    with pytest.raises(UnexpectedResponse, match="must be 1 or larger"):
        http_client.query_points_groups(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            using="text",
            group_by="city.geo",
            group_size=0,
        )

    with pytest.raises(RpcError, match="must be 1 or larger"):
        grpc_client.query_points_groups(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            using="text",
            group_by="city.geo",
            group_size=0,
        )


def test_query_invalid_rrf_k():
    fixture_points = generate_fixtures(5)

    local_client, http_client, grpc_client = init_clients(fixture_points)

    query_vector = np.random.random(text_vector_size).tolist()

    source = models.Prefetch(query=query_vector, using="text", limit=10)
    invalid_rrf = models.RrfQuery(rrf=models.Rrf(k=0))

    with pytest.raises(ValueError, match="rrf k value 0 is invalid"):
        local_client.query_points(
            collection_name=COLLECTION_NAME, query=invalid_rrf, prefetch=source
        )

    with pytest.raises(UnexpectedResponse, match="must be 1 or larger"):
        http_client.query_points(
            collection_name=COLLECTION_NAME, query=invalid_rrf, prefetch=source
        )

    with pytest.raises(RpcError, match="must be 1 or larger"):
        grpc_client.query_points(
            collection_name=COLLECTION_NAME, query=invalid_rrf, prefetch=source
        )

    # the same query carried by a prefetch has to be rejected as well
    nested = models.Prefetch(query=invalid_rrf, limit=10, prefetch=source)

    with pytest.raises(ValueError, match="rrf k value 0 is invalid"):
        local_client.query_points(
            collection_name=COLLECTION_NAME, query=query_vector, using="text", prefetch=nested
        )

    with pytest.raises(UnexpectedResponse, match="must be 1 or larger"):
        http_client.query_points(
            collection_name=COLLECTION_NAME, query=query_vector, using="text", prefetch=nested
        )

    with pytest.raises(RpcError, match="must be 1 or larger"):
        grpc_client.query_points(
            collection_name=COLLECTION_NAME, query=query_vector, using="text", prefetch=nested
        )


def test_query_invalid_dbsf_weights():
    major, minor, patch, dev = read_version()
    if not dev and None not in (major, minor, patch) and (major, minor, patch) < (1, 20, 5):
        pytest.skip("Dbsf queries are not in qdrant 1.20.4")

    fixture_points = generate_fixtures(5)

    local_client, http_client, grpc_client = init_clients(fixture_points)

    prefetch = [
        models.Prefetch(query=np.random.random(text_vector_size).tolist(), using="text"),
        models.Prefetch(query=np.random.random(code_vector_size).tolist(), using="code"),
    ]
    # one non-negative weight per prefetch; the grpc client rejects empty weights itself,
    # since grpc can't tell them from no weights
    for weights in ([], [1.0], [-1.0, 1.0]):
        query = models.DbsfQuery(dbsf=models.Dbsf(weights=weights))
        for client in (local_client, http_client, grpc_client):
            with pytest.raises((ValueError, UnexpectedResponse, RpcError)):
                client.query_points(COLLECTION_NAME, query=query, prefetch=prefetch)


def test_query_invalid_mmr_candidates_limit():
    fixture_points = generate_fixtures(5)

    local_client, http_client, grpc_client = init_clients(fixture_points)

    query_vector = np.random.random(text_vector_size).tolist()

    too_large = models.NearestQuery(nearest=query_vector, mmr=models.Mmr(candidates_limit=16385))

    with pytest.raises(ValueError, match="mmr candidates_limit value 16385 is invalid"):
        local_client.query_points(collection_name=COLLECTION_NAME, query=too_large, using="text")

    with pytest.raises(UnexpectedResponse, match="must be 16384 or smaller"):
        http_client.query_points(collection_name=COLLECTION_NAME, query=too_large, using="text")

    with pytest.raises(RpcError, match="must be 16384 or smaller"):
        grpc_client.query_points(collection_name=COLLECTION_NAME, query=too_large, using="text")

    negative = models.NearestQuery(nearest=query_vector, mmr=models.Mmr(candidates_limit=-1))

    with pytest.raises(ValueError, match="mmr candidates_limit value -1 is invalid"):
        local_client.query_points(collection_name=COLLECTION_NAME, query=negative, using="text")

    # the server rejects the negative value while parsing the body, before the bound is reached
    with pytest.raises(UnexpectedResponse):
        http_client.query_points(collection_name=COLLECTION_NAME, query=negative, using="text")

    with pytest.raises(ValueError, match="out of range"):
        grpc_client.query_points(collection_name=COLLECTION_NAME, query=negative, using="text")


def test_query_empty_feedback():
    fixture_points = generate_fixtures(5)

    local_client, http_client, grpc_client = init_clients(fixture_points)

    query = models.RelevanceFeedbackQuery(
        relevance_feedback=models.RelevanceFeedbackInput(
            target=np.random.random(text_vector_size).tolist(),
            feedback=[],
            strategy=models.NaiveFeedbackStrategy(
                naive=models.NaiveFeedbackStrategyParams(a=0.5, b=1.0, c=0.7)
            ),
        )
    )

    with pytest.raises(ValueError, match="relevance feedback must not be empty"):
        local_client.query_points(collection_name=COLLECTION_NAME, query=query, using="text")

    with pytest.raises(UnexpectedResponse, match="feedback elements must be non-empty"):
        http_client.query_points(collection_name=COLLECTION_NAME, query=query, using="text")

    # Server 1.19.2 accepts empty feedback over gRPC and scores a*target;
    # only REST rejects it. The client cannot raise for the gRPC path, so no gRPC assertion here.


def test_query_invalid_feedback_strategy():
    fixture_points = generate_fixtures(5)

    local_client, http_client, grpc_client = init_clients(fixture_points)

    query_vector = np.random.random(text_vector_size).tolist()

    query = models.RelevanceFeedbackQuery(
        relevance_feedback=models.RelevanceFeedbackInput(
            target=query_vector,
            feedback=[models.FeedbackItem(example=1, score=0.9)],
            strategy=models.NaiveFeedbackStrategy(
                naive=models.NaiveFeedbackStrategyParams(a=0.5, b=-1.0, c=0.7)
            ),
        )
    )

    with pytest.raises(ValueError, match="naive feedback b value -1.0 is invalid"):
        local_client.query_points(collection_name=COLLECTION_NAME, query=query, using="text")

    with pytest.raises(UnexpectedResponse, match="must be 0.0 or larger"):
        http_client.query_points(collection_name=COLLECTION_NAME, query=query, using="text")

    with pytest.raises(RpcError, match="must be 0.0 or larger"):
        grpc_client.query_points(collection_name=COLLECTION_NAME, query=query, using="text")


def test_query_invalid_score_threshold():
    fixture_points = generate_fixtures(5)

    local_client, http_client, grpc_client = init_clients(fixture_points)

    http_client.create_payload_index(
        COLLECTION_NAME, "rand_digit", models.PayloadSchemaType.INTEGER, wait=True
    )

    order_by = models.OrderByQuery(order_by="rand_digit")
    fusion = models.FusionQuery(fusion=models.Fusion.RRF)

    valid_prefetch = models.Prefetch(query=order_by, limit=10)
    invalid_prefetch = models.Prefetch(query=order_by, score_threshold=0.5, limit=10)

    prefetches = [
        invalid_prefetch,
        # the invalid prefetch is not the first element, every element has to be checked
        [valid_prefetch, invalid_prefetch],
        models.Prefetch(query=fusion, prefetch=[valid_prefetch, invalid_prefetch]),
        models.Prefetch(score_threshold=0.5, limit=10),
    ]

    for client, error_type in (
        (local_client, ValueError),
        (http_client, UnexpectedResponse),
        (grpc_client, RpcError),
    ):
        for query in (order_by, None):
            with pytest.raises(error_type):
                client.query_points(COLLECTION_NAME, query=query, score_threshold=0.5)

            with pytest.raises(error_type):
                client.query_points_groups(
                    COLLECTION_NAME, group_by="rand_digit", query=query, score_threshold=0.5
                )

        for prefetch in prefetches:
            with pytest.raises(error_type):
                client.query_points(COLLECTION_NAME, query=fusion, prefetch=prefetch)


def test_query_invalid_prefetch_without_query():
    fixture_points = generate_fixtures(5)

    local_client, http_client, grpc_client = init_clients(fixture_points)

    query_vector = np.random.random(text_vector_size).tolist()

    prefetch = models.Prefetch(query=query_vector, using="text", limit=10)
    fusion = models.FusionQuery(fusion=models.Fusion.RRF)

    for client, error_type in (
        (local_client, ValueError),
        (http_client, UnexpectedResponse),
        (grpc_client, RpcError),
    ):
        with pytest.raises(error_type):
            client.query_points(COLLECTION_NAME, prefetch=[prefetch, prefetch])

        with pytest.raises(error_type):
            client.query_points(
                COLLECTION_NAME, query=fusion, prefetch=models.Prefetch(prefetch=prefetch)
            )

        with pytest.raises(error_type):
            client.query_points_groups(COLLECTION_NAME, group_by="rand_digit", prefetch=prefetch)


def test_query_invalid_fusion_using():
    fixture_points = generate_fixtures(5)

    local_client, http_client, grpc_client = init_clients(fixture_points)

    query_vector = np.random.random(text_vector_size).tolist()

    prefetch = models.Prefetch(query=query_vector, using="text", limit=10)
    fusions = [models.FusionQuery(fusion=models.Fusion.RRF), models.RrfQuery(rrf=models.Rrf())]

    for client, error_type in (
        (local_client, ValueError),
        (http_client, UnexpectedResponse),
        (grpc_client, RpcError),
    ):
        for fusion in fusions:
            with pytest.raises(error_type):
                client.query_points(
                    COLLECTION_NAME, query=fusion, using="text", prefetch=[prefetch, prefetch]
                )

            with pytest.raises(error_type):
                client.query_points(
                    COLLECTION_NAME,
                    query=fusion,
                    prefetch=models.Prefetch(query=fusion, using="text", prefetch=prefetch),
                )

            with pytest.raises(error_type):
                client.query_points_groups(
                    COLLECTION_NAME,
                    group_by="rand_digit",
                    query=fusion,
                    using="text",
                    prefetch=prefetch,
                )


def test_query_with_nan():
    fixture_points = generate_fixtures()

    local_client, http_client, grpc_client = init_clients(fixture_points)

    vector = np.random.random(text_vector_size)
    vector[4] = np.nan
    query = vector.tolist()
    with pytest.raises(ValueError):
        local_client.query_points(COLLECTION_NAME, query=query, using="text")

    with pytest.raises(UnexpectedResponse):
        http_client.query_points(COLLECTION_NAME, query=query, using="text")

    # TODO: this doesn't fail, instead it returns points with `nan` score
    # with pytest.raises(UnexpectedResponse):
    # print(grpc_client.query_points(COLLECTION_NAME, query=query, using="text"))

    single_vector_config = models.VectorParams(
        size=text_vector_size, distance=models.Distance.COSINE
    )

    local_client.delete_collection(COLLECTION_NAME)
    local_client.create_collection(COLLECTION_NAME, vectors_config=single_vector_config)

    http_client.delete_collection(COLLECTION_NAME)
    http_client.create_collection(COLLECTION_NAME, vectors_config=single_vector_config)

    fixture_points = generate_fixtures(vectors_sizes=text_vector_size)
    init_client(local_client, fixture_points, vectors_config=single_vector_config)
    init_client(http_client, fixture_points, vectors_config=single_vector_config)

    with pytest.raises(ValueError):
        print(local_client.query_points(COLLECTION_NAME, query=query))

    with pytest.raises(UnexpectedResponse):
        http_client.query_points(COLLECTION_NAME, query=query)

    # TODO: this doesn't fail, instead it returns points with `nan` score
    # with pytest.raises(UnexpectedResponse):
    #     print(grpc_client.query_points(COLLECTION_NAME, query=query))


def test_query_wrong_vector_size():
    fixture_points = generate_fixtures(10)

    local_client, http_client, grpc_client = init_clients(fixture_points)

    too_long = [0.5] * (code_vector_size + 1)
    queries = [
        # euclid broadcast a one-element query over all dimensions and returned results
        ([0.5], 1),
        (too_long, code_vector_size + 1),
        # the average of the examples becomes a nearest query
        (
            models.RecommendQuery(recommend=models.RecommendInput(positive=[too_long])),
            code_vector_size + 1,
        ),
        # examples are scored one by one, a one-element one was broadcast as well
        (
            models.RecommendQuery(
                recommend=models.RecommendInput(
                    positive=[1], negative=[[0.5]], strategy=models.RecommendStrategy.BEST_SCORE
                )
            ),
            1,
        ),
    ]

    for query, size in queries:
        message = f"Vector dimension error: expected dim: {code_vector_size}, got {size}"

        with pytest.raises(ValueError, match=message):
            local_client.query_points(COLLECTION_NAME, query=query, using="code")

        with pytest.raises(UnexpectedResponse, match=message):
            http_client.query_points(COLLECTION_NAME, query=query, using="code")

        with pytest.raises(RpcError, match=message):
            grpc_client.query_points(COLLECTION_NAME, query=query, using="code")


def test_flat_query_dense_interface():
    fixture_points = generate_fixtures()

    searcher = TestSimpleSearcher()

    local_client, http_client, grpc_client = init_clients(fixture_points)

    compare_clients_results(local_client, http_client, grpc_client, searcher.dense_query_text)
    compare_clients_results(
        local_client, http_client, grpc_client, searcher.dense_query_text_np_array
    )
    compare_clients_results(
        local_client, http_client, grpc_client, searcher.dense_query_text_by_id
    )


def test_flat_query_sparse_interface():
    fixture_points = generate_sparse_fixtures()

    searcher = TestSimpleSearcher()

    local_client, http_client, grpc_client = init_clients(
        fixture_points, sparse_vectors_config=sparse_vectors_config
    )

    compare_clients_results(local_client, http_client, grpc_client, searcher.sparse_query_text)


def test_flat_query_multivector_interface():
    fixture_points = generate_multivector_fixtures()

    searcher = TestSimpleSearcher()

    local_client, http_client, grpc_client = init_clients(
        fixture_points, vectors_config=multi_vector_config
    )

    compare_clients_results(local_client, http_client, grpc_client, searcher.multivec_query_text)


def test_original_input_persistence():
    # this test is not supposed to compare outputs, but to check that we're not modifying input structures
    # it used to fail when we were modifying input structures in local mode
    # the reason was that we were replacing point id with a sparse vector, and then, when we needed a dense vector
    # from the same point id, we already had point id replaced with a sparse vector
    num_points = 50
    vectors_config = {"text": models.VectorParams(size=50, distance=models.Distance.COSINE)}
    sparse_vectors_config = {"sparse-text": models.SparseVectorParams()}
    fixture_points = generate_fixtures(vectors_sizes={"text": 50}, num=num_points)
    sparse_fixture_points = generate_sparse_fixtures(num=num_points)
    points = [
        models.PointStruct(
            id=point.id,
            payload=point.payload,
            vector={
                "text": point.vector["text"],
                "sparse-text": sparse_point.vector["sparse-text"],
            },
        )
        for point, sparse_point in zip(fixture_points, sparse_fixture_points)
    ]
    dense_vector_name = "text"
    sparse_vector_name = "sparse-text"
    local_client, http_client, grpc_client = init_clients(
        points, vectors_config=vectors_config, sparse_vectors_config=sparse_vectors_config
    )

    point_id = 1
    shared_instance = models.RecommendInput(positive=[point_id], negative=[])
    prefetch = [
        models.Prefetch(
            query=models.RecommendQuery(recommend=shared_instance),
            using=sparse_vector_name,
        ),
    ]
    local_client.query_points(
        collection_name=COLLECTION_NAME,
        prefetch=prefetch,
        query=models.RecommendQuery(recommend=shared_instance),
        using=dense_vector_name,
    )

    shared_instance = models.RecommendInput(positive=[point_id], negative=[])
    prefetch = [
        models.Prefetch(
            query=models.RecommendQuery(recommend=shared_instance),
            using=sparse_vector_name,
        ),
    ]
    http_client.query_points(
        collection_name=COLLECTION_NAME,
        prefetch=prefetch,
        query=models.RecommendQuery(recommend=shared_instance),
        using=dense_vector_name,
    )

    grpc_client.query_points(
        collection_name=COLLECTION_NAME,
        prefetch=prefetch,
        query=models.RecommendQuery(recommend=shared_instance),
        using=dense_vector_name,
    )


def test_query_group():
    fixture_points = generate_fixtures()

    secondary_collection_points = generate_fixtures(10)

    searcher = TestSimpleSearcher()

    local_client, http_client, grpc_client = init_clients(fixture_points)

    init_client(local_client, secondary_collection_points, SECONDARY_COLLECTION_NAME)
    init_client(http_client, secondary_collection_points, SECONDARY_COLLECTION_NAME)

    http_client.create_payload_index(
        COLLECTION_NAME, field_name="id", field_schema=models.PayloadSchemaType.INTEGER
    )
    http_client.create_payload_index(
        COLLECTION_NAME, field_name="rand_digit", field_schema=models.PayloadSchemaType.INTEGER
    )
    http_client.create_payload_index(
        COLLECTION_NAME, field_name="two_words", field_schema=models.PayloadSchemaType.KEYWORD
    )
    http_client.create_payload_index(
        COLLECTION_NAME,
        field_name="city.name",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )
    http_client.create_payload_index(
        COLLECTION_NAME,
        field_name="maybe",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )
    http_client.create_payload_index(
        COLLECTION_NAME,
        field_name="maybe_null",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )

    searcher.group_size = 5
    searcher.limit = 3
    for key in group_by_keys():
        searcher.group_by = key
        compare_clients_results(local_client, http_client, grpc_client, searcher.dense_query_group)
        compare_clients_results(
            local_client, http_client, grpc_client, searcher.dense_query_group_with_lookup
        )
        compare_clients_results(
            local_client, http_client, grpc_client, searcher.dense_query_group_with_lookup_from
        )

        compare_clients_results(
            local_client, http_client, grpc_client, searcher.dense_queries_rescore_group
        )
        compare_clients_results(
            local_client,
            http_client,
            grpc_client,
            searcher.dense_queries_rescore_group_single_prefetch,
        )
        compare_clients_results(
            local_client,
            http_client,
            grpc_client,
            searcher.dense_query_lookup_from_group,
            lookup_from=models.LookupLocation(collection=SECONDARY_COLLECTION_NAME, vector="text"),
        )
        compare_clients_results(
            local_client, http_client, grpc_client, searcher.dense_query_group_prefetch_by_id
        )
        compare_clients_results(
            local_client,
            http_client,
            grpc_client,
            searcher.dense_query_group_nested_prefetch_by_id,
        )
        compare_clients_results(
            local_client,
            http_client,
            grpc_client,
            searcher.dense_query_group_sibling_prefetch_by_id,
        )
        compare_clients_results(
            local_client,
            http_client,
            grpc_client,
            searcher.dense_query_group_prefetch_by_id_lookup_from,
            lookup_from=models.LookupLocation(collection=SECONDARY_COLLECTION_NAME, vector="text"),
        )

    searcher.group_by = "city.name"

    for i in range(100):
        query_filter = one_random_filter_please()
        try:
            compare_clients_results(
                local_client,
                http_client,
                grpc_client,
                searcher.filter_dense_query_group,
                query_filter=query_filter,
            )
        except AssertionError as e:
            print(f"\nFailed with filter {query_filter}")
            raise e


def test_query_group_prefetch_recommend_lookup_from():
    vectors_config = models.VectorParams(size=2, distance=models.Distance.DOT)
    fixture_points = [
        models.PointStruct(id=0, vector=[1.0, 0.0], payload={"document": "0"}),
        models.PointStruct(id=1, vector=[0.9, 0.1], payload={"document": "1"}),
        models.PointStruct(id=2, vector=[0.5, 0.5], payload={"document": "2"}),
    ]
    secondary_collection_points = [models.PointStruct(id=0, vector=[0.0, 1.0])]

    local_client, http_client, grpc_client = init_clients(
        fixture_points, vectors_config=vectors_config
    )
    for client in (local_client, http_client):
        init_client(
            client,
            secondary_collection_points,
            SECONDARY_COLLECTION_NAME,
            vectors_config=vectors_config,
        )

    def query_groups(client: QdrantBase) -> GroupsResult:
        return client.query_points_groups(
            collection_name=COLLECTION_NAME,
            prefetch=models.Prefetch(
                query=models.RecommendQuery(recommend=models.RecommendInput(positive=[0])),
                lookup_from=models.LookupLocation(collection=SECONDARY_COLLECTION_NAME),
                limit=3,
            ),
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            group_by="document",
            group_size=1,
        )

    compare_clients_results(local_client, http_client, grpc_client, query_groups)
    # the example is taken from another collection, so point 0 of this one stays a candidate
    assert [group.hits[0].id for group in query_groups(local_client).groups] == [2, 1, 0]


def test_random_sampling():
    fixture_points = generate_fixtures(100)

    searcher = TestSimpleSearcher()

    local_client, http_client, grpc_client = init_clients(fixture_points)

    compare_clients_results(local_client, http_client, grpc_client, searcher.random_query)
    compare_clients_results(local_client, http_client, grpc_client, searcher.random_query_offset)
    compare_clients_results(
        local_client, http_client, grpc_client, searcher.random_query_prefetch_offset
    )


def test_formula_query():
    points_count = 100
    fixture_points = generate_fixtures(points_count)

    searcher = TestSimpleSearcher()

    local_client, http_client, grpc_client = init_clients(fixture_points)

    defaults = {
        "rand_digit": 5,
        "maybe_null": None,
        "mixed_type": 0.3,
        "city.geo": {"lon": 0.4, "lat": 0.5},
    }

    expressions = [one_random_expression_please(max_depth=2) for _ in range(50)]
    # lin_decay accepts the closed midpoint range [0, 1], unlike exp_decay and gauss_decay
    expressions += [
        models.LinDecayExpression(
            lin_decay=models.DecayParamsExpression(x="rand_number", scale=0.5, midpoint=midpoint)
        )
        for midpoint in (0.0, 1.0)
    ]

    for expression in expressions:
        formula = models.FormulaQuery(formula=expression, defaults=defaults)

        # We need to score point by point to make sure that the errors that come up correspond to the same point.
        #
        # Otherwise, we can have discrepancy where one point produced one error,
        # and another caused a different error in the other client
        for point_id in range(points_count):
            try:
                compare_clients_results(
                    local_client,
                    http_client,
                    grpc_client,
                    searcher.score_boosting,
                    formula=formula,
                    point_id=point_id,
                )
            except Exception as e:
                print(f"\nFailed with formula {formula} on point {fixture_points[point_id]}")
                raise e


def test_formula_query_geo_distance_to_several_geo_points():
    fixture_points = generate_fixtures(3)
    # the server scores the distance to the nearest of the geo points, whatever their order
    locations = [
        [{"lon": 2.0, "lat": 0.0}, {"lon": 1.0, "lat": 0.0}, {"lon": 3.0, "lat": 0.0}],
        [{"lon": 1.0, "lat": 0.0}, {"lon": 3.0, "lat": 0.0}, {"lon": 2.0, "lat": 0.0}],
        [{"lon": 3.0, "lat": 0.0}],
    ]
    for point, point_locations in zip(fixture_points, locations):
        point.payload = {"locations": point_locations}

    local_client, http_client, grpc_client = init_clients(fixture_points)

    def query_geo_distance(client: QdrantBase, origin_lon: float) -> models.QueryResponse:
        formula = models.GeoDistance(
            geo_distance=models.GeoDistanceParams(
                origin=models.GeoPoint(lon=origin_lon, lat=0.0), to="locations"
            )
        )
        return client.query_points(
            COLLECTION_NAME,
            prefetch=models.Prefetch(query=[0.1] * text_vector_size, using="text"),
            query=models.FormulaQuery(formula=formula),
            limit=len(fixture_points),
        )

    for origin_lon in (0.0, 10.0):
        compare_clients_results(
            local_client, http_client, grpc_client, query_geo_distance, origin_lon=origin_lon
        )


def test_formula_query_rejected_before_scoring():
    fixture_points = generate_fixtures(10)

    local_client, http_client, grpc_client = init_clients(fixture_points)

    invalid_expressions = [
        models.MaxExpression(max=[]),
        models.MinExpression(min=[]),
        models.LinDecayExpression(lin_decay=models.DecayParamsExpression(x=1.0, midpoint=2.0)),
        models.ExpDecayExpression(exp_decay=models.DecayParamsExpression(x=1.0, midpoint=1.0)),
        models.GaussDecayExpression(gauss_decay=models.DecayParamsExpression(x=1.0, scale=0.0)),
        "$score[abc]",
        "rand_digit[",
        models.DatetimeExpression(datetime="not a datetime"),
        models.DatetimeKeyExpression(datetime_key="rand_datetime["),
        models.GeoDistance(
            geo_distance=models.GeoDistanceParams(
                origin=models.GeoPoint(lon=0.0, lat=0.0), to="rand_geo["
            )
        ),
    ]
    # a zero factor skips the rest of `mult`
    formulas = [
        models.FormulaQuery(formula=models.MultExpression(mult=[0.0, expression]))
        for expression in invalid_expressions
    ]
    formulas.append(models.FormulaQuery(formula="$score", defaults={"$score[abc]": 1.0}))

    missing_point_id = len(fixture_points)  # nothing to score
    for formula in formulas:
        for point_id in (0, missing_point_id):
            prefetch = models.Prefetch(
                filter=models.Filter(must=[models.HasIdCondition(has_id=[point_id])]),
                using="text",
            )
            for client in (local_client, http_client, grpc_client):
                with pytest.raises((ValueError, UnexpectedResponse, RpcError)):
                    client.query_points(COLLECTION_NAME, prefetch=prefetch, query=formula)


def test_formula_query_score_defaults():
    fixture_points = generate_fixtures(10)

    searcher = TestSimpleSearcher()

    local_client, http_client, grpc_client = init_clients(fixture_points)

    # points missing from the first prefetch fall back to the default of `$score`
    prefetch = [
        models.Prefetch(
            query=searcher.dense_vector_query_text,
            filter=models.Filter(must=[models.HasIdCondition(has_id=list(range(5)))]),
            using="text",
        ),
        models.Prefetch(query=searcher.dense_vector_query_text, using="text"),
    ]

    def query_formula(client: QdrantBase, formula: models.FormulaQuery) -> models.QueryResponse:
        return client.query_points(
            COLLECTION_NAME, prefetch=prefetch, query=formula, limit=len(fixture_points)
        )

    formulas = [
        models.FormulaQuery(formula="$score", defaults={"$score[0]": 7.0}),
        models.FormulaQuery(formula="$score[0]", defaults={"$score": 7.0}),
    ]

    for formula in formulas:
        compare_clients_results(
            local_client, http_client, grpc_client, query_formula, formula=formula
        )


def init_text_query_clients() -> tuple[QdrantClient, QdrantClient, QdrantClient]:
    points = generate_fixtures(200)
    # documents of distinct lengths don't tie on scores, which the server orders arbitrarily
    for idx, point in enumerate(points):
        point.payload["document"] = " ".join(random_real_word() for _ in range(idx + 1))
    # documents without words are left out of the BM25 statistics
    points[0].payload["document"] = "!!! ???"
    points[1].payload["document"] = 42
    del points[2].payload["document"]
    # the strings of a list make one document
    points[3].payload["document"] = ["Wolf", 7, "BEAR!"]
    # the server stores lengths above 8191 tokens rounded down, 16387 as 16384
    points[4].payload["document"] = " ".join(["firefly"] + ["moth"] * 16386)

    local_client, http_client, grpc_client = init_clients(points)
    for client in (local_client, http_client):
        client.create_payload_index(
            COLLECTION_NAME,
            "document",
            models.TextIndexParams(type=models.TextIndexType.TEXT, scoring=True),
        )
    return local_client, http_client, grpc_client


def bm25_text_query(query: str, **params: float) -> models.TextQuery:
    return models.TextQuery(
        text=models.TextQueryInput(
            query=query, scoring=models.Bm25Scoring(bm25=models.Bm25Params(**params))
        )
    )


def test_text_query():
    major, minor, patch, dev = read_version()
    if not dev and None not in (major, minor, patch) and (major, minor, patch) < (1, 20, 0):
        pytest.skip("Text queries are supported as of qdrant 1.20.0")

    local_client, http_client, grpc_client = init_text_query_clients()

    def query_text(
        client: QdrantBase, query: models.TextQuery, **kwargs: Any
    ) -> models.QueryResponse:
        return client.query_points(COLLECTION_NAME, query=query, using="document", **kwargs)

    queries = [
        models.TextQuery(text="wolf"),
        models.TextQuery(text="Wolf, ape and BEAR!"),
        models.TextQuery(text="cat cat dog"),  # a repeated term counts once
        models.TextQuery(text=""),
        bm25_text_query("wolf ape", k=2.0, b=0.0),
        bm25_text_query("wolf ape", k=0.0, b=1.0),
    ]
    for query in queries:
        compare_clients_results(local_client, http_client, grpc_client, query_text, query=query)

    query = models.TextQuery(text="wolf bear")  # its scores range from about 0.3 to 1.2
    digit_filter = models.Filter(
        must=[models.FieldCondition(key="rand_digit", match=models.MatchValue(value=1))]
    )
    requests = [
        dict(query_filter=digit_filter),
        dict(score_threshold=0.9, limit=200),
        dict(offset=5),
    ]
    for kwargs in requests:
        compare_clients_results(
            local_client, http_client, grpc_client, query_text, query=query, **kwargs
        )

    # rounding moves the long document's score by less than the usual tolerance
    local_score, http_score = (
        query_text(client, models.TextQuery(text="firefly")).points[0].score
        for client in (local_client, http_client)
    )
    assert local_score == pytest.approx(http_score, rel=1e-5)


def test_text_query_hybrid():
    major, minor, patch, dev = read_version()
    if not dev and None not in (major, minor, patch) and (major, minor, patch) < (1, 20, 0):
        pytest.skip("Text queries are supported as of qdrant 1.20.0")

    local_client, http_client, grpc_client = init_text_query_clients()
    dense_query = TestSimpleSearcher().dense_vector_query_text
    text_query = models.TextQuery(text="wolf ape")

    def query_points(client: QdrantBase, **kwargs: Any) -> models.QueryResponse:
        return client.query_points(COLLECTION_NAME, **kwargs)

    def query_groups(client: QdrantBase) -> models.GroupsResult:
        return client.query_points_groups(
            COLLECTION_NAME, query=text_query, using="document", group_by="rand_digit"
        )

    fusion = dict(
        prefetch=[
            models.Prefetch(query=text_query, using="document"),
            models.Prefetch(query=dense_query, using="text"),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
    )
    # the statistics come from the whole collection, not from the prefetched points
    rescoring = dict(
        prefetch=models.Prefetch(query=dense_query, using="text", limit=50),
        query=text_query,
        using="document",
    )
    compare_clients_results(local_client, http_client, grpc_client, query_points, **fusion)
    compare_clients_results(local_client, http_client, grpc_client, query_points, **rescoring)
    compare_clients_results(local_client, http_client, grpc_client, query_groups)


def test_text_query_errors():
    major, minor, patch, dev = read_version()
    if not dev and None not in (major, minor, patch) and (major, minor, patch) < (1, 20, 0):
        pytest.skip("Text queries are supported as of qdrant 1.20.0")

    local_client, http_client, grpc_client = init_text_query_clients()
    for client in (local_client, http_client):
        # an integer index replaces the text index of the field
        client.create_payload_index(
            COLLECTION_NAME,
            "rand_digit",
            models.TextIndexParams(type=models.TextIndexType.TEXT, scoring=True),
        )
        client.create_payload_index(
            COLLECTION_NAME, "rand_digit", models.PayloadSchemaType.INTEGER
        )
        client.create_payload_index(COLLECTION_NAME, "words", models.PayloadSchemaType.TEXT)

    query = models.TextQuery(text="wolf")
    no_points = models.Filter(must=[models.HasIdCondition(has_id=[100_000])])
    requests = [
        dict(query=query),  # no field to search
        dict(query=query, using="missing"),  # no index
        dict(query=query, using="rand_digit"),  # not a text index
        dict(query=query, using="words"),  # a text index without scoring
        dict(query=bm25_text_query("wolf", k=-1.0), using="document"),
        dict(query=bm25_text_query("wolf", b=1.5), using="document"),
        # rejected even when there are no prefetched points to score
        dict(
            prefetch=models.Prefetch(
                query=TestSimpleSearcher().dense_vector_query_text, using="text", filter=no_points
            ),
            query=query,
            using="missing",
        ),
    ]
    for request in requests:
        for client in (local_client, http_client, grpc_client):
            with pytest.raises((ValueError, UnexpectedResponse, RpcError)):
                client.query_points(COLLECTION_NAME, **request)


def test_text_query_unsupported_in_local_mode():
    # the server supports these, local mode only supports the default tokenization
    local_client = init_local()
    init_client(local_client, generate_fixtures(10))
    query = models.TextQuery(text="wolf")

    def index_words(**params: Any) -> None:
        local_client.create_payload_index(
            COLLECTION_NAME,
            "words",
            models.TextIndexParams(type=models.TextIndexType.TEXT, scoring=True, **params),
        )

    # the defaults given explicitly are still the default tokenization
    no_stemmer = models.DisabledStemmerParams(type=models.NoStemmer.NONE)
    index_words(
        tokenizer=models.TokenizerType.WORD,
        lowercase=True,
        ascii_folding=False,
        stemmer=no_stemmer,
    )
    local_client.query_points(COLLECTION_NAME, query=query, using="words")

    corpus = models.SearchParams(idf=models.IdfCorpusParams(corpus=models.Filter()))
    with pytest.raises(NotImplementedError):
        local_client.query_points(
            COLLECTION_NAME, query=query, using="words", search_params=corpus
        )

    stemmer = models.SnowballParams(
        type=models.Snowball.SNOWBALL, language=models.SnowballLanguage.ENGLISH
    )
    unsupported = [
        dict(tokenizer=models.TokenizerType.MULTILINGUAL),
        dict(lowercase=False),
        dict(ascii_folding=True),
        dict(stopwords=models.Language.ENGLISH),
        dict(stemmer=stemmer),
        dict(min_token_len=2),
        dict(max_token_len=10),
        dict(nested="offers"),
    ]
    for params in unsupported:
        index_words(**params)
        with pytest.raises(NotImplementedError):
            local_client.query_points(COLLECTION_NAME, query=query, using="words")


def test_empty_collection_bm25_search():
    local_client, http_client, grpc_client = init_clients(
        [],
        vectors_config={},
        sparse_vectors_config={"sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )

    query_vector = models.SparseVector(indices=[14, 73], values=[0.3, 0.2])

    def search_please(client: QdrantBase) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            using="sparse",
            limit=10,
        )

    compare_clients_results(local_client, http_client, grpc_client, search_please)


def test_mmr_queries():
    fixture_points = generate_fixtures()

    searcher = TestSimpleSearcher()

    local_client, http_client, grpc_client = init_clients(fixture_points)

    compare_clients_results(local_client, http_client, grpc_client, searcher.default_mmr_query)
    compare_clients_results(
        local_client, http_client, grpc_client, searcher.mmr_query_parametrized
    )
    compare_clients_results(
        local_client, http_client, grpc_client, searcher.mmr_query_parametrized_score_threshold
    )

    # `offset` must paginate the re-ranked output, not the candidate pool. Until qdrant 1.19.2
    # the server applied it to the candidate pool instead, which exhausted it and returned nothing
    major, minor, patch, dev = read_version()
    if dev or None in (major, minor, patch) or (major, minor, patch) >= (1, 19, 2):
        for offset in (0, 10, 20):
            compare_clients_results(
                local_client,
                http_client,
                grpc_client,
                searcher.mmr_query_parametrized_offset,
                offset=offset,
            )

    compare_clients_results(
        local_client, http_client, grpc_client, searcher.default_mmr_query_offset, offset=5
    )

    compare_clients_results(
        local_client, http_client, grpc_client, searcher.mmr_query_parametrized_dot
    )
    compare_clients_results(
        local_client, http_client, grpc_client, searcher.mmr_query_parametrized_dot_score_threshold
    )

    compare_clients_results(
        local_client, http_client, grpc_client, searcher.mmr_query_parametrized_euclid
    )
    compare_clients_results(
        local_client,
        http_client,
        grpc_client,
        searcher.mmr_query_parametrized_euclid_score_threshold,
    )


def test_mmr_tie_breaking():
    """MMR ordering when candidates tie exactly, which is where local mode used to diverge.

    Core seeds the selection with the most relevant candidate and then picks the best MMR score
    with Rust's `max_by_key`, which returns the *last* maximum on ties, while `np.argmax` returns
    the first one. Core also holds the pending candidates in an `IndexSet` and drops the selected
    one with `swap_remove`, which moves the last candidate into the freed slot and so changes the
    order candidates are visited in.

    Relevance scores are kept distinct on purpose. Core resolves a tie in *relevance* by the
    order search returned the candidates in, and `Ord for ScoredPoint` compares score only,
    with no tiebreak on id, so equally scored points come back in the order they sit in the
    segment. `upsert_points_impl` derives that order from `AHashMap` key iteration, which is
    randomly seeded per operation, so it is stable for repeated queries against one collection
    but reshuffles on every rebuild of the fixture - regardless of segment count. Every test
    run rebuilds the collection, so only ties in the MMR score can be asserted on.

    All coordinates are exact binary fractions, so the MMR ties are exact in f32 both locally
    and in core.
    """

    def mmr_query(client: QdrantBase, query, using=None) -> models.QueryResponse:
        return client.query_points(
            collection_name=COLLECTION_NAME,
            query=models.NearestQuery(nearest=query, mmr=models.Mmr()),
            using=using,
            # these points carry no payload, and grpc reports that as None while rest reports {}
            with_payload=False,
            limit=10,
        )

    # dense, DOT: query is [1, 0, 0, 0], so relevance is the first coordinate.
    # Once id 1 is selected, ids 2 and 4 - the first and the last of the pending candidates -
    # both end up with an MMR score of -0.5. `swap_remove` visits the pending candidates as
    # [4, 2, 3], while an order-preserving removal would visit them as [2, 3, 4], so the two
    # disagree on which of the tied candidates is the *last* maximum.
    clients = init_clients(
        [
            models.PointStruct(id=1, vector=[2.0, 1.0, 0.0, 0.0]),  # relevance 2.0, selected first
            models.PointStruct(id=2, vector=[1.0, 0.0, 0.0, 0.0]),  # relevance 1.0, MMR -0.5
            models.PointStruct(id=3, vector=[0.5, 1.0, 0.0, 0.0]),  # relevance 0.5, MMR -0.75
            models.PointStruct(id=4, vector=[0.25, 0.75, 0.0, 0.0]),  # relevance 0.25, MMR -0.5
        ],
        vectors_config=models.VectorParams(size=4, distance=models.Distance.DOT),
    )
    compare_clients_results(*clients, mmr_query, query=[1.0, 0.0, 0.0, 0.0])

    # the same tie with EUCLID, to show the tie-breaking is not specific to DOT
    clients = init_clients(
        [
            models.PointStruct(id=1, vector=[0.25, 0.0]),  # relevance -0.0625, selected first
            models.PointStruct(id=2, vector=[0.5, 0.25]),  # relevance -0.3125, MMR -0.09375
            models.PointStruct(id=3, vector=[0.5, 0.5]),  # relevance -0.5, MMR -0.09375
            models.PointStruct(id=4, vector=[0.75, 0.5]),  # relevance -0.8125, MMR -0.15625
        ],
        vectors_config=models.VectorParams(size=2, distance=models.Distance.EUCLID),
    )
    compare_clients_results(*clients, mmr_query, query=[0.0, 0.0])

    # the same tie on a MAX_SIM multivector field, where the divergence was first spotted
    clients = init_clients(
        [
            # the extra vector is never the closest one, it only exercises the MAX_SIM reduction
            models.PointStruct(
                id=1, vector={"multi": [[2.0, 1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0]]}
            ),
            models.PointStruct(id=2, vector={"multi": [[1.0, 0.0, 0.0, 0.0]]}),
            models.PointStruct(id=3, vector={"multi": [[0.5, 0.5, 0.0, 0.0]]}),
            models.PointStruct(id=4, vector={"multi": [[0.25, 1.0, 0.0, 0.0]]}),
        ],
        vectors_config={
            "multi": models.VectorParams(
                size=4,
                distance=models.Distance.DOT,
                multivector_config=models.MultiVectorConfig(
                    comparator=models.MultiVectorComparator.MAX_SIM
                ),
            )
        },
    )
    compare_clients_results(*clients, mmr_query, query=[[1.0, 0.0, 0.0, 0.0]], using="multi")


def test_relevance_feedback_queries():
    fixture_points = generate_fixtures()

    searcher = TestSimpleSearcher()

    local_client, http_client, grpc_client = init_clients(fixture_points)

    compare_clients_results(
        local_client, http_client, grpc_client, searcher.relevance_feedback_query
    )
    compare_clients_results(
        local_client, http_client, grpc_client, searcher.relevance_feedback_query_euclid
    )


def test_sparse_relevance_feedback_queries():
    fixture_points = generate_sparse_fixtures()

    searcher = TestSimpleSearcher()

    # the server applies IDF to the target and to every feedback example
    local_client, http_client, grpc_client = init_clients(
        fixture_points,
        sparse_vectors_config={
            "sparse-text": models.SparseVectorParams(),
            "sparse-image": models.SparseVectorParams(modifier=models.Modifier.IDF),
        },
    )

    compare_clients_results(
        local_client, http_client, grpc_client, searcher.sparse_relevance_feedback_query_text
    )
    compare_clients_results(
        local_client, http_client, grpc_client, searcher.sparse_relevance_feedback_query_image
    )


def test_multivec_relevance_feedback_queries():
    fixture_points = generate_multivector_fixtures()

    searcher = TestSimpleSearcher()

    local_client, http_client, grpc_client = init_clients(
        fixture_points, vectors_config=multi_vector_config
    )

    compare_clients_results(
        local_client, http_client, grpc_client, searcher.multivec_relevance_feedback_query_text
    )
    # euclid scores of ~20 are added and subtracted, so rounding shows when the result is near zero
    compare_clients_results(
        local_client,
        http_client,
        grpc_client,
        searcher.multivec_relevance_feedback_query_code,
        abs_tol=1e-4,
    )
