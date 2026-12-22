"""Client for Qdrant Serverless.

**In development — do not use yet.** This API is experimental and unstable;
it may change without notice and is not ready for production or general use.

Serverless exposes the same point-level API as a regular Qdrant cluster (minus
read consistency, shard selection, write ordering and filtered updates), but a
much simpler, tenant-facing collection management API. Point operations are
delegated to the regular gRPC client; collection operations talk to the
serverless CollectionsService.
"""

from copy import deepcopy
from typing import Any, Optional, Sequence

from qdrant_client.conversions import common_types as types
from qdrant_client.qdrant_fastembed import QdrantFastembedMixin
from qdrant_client.qdrant_remote import QdrantRemote
from qdrant_client.serverless import models as serverless_models
from qdrant_client.serverless.conversions import (
    _COLLECTION_STATUS_FROM_GRPC,
    collection_config_from_grpc,
    collection_config_to_grpc,
    updates_info_from_grpc,
)
from qdrant_client.serverless.grpc import serverless_collections_pb2 as pb2
from qdrant_client.serverless.grpc.serverless_collections_pb2_grpc import CollectionsServiceStub

# Serverless is exposed on the standard TLS port, not on qdrant's 6334.
DEFAULT_SERVERLESS_GRPC_PORT = 443


class QdrantServerless:
    """Entry point to a Qdrant Serverless space.

    **In development — do not use yet.** This client is experimental and unstable;
    the API may change without notice and is not ready for production or general use.

    Point operations behave like in the regular `QdrantClient`, except that
    parameters serverless does not support (read consistency, shard selection,
    write ordering, filtered updates) are not available. Collection management
    uses the simplified serverless API: only the tenant-facing configuration is
    exposed, storage internals (quantization, WAL, segments, ...) are decided
    by the serverless manager.

    Examples:

        >>> client = QdrantServerless(
        ...     url="https://serverless.example.cloud.qdrant.io",
        ...     api_key="<your api key>",
        ... )
        >>> client.create_collection(
        ...     "my-collection",
        ...     dense_vectors=DenseVectorConfig(size=1536, distance=Distance.COSINE),
        ... )

    Args:
        url: Base url of the serverless space,
            e.g. `https://serverless.example.cloud.qdrant.io`
        api_key: API key of the serverless space,
            sent as `api-key` metadata with every request
        grpc_port: Port of the gRPC interface. Default: 443
        timeout: Timeout for gRPC requests in seconds. Default: 5 seconds
        grpc_options: Additional low-level gRPC channel options
    """

    def __init__(
        self,
        url: str,
        api_key: Optional[str] = None,
        grpc_port: int = DEFAULT_SERVERLESS_GRPC_PORT,
        timeout: Optional[int] = None,
        grpc_options: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ):
        self._remote = QdrantRemote(
            url=url,
            api_key=api_key,
            grpc_port=grpc_port,
            prefer_grpc=True,
            timeout=timeout,
            grpc_options=grpc_options,
            check_compatibility=False,
            **kwargs,
        )
        self._grpc_collections: Optional[CollectionsServiceStub] = None

    @property
    def _collections(self) -> CollectionsServiceStub:
        if self._grpc_collections is None:
            # reuse the delegate's channel: same host, tls, api-key metadata and options
            self._remote._init_grpc_channel()
            self._grpc_collections = CollectionsServiceStub(self._remote._grpc_channel_pool[0])
        assert self._grpc_collections is not None
        return self._grpc_collections

    def _collections_timeout(self, timeout: Optional[int]) -> int:
        return timeout if timeout is not None else self._remote._timeout

    def close(self, grpc_grace: Optional[float] = None, **kwargs: Any) -> None:
        """Closes the underlying gRPC connections.

        The client is unusable afterwards; create a new instance to reconnect.

        Args:
            grpc_grace: Grace period for gRPC connection teardown in seconds.
                If `None` - close immediately, cancelling active calls.
        """
        self._grpc_collections = None
        self._remote.close(grpc_grace=grpc_grace, **kwargs)

    # region collections

    def create_collection(
        self,
        collection_name: str,
        dense_vectors: serverless_models.DenseVectorConfig
        | dict[str, serverless_models.DenseVectorConfig]
        | None = None,
        sparse_vectors: serverless_models.SparseVectorConfig
        | dict[str, serverless_models.SparseVectorConfig]
        | None = None,
        payload_indexes: dict[str, serverless_models.PayloadIndex] | None = None,
        timeout: Optional[int] = None,
    ) -> serverless_models.CreateCollectionResult:
        """Creates a collection with the given tenant-facing configuration.

        At least one dense or sparse vector is required. Unlike the regular
        client, no storage internals (quantization, WAL, segment number, ...)
        can be configured: the serverless manager decides those.

        Args:
            collection_name: Name of the collection to create
            dense_vectors:
                Dense (embedding) vectors of the collection.
                - If `DenseVectorConfig` - register as the single unnamed
                  default vector, like in regular qdrant.
                - If `dict` - one config per vector name.
            sparse_vectors:
                Sparse vectors of the collection.
                - If `SparseVectorConfig` - register as the single unnamed
                  default vector.
                - If `dict` - one config per vector name.
            payload_indexes:
                Payload indexes to create, keyed by payload field name
                (JSON path, e.g. `user_id` or `meta.tags`). Only the kind of
                filter the field supports is chosen (e.g. `KeywordIndex()`,
                `TextIndex(tokenizer=...)`); index placement is decided by the
                serverless manager. Serverless does not support changing
                payload indexes after creation.
            timeout: Overrides global timeout for this request. Unit is seconds.

        Returns:
            `CreateCollectionResult` with the outcome string (e.g. `"created"`)
            and processing `time` in seconds.

        Raises:
            grpc.RpcError: with `StatusCode.ALREADY_EXISTS` if the collection already exists
        """
        if isinstance(dense_vectors, serverless_models.DenseVectorConfig):
            dense_vectors = {"": dense_vectors}
        if isinstance(sparse_vectors, serverless_models.SparseVectorConfig):
            sparse_vectors = {"": sparse_vectors}
        config = serverless_models.CollectionConfig(
            dense_vectors=dense_vectors or {},
            sparse_vectors=sparse_vectors or {},
            payload_indexes=payload_indexes or {},
        )
        response = self._collections.CreateCollection(
            pb2.CreateCollectionRequest(
                collection_name=collection_name,
                config=collection_config_to_grpc(config),
            ),
            timeout=self._collections_timeout(timeout),
        )
        return serverless_models.CreateCollectionResult(
            collection_name=response.collection_name,
            result=response.result,
            time=response.time,
        )

    def delete_collection(
        self, collection_name: str, timeout: Optional[int] = None
    ) -> serverless_models.DeleteCollectionResult:
        """Deletes a collection and all of its data.

        Args:
            collection_name: Name of the collection to delete
            timeout: Overrides global timeout for this request. Unit is seconds.

        Returns:
            `DeleteCollectionResult` with whether the collection was deleted
            and processing `time` in seconds.
        """
        response = self._collections.DeleteCollection(
            pb2.DeleteCollectionRequest(collection_name=collection_name),
            timeout=self._collections_timeout(timeout),
        )
        return serverless_models.DeleteCollectionResult(
            deleted=response.deleted,
            time=response.time,
        )

    def get_collection(
        self, collection_name: str, timeout: Optional[int] = None
    ) -> serverless_models.CollectionInfo:
        """Returns a collection's configuration and stats.

        Unlike the regular client, does not raise if the collection is
        missing: check the `exists` field of the result. The returned config
        is the tenant-facing configuration the collection was created with;
        collection internals (segment number, optimizer status, ...) are not
        exposed by serverless.

        Args:
            collection_name: Name of the collection to fetch
            timeout: Overrides global timeout for this request. Unit is seconds.

        Returns:
            `CollectionInfo` with `exists`, the creation-time `config`, an
            eventually consistent `point_count` (absent until stats have been
            written for the collection), the optimization `status`, the
            estimated `size_bytes`, the approximate `indexed_vectors_count`,
            the progress of acknowledged writes in `updates`, and processing
            `time` in seconds.
        """
        response = self._collections.GetCollection(
            pb2.GetCollectionRequest(collection_name=collection_name),
            timeout=self._collections_timeout(timeout),
        )
        return serverless_models.CollectionInfo(
            exists=response.exists,
            config=collection_config_from_grpc(response.config)
            if response.HasField("config")
            else None,
            point_count=response.point_count if response.HasField("point_count") else None,
            # COLLECTION_STATUS_UNSPECIFIED: could not be determined
            status=_COLLECTION_STATUS_FROM_GRPC.get(response.status),
            size_bytes=response.size_bytes if response.HasField("size_bytes") else None,
            indexed_vectors_count=response.indexed_vectors_count
            if response.HasField("indexed_vectors_count")
            else None,
            updates=updates_info_from_grpc(response.updates)
            if response.HasField("updates")
            else None,
            time=response.time,
        )

    def collection_exists(self, collection_name: str, timeout: Optional[int] = None) -> bool:
        """Checks whether a collection exists.

        Args:
            collection_name: Name of the collection to check
            timeout: Overrides global timeout for this request. Unit is seconds.

        Returns:
            `True` if the collection exists, `False` otherwise
        """
        return self.get_collection(collection_name, timeout=timeout).exists

    def get_collections(
        self,
        limit: Optional[int] = None,
        offset_token: Optional[str] = None,
        timeout: Optional[int] = None,
    ) -> serverless_models.CollectionsList:
        """Lists a page of collections in the space.

        Args:
            limit: Maximum number of collections to return. Defaults to 20
                (server-side) and must not exceed 100.
            offset_token: Opaque token from a previous response's
                `next_offset_token` to fetch the next page.
            timeout: Overrides global timeout for this request. Unit is seconds.

        Returns:
            A page of collection summaries (name, eventually consistent
            point count and estimated size in bytes) plus an optional
            `next_offset_token`.
        """
        request = pb2.ListCollectionsRequest()
        if limit is not None:
            request.limit = limit
        if offset_token is not None:
            request.offset_token = offset_token
        response = self._collections.ListCollections(
            request,
            timeout=self._collections_timeout(timeout),
        )
        return serverless_models.CollectionsList(
            collections=[
                serverless_models.CollectionSummary(
                    collection_name=collection.collection_name,
                    point_count=collection.point_count
                    if collection.HasField("point_count")
                    else None,
                    size_bytes=collection.size_bytes
                    if collection.HasField("size_bytes")
                    else None,
                )
                for collection in response.collections
            ],
            next_offset_token=response.next_offset_token
            if response.HasField("next_offset_token")
            else None,
            time=response.time,
        )

    # endregion

    # region points
    # Same semantics as the regular client, minus parameters serverless does not
    # support: read consistency, shard selection, write ordering, filtered updates.

    def query_points(
        self,
        collection_name: str,
        query: types.PointId
        | list[float]
        | list[list[float]]
        | types.SparseVector
        | types.Query
        | types.NumpyArray
        | types.Document
        | types.Image
        | types.InferenceObject
        | None = None,
        using: Optional[str] = None,
        prefetch: types.Prefetch | list[types.Prefetch] | None = None,
        query_filter: Optional[types.Filter] = None,
        search_params: Optional[types.SearchParams] = None,
        limit: int = 10,
        offset: Optional[int] = None,
        with_payload: bool | Sequence[str] | types.PayloadSelector = True,
        with_vectors: bool | Sequence[str] = False,
        score_threshold: Optional[float] = None,
        timeout: Optional[int] = None,
        with_prefetch_scores: bool | None = None,
    ) -> types.QueryResponse:
        """Universal endpoint to run any available operation, such as search,
        recommendation, discovery, context search. Same as in the regular
        client, minus `consistency`, `shard_key_selector` and `lookup_from`,
        which serverless does not support.

        Args:
            collection_name: Collection to search in
            query:
                Query for the chosen search type operation.
                - If `str` - use string as UUID of the existing point as a search query.
                - If `int` - use integer as ID of the existing point as a search query.
                - If `list[float]` - use as a dense vector for nearest search.
                - If `list[list[float]]` - use as a multi-vector for nearest search.
                - If `SparseVector` - use as a sparse vector for nearest search.
                - If `Query` - use as a query for specific search type.
                - If `NumpyArray` - use as a dense vector for nearest search.
                - If `Document` - the server infers the vector from the document text
                  (serverless performs no client-side embedding inference).
                - If `None` - return first `limit` points from the collection.
            using:
                Name of the vectors to use for query.
                If `None` - use default vectors or provided in named vector structures.
            prefetch: Prefetch queries to make a selection of the data to be used with the main query
            query_filter:
                - Exclude vectors which doesn't fit given conditions.
                - If `None` - search among all vectors
            search_params: Additional search params
            limit: How many results return
            offset:
                Offset of the first result to return.
                May be used to paginate results.
                Note: large offset values may cause performance issues.
            with_payload:
                - Specify which stored payload should be attached to the result.
                - If `True` - attach all payload
                - If `False` - do not attach any payload
                - If List of string - include only specified fields
                - If `PayloadSelector` - use explicit rules
            with_vectors:
                - If `True` - Attach stored vector to the search result.
                - If `False` - Do not attach vector.
                - If List of string - include only specified fields
                - Default: `False`
            with_prefetch_scores:
                Include the original scores in each hit's `prefetch` field, in request order.
                Missing hits are None. Unscored hits have a None score.
            score_threshold:
                Define a minimal score threshold for the result.
                If defined, less similar results will not be returned.
                Score of the returned result might be higher or smaller than the threshold depending
                on the Distance function used.
                E.g. for cosine similarity only higher scores will be returned.
            timeout: Overrides global timeout for this search. Unit is seconds.

        Returns:
            QueryResponse structure containing list of found close points with similarity scores
        """
        # Type resolution only (e.g. a raw list becomes NearestQuery) - no client-side
        # embedding inference: Document/Image inputs go to the server as-is, serverless
        # inference is server-side only.
        query = QdrantFastembedMixin._resolve_query(query)
        return self._remote.query_points(
            collection_name=collection_name,
            query=query,
            using=using,
            prefetch=prefetch,
            query_filter=query_filter,
            search_params=search_params,
            limit=limit,
            offset=offset,
            with_payload=with_payload,
            with_vectors=with_vectors,
            score_threshold=score_threshold,
            timeout=timeout,
            with_prefetch_scores=with_prefetch_scores,
        )

    def query_batch_points(
        self,
        collection_name: str,
        requests: Sequence[types.QueryRequest],
        timeout: Optional[int] = None,
        on_error: types.BatchErrorMode | None = None,
    ) -> list[types.QueryResponse]:
        """Performs several queries in one request, same as in the regular
        client, minus `consistency`, which serverless does not support.

        Args:
            collection_name: Name of the collection
            requests: List of query requests
            timeout: Overrides global timeout for this request. Unit is seconds.
            on_error: Use "fail_query" to return query-specific errors in each response's error field.
                By default ("fail_batch"), one error fails the whole batch.

        Returns:
            List of query responses, in the same order as the requests
        """
        resolved_requests = []
        for request in requests:
            # Type resolution only, as in query_points - no client-side inference.
            request = deepcopy(request)
            request.query = QdrantFastembedMixin._resolve_query(request.query)
            resolved_requests.append(request)
        return self._remote.query_batch_points(
            collection_name=collection_name,
            requests=resolved_requests,
            timeout=timeout,
            on_error=on_error,
        )

    def query_points_groups(
        self,
        collection_name: str,
        group_by: str,
        query: types.PointId
        | list[float]
        | list[list[float]]
        | types.SparseVector
        | types.Query
        | types.NumpyArray
        | types.Document
        | types.Image
        | types.InferenceObject
        | None = None,
        using: Optional[str] = None,
        prefetch: types.Prefetch | list[types.Prefetch] | None = None,
        query_filter: Optional[types.Filter] = None,
        search_params: Optional[types.SearchParams] = None,
        limit: int = 10,
        group_size: int = 3,
        with_payload: bool | Sequence[str] | types.PayloadSelector = True,
        with_vectors: bool | Sequence[str] = False,
        score_threshold: Optional[float] = None,
        timeout: Optional[int] = None,
    ) -> types.GroupsResult:
        """Universal endpoint to run any available operation and group results
        by a payload field. Same as in the regular client, minus `consistency`,
        `shard_key_selector` and the cross-collection lookups (`lookup_from`,
        `with_lookup`), which serverless does not support.

        Args:
            collection_name: Collection to search in
            group_by: Payload field to group by; supports dot notation for
                nested fields
            query: Query for the chosen search type operation, same forms as in
                `query_points`
            using:
                Name of the vectors to use for query.
                If `None` - use default vectors or provided in named vector structures.
            prefetch: Prefetch queries to make a selection of the data to be used with the main query
            query_filter:
                - Exclude vectors which doesn't fit given conditions.
                - If `None` - search among all vectors
            search_params: Additional search params
            limit: How many groups return
            group_size: How many results return for a single group
            with_payload:
                - Specify which stored payload should be attached to the result.
                - If `True` - attach all payload
                - If `False` - do not attach any payload
                - If List of string - include only specified fields
                - If `PayloadSelector` - use explicit rules
            with_vectors:
                - If `True` - Attach stored vector to the search result.
                - If `False` - Do not attach vector.
                - If List of string - include only specified fields
                - Default: `False`
            score_threshold:
                Define a minimal score threshold for the result.
                If defined, less similar results will not be returned.
            timeout: Overrides global timeout for this search. Unit is seconds.

        Returns:
            List of groups with not more than `group_size` hits in each group
        """
        query = QdrantFastembedMixin._resolve_query(query)
        return self._remote.query_points_groups(
            collection_name=collection_name,
            group_by=group_by,
            query=query,
            using=using,
            prefetch=prefetch,
            query_filter=query_filter,
            search_params=search_params,
            limit=limit,
            group_size=group_size,
            with_payload=with_payload,
            with_vectors=with_vectors,
            score_threshold=score_threshold,
            timeout=timeout,
        )

    def retrieve(
        self,
        collection_name: str,
        ids: Sequence[types.PointId],
        with_payload: bool | Sequence[str] | types.PayloadSelector = True,
        with_vectors: bool | Sequence[str] = False,
        timeout: Optional[int] = None,
    ) -> list[types.Record]:
        """Retrieves points by ids.

        Args:
            collection_name: Name of the collection to retrieve from
            ids: List of ids to retrieve
            with_payload:
                - Specify which stored payload should be attached to the result.
                - If `True` - attach all payload
                - If `False` - do not attach any payload
                - If List of string - include only specified fields
                - If `PayloadSelector` - use explicit rules
            with_vectors:
                - If `True` - Attach stored vector to the search result.
                - If `False` - Do not attach vector.
                - If List of string - include only specified fields
                - Default: `False`
            timeout: Overrides global timeout for this request. Unit is seconds.

        Returns:
            List of points. Order of the points is not guaranteed;
            ids that do not exist are silently skipped.
        """
        return self._remote.retrieve(
            collection_name=collection_name,
            ids=ids,
            with_payload=with_payload,
            with_vectors=with_vectors,
            timeout=timeout,
        )

    def scroll(
        self,
        collection_name: str,
        scroll_filter: Optional[types.Filter] = None,
        limit: int = 10,
        order_by: Optional[types.OrderBy] = None,
        offset: Optional[types.PointId] = None,
        with_payload: bool | Sequence[str] | types.PayloadSelector = True,
        with_vectors: bool | Sequence[str] = False,
        timeout: Optional[int] = None,
    ) -> tuple[list[types.Record], Optional[types.PointId]]:
        """Scrolls over all points, optionally filtered.

        This method provides a way to iterate over all stored points with some
        optional filtering condition. Scroll does not apply any similarity
        estimations, it will return points sorted by id in ascending order.

        Args:
            collection_name: Name of the collection to scroll
            scroll_filter: If provided - only returns points matching the filtering conditions
            limit: How many points to return
            order_by: Order the records by a payload key. If `None` - order by id.
                Requires a range-capable payload index on the key.
            offset: If provided - skip points with ids less than given `offset`
            with_payload:
                - Specify which stored payload should be attached to the result.
                - If `True` - attach all payload
                - If `False` - do not attach any payload
                - If List of string - include only specified fields
                - If `PayloadSelector` - use explicit rules
            with_vectors:
                - If `True` - Attach stored vector to the search result.
                - If `False` - Do not attach vector.
                - If List of string - include only specified fields
                - Default: `False`
            timeout: Overrides global timeout for this request. Unit is seconds.

        Returns:
            A pair of (List of points) and (optional offset of the next scroll request).
            If the next offset is `None` - there are no more points to scroll.
        """
        return self._remote.scroll(
            collection_name=collection_name,
            scroll_filter=scroll_filter,
            limit=limit,
            order_by=order_by,
            offset=offset,
            with_payload=with_payload,
            with_vectors=with_vectors,
            timeout=timeout,
        )

    def count(
        self,
        collection_name: str,
        count_filter: Optional[types.Filter] = None,
        exact: bool = True,
        timeout: Optional[int] = None,
    ) -> types.CountResult:
        """Counts points in the collection.

        Counts points matching the filtering conditions, or all points if no
        filter is given.

        Args:
            collection_name: Name of the collection to count points in
            count_filter: Filtering conditions
            exact:
                - If `True` - provide the exact count of points matching the filter.
                - If `False` - provide the approximate count of points matching the filter.
                  Works faster.
            timeout: Overrides global timeout for this request. Unit is seconds.

        Returns:
            Amount of points in the collection matching the filter
        """
        return self._remote.count(
            collection_name=collection_name,
            count_filter=count_filter,
            exact=exact,
            timeout=timeout,
        )

    def facet(
        self,
        collection_name: str,
        key: str,
        facet_filter: Optional[types.Filter] = None,
        limit: int = 10,
        exact: bool = False,
        timeout: Optional[int] = None,
    ) -> types.FacetResponse:
        """Facet counts for the collection.

        For a specific payload key, returns unique values along with their counts.
        Higher counts come first in the results. Same as in the regular client,
        minus `consistency` and `shard_key_selector`, which serverless does not support.

        The key needs a payload index that supports exact match
        (keyword, integer with lookup, uuid or bool).

        Args:
            collection_name: Name of the collection
            key: Payload field to facet
            facet_filter: Filter to apply
            limit: Maximum number of hits to return
            exact:
                - If `True` - provide the exact count of points matching the filter.
                - If `False` - provide the approximate count of points matching the filter.
                  Works faster.
            timeout: Overrides global timeout for this request. Unit is seconds.

        Returns:
            Unique values in the facet and the amount of points that they cover.
        """
        return self._remote.facet(
            collection_name=collection_name,
            key=key,
            facet_filter=facet_filter,
            limit=limit,
            exact=exact,
            timeout=timeout,
        )

    def upsert(
        self,
        collection_name: str,
        points: types.Points,
        wait: bool = False,
        timeout: Optional[int] = None,
    ) -> types.UpdateResult:
        """Updates or inserts points into the collection.

        If a point with a given ID already exists - it will be overwritten.
        Same as in the regular client, minus `ordering`, `shard_key_selector`,
        `update_filter` and `update_mode`, which serverless does not support.

        Args:
            collection_name: To which collection to insert
            points: Batch or list of points to insert
            wait: Await for the write to be accepted on the server side.
                Default `False`: serverless reads are eventually consistent with
                writes, so waiting does not guarantee read-your-write anyway.
            timeout: Overrides global timeout for this request. Unit is seconds.

        Returns:
            Operation Result(UpdateResult)
        """
        return self._remote.upsert(
            collection_name=collection_name,
            points=points,
            wait=wait,
            timeout=timeout,
        )

    def update_vectors(
        self,
        collection_name: str,
        points: Sequence[types.PointVectors],
        wait: bool = False,
        timeout: Optional[int] = None,
    ) -> types.UpdateResult:
        """Updates specified vectors of the given points, keeping payload and
        the remaining vectors untouched.

        Args:
            collection_name: Name of the collection to update vectors in
            points: List of (id, vector) pairs to update
            wait: Await for the write to be accepted on the server side.
                Default `False`: serverless reads are eventually consistent with
                writes, so waiting does not guarantee read-your-write anyway.
            timeout: Overrides global timeout for this request. Unit is seconds.

        Returns:
            Operation Result(UpdateResult)
        """
        return self._remote.update_vectors(
            collection_name=collection_name,
            points=points,
            wait=wait,
            timeout=timeout,
        )

    def delete_vectors(
        self,
        collection_name: str,
        vectors: Sequence[str],
        points: Sequence[types.PointId],
        wait: bool = False,
        timeout: Optional[int] = None,
    ) -> types.UpdateResult:
        """Removes the given named vectors from the selected points, keeping
        the points themselves.

        Selection is currently limited to explicit ids. Once serverless
        supports filtered updates, this parameter will also accept
        filter-based selectors (a non-breaking type widening).

        Args:
            collection_name: Name of the collection to delete vectors from
            vectors: List of vector names to delete; use `""` for the unnamed
                default vector
            points: List of ids of the points to modify
            wait: Await for the write to be accepted on the server side.
                Default `False`: serverless reads are eventually consistent with
                writes, so waiting does not guarantee read-your-write anyway.
            timeout: Overrides global timeout for this request. Unit is seconds.

        Returns:
            Operation Result(UpdateResult)
        """
        return self._remote.delete_vectors(
            collection_name=collection_name,
            vectors=vectors,
            points=list(points),
            wait=wait,
            timeout=timeout,
        )

    def overwrite_payload(
        self,
        collection_name: str,
        payload: types.Payload,
        points: Sequence[types.PointId],
        wait: bool = False,
        timeout: Optional[int] = None,
    ) -> types.UpdateResult:
        """Replaces the entire payload of the selected points with the given payload.

        Unlike `set_payload`, existing keys not present in the new payload are
        removed. Selection is currently limited to explicit ids. Once
        serverless supports filtered updates, this parameter will also accept
        filter-based selectors (a non-breaking type widening).

        Args:
            collection_name: Name of the collection to overwrite payload in
            payload: Key-value pairs of payload to assign
            points: List of ids of the points to modify
            wait: Await for the write to be accepted on the server side.
                Default `False`: serverless reads are eventually consistent with
                writes, so waiting does not guarantee read-your-write anyway.
            timeout: Overrides global timeout for this request. Unit is seconds.

        Returns:
            Operation Result(UpdateResult)
        """
        return self._remote.overwrite_payload(
            collection_name=collection_name,
            payload=payload,
            points=list(points),
            wait=wait,
            timeout=timeout,
        )

    def clear_payload(
        self,
        collection_name: str,
        points: Sequence[types.PointId],
        wait: bool = False,
        timeout: Optional[int] = None,
    ) -> types.UpdateResult:
        """Removes the entire payload of the selected points.

        Selection is currently limited to explicit ids. Once serverless
        supports filtered updates, this parameter will also accept
        filter-based selectors (a non-breaking type widening).

        Args:
            collection_name: Name of the collection to clear payload in
            points: List of ids of the points to modify
            wait: Await for the write to be accepted on the server side.
                Default `False`: serverless reads are eventually consistent with
                writes, so waiting does not guarantee read-your-write anyway.
            timeout: Overrides global timeout for this request. Unit is seconds.

        Returns:
            Operation Result(UpdateResult)
        """
        return self._remote.clear_payload(
            collection_name=collection_name,
            points_selector=list(points),
            wait=wait,
            timeout=timeout,
        )

    def batch_update_points(
        self,
        collection_name: str,
        update_operations: Sequence[types.UpdateOperation],
        wait: bool = False,
        timeout: Optional[int] = None,
    ) -> list[types.UpdateResult]:
        """Performs a batch of point update operations in one request.

        Operations with filter-based selectors are rejected by the serverless
        service; select points by explicit ids inside each operation.

        Args:
            collection_name: Name of the collection to update
            update_operations: List of update operations (upsert, delete,
                set/overwrite/delete/clear payload, update/delete vectors)
            wait: Await for the write to be accepted on the server side.
                Default `False`: serverless reads are eventually consistent with
                writes, so waiting does not guarantee read-your-write anyway.
            timeout: Overrides global timeout for this request. Unit is seconds.

        Returns:
            List of operation results, one per operation
        """
        return self._remote.batch_update_points(
            collection_name=collection_name,
            update_operations=update_operations,
            wait=wait,
            timeout=timeout,
        )

    def delete(
        self,
        collection_name: str,
        points: Sequence[types.PointId],
        wait: bool = False,
        timeout: Optional[int] = None,
    ) -> types.UpdateResult:
        """Deletes selected points.

        Selection is currently limited to explicit ids. Once serverless
        supports filtered updates, this parameter will also accept
        filter-based selectors (a non-breaking type widening).

        Args:
            collection_name: Deletes points from this collection
            points: List of ids of the points to delete
            wait: Await for the write to be accepted on the server side.
                Default `False`: serverless reads are eventually consistent with
                writes, so waiting does not guarantee read-your-write anyway.
            timeout: Overrides global timeout for this request. Unit is seconds.

        Returns:
            Operation Result(UpdateResult)
        """
        return self._remote.delete(
            collection_name=collection_name,
            points_selector=list(points),
            wait=wait,
            timeout=timeout,
        )

    def set_payload(
        self,
        collection_name: str,
        payload: types.Payload,
        points: Sequence[types.PointId],
        key: Optional[str] = None,
        wait: bool = False,
        timeout: Optional[int] = None,
    ) -> types.UpdateResult:
        """Modifies payload of the selected points.

        Only the given payload values are merged into the stored payload;
        other existing keys stay untouched. Selection is currently limited to
        explicit ids. Once serverless supports filtered updates, this
        parameter will also accept filter-based selectors (a non-breaking
        type widening).

        Args:
            collection_name: Name of the collection to set payload in
            payload: Key-value pairs of payload to assign
            points: List of ids of the points to modify
            key: Path to the nested field in the payload to modify.
                If `None` - modify the root of the payload.
            wait: Await for the write to be accepted on the server side.
                Default `False`: serverless reads are eventually consistent with
                writes, so waiting does not guarantee read-your-write anyway.
            timeout: Overrides global timeout for this request. Unit is seconds.

        Returns:
            Operation Result(UpdateResult)
        """
        return self._remote.set_payload(
            collection_name=collection_name,
            payload=payload,
            points=list(points),
            key=key,
            wait=wait,
            timeout=timeout,
        )

    def delete_payload(
        self,
        collection_name: str,
        keys: Sequence[str],
        points: Sequence[types.PointId],
        wait: bool = False,
        timeout: Optional[int] = None,
    ) -> types.UpdateResult:
        """Removes the given payload keys from the selected points.

        Selection is currently limited to explicit ids. Once serverless
        supports filtered updates, this parameter will also accept
        filter-based selectors (a non-breaking type widening).

        Args:
            collection_name: Name of the collection to delete payload from
            keys: List of payload keys to remove
            points: List of ids of the points to modify
            wait: Await for the write to be accepted on the server side.
                Default `False`: serverless reads are eventually consistent with
                writes, so waiting does not guarantee read-your-write anyway.
            timeout: Overrides global timeout for this request. Unit is seconds.

        Returns:
            Operation Result(UpdateResult)
        """
        return self._remote.delete_payload(
            collection_name=collection_name,
            keys=keys,
            points=list(points),
            wait=wait,
            timeout=timeout,
        )

    # endregion
