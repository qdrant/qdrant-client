import importlib.metadata
import itertools
import json
import os
import shutil
import uuid
from copy import deepcopy
from io import TextIOWrapper
from typing import (
    Any,
    Generator,
    Iterable,
    Mapping,
    Sequence,
    get_args,
)
from uuid import uuid4

import numpy as np

from qdrant_client.common.client_warnings import show_warning, show_warning_once
from qdrant_client._pydantic_compat import to_dict
from qdrant_client.client_base import QdrantBase
from qdrant_client.conversions import common_types as types
from qdrant_client.http import models as rest_models
from qdrant_client.local.local_collection import (
    LocalCollection,
    QueryError,
    DEFAULT_VECTOR_NAME,
    ignore_mentioned_ids_filter,
    to_jsonable_python,
)
from qdrant_client.local.payload_value_setter import merge_payload

META_INFO_FILENAME = "meta.json"
# characters the server does not allow in collection and vector names
INVALID_NAME_CHARS = ("<", ">", ":", '"', "/", "\\", "|", "?", "*", "\0", "\x1f")


def _parse_search_params(search_params: types.SearchParams | None) -> types.SearchParams | None:
    """Coerce a plain dict, which the public API accepts in place of any REST model."""
    if isinstance(search_params, dict):
        return rest_models.SearchParams(**search_params)
    return search_params


def _has_ignored_search_params(search_params: types.SearchParams | None) -> bool:
    """`idf` is the only `SearchParams` field local mode acts on: it scopes the IDF corpus, which
    affects scores rather than the index traversal. Everything else describes index behaviour that
    an exact brute-force search has no use for (including `max_sparse_dims`, which only makes
    sparse search approximate).
    """
    if search_params is None:
        return False
    return bool(
        search_params.hnsw_ef
        or search_params.quantization
        or search_params.acorn
        or search_params.exact
        or search_params.indexed_only
        or search_params.max_sparse_dims
    )


class QdrantLocal(QdrantBase):
    """
    Everything Qdrant server can do, but locally.

    Use this implementation to run vector search without running a Qdrant server.
    Everything that works with local Qdrant will work with server Qdrant as well.

    Use for small-scale data, demos, and tests.
    If you need more speed or size, use Qdrant server.
    """

    LARGE_DATA_THRESHOLD = 20_000
    MMR_CANDIDATES_LIMIT_MAX = 16384

    def __init__(self, location: str, force_disable_check_same_thread: bool = False) -> None:
        """
        Initialize local Qdrant.

        Args:
            location: Where to store data. Can be a path to a directory or `:memory:` for in-memory storage.
            force_disable_check_same_thread: Disable SQLite check_same_thread check. Use only if you know what you are doing.
        """
        super().__init__()
        self.force_disable_check_same_thread = force_disable_check_same_thread
        self.location = location
        self.persistent = location != ":memory:"
        self.collections: dict[str, LocalCollection] = {}
        self.aliases: dict[str, str] = {}
        self._flock_file: TextIOWrapper | None = None
        self._load()
        self._closed: bool = False

    @property
    def closed(self) -> bool:
        return self._closed

    def close(self, **kwargs: Any) -> None:
        self._closed = True
        for collection in self.collections.values():
            if collection is not None:
                collection.close()
            else:
                show_warning(
                    message=f"Collection appears to be None before closing. The existing collections are: "
                    f"{list(self.collections.keys())}",
                    category=UserWarning,
                    stacklevel=4,
                )

        try:
            if self._flock_file is not None and not self._flock_file.closed:
                import portalocker  # `portalocker` can't be imported at the top level: it checks for writeable
                # directories on import and crashes in read-only systems even if local mode is not used

                portalocker.unlock(self._flock_file)
                self._flock_file.close()
        except TypeError:  # sometimes portalocker module can be garbage collected before
            # QdrantLocal instance
            pass

    def _load(self) -> None:
        deprecated_config_fields = ("init_from",)

        if not self.persistent:
            return
        os.makedirs(self.location, exist_ok=True)
        lock_file_path = os.path.join(self.location, ".lock")
        # Open without truncating and acquire the lock before inspecting or writing meta.json
        # so a failed concurrent constructor can never overwrite committed metadata.
        self._flock_file = open(lock_file_path, "a+")

        import portalocker  # `portalocker` can't be imported at the top level: it checks for writeable directories
        # on import and crashes in read-only systems even if local mode is not used

        try:
            portalocker.lock(
                self._flock_file,
                portalocker.LockFlags.EXCLUSIVE | portalocker.LockFlags.NON_BLOCKING,
            )
        except portalocker.exceptions.LockException:
            self._flock_file.close()
            self._flock_file = None
            raise RuntimeError(
                f"Storage folder {self.location} is already accessed by another instance of Qdrant client."
                f" If you require concurrent access, use Qdrant server instead."
            )

        try:
            meta_path = os.path.join(self.location, META_INFO_FILENAME)
            if not os.path.exists(meta_path):
                tmp_path = f"{meta_path}.tmp"
                with open(tmp_path, "w") as f:
                    f.write(json.dumps({"collections": {}, "aliases": {}}))
                os.replace(tmp_path, meta_path)
            else:
                with open(meta_path, "r") as f:
                    meta = json.load(f)
                    for collection_name, config_json in meta["collections"].items():
                        for key in (
                            deprecated_config_fields
                        ):  # fixes backward compatibility by removing parameters deleted
                            # from rest.CreateCollection
                            config_json.pop(key, None)
                        config = rest_models.CreateCollection(**config_json)
                        collection_path = self._collection_path(collection_name)
                        collection = LocalCollection(
                            config,
                            collection_path,
                            force_disable_check_same_thread=self.force_disable_check_same_thread,
                        )
                        self.collections[collection_name] = collection
                        if len(collection.ids) > self.LARGE_DATA_THRESHOLD:
                            show_warning(
                                f"Local mode is not recommended for collections with more than "
                                f"{self.LARGE_DATA_THRESHOLD:,} points. "
                                f"Collection <{collection_name}> contains {len(collection.ids)} points. "
                                "Consider using Qdrant in Docker or Qdrant Cloud for better performance "
                                "with large datasets.",
                                category=UserWarning,
                                stacklevel=5,
                            )
                    self.aliases = meta["aliases"]
                    # storages written before text indexes were recorded have none
                    for collection_name, indexes in meta.get("text_indexes", {}).items():
                        self.collections[collection_name].text_indexes = {
                            LocalCollection._canonical_payload_path(
                                field_name
                            ): rest_models.TextIndexParams(**params)
                            for field_name, params in indexes.items()
                        }
                    # storages written before payload schemas were recorded have none
                    for collection_name, schema in meta.get("payload_schema", {}).items():
                        self.collections[collection_name].payload_schema = {
                            LocalCollection._canonical_payload_path(
                                field_name
                            ): rest_models.PayloadSchemaType(schema_type)
                            for field_name, schema_type in schema.items()
                        }
                    # storages written before payload_schema existed may still have scoring
                    # text indexes; derive their TEXT schema so reopened collections match
                    # newly created text indexes in facet/order_by.
                    for collection in self.collections.values():
                        for field_name in collection.text_indexes:
                            collection.payload_schema.setdefault(
                                field_name, rest_models.PayloadSchemaType.TEXT
                            )
        except Exception:
            for collection in self.collections.values():
                if collection is not None:
                    collection.close()
            self.collections.clear()
            try:
                portalocker.unlock(self._flock_file)
            finally:
                self._flock_file.close()
                self._flock_file = None
            raise

    def _save(self, aliases: dict[str, str] | None = None) -> None:
        if not self.persistent:
            return

        if self.closed:
            raise RuntimeError("QdrantLocal instance is closed. Please create a new instance.")

        meta = json.dumps(
            {
                "collections": {
                    collection_name: to_dict(collection.config)
                    for collection_name, collection in self.collections.items()
                },
                "aliases": self.aliases if aliases is None else aliases,
                "text_indexes": {
                    collection_name: {
                        field_name: to_dict(params, exclude_none=True)
                        for field_name, params in collection.text_indexes.items()
                    }
                    for collection_name, collection in self.collections.items()
                    if collection.text_indexes
                },
                "payload_schema": {
                    collection_name: {
                        field_name: schema_type.value
                        for field_name, schema_type in collection.payload_schema.items()
                    }
                    for collection_name, collection in self.collections.items()
                    if collection.payload_schema
                },
            }
        )
        meta_path = os.path.join(self.location, META_INFO_FILENAME)
        # opening a file for writing empties it, so meta.json is only replaced by a complete copy
        tmp_path = f"{meta_path}.tmp"
        with open(tmp_path, "w") as f:
            f.write(meta)
        os.replace(tmp_path, meta_path)

    def _get_collection(self, collection_name: str) -> LocalCollection:
        if self.closed:
            raise RuntimeError("QdrantLocal instance is closed. Please create a new instance.")

        if collection_name in self.collections:
            return self.collections[collection_name]
        if collection_name in self.aliases:
            return self.collections[self.aliases[collection_name]]
        raise ValueError(f"Collection {collection_name} not found")

    @classmethod
    def _validate_query(
        cls,
        query: types.Query | None,
        using: str | None,
        prefetch: types.Prefetch | list[types.Prefetch] | None,
        score_threshold: float | None,
    ) -> None:
        # the server reports these per query in a batch with on_error="fail_query"
        if prefetch and query is None:
            raise QueryError("A query is needed to merge the prefetches.")

        if score_threshold is not None:
            if query is None:
                raise QueryError("A query is needed to use the score_threshold.")
            if isinstance(query, rest_models.OrderByQuery):
                raise QueryError("Can't use score_threshold with an order_by query.")

        if using and isinstance(
            query, (rest_models.FusionQuery, rest_models.RrfQuery, rest_models.DbsfQuery)
        ):
            raise QueryError("Fusion queries cannot be combined with the 'using' field.")

        if isinstance(query, rest_models.RrfQuery):
            if query.rrf.k is not None and query.rrf.k < 1:
                raise ValueError(f"rrf k value {query.rrf.k} is invalid. Must be 1 or larger.")

        elif isinstance(query, rest_models.NearestQuery):
            mmr = query.mmr
            if mmr is not None and mmr.candidates_limit is not None:
                if mmr.candidates_limit < 0:
                    raise ValueError(
                        f"mmr candidates_limit value {mmr.candidates_limit} is invalid."
                        f" Must be 0 or larger."
                    )
                if mmr.candidates_limit > cls.MMR_CANDIDATES_LIMIT_MAX:
                    raise ValueError(
                        f"mmr candidates_limit value {mmr.candidates_limit} is invalid."
                        f" Must be {cls.MMR_CANDIDATES_LIMIT_MAX} or smaller."
                    )

        elif isinstance(query, rest_models.RelevanceFeedbackQuery):
            naive = query.relevance_feedback.strategy.naive
            if naive.b < 0:
                raise ValueError(
                    f"naive feedback b value {naive.b} is invalid. Must be 0 or larger."
                )

    @classmethod
    def _validate_prefetch(cls, prefetch: types.Prefetch | list[types.Prefetch] | None) -> None:
        if prefetch is None:
            return

        prefetches = prefetch if isinstance(prefetch, list) else [prefetch]
        for item in prefetches:
            if item.limit is not None and item.limit < 1:
                raise ValueError(
                    f"prefetch limit value {item.limit} is invalid. Must be 1 or larger."
                )
            cls._validate_query(item.query, item.using, item.prefetch, item.score_threshold)
            cls._validate_prefetch(item.prefetch)

    def search_matrix_offsets(
        self,
        collection_name: str,
        query_filter: types.Filter | None = None,
        limit: int = 3,
        sample: int = 10,
        using: str | None = None,
        **kwargs: Any,
    ) -> types.SearchMatrixOffsetsResponse:
        if limit < 1:
            raise ValueError(f"limit value {limit} is invalid. Must be 1 or larger.")
        if sample < 2:
            raise ValueError(f"sample value {sample} is invalid. Must be 2 or larger.")
        collection = self._get_collection(collection_name)
        return collection.search_matrix_offsets(
            query_filter=query_filter, limit=limit, sample=sample, using=using
        )

    def search_matrix_pairs(
        self,
        collection_name: str,
        query_filter: types.Filter | None = None,
        limit: int = 3,
        sample: int = 10,
        using: str | None = None,
        **kwargs: Any,
    ) -> types.SearchMatrixPairsResponse:
        if limit < 1:
            raise ValueError(f"limit value {limit} is invalid. Must be 1 or larger.")
        if sample < 2:
            raise ValueError(f"sample value {sample} is invalid. Must be 2 or larger.")
        collection = self._get_collection(collection_name)
        return collection.search_matrix_pairs(
            query_filter=query_filter, limit=limit, sample=sample, using=using
        )

    def _resolve_query_input(
        self,
        collection_name: str,
        query: types.Query | None,
        using: str | None,
        lookup_from: types.LookupLocation | None,
    ) -> tuple[types.Query, set[types.PointId]]:
        """
        Resolves any possible ids into vectors and returns a new query object, along with a set of the mentioned
        point ids that should be filtered when searching.
        """

        lookup_collection_name = lookup_from.collection if lookup_from else collection_name
        collection = self._get_collection(lookup_collection_name)

        search_in_vector_name = using if using is not None else DEFAULT_VECTOR_NAME
        vector_name = (
            lookup_from.vector
            if lookup_from is not None and lookup_from.vector is not None
            else search_in_vector_name
        )

        # mentioned ids in the search collection which should be excluded from search
        mentioned_ids: set[types.PointId] = set()

        def input_into_vector(
            vector_input: types.VectorInput,
        ) -> types.VectorInput:
            if isinstance(vector_input, get_args(types.PointId)):
                if isinstance(vector_input, uuid.UUID):
                    vector_input = str(vector_input)
                point_id = vector_input  # rename for clarity
                vec = collection._vector_by_point_id(vector_name, point_id)
                if collection_name == lookup_collection_name:
                    mentioned_ids.add(point_id)
                return vec
            else:
                return vector_input

        query = deepcopy(query)
        if isinstance(query, rest_models.NearestQuery):
            query.nearest = input_into_vector(query.nearest)

        elif isinstance(query, rest_models.RecommendQuery):
            if query.recommend.negative is not None:
                query.recommend.negative = [
                    input_into_vector(vector_input) for vector_input in query.recommend.negative
                ]
            if query.recommend.positive is not None:
                query.recommend.positive = [
                    input_into_vector(vector_input) for vector_input in query.recommend.positive
                ]

        elif isinstance(query, rest_models.DiscoverQuery):
            query.discover.target = input_into_vector(query.discover.target)
            pairs = (
                query.discover.context
                if isinstance(query.discover.context, list)
                else [query.discover.context]
            )
            query.discover.context = [
                rest_models.ContextPair(
                    positive=input_into_vector(pair.positive),
                    negative=input_into_vector(pair.negative),
                )
                for pair in pairs
            ]
        elif isinstance(query, rest_models.ContextQuery):
            pairs = query.context if isinstance(query.context, list) else [query.context]
            query.context = [
                rest_models.ContextPair(
                    positive=input_into_vector(pair.positive),
                    negative=input_into_vector(pair.negative),
                )
                for pair in pairs
            ]
        elif isinstance(query, rest_models.RelevanceFeedbackQuery):
            query.relevance_feedback.target = input_into_vector(query.relevance_feedback.target)
            for item in query.relevance_feedback.feedback:
                item.example = input_into_vector(item.example)
        elif isinstance(query, rest_models.OrderByQuery):
            pass
        elif isinstance(query, rest_models.FusionQuery):
            pass
        elif isinstance(query, rest_models.RrfQuery):
            pass
        elif isinstance(query, rest_models.DbsfQuery):
            pass
        elif isinstance(query, rest_models.FormulaQuery):
            pass
        elif isinstance(query, rest_models.SampleQuery):
            pass
        elif isinstance(query, rest_models.TextQuery):
            pass
        elif query is not None and not isinstance(query, get_args(rest_models.Query)):
            # a bare vector input, e.g. a point id, is a shorthand for a nearest query
            query = rest_models.NearestQuery(nearest=input_into_vector(query))

        return query, mentioned_ids

    def _resolve_prefetches_input(
        self,
        prefetch: Sequence[types.Prefetch] | types.Prefetch | None,
        collection_name: str,
        mentioned_ids: set[types.PointId],
    ) -> list[types.Prefetch]:
        if prefetch is None:
            return []

        if isinstance(prefetch, list) and len(prefetch) == 0:
            return []

        prefetches = []
        if isinstance(prefetch, types.Prefetch):
            # nested prefetches are resolved recursively in `_resolve_prefetch_input`,
            # they must not be hoisted to this level
            prefetches = [prefetch]
        elif isinstance(prefetch, Sequence):
            prefetches = list(prefetch)

        return [
            self._resolve_prefetch_input(prefetch, collection_name, mentioned_ids)
            for prefetch in prefetches
            if prefetch is not None
        ]

    def _resolve_prefetch_input(
        self, prefetch: types.Prefetch, collection_name: str, mentioned_ids: set[types.PointId]
    ) -> types.Prefetch:
        """
        Resolves a copy of a prefetch tree and adds the point ids mentioned anywhere in it to
        `mentioned_ids`. The server excludes these ids from every prefetch, so they belong in the
        root filter.
        """
        if prefetch.query is None:
            return prefetch

        prefetch = deepcopy(prefetch)
        query, query_mentioned_ids = self._resolve_query_input(
            collection_name,
            prefetch.query,
            prefetch.using,
            prefetch.lookup_from,
        )
        prefetch.query = query
        mentioned_ids.update(query_mentioned_ids)

        prefetch.prefetch = self._resolve_prefetches_input(
            prefetch.prefetch, collection_name, mentioned_ids
        )

        return prefetch

    def query_points(
        self,
        collection_name: str,
        query: types.Query | None = None,
        using: str | None = None,
        prefetch: types.Prefetch | list[types.Prefetch] | None = None,
        query_filter: types.Filter | None = None,
        search_params: types.SearchParams | None = None,
        limit: int = 10,
        offset: int | None = None,
        with_payload: types.WithPayloadInterface = True,
        with_vectors: types.WithVector = False,
        score_threshold: float | None = None,
        lookup_from: types.LookupLocation | None = None,
        with_prefetch_scores: bool | None = None,
        **kwargs: Any,
    ) -> types.QueryResponse:
        if limit < 1:
            raise ValueError(f"limit value {limit} is invalid. Must be 1 or larger.")
        if offset is not None and offset < 0:
            raise ValueError(f"offset value {offset} is invalid. Must be 0 or larger.")
        self._validate_query(query, using, prefetch, score_threshold)
        self._validate_prefetch(prefetch)

        collection = self._get_collection(collection_name)

        search_params = _parse_search_params(search_params)
        if _has_ignored_search_params(search_params):
            show_warning_once(
                message="Local mode performs exact (brute-force) search, so `search_params` has"
                " no effect, with the exception of `idf`.",
                idx="local_query_points_search_params_ignored",
                stacklevel=5,
            )

        mentioned_ids: set[types.PointId] = set()
        if query is not None:
            query, mentioned_ids = self._resolve_query_input(
                collection_name, query, using, lookup_from
            )

        prefetch = self._resolve_prefetches_input(prefetch, collection_name, mentioned_ids)
        query_filter = ignore_mentioned_ids_filter(query_filter, list(mentioned_ids))

        return collection.query_points(
            query=query,
            prefetch=prefetch,
            query_filter=query_filter,
            using=using,
            score_threshold=score_threshold,
            limit=limit,
            offset=offset or 0,
            with_payload=with_payload,
            with_vectors=with_vectors,
            with_prefetch_scores=with_prefetch_scores,
            search_params=search_params,
        )

    def query_batch_points(
        self,
        collection_name: str,
        requests: Sequence[types.QueryRequest],
        on_error: types.BatchErrorMode | None = None,
        **kwargs: Any,
    ) -> list[types.QueryResponse]:
        mode = rest_models.BatchErrorMode(on_error) if on_error is not None else None
        results = []
        for request in requests:
            try:
                result = self.query_points(
                    collection_name=collection_name,
                    query=request.query,
                    prefetch=request.prefetch,
                    query_filter=request.filter,
                    search_params=request.params,
                    limit=request.limit if request.limit is not None else 10,
                    offset=request.offset,
                    with_payload=request.with_payload,
                    with_vectors=request.with_vector,
                    score_threshold=request.score_threshold,
                    using=request.using,
                    lookup_from=request.lookup_from,
                    with_prefetch_scores=request.with_prefetch_scores,
                )
            except QueryError as error:
                if mode != rest_models.BatchErrorMode.QUERY:
                    raise
                result = types.QueryResponse(points=[], error=error.as_batch_error())
            results.append(result)
        return results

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
        using: str | None = None,
        prefetch: types.Prefetch | list[types.Prefetch] | None = None,
        query_filter: types.Filter | None = None,
        search_params: types.SearchParams | None = None,
        limit: int = 10,
        group_size: int = 3,
        with_payload: types.WithPayloadInterface = True,
        with_vectors: types.WithVector = False,
        score_threshold: float | None = None,
        with_lookup: types.WithLookupInterface | None = None,
        lookup_from: types.LookupLocation | None = None,
        **kwargs: Any,
    ) -> types.GroupsResult:
        if limit < 1:
            raise ValueError(f"limit value {limit} is invalid. Must be 1 or larger.")
        if group_size < 1:
            raise ValueError(f"group_size value {group_size} is invalid. Must be 1 or larger.")
        self._validate_query(query, using, prefetch, score_threshold)
        self._validate_prefetch(prefetch)

        collection = self._get_collection(collection_name)

        search_params = _parse_search_params(search_params)
        if _has_ignored_search_params(search_params):
            show_warning_once(
                message="Local mode performs exact (brute-force) search, so `search_params` has"
                " no effect, with the exception of `idf`.",
                idx="local_query_points_search_params_ignored",
                stacklevel=5,
            )

        mentioned_ids: set[types.PointId] = set()
        if query is not None:
            query, mentioned_ids = self._resolve_query_input(
                collection_name, query, using, lookup_from
            )

        prefetch = self._resolve_prefetches_input(prefetch, collection_name, mentioned_ids)
        query_filter = ignore_mentioned_ids_filter(query_filter, list(mentioned_ids))

        with_lookup_collection = None
        if with_lookup is not None:
            if isinstance(with_lookup, str):
                with_lookup_collection = self._get_collection(with_lookup)
            else:
                with_lookup_collection = self._get_collection(with_lookup.collection)

        return collection.query_groups(
            query=query,
            query_filter=query_filter,
            using=using,
            prefetch=prefetch,
            limit=limit,
            group_by=group_by,
            group_size=group_size,
            with_payload=with_payload,
            with_vectors=with_vectors,
            score_threshold=score_threshold,
            with_lookup=with_lookup,
            with_lookup_collection=with_lookup_collection,
            search_params=search_params,
        )

    def scroll(
        self,
        collection_name: str,
        scroll_filter: types.Filter | None = None,
        limit: int = 10,
        order_by: types.OrderBy | None = None,
        offset: types.PointId | None = None,
        with_payload: types.WithPayloadInterface = True,
        with_vectors: types.WithVector = False,
        **kwargs: Any,
    ) -> tuple[list[types.Record], types.PointId | None]:
        if limit < 1:
            raise ValueError(f"limit value {limit} is invalid. Must be 1 or larger.")
        collection = self._get_collection(collection_name)
        return collection.scroll(
            scroll_filter=scroll_filter,
            limit=limit,
            order_by=order_by,
            offset=offset,
            with_payload=with_payload,
            with_vectors=with_vectors,
        )

    def count(
        self,
        collection_name: str,
        count_filter: types.Filter | None = None,
        exact: bool = True,
        **kwargs: Any,
    ) -> types.CountResult:
        collection = self._get_collection(collection_name)
        return collection.count(count_filter=count_filter)

    def facet(
        self,
        collection_name: str,
        key: str,
        facet_filter: types.Filter | None = None,
        limit: int = 10,
        exact: bool = False,
        **kwargs: Any,
    ) -> types.FacetResponse:
        if limit < 1:
            raise ValueError(f"limit value {limit} is invalid. Must be 1 or larger.")
        collection = self._get_collection(collection_name)
        return collection.facet(key=key, facet_filter=facet_filter, limit=limit)

    def upsert(
        self,
        collection_name: str,
        points: types.Points,
        update_filter: types.Filter | None = None,
        update_mode: types.UpdateMode | None = None,
        **kwargs: Any,
    ) -> types.UpdateResult:
        collection = self._get_collection(collection_name)
        collection.upsert(points, update_filter=update_filter, update_mode=update_mode)
        return self._default_update_result()

    def update_vectors(
        self,
        collection_name: str,
        points: Sequence[types.PointVectors],
        update_filter: types.Filter | None = None,
        **kwargs: Any,
    ) -> types.UpdateResult:
        collection = self._get_collection(collection_name)
        collection.update_vectors(points, update_filter=update_filter)
        return self._default_update_result()

    def delete_vectors(
        self,
        collection_name: str,
        vectors: Sequence[str],
        points: types.PointsSelector,
        **kwargs: Any,
    ) -> types.UpdateResult:
        collection = self._get_collection(collection_name)
        collection.delete_vectors(vectors, points)
        return self._default_update_result()

    def retrieve(
        self,
        collection_name: str,
        ids: Sequence[types.PointId],
        with_payload: types.WithPayloadInterface = True,
        with_vectors: types.WithVector = False,
        **kwargs: Any,
    ) -> list[types.Record]:
        collection = self._get_collection(collection_name)
        return collection.retrieve(ids, with_payload, with_vectors)

    @classmethod
    def _default_update_result(cls, operation_id: int = 0) -> types.UpdateResult:
        return types.UpdateResult(
            operation_id=operation_id,
            status=rest_models.UpdateStatus.COMPLETED,
        )

    def delete(
        self, collection_name: str, points_selector: types.PointsSelector, **kwargs: Any
    ) -> types.UpdateResult:
        collection = self._get_collection(collection_name)
        collection.delete(points_selector)
        return self._default_update_result()

    def set_payload(
        self,
        collection_name: str,
        payload: types.Payload,
        points: types.PointsSelector,
        key: str | None = None,
        **kwargs: Any,
    ) -> types.UpdateResult:
        collection = self._get_collection(collection_name)
        collection.set_payload(payload=payload, selector=points, key=key)
        return self._default_update_result()

    def overwrite_payload(
        self,
        collection_name: str,
        payload: types.Payload,
        points: types.PointsSelector,
        **kwargs: Any,
    ) -> types.UpdateResult:
        collection = self._get_collection(collection_name)
        collection.overwrite_payload(payload=payload, selector=points)
        return self._default_update_result()

    def delete_payload(
        self,
        collection_name: str,
        keys: Sequence[str],
        points: types.PointsSelector,
        **kwargs: Any,
    ) -> types.UpdateResult:
        collection = self._get_collection(collection_name)
        collection.delete_payload(keys=keys, selector=points)
        return self._default_update_result()

    def clear_payload(
        self, collection_name: str, points_selector: types.PointsSelector, **kwargs: Any
    ) -> types.UpdateResult:
        collection = self._get_collection(collection_name)
        collection.clear_payload(selector=points_selector)
        return self._default_update_result()

    def batch_update_points(
        self,
        collection_name: str,
        update_operations: Sequence[types.UpdateOperation],
        **kwargs: Any,
    ) -> list[types.UpdateResult]:
        collection = self._get_collection(collection_name)
        collection.batch_update_points(update_operations)
        return [self._default_update_result()] * len(update_operations)

    def update_collection_aliases(
        self, change_aliases_operations: Sequence[types.AliasOperations], **kwargs: Any
    ) -> bool:
        if self.closed:
            raise RuntimeError("QdrantLocal instance is closed. Please create a new instance.")

        # apply the operations to a copy, so a rejected one leaves the aliases untouched
        aliases = self.aliases.copy()
        for operation in change_aliases_operations:
            if isinstance(operation, rest_models.CreateAliasOperation):
                collection_name = operation.create_alias.collection_name
                # an alias must point at a collection, not at another alias
                if collection_name not in self.collections:
                    raise ValueError(f"Collection {collection_name} not found")
                alias_name = operation.create_alias.alias_name
                # and must not take the name of an existing collection
                if alias_name in self.collections:
                    raise ValueError(f"Collection {alias_name} already exists")
                aliases[alias_name] = collection_name
            elif isinstance(operation, rest_models.DeleteAliasOperation):
                aliases.pop(operation.delete_alias.alias_name, None)
            elif isinstance(operation, rest_models.RenameAliasOperation):
                new_name = operation.rename_alias.new_alias_name
                old_name = operation.rename_alias.old_alias_name
                # the new name must not take the name of an existing collection either
                if new_name in self.collections:
                    raise ValueError(f"Collection {new_name} already exists")
                if old_name not in aliases:
                    raise ValueError(f"Alias {old_name} does not exist")
                aliases[new_name] = aliases.pop(old_name)
            else:
                raise ValueError(f"Unknown operation: {operation}")
        # save first, so a failed write leaves the aliases in memory untouched as well
        self._save(aliases=aliases)
        self.aliases = aliases
        return True

    def get_collection_aliases(
        self, collection_name: str, **kwargs: Any
    ) -> types.CollectionsAliasesResponse:
        if self.closed:
            raise RuntimeError("QdrantLocal instance is closed. Please create a new instance.")

        return types.CollectionsAliasesResponse(
            aliases=[
                rest_models.AliasDescription(
                    alias_name=alias_name,
                    collection_name=name,
                )
                for alias_name, name in self.aliases.items()
                if name == collection_name
            ]
        )

    def get_aliases(self, **kwargs: Any) -> types.CollectionsAliasesResponse:
        if self.closed:
            raise RuntimeError("QdrantLocal instance is closed. Please create a new instance.")

        return types.CollectionsAliasesResponse(
            aliases=[
                rest_models.AliasDescription(
                    alias_name=alias_name,
                    collection_name=name,
                )
                for alias_name, name in self.aliases.items()
            ]
        )

    def get_collections(self, **kwargs: Any) -> types.CollectionsResponse:
        if self.closed:
            raise RuntimeError("QdrantLocal instance is closed. Please create a new instance.")

        return types.CollectionsResponse(
            collections=[
                rest_models.CollectionDescription(name=name)
                for name, _ in self.collections.items()
            ]
        )

    def get_collection(self, collection_name: str, **kwargs: Any) -> types.CollectionInfo:
        collection = self._get_collection(collection_name)
        return collection.info()

    def collection_exists(self, collection_name: str, **kwargs: Any) -> bool:
        try:
            self._get_collection(collection_name)
            return True
        except ValueError:
            return False

    def update_collection(
        self,
        collection_name: str,
        sparse_vectors_config: Mapping[str, types.SparseVectorParams] | None = None,
        metadata: types.Payload | None = None,
        vectors_config: types.VectorsConfigDiff | None = None,
        **kwargs: Any,
    ) -> bool:
        _collection = self._get_collection(collection_name)
        # stored as JSON, like the server does: datetimes and UUIDs become strings
        metadata = to_jsonable_python(metadata)

        # like the server, check every diff before applying any of them. Dense vector diffs
        # have nothing to change in local mode, their names are checked all the same
        if isinstance(vectors_config, Mapping):
            for vector_name in vectors_config:
                if (
                    vector_name not in _collection.vectors_config
                    and vector_name not in _collection.multivectors_config
                ):
                    raise ValueError(f"Wrong input: Not existing vector name error: {vector_name}")
        for vector_name in sparse_vectors_config or {}:
            if vector_name not in _collection.sparse_vectors:
                raise ValueError(f"Vector {vector_name} does not exist in the collection")

        updated = False
        if sparse_vectors_config is not None:
            for vector_name, vector_params in sparse_vectors_config.items():
                _collection.update_sparse_vectors_config(vector_name, vector_params)
            updated = True

        if metadata is not None:
            if _collection.config.metadata is None:
                _collection.config.metadata = {}
            merge_payload(_collection.config.metadata, metadata)
            updated = True

        self._save()
        return updated

    @staticmethod
    def _validate_new_collection_name(collection_name: str) -> None:
        # same characters as the server rejects on creation, names of already existing
        # collections are not checked to keep them accessible
        for char in INVALID_NAME_CHARS:
            if char in collection_name:
                raise ValueError(f"Collection name cannot contain {char!r} char")
        if collection_name in ("", ".", ".."):
            raise ValueError(f"Collection name cannot be {collection_name!r}")
        if len(collection_name) > 255:
            raise ValueError("Collection name must be at most 255 characters long")

    @staticmethod
    def _validate_new_vector_name(vector_name: str, kind: str) -> None:
        # same rules as the server, which keeps vectors in directories named after them,
        # the empty name is the unnamed vector
        if len(vector_name.encode()) > 200:
            raise ValueError(
                f"Invalid {kind} vector name `{vector_name}`: must be at most 200 bytes long"
            )
        for char in INVALID_NAME_CHARS:
            if char in vector_name:
                raise ValueError(
                    f"Invalid {kind} vector name `{vector_name}`: cannot contain {char!r} char"
                )
        if vector_name in (".", ".."):
            raise ValueError(f"Invalid {kind} vector name `{vector_name}`")

    @staticmethod
    def _validate_new_vector_size(size: int) -> None:
        if not 1 <= size <= 65536:
            raise ValueError(f"Vector size {size} is invalid. Must be from 1 to 65536.")

    @classmethod
    def _validate_new_collection_config(
        cls,
        vectors_config: types.VectorParams | Mapping[str, types.VectorParams] | None,
        sparse_vectors_config: Mapping[str, types.SparseVectorParams] | None,
    ) -> None:
        """Check a vector configuration the way `create_collection` will, so that a rejected
        `recreate_collection` leaves the existing collection untouched."""
        if isinstance(vectors_config, Mapping):
            for vector_name, vector_params in vectors_config.items():
                cls._validate_new_vector_name(vector_name, "dense")
                cls._validate_new_vector_size(vector_params.size)
        elif vectors_config is not None:
            cls._validate_new_vector_size(vectors_config.size)
        for vector_name in sparse_vectors_config or {}:
            cls._validate_new_vector_name(vector_name, "sparse")
        # the server reserves the empty name for the default dense vector
        if sparse_vectors_config is not None and "" in sparse_vectors_config:
            raise ValueError("Sparse vector name cannot be empty")
        if isinstance(vectors_config, Mapping):
            for vector_name in vectors_config:
                if vector_name in (sparse_vectors_config or {}):
                    raise ValueError(
                        "Dense and sparse vector names must be unique - "
                        f"duplicate found with '{vector_name}'"
                    )

    def _collection_path(self, collection_name: str) -> str | None:
        if self.persistent:
            # names come from users and from meta.json, the path must stay strictly inside
            # `collection/`, otherwise absolute paths and `..` would escape the storage folder
            # (nested legacy names like `a/b` are still allowed, new ones are rejected on creation)
            # symlinks are resolved, so a planted link can't point the path outside either
            base_path = os.path.realpath(os.path.join(self.location, "collection"))
            path = os.path.realpath(os.path.join(base_path, collection_name))
            try:
                is_inside = (
                    path != base_path and os.path.commonpath([base_path, path]) == base_path
                )
            except ValueError:
                is_inside = False
            if not is_inside:
                raise ValueError(
                    f"Collection name {collection_name!r} is not allowed, it points outside of the storage folder"
                )
            return os.path.join(self.location, "collection", collection_name)
        else:
            return None

    def delete_collection(self, collection_name: str, **kwargs: Any) -> bool:
        if self.closed:
            raise RuntimeError("QdrantLocal instance is closed. Please create a new instance.")

        existed = collection_name in self.collections
        old_collection = self.collections.pop(collection_name, None)
        old_aliases = self.aliases
        self.aliases = {
            alias_name: name
            for alias_name, name in self.aliases.items()
            if name != collection_name
        }
        try:
            # Persist removal from meta.json before removing on-disk files so an
            # interrupted delete cannot reopen an empty collection with stale schemas.
            self._save()
        except Exception:
            if old_collection is not None:
                self.collections[collection_name] = old_collection
            self.aliases = old_aliases
            raise
        if old_collection is not None:
            old_collection.close()
        collection_path = self._collection_path(collection_name)
        if collection_path is not None:
            shutil.rmtree(collection_path, ignore_errors=True)
        return existed

    def create_collection(
        self,
        collection_name: str,
        vectors_config: types.VectorParams | Mapping[str, types.VectorParams] | None = None,
        sparse_vectors_config: Mapping[str, types.SparseVectorParams] | None = None,
        metadata: types.Payload | None = None,
        # accepted for signature parity with the remote client and ignored: memory placement
        # and quantized rescoring are meaningless in local mode
        payload: types.PayloadStorageParams | None = None,
        id_tracker: types.IdTrackerParams | None = None,
        rescoring_strategy: types.RescoringStrategy | None = None,
        **kwargs: Any,
    ) -> bool:
        """Create a local collection after validating its name and vector configuration."""
        if self.closed:
            raise RuntimeError("QdrantLocal instance is closed. Please create a new instance.")

        self._validate_new_collection_name(collection_name)
        self._validate_new_collection_config(vectors_config, sparse_vectors_config)
        if collection_name in self.collections:
            raise ValueError(f"Collection {collection_name} already exists")
        # a collection must not take the name of an existing alias either
        if collection_name in self.aliases:
            raise ValueError(f"Alias {collection_name} already exists")
        # stored as JSON, like the server does: datetimes and UUIDs become strings
        metadata = to_jsonable_python(metadata)
        collection_path = self._collection_path(collection_name)
        if collection_path is not None:
            # Clear any leftover directory from an interrupted delete before creating a fresh store.
            shutil.rmtree(collection_path, ignore_errors=True)
            os.makedirs(collection_path, exist_ok=True)

        collection = LocalCollection(
            rest_models.CreateCollection(
                vectors=vectors_config or {},
                sparse_vectors=sparse_vectors_config,
                metadata=metadata,
            ),
            location=collection_path,
            force_disable_check_same_thread=self.force_disable_check_same_thread,
        )
        self.collections[collection_name] = collection

        self._save()
        return True

    def recreate_collection(
        self,
        collection_name: str,
        vectors_config: types.VectorParams | Mapping[str, types.VectorParams] | None = None,
        sparse_vectors_config: Mapping[str, types.SparseVectorParams] | None = None,
        metadata: types.Payload | None = None,
        payload: types.PayloadStorageParams | None = None,
        id_tracker: types.IdTrackerParams | None = None,
        rescoring_strategy: types.RescoringStrategy | None = None,
        **kwargs: Any,
    ) -> bool:
        self._validate_new_collection_name(collection_name)
        # a rejected configuration must not cost the caller the existing collection
        self._validate_new_collection_config(vectors_config, sparse_vectors_config)
        self.delete_collection(collection_name)
        return self.create_collection(
            collection_name,
            vectors_config,
            sparse_vectors_config,
            metadata=metadata,
            payload=payload,
            id_tracker=id_tracker,
            rescoring_strategy=rescoring_strategy,
        )

    def upload_points(
        self,
        collection_name: str,
        points: Iterable[types.PointStruct],
        update_filter: types.Filter | None = None,
        update_mode: types.UpdateMode | None = None,
        **kwargs: Any,
    ) -> None:
        # upload_points in local mode behaves like upload_points with wait=True in server mode
        self._upload_points(
            collection_name, points, update_filter=update_filter, update_mode=update_mode
        )

    def _upload_points(
        self,
        collection_name: str,
        points: Iterable[types.PointStruct | types.Record],
        update_filter: types.Filter | None = None,
        update_mode: types.UpdateMode | None = None,
    ) -> None:
        collection = self._get_collection(collection_name)
        point_structs = [
            rest_models.PointStruct(
                id=point.id,
                vector=point.vector or {},
                payload=point.payload or {},
            )
            for point in points
        ]
        # remote mode sends no request for an empty upload, while an empty upsert is an error
        if len(point_structs) > 0:
            collection.upsert(point_structs, update_filter=update_filter, update_mode=update_mode)

    def upload_collection(
        self,
        collection_name: str,
        vectors: dict[str, types.NumpyArray] | types.NumpyArray | Iterable[types.VectorStruct],
        payload: Iterable[dict[Any, Any]] | None = None,
        ids: Iterable[types.PointId] | None = None,
        update_filter: types.Filter | None = None,
        update_mode: types.UpdateMode | None = None,
        **kwargs: Any,
    ) -> None:
        # upload_collection in local mode behaves like upload_collection with wait=True in server mode
        def uuid_generator() -> Generator[str, None, None]:
            while True:
                yield str(uuid4())

        collection = self._get_collection(collection_name)
        if isinstance(vectors, dict) and any(isinstance(v, np.ndarray) for v in vectors.values()):
            if len(set([arr.shape[0] for arr in vectors.values()])) != 1:
                raise ValueError("Each named vector should have the same number of vectors")

            num_vectors = next(iter(vectors.values())).shape[0]
            # convert dict[str, np.ndarray] to list[dict[str, list[float]]]
            vectors = [
                {name: vectors[name][i].tolist() for name in vectors.keys()}
                for i in range(num_vectors)
            ]

        point_structs = [
            rest_models.PointStruct(
                id=str(point_id) if isinstance(point_id, uuid.UUID) else point_id,
                vector=(vector.tolist() if isinstance(vector, np.ndarray) else vector) or {},
                payload=payload or {},
            )
            for (point_id, vector, payload) in zip(
                uuid_generator() if ids is None else ids,
                iter(vectors),
                itertools.cycle([{}]) if payload is None else payload,
            )
        ]
        # remote mode sends no request for an empty upload, while an empty upsert is an error
        if len(point_structs) > 0:
            collection.upsert(point_structs, update_filter=update_filter, update_mode=update_mode)

    def create_payload_index(
        self,
        collection_name: str,
        field_name: str,
        field_schema: types.PayloadSchemaType | None = None,
        field_type: types.PayloadSchemaType | None = None,
        **kwargs: Any,
    ) -> types.UpdateResult:
        collection = self._get_collection(collection_name)
        field_schema = field_schema if field_schema is not None else field_type
        if field_schema is not None:
            prev_schema = collection.payload_schema.copy()
            prev_text = collection.text_indexes.copy()
            collection.create_payload_index(field_name, field_schema)
            try:
                self._save()
            except Exception:
                collection.payload_schema = prev_schema
                collection.text_indexes = prev_text
                raise

        # text indexes with scoring are the only ones serving queries in local mode
        canonical_field = LocalCollection._canonical_payload_path(field_name)
        if canonical_field not in collection.text_indexes:
            show_warning_once(
                message="Payload indexes have no effect in the local Qdrant, except text indexes with `scoring`, which enable text queries. Please use server Qdrant if you need payload indexes.",
                category=UserWarning,
                idx="create-local-payload-indexes",
                stacklevel=5,
            )
        return self._default_update_result()

    def delete_payload_index(
        self, collection_name: str, field_name: str, **kwargs: Any
    ) -> types.UpdateResult:
        collection = self._get_collection(collection_name)
        canonical_field = LocalCollection._canonical_payload_path(field_name)
        if canonical_field not in collection.text_indexes:
            show_warning_once(
                message="Payload indexes have no effect in the local Qdrant, except text indexes with `scoring`, which enable text queries. Please use server Qdrant if you need payload indexes.",
                category=UserWarning,
                idx="delete-local-payload-indexes",
                stacklevel=5,
            )

        prev_schema = collection.payload_schema.copy()
        prev_text = collection.text_indexes.copy()
        collection.delete_payload_index(field_name)
        try:
            self._save()
        except Exception:
            collection.payload_schema = prev_schema
            collection.text_indexes = prev_text
            raise
        return self._default_update_result()

    def create_vector_name(
        self,
        collection_name: str,
        vector_name: str,
        vector_name_config: types.VectorNameConfig,
        **kwargs: Any,
    ) -> types.UpdateResult:
        collection = self._get_collection(collection_name)
        if isinstance(vector_name_config, rest_models.DenseVectorNameConfig):
            self._validate_new_vector_name(vector_name, "dense")
            self._validate_new_vector_size(vector_name_config.dense.size)
            collection.create_dense_vector_name(vector_name, vector_name_config.dense)
        elif isinstance(vector_name_config, rest_models.SparseVectorNameConfig):
            self._validate_new_vector_name(vector_name, "sparse")
            # same rule as `create_collection`: the empty name is the unnamed dense vector
            if not vector_name:
                raise ValueError("Sparse vector name cannot be empty")
            collection.create_sparse_vector_name(vector_name, vector_name_config.sparse)
        else:
            raise ValueError(f"Unsupported vector name config type: {type(vector_name_config)}")
        self._save()
        return self._default_update_result()

    def delete_vector_name(
        self,
        collection_name: str,
        vector_name: str,
        **kwargs: Any,
    ) -> types.UpdateResult:
        collection = self._get_collection(collection_name)
        collection.delete_vector_name(vector_name)
        self._save()
        return self._default_update_result()

    def list_snapshots(
        self, collection_name: str, **kwargs: Any
    ) -> list[types.SnapshotDescription]:
        return []

    def create_snapshot(
        self, collection_name: str, **kwargs: Any
    ) -> types.SnapshotDescription | None:
        raise NotImplementedError(
            "Snapshots are not supported in the local Qdrant. Please use server Qdrant if you need full snapshots."
        )

    def delete_snapshot(self, collection_name: str, snapshot_name: str, **kwargs: Any) -> bool:
        raise NotImplementedError(
            "Snapshots are not supported in the local Qdrant. Please use server Qdrant if you need full snapshots."
        )

    def list_full_snapshots(self, **kwargs: Any) -> list[types.SnapshotDescription]:
        return []

    def create_full_snapshot(self, **kwargs: Any) -> types.SnapshotDescription:
        raise NotImplementedError(
            "Snapshots are not supported in the local Qdrant. Please use server Qdrant if you need full snapshots."
        )

    def delete_full_snapshot(self, snapshot_name: str, **kwargs: Any) -> bool:
        raise NotImplementedError(
            "Snapshots are not supported in the local Qdrant. Please use server Qdrant if you need full snapshots."
        )

    def recover_snapshot(self, collection_name: str, location: str, **kwargs: Any) -> bool:
        raise NotImplementedError(
            "Snapshots are not supported in the local Qdrant. Please use server Qdrant if you need full snapshots."
        )

    def list_shard_snapshots(
        self, collection_name: str, shard_id: int, **kwargs: Any
    ) -> list[types.SnapshotDescription]:
        return []

    def create_shard_snapshot(
        self, collection_name: str, shard_id: int, **kwargs: Any
    ) -> types.SnapshotDescription | None:
        raise NotImplementedError(
            "Snapshots are not supported in the local Qdrant. Please use server Qdrant if you need snapshots."
        )

    def delete_shard_snapshot(
        self, collection_name: str, shard_id: int, snapshot_name: str, **kwargs: Any
    ) -> bool:
        raise NotImplementedError(
            "Snapshots are not supported in the local Qdrant. Please use server Qdrant if you need snapshots."
        )

    def recover_shard_snapshot(
        self,
        collection_name: str,
        shard_id: int,
        location: str,
        **kwargs: Any,
    ) -> bool:
        raise NotImplementedError(
            "Snapshots are not supported in the local Qdrant. Please use server Qdrant if you need snapshots."
        )

    def create_shard_key(
        self,
        collection_name: str,
        shard_key: types.ShardKey,
        shards_number: int | None = None,
        replication_factor: int | None = None,
        placement: list[int] | None = None,
        **kwargs: Any,
    ) -> bool:
        raise NotImplementedError(
            "Sharding is not supported in the local Qdrant. Please use server Qdrant if you need sharding."
        )

    def delete_shard_key(
        self,
        collection_name: str,
        shard_key: types.ShardKey,
        **kwargs: Any,
    ) -> bool:
        raise NotImplementedError(
            "Sharding is not supported in the local Qdrant. Please use server Qdrant if you need sharding."
        )

    def info(self) -> types.VersionInfo:
        version = importlib.metadata.version("qdrant-client")
        return rest_models.VersionInfo(
            title="qdrant - vector search engine", version=version, commit=None
        )

    def cluster_collection_update(
        self,
        collection_name: str,
        cluster_operation: types.ClusterOperations,
        **kwargs: Any,
    ) -> bool:
        raise NotImplementedError(
            "Cluster collection update is not supported in the local Qdrant. "
            "Please use server Qdrant if you need a cluster"
        )

    def collection_cluster_info(self, collection_name: str) -> types.CollectionClusterInfo:
        raise NotImplementedError(
            "Collection cluster info is not supported in the local Qdrant. "
            "Please use server Qdrant if you need a cluster"
        )

    def cluster_status(self) -> types.ClusterStatus:
        raise NotImplementedError(
            "Cluster status is not supported in the local Qdrant. "
            "Please use server Qdrant if you need a cluster"
        )

    def get_shared_indexing(self) -> types.SharedIndexingStatus:
        raise NotImplementedError("Shared indexing requires a Qdrant server.")

    def update_shared_indexing(self, enabled: bool, wait: bool | None = None) -> bool:
        raise NotImplementedError("Shared indexing requires a Qdrant server.")

    def recover_current_peer(self) -> bool:
        raise NotImplementedError(
            "Recover current peer is not supported in the local Qdrant. "
            "Please use server Qdrant if you need a cluster"
        )

    def remove_peer(self, peer_id: int, **kwargs: Any) -> bool:
        raise NotImplementedError(
            "Remove peer info is not supported in the local Qdrant. "
            "Please use server Qdrant if you need a cluster"
        )

    def get_optimizations(
        self,
        collection_name: str,
        **kwargs: Any,
    ) -> types.OptimizationsResponse:
        raise NotImplementedError(
            "Get optimizations is not supported in the local Qdrant. Please use server Qdrant."
        )

    def list_shard_keys(
        self,
        collection_name: str,
        **kwargs: Any,
    ) -> types.ShardKeysResponse:
        raise NotImplementedError(
            "List shard keys is not supported in the local Qdrant. "
            "Please use server Qdrant if you need sharding."
        )

    def cluster_telemetry(
        self,
        **kwargs: Any,
    ) -> types.DistributedTelemetryData:
        raise NotImplementedError(
            "Cluster telemetry is not supported in the local Qdrant. "
            "Please use server Qdrant if you need a cluster."
        )
