import json
import math
import uuid
from collections import OrderedDict, defaultdict
from typing import (
    Any,
    Iterable,
    Mapping,
    Sequence,
    get_args,
)
from copy import deepcopy
import warnings

import numpy as np

from qdrant_client import grpc as grpc
from qdrant_client.common.client_warnings import show_warning_once
from qdrant_client.common.validation import validate_batch_lengths
from qdrant_client._pydantic_compat import (
    construct,
    model_copy,
    to_dict,
    to_jsonable_python as _to_jsonable_python,
)
from qdrant_client.conversions import common_types as types
from qdrant_client.conversions.common_types import get_args_subscribed
from qdrant_client.conversions.conversion import GrpcToRest
from qdrant_client.http import models
from qdrant_client.http.models import ScoredPoint
from qdrant_client.http.models.models import Distance, ExtendedPointId, SparseVector, OrderValue
from qdrant_client.hybrid.formula import (
    evaluate_expression,
    parse_defaults,
    raise_non_finite_error,
    validate_expression,
)
from qdrant_client.hybrid.fusion import reciprocal_rank_fusion, distribution_based_score_fusion
from qdrant_client.local.distances import (
    ContextPair,
    ContextQuery,
    DenseQueryVector,
    DiscoveryQuery,
    DistanceOrder,
    RecoQuery,
    calculate_context_scores,
    calculate_discovery_scores,
    calculate_distance,
    calculate_recommend_best_scores,
    distance_to_order,
    calculate_recommend_sum_scores,
    calculate_distance_core,
    calculate_naive_feedback_query,
    NaiveFeedbackQuery,
    FeedbackItem as DistFeedbackItem,
    NaiveFeedbackCoefficients,
)
from qdrant_client.local.multi_distances import (
    MultiQueryVector,
    MultiRecoQuery,
    MultiDiscoveryQuery,
    MultiContextQuery,
    MultiContextPair,
    MultiNaiveFeedbackQuery,
    calculate_multi_distance,
    calculate_multi_recommend_best_scores,
    calculate_multi_discovery_scores,
    calculate_multi_context_scores,
    calculate_multi_recommend_sum_scores,
    calculate_multi_distance_core,
    calculate_multi_naive_feedback_scores,
)
from qdrant_client.local.bm25 import (
    DEFAULT_B,
    DEFAULT_K1,
    bm25_scores,
    document_tokens,
    has_default_tokenization,
)
from qdrant_client.local.json_path_parser import JsonPathItem, parse_json_path
from qdrant_client.local.order_by import to_order_value
from qdrant_client.local.payload_filters import (
    calculate_payload_mask,
    check_filter,
    validate_filter,
)
from qdrant_client.local.payload_value_extractor import (
    exclude_payload,
    include_payload,
    parse_uuid,
    value_by_key,
)
from qdrant_client.local.payload_value_setter import (
    delete_value_by_key,
    merge_payload,
    set_value_by_key,
)
from qdrant_client.local.persistence import CollectionPersistence
from qdrant_client.local.utils import last_argmax, normalize_point_id, swap_remove
from qdrant_client.local.sparse import (
    copy_sparse_vector,
    empty_sparse_vector,
    sort_sparse_vector,
    validate_sparse_vector,
)
from qdrant_client.local.sparse_distances import (
    SparseContextPair,
    SparseContextQuery,
    SparseDiscoveryQuery,
    SparseFeedbackItem,
    SparseNaiveFeedbackQuery,
    SparseQueryVector,
    SparseRecoQuery,
    calculate_distance_sparse,
    calculate_sparse_context_scores,
    calculate_sparse_discovery_scores,
    calculate_sparse_naive_feedback_scores,
    calculate_sparse_recommend_best_scores,
    merge_positive_and_negative_avg,
    sparse_avg,
    calculate_sparse_recommend_sum_scores,
)

DEFAULT_VECTOR_NAME = ""
EPSILON = 1.1920929e-7  # https://doc.rust-lang.org/std/f32/constant.EPSILON.html
# https://github.com/qdrant/qdrant/blob/7164ac4a5987d28f1c93f5712aef8e09e7d93555/lib/segment/src/spaces/simple_avx.rs#L99C10-L99C10


def to_jsonable_python(x: Any) -> Any:
    try:
        return json.loads(json.dumps(x, allow_nan=True))
    except Exception:
        return json.loads(json.dumps(x, allow_nan=True, default=_to_jsonable_python))


def validate_dense_vector(vector: Any, vector_name: str) -> None:
    """Reject empty, nested and NaN dense vectors, as the server does at write time."""
    if len(vector) == 0:
        raise ValueError(f"Wrong input: Dense vector must not be empty for vector '{vector_name}'")

    try:
        vector_np = np.asarray(vector, dtype=np.float32)
    except ValueError:  # ragged nested lists
        vector_np = None
    if vector_np is None or vector_np.ndim != 1:
        raise ValueError(
            f"Wrong input: Dense vector must be one-dimensional for vector '{vector_name}'"
        )

    if np.isnan(vector_np).any():
        raise ValueError("Vector contains NaN values")


def validate_vector_dimension(got: int, expected: int, vector_name: str) -> None:
    """Reject a vector whose size does not match the collection's, as the server does.

    Without this a wrong-size dense vector reached numpy and died with a raw broadcast
    error part-way through the write, and a wrong-size multivector was stored silently.
    """
    if got != expected:
        raise ValueError(
            f"Wrong input: Vector dimension error: expected dim: {expected}, "
            f"got {got} for vector '{vector_name}'"
        )


def validate_multivector(vector: Any, vector_name: str) -> None:
    """Reject empty multivectors, empty sub-vectors and NaN values, as the server does."""
    if len(vector) == 0:
        raise ValueError(f"Wrong input: Multivector must not be empty for vector '{vector_name}'")

    for sub_vector in vector:
        if hasattr(sub_vector, "__len__") and len(sub_vector) == 0:
            raise ValueError(
                "Wrong input: All vectors of a multivector must be non-empty "
                f"for vector '{vector_name}'"
            )

    if np.isnan(np.asarray(vector, dtype=np.float32)).any():
        raise ValueError("Vector contains NaN values")


def _validate_payload_selector(operation: models.SetPayload | models.DeletePayload) -> None:
    # the server cannot parse such an operation, so the whole batch fails
    if operation.points is None and operation.filter is None:
        raise ValueError("No filter or points provided")


def _batch_selector(
    operation: models.SetPayload | models.DeletePayload | models.DeleteVectors,
) -> list[models.ExtendedPointId] | models.Filter:
    # an id list wins over the filter even when it is empty, `_selector_to_ids` rejects it then
    if operation.points is not None:
        return operation.points
    if operation.filter is None:
        raise ValueError("No filter or points provided")
    return operation.filter


def _validate_points_to_update(points: Sequence[models.PointVectors]) -> None:
    # the server rejects this while parsing the request
    if len(points) == 0:
        raise ValueError("must specify points to update")


def _validate_vector_names_to_delete(vector_names: Sequence[str]) -> None:
    # the server rejects this while parsing the request
    if len(vector_names) == 0:
        raise ValueError("must specify vector names to delete")


class QueryError(ValueError):
    """A failure that can be returned for one query in a batch."""

    def __init__(
        self,
        message: str,
        point_id: ExtendedPointId | None = None,
        code: models.QueryBatchErrorCode = models.QueryBatchErrorCode.BAD_REQUEST,
    ) -> None:
        super().__init__(message)
        self.point_id = point_id
        self.code = code

    def as_batch_error(self) -> models.QueryBatchError:
        if self.point_id is not None:
            return models.QueryBatchError(
                code=models.QueryBatchErrorCode.POINT_NOT_FOUND,
                message=f"No point with id {self.point_id} found",
                point_id=self.point_id,
            )
        return models.QueryBatchError(code=self.code, message=str(self))


class LocalCollection:
    """
    LocalCollection is a class that represents a collection of vectors in the local storage.
    """

    LARGE_DATA_THRESHOLD = 20_000

    def __init__(
        self,
        config: models.CreateCollection,
        location: str | None = None,
        force_disable_check_same_thread: bool = False,
    ) -> None:
        """
        Create or load a collection from the local storage.
        Args:
            location: path to the collection directory. If None, the collection will be created in memory.
            force_disable_check_same_thread: force disable check_same_thread for sqlite3 connection. default: False
        """
        # copy before deriving `vectors_config`, so the collection shares nothing with the caller
        config = deepcopy(config)
        self.vectors_config, self.multivectors_config = self._resolve_vectors_config(
            config.vectors
        )
        sparse_vectors_config = config.sparse_vectors
        self.vectors: dict[str, types.NumpyArray] = {
            name: np.zeros((0, params.size), dtype=np.float32)
            for name, params in self.vectors_config.items()
        }
        self.sparse_vectors: dict[str, list[SparseVector]] = (
            {name: [] for name, params in sparse_vectors_config.items()}
            if sparse_vectors_config is not None
            else {}
        )
        self.sparse_vectors_idf: dict[
            str, dict[int, int]
        ] = {}  # vector_name: {idx_in_vocab: doc frequency}
        self.multivectors: dict[str, list[types.NumpyArray]] = {
            name: [] for name in self.multivectors_config
        }
        self.payload: list[models.Payload] = []
        # field name: params of its text index with scoring, the only index local mode uses
        self.text_indexes: dict[str, models.TextIndexParams] = {}
        self.deleted: types.NumpyArray = np.zeros(0, dtype=bool)
        self._all_vectors_keys = (
            list(self.vectors.keys())
            + list(self.sparse_vectors.keys())
            + list(self.multivectors.keys())
        )
        self.deleted_per_vector: dict[str, types.NumpyArray] = {
            name: np.zeros(0, dtype=bool) for name in self._all_vectors_keys
        }
        self.ids: dict[models.ExtendedPointId, int] = {}  # Mapping from external id to internal id
        self.ids_inv: list[models.ExtendedPointId] = []  # Mapping from internal id to external id
        self.persistent = location is not None
        self.storage = None
        self.config = config
        if location is not None:
            self.storage = CollectionPersistence(location, force_disable_check_same_thread)
        try:
            self.load_vectors()
        except Exception:
            self.close()
            raise

    @staticmethod
    def _resolve_vectors_config(
        vectors: dict[str, models.VectorParams],
    ) -> tuple[dict[str, models.VectorParams], dict[str, models.VectorParams]]:
        vectors_config = {}
        multivectors_config = {}
        if isinstance(vectors, models.VectorParams):
            if vectors.multivector_config is not None:
                multivectors_config = {DEFAULT_VECTOR_NAME: vectors}
            else:
                vectors_config = {DEFAULT_VECTOR_NAME: vectors}
            return vectors_config, multivectors_config

        for name, params in vectors.items():
            if params.multivector_config is not None:
                multivectors_config[name] = params
            else:
                vectors_config[name] = params

        return vectors_config, multivectors_config

    def close(self) -> None:
        if self.storage is not None:
            self.storage.close()

    def _update_idf_append(self, vector: SparseVector, vector_name: str) -> None:
        if vector_name not in self.sparse_vectors_idf:
            self.sparse_vectors_idf[vector_name] = defaultdict(int)
        for idx in vector.indices:
            self.sparse_vectors_idf[vector_name][idx] += 1

    def _update_idf_remove(self, vector: SparseVector, vector_name: str) -> None:
        for idx in vector.indices:
            self.sparse_vectors_idf[vector_name][idx] -= 1

    def _drop_idf_contribution(self, idx: int, vector_name: str) -> None:
        """Take point `idx` out of the IDF counters of `vector_name`.

        `sparse_vectors_idf` must stay in sync with the corpus `_rescore_idf` measures, which
        is every point that is alive and actually has the vector. A point that is already
        deleted, point-wise or vector-wise, never counted, so dropping it again is a no-op.
        """
        if self.deleted[idx] or self.deleted_per_vector[vector_name][idx]:
            return
        self._update_idf_remove(self.sparse_vectors[vector_name][idx], vector_name)

    def _existing_idx(self, point_id: types.PointId) -> int | None:
        """Internal id of a point the collection still holds, `None` if it holds none.

        Deleted points keep their slot so that internal ids stay stable, but the server
        answers 404 for them exactly as it does for ids it has never seen.
        """
        idx = self.ids.get(normalize_point_id(point_id))
        if idx is None or self.deleted[idx]:
            return None
        return idx

    @staticmethod
    def _idf_corpus_of(search_params: types.SearchParams | None) -> types.Filter | None:
        """Corpus filter scoping IDF statistics, if `search_params` asks for a narrowed scope.

        `IdfScope.GLOBAL` (and no `idf` at all) means collection-wide statistics, which is
        represented by `None`.
        """
        if search_params is None:
            return None
        if isinstance(search_params.idf, models.IdfCorpusParams):
            return search_params.idf.corpus
        return None

    @classmethod
    def _compute_idf(cls, df: int, n: int) -> float:
        # ((n - df + 0.5) / (df + 0.5) + 1.).ln()
        return math.log((n - df + 0.5) / (df + 0.5) + 1)

    def _corpus_document_frequencies(
        self, vector_name: str, indices: Sequence[int], mask: np.ndarray
    ) -> dict[int, int]:
        """Document frequency of each of `indices` among the points selected by `mask`."""
        wanted = {int(idx) for idx in indices}
        frequencies = dict.fromkeys(wanted, 0)

        vectors = self.sparse_vectors[vector_name]
        for internal_id in np.nonzero(mask)[0]:
            if internal_id >= len(vectors):
                continue
            for idx in vectors[internal_id].indices:
                if idx in wanted:
                    frequencies[idx] += 1

        return frequencies

    def _rescore_idf(
        self,
        vector: SparseVector,
        vector_name: str,
        idf_corpus: types.Filter | None = None,
    ) -> SparseVector:
        idf_store = self.sparse_vectors_idf.get(vector_name)
        if idf_store is None:
            return vector

        # IDF statistics only take into account points which actually have this sparse vector,
        # points missing it are not part of the corpus. `idf_corpus` narrows it down further.
        #
        # Deleted points leave the corpus right away. `IdfScope.GLOBAL` on the server reads
        # the sparse index rather than the live points, so it goes on counting deleted ones
        # for as long as they sit in that index; local mode has no index to go stale and
        # answers from live statistics immediately. The two agree on `IdfCorpusParams`, which
        # is measured over live points either way - that is what the congruence tests pin.
        mask = self._payload_and_non_deleted_mask(idf_corpus, vector_name=vector_name)
        num_docs = int(np.count_nonzero(mask))

        document_frequencies: Mapping[int, int] = (
            idf_store
            if idf_corpus is None
            else self._corpus_document_frequencies(vector_name, vector.indices, mask)
        )

        new_values = []
        for idx, value in zip(vector.indices, vector.values):
            document_frequency = document_frequencies.get(idx, 0)
            idf = self._compute_idf(document_frequency, num_docs)
            new_values.append(value * idf)

        return SparseVector(indices=vector.indices, values=new_values)

    def load_vectors(self) -> None:
        if self.storage is not None:
            vectors = defaultdict(list)
            sparse_vectors = defaultdict(list)
            multivectors = defaultdict(list)
            deleted_ids = []

            for idx, point in enumerate(self.storage.load()):
                # id tracker
                self.ids[point.id] = idx
                # no gaps in idx
                self.ids_inv.append(point.id)

                # payload tracker
                self.payload.append(to_jsonable_python(point.payload) or {})

                # persisted named vectors
                loaded_vector = point.vector

                # add default name to anonymous dense or multivector
                if isinstance(point.vector, list):
                    loaded_vector = {DEFAULT_VECTOR_NAME: point.vector}

                # handle dense vectors
                all_dense_vector_names = list(self.vectors.keys())
                for name in all_dense_vector_names:
                    v = loaded_vector.get(name)
                    if v is not None:
                        vectors[name].append(v)
                    else:
                        vectors[name].append(
                            np.ones(self.vectors_config[name].size, dtype=np.float32)
                        )
                        deleted_ids.append((idx, name))

                # handle sparse vectors
                all_sparse_vector_names = list(self.sparse_vectors.keys())
                for name in all_sparse_vector_names:
                    v = loaded_vector.get(name)
                    if v is not None:
                        sparse_vectors[name].append(v)
                    else:
                        sparse_vectors[name].append(empty_sparse_vector())
                        deleted_ids.append((idx, name))

                # handle multivectors
                all_multivector_names = list(self.multivectors.keys())
                for name in all_multivector_names:
                    v = loaded_vector.get(name)
                    if v is not None:
                        multivectors[name].append(v)
                    else:
                        multivectors[name].append(
                            np.ones((1, self.multivectors_config[name].size), dtype=np.float32)
                        )
                        deleted_ids.append((idx, name))

            # vectors are stored already normalized (see `_to_stored_point`),
            # normalizing them again would change their last bits

            # setup dense vectors by name
            for name, named_vectors in vectors.items():
                self.vectors[name] = np.array(named_vectors, dtype=np.float32)
                self.deleted_per_vector[name] = np.zeros(len(self.payload), dtype=bool)

            # setup sparse vectors by name
            for name, named_vectors in sparse_vectors.items():
                self.sparse_vectors[name] = named_vectors
                self.deleted_per_vector[name] = np.zeros(len(self.payload), dtype=bool)
                for vector in named_vectors:
                    self._update_idf_append(vector, name)

            # setup multivectors by name
            for name, named_vectors in multivectors.items():
                self.multivectors[name] = [
                    np.array(vector, dtype=np.float32) for vector in named_vectors
                ]
                self.deleted_per_vector[name] = np.zeros(len(self.payload), dtype=bool)

            # track deleted points by named vector
            for idx, name in deleted_ids:
                self.deleted_per_vector[name][idx] = 1

            self.deleted = np.zeros(len(self.payload), dtype=bool)

    @classmethod
    def _resolve_query_vector_name(
        cls,
        query_vector: (
            list[float]
            | tuple[str, list[float]]
            | list[list[float]]
            | tuple[str, list[list[float]]]
            | DenseQueryVector
            | tuple[str, DenseQueryVector]
            | tuple[str, SparseQueryVector]
            | MultiQueryVector
            | tuple[str, MultiQueryVector]
            | types.NumpyArray
        ),
    ) -> tuple[str, DenseQueryVector | SparseQueryVector | MultiQueryVector | types.NumpyArray]:
        # SparseQueryVector is not in the method's signature, because sparse vectors can only be used as named vectors,
        # and there is no default name for them
        vector: DenseQueryVector | SparseQueryVector | MultiQueryVector | types.NumpyArray
        if isinstance(query_vector, tuple):
            name, query = query_vector
            if isinstance(query, list):
                vector = np.array(query)
            else:
                vector = query
        elif isinstance(query_vector, np.ndarray):
            name = DEFAULT_VECTOR_NAME
            vector = query_vector
        elif isinstance(query_vector, list):
            name = DEFAULT_VECTOR_NAME
            vector = np.array(query_vector)
        elif isinstance(query_vector, get_args(DenseQueryVector)):
            name = DEFAULT_VECTOR_NAME
            vector = query_vector
        elif isinstance(query_vector, get_args(MultiQueryVector)):
            name = DEFAULT_VECTOR_NAME
            vector = query_vector
        else:
            raise ValueError(f"Unsupported vector type {type(query_vector)}")

        return name, vector

    def get_vector_params(self, name: str) -> models.VectorParams:
        if isinstance(self.config.vectors, dict):
            if name in self.config.vectors:
                return self.config.vectors[name]
            else:
                raise ValueError(f"Vector {name} is not found in the collection")

        if isinstance(self.config.vectors, models.VectorParams):
            if name != DEFAULT_VECTOR_NAME:
                raise ValueError(f"Vector {name} is not found in the collection")

            return self.config.vectors

        raise ValueError(f"Malformed config.vectors: {self.config.vectors}")

    def _validate_vector_kind(self, vector: Any, vector_name: str) -> None:
        """Reject a sparse vector for a dense or multivector name, and the other way around.

        The mismatch used to pass validation and fail part-way through the write, leaving the
        point ids and the vector storage out of sync.
        """
        if isinstance(vector, SparseVector) != (vector_name in self.sparse_vectors):
            raise ValueError(
                "Wrong input: Conversion between sparse and regular vectors failed "
                f"for vector '{vector_name}'"
            )

    def _validate_dense_or_multivector(self, vector: Any, vector_name: str) -> None:
        """Reject vectors the server would refuse on the write path: empty, NaN, wrong size.

        Sparse vectors are validated by `validate_sparse_vector`; an empty sparse vector is
        legitimate, so it is not routed here.
        """
        if vector is None:
            return

        if vector_name in self.multivectors:
            validate_multivector(vector, vector_name)
            expected_dim = self.get_vector_params(vector_name).size
            for sub_vector in vector:
                validate_vector_dimension(len(sub_vector), expected_dim, vector_name)
        elif vector_name in self.vectors:
            validate_dense_vector(vector, vector_name)
            validate_vector_dimension(
                len(vector), self.get_vector_params(vector_name).size, vector_name
            )

    @classmethod
    def _process_payload(
        cls,
        payload: dict,
        with_payload: types.WithPayloadInterface = True,
    ) -> dict | None:
        """
        >>> payload = {"a": {"b": 1, "c": 2}, "aa": {"b": 3}, "a.b": 4, "l": [{"b": 5, "c": 6}]}
        >>> LocalCollection._process_payload(payload, ["a.b"])
        {'a': {'b': 1}}
        >>> LocalCollection._process_payload(payload, ['"a.b"', "l[].c"])
        {'a.b': 4, 'l': [{'c': 6}]}
        >>> selector = models.PayloadSelectorExclude(exclude=["a", "l[].b"])
        >>> LocalCollection._process_payload(payload, selector)
        {'aa': {'b': 3}, 'a.b': 4, 'l': [{'c': 6}]}
        """
        # an empty list selects no fields, it doesn't disable the payload
        if with_payload is False or with_payload is None:
            return None

        if isinstance(with_payload, bool):
            return payload

        if isinstance(with_payload, str):
            raise ValueError(
                "with_payload must be a bool, a list of payload keys or a PayloadSelector, "
                f"got a str: {with_payload!r}"
            )

        if isinstance(with_payload, models.PayloadSelectorExclude):
            return exclude_payload(payload, with_payload.exclude)

        include = (
            with_payload.include
            if isinstance(with_payload, models.PayloadSelectorInclude)
            else list(with_payload)  # type: ignore
        )

        return include_payload(payload, include)

    @classmethod
    def _validate_with_payload(cls, with_payload: types.WithPayloadInterface) -> None:
        # the server rejects an invalid selector even when no points match
        cls._process_payload({}, with_payload)

    def _get_payload(
        self,
        idx: int,
        with_payload: types.WithPayloadInterface = True,
        return_copy: bool = True,
    ) -> models.Payload:
        payload = self.payload[idx]
        processed_payload = self._process_payload(payload, with_payload)
        return deepcopy(processed_payload) if return_copy else processed_payload

    def _get_vectors(
        self, idx: int, with_vectors: types.WithVector | None = False
    ) -> models.VectorStruct | None:
        if with_vectors is False or with_vectors is None:
            return None

        if isinstance(with_vectors, str):
            raise ValueError(
                "with_vectors must be a bool or a list of vector names, "
                f"got a str: {with_vectors!r}"
            )

        if not isinstance(with_vectors, bool):
            for name in with_vectors:
                if name not in self._all_vectors_keys:
                    raise ValueError(f"Wrong input: Not existing vector name error: {name}")
            requested_names = set(with_vectors)
        else:
            requested_names = None

        def included(name: str) -> bool:
            if requested_names is not None and name not in requested_names:
                return False
            return not self.deleted_per_vector[name][idx]

        dense_vectors = {
            name: self.vectors[name][idx].tolist() for name in self.vectors if included(name)
        }

        sparse_vectors = {
            name: copy_sparse_vector(self.sparse_vectors[name][idx])
            for name in self.sparse_vectors
            if included(name)
        }

        multivectors = {
            name: self.multivectors[name][idx].tolist()
            for name in self.multivectors
            if included(name)
        }

        # merge vectors
        all_vectors = {**dense_vectors, **sparse_vectors, **multivectors}

        if not isinstance(with_vectors, bool):
            all_vectors = {name: all_vectors[name] for name in with_vectors if name in all_vectors}

        if len(all_vectors) == 1 and DEFAULT_VECTOR_NAME in all_vectors:
            return all_vectors[DEFAULT_VECTOR_NAME]

        return all_vectors

    def _payload_and_non_deleted_mask(
        self,
        payload_filter: models.Filter | None,
        vector_name: str | None = None,
    ) -> np.ndarray:
        """
        Calculate mask for filtered payload and non-deleted points. True - accepted, False - rejected
        """
        validate_filter(payload_filter)

        payload_mask = calculate_payload_mask(
            payloads=self.payload,
            payload_filter=payload_filter,
            ids_inv=self.ids_inv,
            deleted_per_vector=self.deleted_per_vector,
        )

        # in deleted: 1 - deleted, 0 - not deleted
        # in payload_mask: 1 - accepted, 0 - rejected
        # in mask: 1 - ok, 0 - rejected
        mask = payload_mask & ~self.deleted

        if vector_name is not None:
            # in deleted: 1 - deleted, 0 - not deleted
            mask = mask & ~self.deleted_per_vector[vector_name]

        return mask

    def _calculate_has_vector(self, internal_id: int) -> dict[str, bool]:
        has_vector: dict[str, bool] = {}
        for vector_name, deleted in self.deleted_per_vector.items():
            if not deleted[internal_id]:
                has_vector[vector_name] = True

        return has_vector

    def search(
        self,
        query_vector: (
            list[float]
            | tuple[str, list[float]]
            | list[list[float]]
            | tuple[str, list[list[float]]]
            | DenseQueryVector
            | tuple[str, DenseQueryVector]
            | SparseQueryVector
            | tuple[str, SparseQueryVector]
            | MultiQueryVector
            | tuple[str, MultiQueryVector]
            | types.NumpyArray
        ),
        query_filter: types.Filter | None = None,
        limit: int = 10,
        offset: int | None = None,
        with_payload: types.WithPayloadInterface = True,
        with_vectors: types.WithVector = False,
        score_threshold: float | None = None,
        idf_corpus: types.Filter | None = None,
    ) -> list[models.ScoredPoint]:
        name, query_vector = self._resolve_query_vector_name(query_vector)
        result: list[models.ScoredPoint] = []
        sparse_scoring = False
        rescore_idf = False

        # early exit if the named vector does not exist
        if isinstance(query_vector, get_args(SparseQueryVector)):
            if name not in self.sparse_vectors:
                raise ValueError(f"Sparse vector {name} is not found in the collection")
            vectors = self.sparse_vectors[name]
            if self.config.sparse_vectors[name].modifier == models.Modifier.IDF:
                rescore_idf = True
            distance = Distance.DOT
            sparse_scoring = True
        elif isinstance(query_vector, get_args(MultiQueryVector)) or (
            isinstance(query_vector, np.ndarray) and len(query_vector.shape) == 2
        ):
            if name not in self.multivectors:
                raise ValueError(f"Multivector {name} is not found in the collection")
            vectors = self.multivectors[name]
            distance = self.get_vector_params(name).distance
        else:
            if name not in self.vectors:
                raise ValueError(f"Dense vector {name} is not found in the collection")
            vectors = self.vectors[name]
            distance = self.get_vector_params(name).distance

        vectors = vectors[: len(self.payload)]

        query_vectors: list[types.NumpyArray] = []  # sparse vectors have no fixed size
        if isinstance(query_vector, np.ndarray):
            query_vectors = [query_vector]
        elif isinstance(query_vector, (RecoQuery, MultiRecoQuery)):
            query_vectors = [*query_vector.positive, *query_vector.negative]
        elif isinstance(query_vector, (DiscoveryQuery, MultiDiscoveryQuery)):
            query_vectors = [query_vector.target]
            for pair in query_vector.context:
                query_vectors += [pair.positive, pair.negative]
        elif isinstance(query_vector, (ContextQuery, MultiContextQuery)):
            for pair in query_vector.context_pairs:
                query_vectors += [pair.positive, pair.negative]
        elif isinstance(query_vector, (NaiveFeedbackQuery, MultiNaiveFeedbackQuery)):
            query_vectors = [item.vector for item in query_vector.feedback] + [query_vector.target]

        # numpy broadcasts a one-element vector instead of failing like the server
        for vector in query_vectors:
            expected_dim = self.get_vector_params(name).size
            if vector.shape[-1] != expected_dim:
                raise ValueError(
                    "Wrong input: Vector dimension error: "
                    f"expected dim: {expected_dim}, got {vector.shape[-1]}"
                )

        if isinstance(query_vector, np.ndarray):
            if len(query_vector.shape) == 1:
                scores = calculate_distance(query_vector, vectors, distance)
            else:
                scores = calculate_multi_distance(query_vector, vectors, distance)
        elif isinstance(query_vector, RecoQuery):
            if query_vector.strategy == models.RecommendStrategy.BEST_SCORE:
                scores = calculate_recommend_best_scores(query_vector, vectors, distance)
            elif query_vector.strategy == models.RecommendStrategy.SUM_SCORES:
                scores = calculate_recommend_sum_scores(query_vector, vectors, distance)
            else:
                raise TypeError(
                    f"Recommend strategy is expected to be either "
                    f"BEST_SCORE or SUM_SCORES, got: {query_vector.strategy}"
                )
        elif isinstance(query_vector, SparseRecoQuery):
            if rescore_idf:
                query_vector = query_vector.transform_sparse(
                    lambda x: self._rescore_idf(x, name, idf_corpus)
                )
            if query_vector.strategy == models.RecommendStrategy.BEST_SCORE:
                scores = calculate_sparse_recommend_best_scores(query_vector, vectors)
            elif query_vector.strategy == models.RecommendStrategy.SUM_SCORES:
                scores = calculate_sparse_recommend_sum_scores(query_vector, vectors)
            else:
                raise TypeError(
                    f"Recommend strategy is expected to be either "
                    f"BEST_SCORE or SUM_SCORES, got: {query_vector.strategy}"
                )
        elif isinstance(query_vector, MultiRecoQuery):
            if query_vector.strategy == models.RecommendStrategy.BEST_SCORE:
                scores = calculate_multi_recommend_best_scores(query_vector, vectors, distance)
            elif query_vector.strategy == models.RecommendStrategy.SUM_SCORES:
                scores = calculate_multi_recommend_sum_scores(query_vector, vectors, distance)
            else:
                raise TypeError(
                    f"Recommend strategy is expected to be either "
                    f"BEST_SCORE or SUM_SCORES, got: {query_vector.strategy}"
                )
        elif isinstance(query_vector, DiscoveryQuery):
            scores = calculate_discovery_scores(query_vector, vectors, distance)
        elif isinstance(query_vector, SparseDiscoveryQuery):
            if rescore_idf:
                query_vector = query_vector.transform_sparse(
                    lambda x: self._rescore_idf(x, name, idf_corpus)
                )
            scores = calculate_sparse_discovery_scores(query_vector, vectors)
        elif isinstance(query_vector, MultiDiscoveryQuery):
            scores = calculate_multi_discovery_scores(query_vector, vectors, distance)
        elif isinstance(query_vector, ContextQuery):
            scores = calculate_context_scores(query_vector, vectors, distance)
        elif isinstance(query_vector, SparseContextQuery):
            if rescore_idf:
                query_vector = query_vector.transform_sparse(
                    lambda x: self._rescore_idf(x, name, idf_corpus)
                )
            scores = calculate_sparse_context_scores(query_vector, vectors)
        elif isinstance(query_vector, MultiContextQuery):
            scores = calculate_multi_context_scores(query_vector, vectors, distance)
        elif isinstance(query_vector, SparseVector):
            validate_sparse_vector(query_vector)
            if rescore_idf:
                query_vector = self._rescore_idf(query_vector, name, idf_corpus)
            # sparse vector query must be sorted by indices for dot product to work with persisted vectors
            query_vector = sort_sparse_vector(query_vector)
            scores = calculate_distance_sparse(query_vector, vectors)
        elif isinstance(query_vector, NaiveFeedbackQuery):
            scores = calculate_naive_feedback_query(query_vector, vectors, distance)
        elif isinstance(query_vector, SparseNaiveFeedbackQuery):
            if rescore_idf:
                query_vector = query_vector.transform_sparse(
                    lambda x: self._rescore_idf(x, name, idf_corpus)
                )
            scores = calculate_sparse_naive_feedback_scores(query_vector, vectors)
        elif isinstance(query_vector, MultiNaiveFeedbackQuery):
            scores = calculate_multi_naive_feedback_scores(query_vector, vectors, distance)
        else:
            raise (ValueError(f"Unsupported query vector type {type(query_vector)}"))

        mask = self._payload_and_non_deleted_mask(query_filter, vector_name=name)

        # Custom scoring queries (recommend, discovery, context, feedback) produce
        # bigger-is-better scores whatever the distance is, and score_threshold follows the
        # order of the scores, not the one of the distance (as in the server).
        custom_scoring = isinstance(
            query_vector,
            (
                DiscoveryQuery,
                ContextQuery,
                RecoQuery,
                MultiDiscoveryQuery,
                MultiContextQuery,
                MultiRecoQuery,
                NaiveFeedbackQuery,
                MultiNaiveFeedbackQuery,
            ),  # sparse structures are not required, sparse always uses DOT
        )
        bigger_is_better = (
            custom_scoring or distance_to_order(distance) == DistanceOrder.BIGGER_IS_BETTER
        )
        if bigger_is_better:
            order = np.argsort(scores)[::-1]
        else:
            order = np.argsort(scores)

        offset = offset if offset is not None else 0
        for idx in order:
            if len(result) >= limit + offset:
                break

            if not mask[idx]:
                continue

            score = scores[idx]
            # skip undefined scores from sparse vectors
            if sparse_scoring and score == -np.inf:
                continue
            point_id = self.ids_inv[idx]

            if score_threshold is not None:
                if bigger_is_better:
                    if score <= score_threshold:
                        break
                else:
                    if score >= score_threshold:
                        break

            scored_point = construct(
                models.ScoredPoint,
                id=point_id,
                score=float(score),
                version=0,
                payload=self._get_payload(idx, with_payload),
                vector=self._get_vectors(idx, with_vectors),
            )

            result.append(scored_point)

        return result[offset:]

    def query_points(
        self,
        query: types.Query | None = None,
        prefetch: list[types.Prefetch] | None = None,
        query_filter: types.Filter | None = None,
        limit: int = 10,
        offset: int = 0,
        with_payload: types.WithPayloadInterface = True,
        with_vectors: types.WithVector = False,
        score_threshold: float | None = None,
        using: str | None = None,
        search_params: types.SearchParams | None = None,
        with_prefetch_scores: bool | None = None,
        **kwargs: Any,
    ) -> types.QueryResponse:
        """
        Queries points in the local collection, resolving any prefetches first.

        Assumes all vectors have been homogenized so that there are no ids in the inputs
        """
        self._validate_with_payload(with_payload)
        self._validate_text_queries(query, using, prefetch, search_params)

        prefetches = []
        if prefetch is not None:
            prefetches = prefetch if isinstance(prefetch, list) else [prefetch]

        if len(prefetches) > 0:
            # It is a hybrid/re-scoring query
            sources = [
                self._prefetch(prefetch, query_filter, with_prefetch_scores)
                for prefetch in prefetches
            ]

            # Merge sources
            scored_points = self._merge_sources(
                sources=sources,
                query=query,
                limit=limit,
                offset=offset,
                using=using,
                query_filter=query_filter,
                with_payload=with_payload,
                with_vectors=with_vectors,
                score_threshold=score_threshold,
                idf_corpus=self._idf_corpus_of(search_params),
            )
            if with_prefetch_scores:
                self._attach_prefetch_scores(scored_points, sources, prefetches)
        else:
            # Same as the server: a random sample without prefetches ignores offset, since its output is not stable
            offset = 0 if isinstance(query, models.SampleQuery) else offset

            scored_points = self._query_collection(
                query=query,
                using=using,
                query_filter=query_filter,
                limit=limit,
                offset=offset,
                with_payload=with_payload,
                with_vectors=with_vectors,
                score_threshold=score_threshold,
                idf_corpus=self._idf_corpus_of(search_params),
            )

        return types.QueryResponse(points=scored_points)

    @staticmethod
    def _attach_prefetch_scores(
        points: list[types.ScoredPoint],
        sources: list[list[types.ScoredPoint]],
        prefetches: list[types.Prefetch],
    ) -> None:
        # A missing hit is None, while an unscored hit has a result with score=None.
        results: dict[ExtendedPointId, list[models.PrefetchResult | None]] = {
            point.id: [None] * len(sources) for point in points
        }
        for i, (source, prefetch) in enumerate(zip(sources, prefetches)):
            unscored = prefetch.query is None or isinstance(
                prefetch.query, (models.OrderByQuery, models.SampleQuery)
            )
            for hit in source:
                if hit.id in results:
                    results[hit.id][i] = models.PrefetchResult(
                        score=None if unscored else hit.score, prefetch=hit.prefetch
                    )
        for point in points:
            point.prefetch = results[point.id]

    def _prefetch(
        self,
        prefetch: types.Prefetch,
        propagated_filter: types.Filter | None = None,
        with_prefetch_scores: bool | None = None,
    ) -> list[types.ScoredPoint]:
        # The server propagates the filter of each level down into the leaves of the prefetch
        # tree, so prefetch limits are applied to already filtered candidates.
        prefetch_filter = _merge_filters(propagated_filter, prefetch.filter)

        inner_prefetches = []
        if prefetch.prefetch is not None:
            inner_prefetches = (
                prefetch.prefetch if isinstance(prefetch.prefetch, list) else [prefetch.prefetch]
            )

        if len(inner_prefetches) > 0:
            sources = [
                self._prefetch(inner_prefetch, prefetch_filter, with_prefetch_scores)
                for inner_prefetch in inner_prefetches
            ]

            # Merge sources
            points = self._merge_sources(
                sources=sources,
                query=prefetch.query,
                limit=prefetch.limit if prefetch.limit is not None else 10,
                offset=0,
                using=prefetch.using,
                query_filter=prefetch_filter,
                with_payload=False,
                with_vectors=False,
                score_threshold=prefetch.score_threshold,
                idf_corpus=self._idf_corpus_of(prefetch.params),
            )
            if with_prefetch_scores:
                self._attach_prefetch_scores(points, sources, inner_prefetches)
            return points
        else:
            # Base case: fetch from collection
            return self._query_collection(
                query=prefetch.query,
                using=prefetch.using,
                query_filter=prefetch_filter,
                limit=prefetch.limit,
                offset=0,
                with_payload=False,
                with_vectors=False,
                score_threshold=prefetch.score_threshold,
                idf_corpus=self._idf_corpus_of(prefetch.params),
            )

    def _merge_sources(
        self,
        sources: list[list[types.ScoredPoint]],
        query: types.Query,
        limit: int,
        offset: int,
        using: str | None = None,
        query_filter: types.Filter | None = None,
        score_threshold: float | None = None,
        with_payload: types.WithPayloadInterface = True,
        with_vectors: types.WithVector = False,
        idf_corpus: types.Filter | None = None,
    ) -> list[types.ScoredPoint]:
        if isinstance(query, (models.FusionQuery, models.RrfQuery, models.DbsfQuery)):
            # Fuse results
            if isinstance(query, models.RrfQuery):
                fused = reciprocal_rank_fusion(
                    responses=sources,
                    limit=limit + offset,
                    ranking_constant_k=query.rrf.k,
                    weights=query.rrf.weights,
                )
            elif isinstance(query, models.DbsfQuery):
                fused = distribution_based_score_fusion(
                    responses=sources, limit=limit + offset, weights=query.dbsf.weights
                )
            else:
                if query.fusion == models.Fusion.RRF:
                    # RRF: Reciprocal Rank Fusion
                    fused = reciprocal_rank_fusion(responses=sources, limit=limit + offset)
                elif query.fusion == models.Fusion.DBSF:
                    # DBSF: Distribution-Based Score Fusion
                    fused = distribution_based_score_fusion(
                        responses=sources, limit=limit + offset
                    )
                else:
                    raise ValueError(f"Fusion method {query.fusion} does not exist")

            # Apply score_threshold filtering (matching server behavior)
            if score_threshold is not None:
                fused = [p for p in fused if p.score >= score_threshold]

            # Fetch payload and vectors
            ids = [point.id for point in fused]
            fetched_points = self.retrieve(
                ids, with_payload=with_payload, with_vectors=with_vectors
            )
            for fetched, scored in zip(fetched_points, fused):
                scored.payload = fetched.payload
                scored.vector = fetched.vector

            return fused[offset:]

        elif isinstance(query, models.FormulaQuery):
            # Re-score with formula
            rescored = self._rescore_with_formula(
                query=query,
                prefetches_results=sources,
                limit=limit + offset,
                with_payload=with_payload,
                with_vectors=with_vectors,
            )

            rescored = [
                point
                for point in rescored
                if score_threshold is None or point.score >= score_threshold
            ]

            return rescored[offset:]
        else:
            # Re-score with vector
            sources_ids = set()
            for source in sources:
                for point in source:
                    sources_ids.add(point.id)

            if len(sources_ids) == 0:
                # no need to perform a query if there are no matches for the sources
                return []
            else:
                filter_with_sources = _include_ids_in_filter(query_filter, list(sources_ids))
                return self._query_collection(
                    query=query,
                    using=using,
                    query_filter=filter_with_sources,
                    limit=limit,
                    offset=offset,
                    with_payload=with_payload,
                    with_vectors=with_vectors,
                    score_threshold=score_threshold,
                    idf_corpus=idf_corpus,
                )

    def _query_collection(
        self,
        query: types.Query | None = None,
        using: str | None = None,
        query_filter: types.Filter | None = None,
        limit: int | None = None,
        offset: int | None = None,
        with_payload: types.WithPayloadInterface = False,
        with_vectors: types.WithVector = False,
        score_threshold: float | None = None,
        idf_corpus: types.Filter | None = None,
    ) -> list[types.ScoredPoint]:
        """
        Performs the query on the collection, assuming it didn't have any prefetches.
        """

        if isinstance(query, models.TextQuery):
            # `using` names the payload field of a text query, not a vector
            return self._query_text(
                query=query,
                field=using,
                query_filter=query_filter,
                limit=limit or 10,
                offset=offset or 0,
                with_payload=with_payload,
                with_vectors=with_vectors,
                score_threshold=score_threshold,
                idf_corpus=idf_corpus,
            )

        using = using or DEFAULT_VECTOR_NAME
        limit = limit or 10
        offset = offset or 0

        if query is None:
            records, _ = self.scroll(
                scroll_filter=query_filter,
                limit=limit + offset,
                with_payload=with_payload,
                with_vectors=with_vectors,
            )
            return [record_to_scored_point(record) for record in records[offset:]]
        elif isinstance(query, models.NearestQuery):
            if query.mmr is not None:
                return self._search_with_mmr(
                    query_vector=query.nearest,
                    mmr=query.mmr,
                    query_filter=query_filter,
                    limit=limit,
                    offset=offset,
                    using=using,
                    with_payload=with_payload,
                    with_vectors=with_vectors,
                    score_threshold=score_threshold,
                    idf_corpus=idf_corpus,
                )

            return self.search(
                query_vector=(using, query.nearest),
                query_filter=query_filter,
                limit=limit,
                offset=offset,
                with_payload=with_payload,
                with_vectors=with_vectors,
                score_threshold=score_threshold,
                idf_corpus=idf_corpus,
            )
        elif isinstance(query, models.RecommendQuery):
            return self.recommend(
                positive=query.recommend.positive,
                negative=query.recommend.negative,
                strategy=query.recommend.strategy,
                using=using,
                query_filter=query_filter,
                limit=limit,
                offset=offset,
                with_payload=with_payload,
                with_vectors=with_vectors,
                score_threshold=score_threshold,
                idf_corpus=idf_corpus,
            )
        elif isinstance(query, models.DiscoverQuery):
            return self.discover(
                target=query.discover.target,
                context=query.discover.context,
                using=using,
                query_filter=query_filter,
                limit=limit,
                offset=offset,
                with_payload=with_payload,
                with_vectors=with_vectors,
                score_threshold=score_threshold,
                idf_corpus=idf_corpus,
            )
        elif isinstance(query, models.ContextQuery):
            return self.discover(
                context=query.context,
                using=using,
                query_filter=query_filter,
                limit=limit,
                offset=offset,
                with_payload=with_payload,
                with_vectors=with_vectors,
                score_threshold=score_threshold,
                idf_corpus=idf_corpus,
            )
        elif isinstance(query, models.OrderByQuery):
            records, _ = self.scroll(
                scroll_filter=query_filter,
                order_by=query.order_by,
                limit=limit + offset,
                with_payload=with_payload,
                with_vectors=with_vectors,
            )
            return [record_to_scored_point(record) for record in records[offset:]]
        elif isinstance(query, models.SampleQuery):
            if query.sample == models.Sample.RANDOM:
                return self._sample_randomly(
                    limit=limit + offset,
                    query_filter=query_filter,
                    with_payload=with_payload,
                    with_vectors=with_vectors,
                )[offset:]
            else:
                raise ValueError(f"Unknown Sample variant: {query.sample}")
        elif isinstance(query, (models.FusionQuery, models.DbsfQuery)):
            raise ValueError("Cannot perform fusion without prefetches")
        elif isinstance(query, models.FormulaQuery):
            raise ValueError("Cannot perform formula without prefetches")
        elif isinstance(query, models.RrfQuery):
            raise ValueError("Cannot perform RRF query without prefetches")
        elif isinstance(query, models.RelevanceFeedbackQuery):
            return self._relevance_feedback(
                relevance_feedback=query.relevance_feedback,
                using=using,
                query_filter=query_filter,
                limit=limit,
                offset=offset,
                with_payload=with_payload,
                with_vectors=with_vectors,
                score_threshold=score_threshold,
                idf_corpus=idf_corpus,
            )
        else:
            # most likely a VectorInput, delegate to search
            return self.search(
                query_vector=(using, query),
                query_filter=query_filter,
                limit=limit,
                offset=offset,
                with_payload=with_payload,
                with_vectors=with_vectors,
                score_threshold=score_threshold,
                idf_corpus=idf_corpus,
            )

    def _validate_text_queries(
        self,
        query: types.Query | None,
        using: str | None,
        prefetch: types.Prefetch | list[types.Prefetch] | None,
        search_params: types.SearchParams | None,
    ) -> None:
        """Reject an invalid text query anywhere in the request before running any of it"""
        if isinstance(query, models.TextQuery):
            self._text_query_params(query, using, self._idf_corpus_of(search_params))

        prefetches = prefetch if isinstance(prefetch, list) else [prefetch] if prefetch else []
        for item in prefetches:
            self._validate_text_queries(item.query, item.using, item.prefetch, item.params)

    def _text_query_params(
        self, query: models.TextQuery, field: str | None, idf_corpus: types.Filter | None
    ) -> tuple[str, float, float]:
        """Text, k1 and b of a valid text query"""
        if field is None:
            raise QueryError("A text query needs `using` to name the payload field to search")
        params = self.text_indexes.get(field)
        if params is None:
            raise QueryError(f"A text query needs a text index with `scoring` on `{field}`")
        if not has_default_tokenization(params):
            raise NotImplementedError(
                "Text queries in the local Qdrant only support text indexes with the default"
                " tokenization. Please use server Qdrant if you need other text index params."
            )
        if idf_corpus is not None:
            raise NotImplementedError(
                "IDF corpus is not supported for text queries in the local Qdrant."
                " Please use server Qdrant if you need it."
            )

        if isinstance(query.text, str):
            return query.text, DEFAULT_K1, DEFAULT_B

        bm25 = query.text.scoring.bm25 if query.text.scoring is not None else models.Bm25Params()
        k1 = bm25.k if bm25.k is not None else DEFAULT_K1
        b = bm25.b if bm25.b is not None else DEFAULT_B
        if k1 < 0:
            raise QueryError(f"BM25 k value {k1} is invalid. Must be 0.0 or larger.")
        if not 0 <= b <= 1:
            raise QueryError(f"BM25 b value {b} is invalid. Must be from 0.0 to 1.0.")
        return query.text.query, k1, b

    def _query_text(
        self,
        query: models.TextQuery,
        field: str | None,
        query_filter: types.Filter | None,
        limit: int,
        offset: int,
        with_payload: types.WithPayloadInterface,
        with_vectors: types.WithVector,
        score_threshold: float | None,
        idf_corpus: types.Filter | None,
    ) -> list[models.ScoredPoint]:
        text, k1, b = self._text_query_params(query, field, idf_corpus)
        assert field is not None

        # the corpus: points holding at least one token in the field, whatever the filter is
        documents = {}
        for idx, payload in enumerate(self.payload):
            if not self.deleted[idx]:
                tokens = document_tokens(value_by_key(payload, field))
                if tokens:
                    documents[idx] = tokens

        scores = bm25_scores(documents, text, k1, b)
        mask = self._payload_and_non_deleted_mask(query_filter)

        result: list[models.ScoredPoint] = []
        for idx in sorted(scores, key=lambda idx: (-scores[idx], idx)):
            if len(result) >= limit + offset:
                break
            if not mask[idx]:
                continue

            score = float(np.float32(scores[idx]))  # core scores in f32
            if score_threshold is not None and score <= score_threshold:
                break

            result.append(
                construct(
                    models.ScoredPoint,
                    id=self.ids_inv[idx],
                    score=score,
                    version=0,
                    payload=self._get_payload(idx, with_payload),
                    vector=self._get_vectors(idx, with_vectors),
                )
            )

        return result[offset:]

    def _group_ids(self, payload: dict[str, Any], group_by: str) -> list[models.GroupId] | None:
        """Unique group ids a point belongs to, or None if it cannot be grouped at all.

        `type(...) in` rather than `isinstance`, because `bool` subclasses `int`, so `True`/`1`
        (equal and same-hash in python) would end up in a single group.

        A value which cannot become a group id is not merely skipped: the server drops the
        whole point as soon as one of the `group_by` values has an unsupported type
        (`GroupId::try_from` fails and the aggregator ignores the point), so a point with
        `{"a": [1, true]}` joins no group at all.
        """
        values = value_by_key(payload, group_by)
        if values is None:
            return None

        group_id_types = get_args_subscribed(models.GroupId)
        if any(type(value) not in group_id_types for value in values):
            return None

        # dedup keeping the payload order: set() orders str values by the hash seed
        return list(dict.fromkeys(values))

    def query_groups(
        self,
        group_by: str,
        query: (
            types.PointId
            | list[float]
            | list[list[float]]
            | types.SparseVector
            | types.Query
            | types.NumpyArray
            | types.Document
            | types.Image
            | types.InferenceObject
            | None
        ) = None,
        using: str | None = None,
        prefetch: types.Prefetch | list[types.Prefetch] | None = None,
        query_filter: types.Filter | None = None,
        limit: int = 10,
        group_size: int = 3,
        with_payload: types.WithPayloadInterface = True,
        with_vectors: types.WithVector = False,
        score_threshold: float | None = None,
        with_lookup: types.WithLookupInterface | None = None,
        with_lookup_collection: "LocalCollection | None" = None,
        search_params: types.SearchParams | None = None,
    ) -> models.GroupsResult:
        self._validate_with_payload(with_payload)
        if isinstance(with_lookup, models.WithLookup) and with_lookup.with_payload is not None:
            self._validate_with_payload(with_lookup.with_payload)

        max_limit = len(self.ids_inv)
        # rewrite prefetch with larger limit
        if prefetch is not None:
            prefetch = deepcopy(
                prefetch
            )  # we're modifying Prefetch inplace, but we don't want to modify
            # the original object, if users want to reuse it somehow
            set_prefetch_limit_iteratively(prefetch, max_limit)

        if isinstance(query, models.NearestQuery) and query.mmr is not None:
            groups_result = self._query_mmr_groups(
                query=query,
                group_by=group_by,
                query_filter=query_filter,
                using=using,
                prefetch=prefetch,
                limit=limit,
                group_size=group_size,
                with_payload=with_payload,
                with_vectors=with_vectors,
                score_threshold=score_threshold,
                search_params=search_params,
            )
        else:
            points = self.query_points(
                query=query,
                query_filter=query_filter,
                prefetch=prefetch,
                using=using,
                limit=len(self.ids_inv),
                with_payload=True,
                with_vectors=with_vectors,
                score_threshold=score_threshold,
                search_params=search_params,
            )

            groups = OrderedDict()

            for point in points.points:
                if not isinstance(point.payload, dict):
                    continue

                group_values = self._group_ids(point.payload, group_by)
                if group_values is None:
                    continue

                point.payload = self._process_payload(point.payload, with_payload)

                for group_value in group_values:
                    if group_value not in groups:
                        groups[group_value] = models.PointGroup(id=group_value, hits=[])

                    if len(groups[group_value].hits) >= group_size:
                        continue

                    groups[group_value].hits.append(point)

            groups_result = list(groups.values())[:limit]

        if isinstance(with_lookup, str):
            with_lookup = models.WithLookup(
                collection=with_lookup,
                with_payload=None,
                with_vectors=None,
            )

        if with_lookup is not None and with_lookup_collection is not None:
            for group in groups_result:
                lookup = with_lookup_collection.retrieve(
                    ids=[group.id],
                    with_payload=(
                        True if with_lookup.with_payload is None else with_lookup.with_payload
                    ),
                    with_vectors=with_lookup.with_vectors,
                )
                group.lookup = next(iter(lookup), None)

        return models.GroupsResult(groups=groups_result)

    def _query_mmr_groups(
        self,
        query: models.NearestQuery,
        group_by: str,
        query_filter: types.Filter | None,
        using: str | None,
        prefetch: types.Prefetch | list[types.Prefetch] | None,
        limit: int,
        group_size: int,
        with_payload: types.WithPayloadInterface,
        with_vectors: types.WithVector,
        score_threshold: float | None,
        search_params: types.SearchParams | None,
    ) -> list[models.PointGroup]:
        """Group an MMR query the same way the server does.

        The server freezes `candidates_limit` from the group `limit` before it inflates the
        search window to `limit * group_size`. It then repeats that window, excluding points
        it already kept, until the best groups are full or its request budget (5 requests to
        collect groups, 5 to fill them) runs out, so groups may be left partially filled. Hits
        keep their original similarity scores, so groups and hits are ordered by those scores
        rather than by MMR rank.
        """
        mmr = query.mmr
        assert mmr is not None
        if mmr.candidates_limit is None:
            query = model_copy(
                query,
                update={"mmr": model_copy(mmr, update={"candidates_limit": limit})},
            )

        smaller_is_better = self._mmr_group_score_smaller_is_better(using)
        candidate_limit = limit * group_size
        grouped: dict[models.GroupId, dict[models.ExtendedPointId, models.ScoredPoint]] = {}
        best_hits: dict[models.GroupId, models.ScoredPoint] = {}
        seen_ids: set[models.ExtendedPointId] = set()
        full_groups: set[models.GroupId] = set()

        def add_points(points: list[models.ScoredPoint]) -> None:
            for point in points:
                if not isinstance(point.payload, dict):
                    seen_ids.add(point.id)
                    continue

                group_values = self._group_ids(point.payload, group_by)
                if group_values is None:
                    seen_ids.add(point.id)
                    continue

                point.payload = self._process_payload(point.payload, with_payload)
                seen_ids.add(point.id)

                for group_value in group_values:
                    hits = grouped.setdefault(group_value, {})
                    hits.setdefault(point.id, point)
                    if len(hits) >= group_size:
                        full_groups.add(group_value)

                    current_best = best_hits.get(group_value)
                    if current_best is None or self._mmr_group_score_is_better(
                        point, current_best, smaller_is_better
                    ):
                        best_hits[group_value] = point

        def best_group_ids() -> list[models.GroupId]:
            ordered = sorted(
                best_hits.items(),
                key=lambda item: item[1].score,
                reverse=not smaller_is_better,
            )
            return [group_id for group_id, _ in ordered[:limit]]

        def filled_best_groups() -> int:
            return sum(1 for group_id in best_group_ids() if group_id in full_groups)

        def fetch(request_filter: types.Filter | None) -> list[models.ScoredPoint]:
            return self.query_points(
                query=query,
                query_filter=request_filter,
                prefetch=prefetch,
                using=using,
                limit=candidate_limit,
                with_payload=True,
                with_vectors=with_vectors,
                score_threshold=score_threshold,
                search_params=search_params,
            ).points

        base_filter = _merge_filters(
            query_filter,
            models.Filter(
                must_not=[
                    models.IsEmptyCondition(is_empty=models.PayloadField(key=group_by)),
                ]
            ),
        )

        collect_left = 5
        fill_left = 5
        collecting = True
        while True:
            if collecting:
                if filled_best_groups() >= limit:
                    break
                if collect_left == 0:
                    collecting = False
                    continue
                collect_left -= 1
                request_filter = base_filter
                if full_groups:
                    request_filter = _merge_filters(
                        request_filter,
                        models.Filter(
                            must=[
                                models.FieldCondition(
                                    key=group_by, match=models.MatchExcept(**{"except": ids})
                                )
                                for ids in _split_group_ids_by_type(full_groups)
                            ]
                        ),
                    )
            else:
                if filled_best_groups() >= limit or fill_left == 0:
                    break
                fill_left -= 1
                unfilled = [
                    group_id for group_id in best_group_ids() if group_id not in full_groups
                ]
                # With no group left to fill, `must` is empty and any unseen point matches, as on
                # the server: a later point may still score better than the hits already kept.
                request_filter = _merge_filters(
                    base_filter,
                    models.Filter(
                        must=[
                            models.FieldCondition(key=group_by, match=models.MatchAny(any=ids))
                            for ids in _split_group_ids_by_type(unfilled)
                        ]
                    ),
                )

            if seen_ids:
                request_filter = _merge_filters(
                    request_filter,
                    models.Filter(
                        must_not=[models.HasIdCondition(has_id=list(seen_ids))],
                    ),
                )

            points = fetch(request_filter)
            add_points(points)
            if not points:
                if collecting:
                    collecting = False
                else:
                    break

        groups_result: list[models.PointGroup] = []
        for group_id in best_group_ids():
            hits = list(grouped[group_id].values())
            hits.sort(key=lambda point: point.score, reverse=not smaller_is_better)
            groups_result.append(models.PointGroup(id=group_id, hits=hits[:group_size]))
        return groups_result

    def _mmr_group_score_smaller_is_better(self, using: str | None) -> bool:
        using = using or DEFAULT_VECTOR_NAME
        if using in self.sparse_vectors:
            return False
        return distance_to_order(self.get_vector_params(using).distance) == (
            DistanceOrder.SMALLER_IS_BETTER
        )

    @staticmethod
    def _mmr_group_score_is_better(
        point: models.ScoredPoint,
        current_best: models.ScoredPoint,
        smaller_is_better: bool,
    ) -> bool:
        if smaller_is_better:
            return point.score < current_best.score
        return point.score > current_best.score

    def search_groups(
        self,
        query_vector: Sequence[float]
        | list[list[float]]
        | tuple[
            str, models.Vector | RecoQuery | SparseRecoQuery | MultiRecoQuery | types.NumpyArray
        ]
        | RecoQuery
        | SparseRecoQuery
        | MultiRecoQuery
        | types.NumpyArray,
        group_by: str,
        query_filter: models.Filter | None = None,
        limit: int = 10,
        group_size: int = 1,
        with_payload: models.WithPayloadInterface = True,
        with_vectors: types.WithVector = False,
        score_threshold: float | None = None,
        with_lookup: types.WithLookupInterface | None = None,
        with_lookup_collection: "LocalCollection | None" = None,
    ) -> models.GroupsResult:
        points = self.search(
            query_vector=query_vector,
            query_filter=query_filter,
            limit=len(self.ids_inv),
            with_payload=True,
            with_vectors=with_vectors,
            score_threshold=score_threshold,
        )

        groups = OrderedDict()

        for point in points:
            if not isinstance(point.payload, dict):
                continue

            group_values = self._group_ids(point.payload, group_by)
            if group_values is None:
                continue

            point.payload = self._process_payload(point.payload, with_payload)

            for group_value in group_values:
                if group_value not in groups:
                    groups[group_value] = models.PointGroup(id=group_value, hits=[])

                if len(groups[group_value].hits) >= group_size:
                    continue

                groups[group_value].hits.append(point)

        groups_result: list[models.PointGroup] = list(groups.values())[:limit]

        if isinstance(with_lookup, str):
            with_lookup = models.WithLookup(
                collection=with_lookup,
                with_payload=None,
                with_vectors=None,
            )

        if with_lookup is not None and with_lookup_collection is not None:
            for group in groups_result:
                lookup = with_lookup_collection.retrieve(
                    ids=[group.id],
                    with_payload=(
                        True if with_lookup.with_payload is None else with_lookup.with_payload
                    ),
                    with_vectors=with_lookup.with_vectors,
                )
                group.lookup = next(iter(lookup), None)

        return models.GroupsResult(groups=groups_result)

    def facet(
        self,
        key: str,
        facet_filter: types.Filter | None = None,
        limit: int = 10,
    ) -> types.FacetResponse:
        # (bool, int, str). A value's position in this tuple is used as a type tag, so
        # that `False`/`0` and `True`/`1` (equal and same-hash in python) don't collapse
        # into a single bucket, and so that values of different types stay totally
        # ordered when their counts tie. The server never mixes types in one facet (it
        # reads a single payload index), so this cross-type order is local-mode only.
        value_types = get_args_subscribed(types.FacetValue)

        facet_hits: dict[tuple[int, types.FacetValue], int] = defaultdict(int)

        mask = self._payload_and_non_deleted_mask(facet_filter)

        for idx, payload in enumerate(self.payload):
            if not mask[idx]:
                continue

            if not isinstance(payload, dict):
                continue

            values = value_by_key(payload, key)

            if values is None:
                continue

            # Only count the same value for each point once
            values_set: set[tuple[int, types.FacetValue]] = set()

            # Sanitize to use only valid values
            for v in values:
                if type(v) not in value_types:
                    continue

                # If values are UUIDs, format with hyphens
                as_uuid = parse_uuid(v)
                if as_uuid:
                    v = str(as_uuid)

                values_set.add((value_types.index(type(v)), v))

            for v in values_set:
                facet_hits[v] += 1

        hits = [
            models.FacetValueHit(value=value, count=count)
            for (_, value), count in sorted(
                facet_hits.items(),
                # order by count descending, then by value ascending
                key=lambda x: (-x[1], x[0]),
            )[:limit]
        ]

        return types.FacetResponse(hits=hits)

    def retrieve(
        self,
        ids: Sequence[types.PointId],
        with_payload: types.WithPayloadInterface = True,
        with_vectors: types.WithVector = False,
    ) -> list[models.Record]:
        self._validate_with_payload(with_payload)

        result = []
        # the server returns each point once, in the order of its first occurrence in `ids`
        unique_ids = dict.fromkeys(normalize_point_id(id_) for id_ in ids)
        for point_id in unique_ids:
            if point_id not in self.ids:
                continue

            idx = self.ids[point_id]
            if self.deleted[idx] == 1:
                continue

            result.append(
                models.Record(
                    id=point_id,
                    payload=self._get_payload(idx, with_payload),
                    vector=self._get_vectors(idx, with_vectors),
                )
            )

        return result

    def _preprocess_recommend_input(
        self,
        positive: Sequence[models.VectorInput] | None = None,
        negative: Sequence[models.VectorInput] | None = None,
        strategy: types.RecommendStrategy | None = None,
        query_filter: types.Filter | None = None,
        using: str | None = None,
        lookup_from_collection: "LocalCollection | None" = None,
        lookup_from_vector_name: str | None = None,
    ) -> tuple[
        list[list[float]],
        list[list[float]],
        list[models.SparseVector],
        list[models.SparseVector],
        list[list[list[float]]],
        list[list[list[float]]],
        types.Filter,
    ]:
        def examples_into_vectors(
            examples: Sequence[models.VectorInput],
            acc: list[list[float]] | list[models.SparseVector] | list[list[list[float]]],
        ) -> None:
            for example in examples:
                if isinstance(example, get_args(types.PointId)):
                    vec: Any = collection._vector_by_point_id(vector_name, example)
                    acc.append(vec)
                    if collection == self:
                        mentioned_ids.append(example)
                else:
                    acc.append(example)

        collection = lookup_from_collection if lookup_from_collection is not None else self
        search_in_vector_name = using if using is not None else DEFAULT_VECTOR_NAME
        vector_name = (
            lookup_from_vector_name
            if lookup_from_vector_name is not None
            else search_in_vector_name
        )

        positive = positive if positive is not None else []
        negative = negative if negative is not None else []

        # Validate input depending on strategy
        if strategy == types.RecommendStrategy.AVERAGE_VECTOR:
            if len(positive) == 0:
                raise ValueError("Positive list is empty")
        elif (
            strategy == types.RecommendStrategy.BEST_SCORE
            or strategy == types.RecommendStrategy.SUM_SCORES
        ):
            if len(positive) == 0 and len(negative) == 0:
                raise ValueError("No positive or negative examples given")

        # Turn every example into vectors
        positive_vectors: list[list[float]] = []
        negative_vectors: list[list[float]] = []
        sparse_positive_vectors: list[models.SparseVector] = []
        sparse_negative_vectors: list[models.SparseVector] = []
        positive_multivectors: list[list[list[float]]] = []
        negative_multivectors: list[list[list[float]]] = []
        mentioned_ids: list[ExtendedPointId] = []

        sparse = vector_name in collection.sparse_vectors
        multi = vector_name in collection.multivectors
        if sparse:
            examples_into_vectors(positive, sparse_positive_vectors)
            examples_into_vectors(negative, sparse_negative_vectors)
        elif multi:
            examples_into_vectors(positive, positive_multivectors)
            examples_into_vectors(negative, negative_multivectors)
        else:
            examples_into_vectors(positive, positive_vectors)
            examples_into_vectors(negative, negative_vectors)

        # Edit query filter
        query_filter = ignore_mentioned_ids_filter(query_filter, mentioned_ids)

        return (
            positive_vectors,
            negative_vectors,
            sparse_positive_vectors,
            sparse_negative_vectors,
            positive_multivectors,
            negative_multivectors,
            query_filter,
        )

    @staticmethod
    def _recommend_average_dense(
        positive_vectors: list[list[float]], negative_vectors: list[list[float]]
    ) -> types.NumpyArray:
        positive_vectors_np = np.stack(positive_vectors)
        negative_vectors_np = np.stack(negative_vectors) if len(negative_vectors) > 0 else None

        mean_positive_vector = np.mean(positive_vectors_np, axis=0)

        if negative_vectors_np is not None:
            mean_negative_vector = np.mean(negative_vectors_np, axis=0)
            if len(mean_positive_vector) != len(mean_negative_vector):
                raise ValueError(
                    "Wrong input: Vector dimension error: "
                    f"expected dim: {len(mean_positive_vector)}, got {len(mean_negative_vector)}"
                )
            vector = mean_positive_vector + mean_positive_vector - mean_negative_vector
        else:
            vector = mean_positive_vector
        return vector

    @staticmethod
    def _recommend_average_sparse(
        positive_vectors: list[models.SparseVector],
        negative_vectors: list[models.SparseVector],
    ) -> models.SparseVector:
        for i, vector in enumerate(positive_vectors):
            validate_sparse_vector(vector)
            positive_vectors[i] = sort_sparse_vector(vector)

        for i, vector in enumerate(negative_vectors):
            validate_sparse_vector(vector)
            negative_vectors[i] = sort_sparse_vector(vector)

        mean_positive_vector = sparse_avg(positive_vectors)

        if negative_vectors:
            mean_negative_vector = sparse_avg(negative_vectors)
            vector = merge_positive_and_negative_avg(mean_positive_vector, mean_negative_vector)
        else:
            vector = mean_positive_vector
        return vector

    @staticmethod
    def _recommend_average_multi(
        positive_vectors: list[list[list[float]]], negative_vectors: list[list[list[float]]]
    ) -> list[list[float]]:
        recommend_vector = [vector for multi_vector in positive_vectors for vector in multi_vector]
        if len(negative_vectors) > 0:
            for multi_vector in negative_vectors:
                for vector in multi_vector:
                    recommend_vector.append([-value for value in vector])

        return recommend_vector

    def _construct_recommend_query(
        self,
        positive: Sequence[models.VectorInput] | None = None,
        negative: Sequence[models.VectorInput] | None = None,
        query_filter: types.Filter | None = None,
        using: str | None = None,
        lookup_from_collection: "LocalCollection | None" = None,
        lookup_from_vector_name: str | None = None,
        strategy: types.RecommendStrategy | None = None,
    ) -> tuple[
        RecoQuery | SparseRecoQuery | MultiRecoQuery | models.SparseVector | types.NumpyArray,
        types.Filter,
    ]:
        strategy = strategy if strategy is not None else types.RecommendStrategy.AVERAGE_VECTOR

        (
            positive_vectors,
            negative_vectors,
            sparse_positive_vectors,
            sparse_negative_vectors,
            multi_positive_vectors,
            multi_negative_vectors,
            edited_query_filter,
        ) = self._preprocess_recommend_input(
            positive,
            negative,
            strategy,
            query_filter,
            using,
            lookup_from_collection,
            lookup_from_vector_name,
        )

        if strategy == types.RecommendStrategy.AVERAGE_VECTOR:
            # Validate input
            if positive_vectors:
                query_vector = self._recommend_average_dense(
                    positive_vectors,
                    negative_vectors,
                )
            elif sparse_positive_vectors:
                query_vector = self._recommend_average_sparse(
                    sparse_positive_vectors,
                    sparse_negative_vectors,
                )
            elif multi_positive_vectors:
                query_vector = self._recommend_average_multi(
                    multi_positive_vectors, multi_negative_vectors
                )
            else:
                raise ValueError("No positive examples given with 'average_vector' strategy")

        elif (
            strategy == types.RecommendStrategy.BEST_SCORE
            or strategy == types.RecommendStrategy.SUM_SCORES
        ):
            if positive_vectors or negative_vectors:
                query_vector = RecoQuery(
                    positive=positive_vectors,
                    negative=negative_vectors,
                    strategy=strategy,
                )
            elif sparse_positive_vectors or sparse_negative_vectors:
                query_vector = SparseRecoQuery(
                    positive=sparse_positive_vectors,
                    negative=sparse_negative_vectors,
                    strategy=strategy,
                )
            elif multi_positive_vectors or multi_negative_vectors:
                query_vector = MultiRecoQuery(
                    positive=multi_positive_vectors,
                    negative=multi_negative_vectors,
                    strategy=strategy,
                )
            else:
                raise ValueError(
                    f"No positive or negative examples given with '{strategy}' strategy"
                )
        else:
            raise ValueError(
                f"strategy `{strategy}` is not a valid strategy, choose one from {types.RecommendStrategy}"
            )
        return query_vector, edited_query_filter

    def recommend(
        self,
        positive: Sequence[models.VectorInput] | None = None,
        negative: Sequence[models.VectorInput] | None = None,
        query_filter: types.Filter | None = None,
        limit: int = 10,
        offset: int = 0,
        with_payload: types.WithPayloadInterface = True,
        with_vectors: types.WithVector = False,
        score_threshold: float | None = None,
        using: str | None = None,
        lookup_from_collection: "LocalCollection | None" = None,
        lookup_from_vector_name: str | None = None,
        strategy: types.RecommendStrategy | None = None,
        idf_corpus: types.Filter | None = None,
    ) -> list[models.ScoredPoint]:
        query_vector, edited_query_filter = self._construct_recommend_query(
            positive,
            negative,
            query_filter,
            using,
            lookup_from_collection,
            lookup_from_vector_name,
            strategy,
        )
        search_in_vector_name = using if using is not None else DEFAULT_VECTOR_NAME

        return self.search(
            query_vector=(search_in_vector_name, query_vector),
            query_filter=edited_query_filter,
            limit=limit,
            offset=offset,
            with_payload=with_payload,
            with_vectors=with_vectors,
            score_threshold=score_threshold,
            idf_corpus=idf_corpus,
        )

    def recommend_groups(
        self,
        group_by: str,
        positive: Sequence[models.VectorInput] | None = None,
        negative: Sequence[models.VectorInput] | None = None,
        query_filter: models.Filter | None = None,
        limit: int = 10,
        group_size: int = 1,
        score_threshold: float | None = None,
        with_payload: models.WithPayloadInterface = True,
        with_vectors: types.WithVector = False,
        using: str | None = None,
        lookup_from_collection: "LocalCollection | None" = None,
        lookup_from_vector_name: str | None = None,
        with_lookup: types.WithLookupInterface | None = None,
        with_lookup_collection: "LocalCollection | None" = None,
        strategy: types.RecommendStrategy | None = None,
    ) -> types.GroupsResult:
        strategy = strategy if strategy is not None else types.RecommendStrategy.AVERAGE_VECTOR

        query_vector, edited_query_filter = self._construct_recommend_query(
            positive,
            negative,
            query_filter,
            using,
            lookup_from_collection,
            lookup_from_vector_name,
            strategy,
        )

        search_in_vector_name = using if using is not None else DEFAULT_VECTOR_NAME

        return self.search_groups(
            query_vector=(search_in_vector_name, query_vector),
            query_filter=edited_query_filter,
            group_by=group_by,
            group_size=group_size,
            limit=limit,
            with_payload=with_payload,
            with_vectors=with_vectors,
            score_threshold=score_threshold,
            with_lookup=with_lookup,
            with_lookup_collection=with_lookup_collection,
        )

    def search_matrix_offsets(
        self,
        query_filter: types.Filter | None = None,
        limit: int = 3,
        sample: int = 10,
        using: str | None = None,
    ) -> types.SearchMatrixOffsetsResponse:
        ids, all_scores = self._search_distance_matrix(
            query_filter=query_filter, limit=limit, sample=sample, using=using
        )

        offsets_row = []
        offsets_col = []

        offset_by_id = {point_id: idx for idx, point_id in enumerate(ids)}

        for row_offset, scored_points in enumerate(all_scores):
            for scored_point in scored_points:
                offsets_row.append(row_offset)
                offsets_col.append(offset_by_id[scored_point.id])

        # flatten the scores
        scores = []
        for sample_scores in all_scores:
            for score in sample_scores:
                scores.append(score.score)

        return types.SearchMatrixOffsetsResponse(
            offsets_row=offsets_row,
            offsets_col=offsets_col,
            scores=scores,
            ids=ids,
        )

    def search_matrix_pairs(
        self,
        query_filter: types.Filter | None = None,
        limit: int = 3,
        sample: int = 10,
        using: str | None = None,
    ) -> types.SearchMatrixPairsResponse:
        ids, all_scores = self._search_distance_matrix(
            query_filter=query_filter, limit=limit, sample=sample, using=using
        )
        pairs = []
        for sample_id, sample_scores in list(zip(ids, all_scores)):
            for sample_score in sample_scores:
                pairs.append(
                    types.SearchMatrixPair(
                        a=sample_id, b=sample_score.id, score=sample_score.score
                    )
                )

        return types.SearchMatrixPairsResponse(
            pairs=pairs,
        )

    def _search_distance_matrix(
        self,
        query_filter: types.Filter | None = None,
        limit: int = 3,
        sample: int = 10,
        using: str | None = None,
    ) -> tuple[list[ExtendedPointId], list[list[ScoredPoint]]]:
        search_in_vector_name = using if using is not None else DEFAULT_VECTOR_NAME
        has_vector = models.HasVectorCondition(has_vector=search_in_vector_name)
        if query_filter is None:
            search_filter = models.Filter(must=[has_vector])
        else:
            search_filter = deepcopy(query_filter)
            if search_filter.must is None:
                search_filter.must = [has_vector]
            elif isinstance(search_filter.must, list):
                search_filter.must.append(has_vector)
            else:
                search_filter.must = [search_filter.must, has_vector]
        samples = self._sample_randomly(sample, search_filter, False, [search_in_vector_name])

        # can't build a matrix with less than 2 results
        if len(samples) < 2:
            return [], []

        # sort samples by id; use a type-safe key since a collection may mix
        # integer and UUID (str) point ids, which cannot be compared directly
        samples = sorted(samples, key=lambda x: self._universal_id(x.id))
        # extract the ids
        ids = [sample.id for sample in samples]
        scores: list[list[ScoredPoint]] = []

        # Query `limit` neighbors for each sample
        for sampled_id_index, sampled in enumerate(samples):
            ids_to_includes = [x for (i, x) in enumerate(ids) if i != sampled_id_index]
            sampling_filter = _include_ids_in_filter(query_filter, ids_to_includes)
            sampled_vector = sampled.vector
            search_vector = (
                sampled_vector[search_in_vector_name]
                if isinstance(sampled_vector, dict)
                else sampled_vector
            )
            samples_scores = self.search(
                query_vector=(search_in_vector_name, search_vector),
                query_filter=sampling_filter,
                limit=limit,
                with_payload=False,
                with_vectors=False,
            )
            scores.append(samples_scores)

        return ids, scores

    def _vector_by_point_id(
        self, vector_name: str, point_id: types.PointId
    ) -> list[float] | SparseVector | list[list[float]]:
        idx = self._existing_idx(point_id)
        if idx is None:
            raise QueryError(
                f"Point {point_id} is not found in the collection",
                point_id=normalize_point_id(point_id),
            )

        if vector_name in self.vectors:
            vector = self.vectors[vector_name][idx].tolist()
        elif vector_name in self.sparse_vectors:
            vector = copy_sparse_vector(self.sparse_vectors[vector_name][idx])
        elif vector_name in self.multivectors:
            vector = self.multivectors[vector_name][idx].tolist()
        else:
            raise ValueError(f"Vector {vector_name} not found")

        # Absent vectors are kept as placeholders to keep the storage dense, they are
        # filtered out of search results by the mask and must not be used as query vectors
        if self.deleted_per_vector[vector_name][idx]:
            raise QueryError(
                f"Vector with name {vector_name} for point {point_id} not found",
                code=models.QueryBatchErrorCode.NOT_FOUND,
            )

        return vector

    @staticmethod
    def _preprocess_vector_input(
        target: models.VectorInput | None, collection: "LocalCollection", vector_name: str
    ) -> tuple[models.Vector, types.PointId | None]:
        if isinstance(target, get_args(types.PointId)):
            target_vector = collection._vector_by_point_id(vector_name, target)
            return target_vector, target

        return target, None

    def _preprocess_context(
        self, context: list[models.ContextPair], collection: "LocalCollection", vector_name: str
    ) -> tuple[
        list[ContextPair], list[SparseContextPair], list[MultiContextPair], list[types.PointId]
    ]:
        mentioned_ids = []
        dense_context_vectors = []
        sparse_context_vectors = []
        multi_context_vectors = []

        for pair in context:
            # holds a dense, sparse or multi vector, dispatched on by type below
            pair_vectors: list[Any] = []
            for example in [pair.positive, pair.negative]:
                if isinstance(example, get_args(types.PointId)):
                    vector = collection._vector_by_point_id(vector_name, example)

                    pair_vectors.append(vector)
                    if collection == self:
                        mentioned_ids.append(example)
                else:
                    pair_vectors.append(example)

            if isinstance(pair_vectors[0], SparseVector) and isinstance(
                pair_vectors[1], SparseVector
            ):
                sparse_context_vectors.append(
                    SparseContextPair(positive=pair_vectors[0], negative=pair_vectors[1])
                )
            elif isinstance(pair_vectors[0], list) and isinstance(pair_vectors[1], list):
                if isinstance(pair_vectors[0][0], float) and isinstance(pair_vectors[1][0], float):
                    dense_context_vectors.append(
                        ContextPair(positive=pair_vectors[0], negative=pair_vectors[1])
                    )
                elif isinstance(pair_vectors[0][0], list) and isinstance(pair_vectors[1][0], list):
                    multi_context_vectors.append(
                        MultiContextPair(positive=pair_vectors[0], negative=pair_vectors[1])
                    )
                else:
                    raise ValueError(
                        "Context example pair must be of the same type: dense, sparse or multi vectors"
                    )
            else:
                raise ValueError(
                    "Context example pair must be of the same type: dense, sparse or multi vectors"
                )

        if (
            sum(
                [
                    bool(sparse_context_vectors),
                    bool(dense_context_vectors),
                    bool(multi_context_vectors),
                ]
            )
            > 1
        ):
            raise ValueError(
                "All context example pairs must be either dense or sparse or multi vectors"
            )
        return dense_context_vectors, sparse_context_vectors, multi_context_vectors, mentioned_ids

    def _preprocess_discover(
        self,
        target: models.VectorInput | None = None,
        context: Sequence[models.ContextPair] | None = None,
        query_filter: types.Filter | None = None,
        using: str | None = None,
        lookup_from_collection: "LocalCollection | None" = None,
        lookup_from_vector_name: str | None = None,
    ) -> tuple[
        models.Vector | None,
        list[ContextPair],
        list[SparseContextPair],
        list[MultiContextPair],
        types.Filter,
    ]:
        if target is None and not context:
            raise ValueError("No target or context given")

        collection = lookup_from_collection if lookup_from_collection is not None else self
        search_in_vector_name = using if using is not None else DEFAULT_VECTOR_NAME
        vector_name = (
            lookup_from_vector_name
            if lookup_from_vector_name is not None
            else search_in_vector_name
        )

        target_vector, target_id = self._preprocess_vector_input(target, collection, vector_name)
        context = list(context) if context is not None else []

        dense_context_vectors, sparse_context_vectors, multi_context_vectors, mentioned_ids = (
            self._preprocess_context(context, collection, vector_name)
        )

        if target_id is not None and collection == self:
            mentioned_ids.append(target_id)

        # Edit query filter
        query_filter = ignore_mentioned_ids_filter(query_filter, mentioned_ids)

        return (
            target_vector,
            dense_context_vectors,
            sparse_context_vectors,
            multi_context_vectors,
            query_filter,
        )  # type: ignore

    def discover(
        self,
        target: models.VectorInput | None = None,
        context: Sequence[models.ContextPair] | None = None,
        query_filter: types.Filter | None = None,
        limit: int = 10,
        offset: int = 0,
        with_payload: types.WithPayloadInterface = True,
        with_vectors: types.WithVector = False,
        using: str | None = None,
        lookup_from_collection: "LocalCollection | None" = None,
        lookup_from_vector_name: str | None = None,
        score_threshold: float | None = None,
        idf_corpus: types.Filter | None = None,
    ) -> list[models.ScoredPoint]:
        (
            target_vector,
            dense_context_vectors,
            sparse_context_vectors,
            multi_context_vectors,
            edited_query_filter,
        ) = self._preprocess_discover(
            target,
            context,
            query_filter,
            using,
            lookup_from_collection,
            lookup_from_vector_name,
        )

        query_vector: DenseQueryVector | SparseQueryVector | MultiQueryVector

        # Discovery search
        if target_vector is not None:
            if isinstance(target_vector, list):
                if isinstance(target_vector[0], float):
                    query_vector = DiscoveryQuery(target_vector, dense_context_vectors)
                else:
                    query_vector = MultiDiscoveryQuery(target_vector, multi_context_vectors)
            elif isinstance(target_vector, SparseVector):
                query_vector = SparseDiscoveryQuery(target_vector, sparse_context_vectors)
            else:
                raise ValueError("Unsupported target vector type")

        # Context search
        elif target_vector is None and dense_context_vectors:
            query_vector = ContextQuery(dense_context_vectors)
        elif target_vector is None and sparse_context_vectors:
            query_vector = SparseContextQuery(sparse_context_vectors)
        elif target_vector is None and multi_context_vectors:
            query_vector = MultiContextQuery(multi_context_vectors)
        else:
            raise ValueError("No target or context given")

        search_in_vector_name = using if using is not None else DEFAULT_VECTOR_NAME
        return self.search(
            query_vector=(search_in_vector_name, query_vector),
            query_filter=edited_query_filter,
            limit=limit,
            offset=offset,
            with_payload=with_payload,
            with_vectors=with_vectors,
            score_threshold=score_threshold,
            idf_corpus=idf_corpus,
        )

    @classmethod
    def _universal_id(cls, point_id: models.ExtendedPointId) -> tuple[str, int]:
        if isinstance(point_id, str):
            return point_id, 0
        elif isinstance(point_id, int):
            return "", point_id
        raise TypeError(f"Incompatible point id type: {type(point_id)}")

    def scroll(
        self,
        scroll_filter: types.Filter | None = None,
        limit: int = 10,
        order_by: types.OrderBy | None = None,
        offset: types.PointId | None = None,
        with_payload: types.WithPayloadInterface = True,
        with_vectors: types.WithVector = False,
    ) -> tuple[list[types.Record], types.PointId | None]:
        self._validate_with_payload(with_payload)

        if order_by is not None and offset is not None:
            raise ValueError(
                "Offset is not supported in conjunction with `order_by` scroll parameter"
            )

        if len(self.ids) == 0:
            validate_filter(
                scroll_filter
            )  # check the filter to have the same behaviour as the server
            return [], None

        if order_by is None:
            # order by id (default)
            return self._scroll_by_id(
                scroll_filter=scroll_filter,
                limit=limit,
                offset=offset,
                with_payload=with_payload,
                with_vectors=with_vectors,
            )

        # order by value
        return self._scroll_by_value(
            order_by=order_by,
            scroll_filter=scroll_filter,
            limit=limit,
            with_payload=with_payload,
            with_vectors=with_vectors,
        )

    def count(self, count_filter: types.Filter | None = None) -> models.CountResult:
        mask = self._payload_and_non_deleted_mask(count_filter)

        return models.CountResult(count=np.count_nonzero(mask))

    def _scroll_by_id(
        self,
        scroll_filter: types.Filter | None = None,
        limit: int = 10,
        offset: types.PointId | None = None,
        with_payload: types.WithPayloadInterface = True,
        with_vectors: types.WithVector = False,
    ) -> tuple[list[types.Record], types.PointId | None]:
        sorted_ids = sorted(self.ids.items(), key=lambda x: self._universal_id(x[0]))

        result: list[types.Record] = []

        mask = self._payload_and_non_deleted_mask(scroll_filter)

        offset_id = None if offset is None else self._universal_id(normalize_point_id(offset))

        for point_id, idx in sorted_ids:
            if offset_id is not None and self._universal_id(point_id) < offset_id:
                continue

            if len(result) >= limit + 1:
                break

            if not mask[idx]:
                continue

            result.append(
                models.Record(
                    id=point_id,
                    payload=self._get_payload(idx, with_payload),
                    vector=self._get_vectors(idx, with_vectors),
                )
            )

        if len(result) > limit:
            return result[:limit], result[limit].id
        else:
            return result, None

    def _scroll_by_value(
        self,
        order_by: types.OrderBy,
        scroll_filter: types.Filter | None = None,
        limit: int = 10,
        with_payload: types.WithPayloadInterface = True,
        with_vectors: types.WithVector = False,
    ) -> tuple[list[types.Record], types.PointId | None]:
        if isinstance(order_by, grpc.OrderBy):
            order_by = GrpcToRest.convert_order_by(order_by)
        if isinstance(order_by, str):
            order_by = models.OrderBy(key=order_by)

        # Validate the path even when no point passes the filter.
        parse_json_path(order_by.key)
        mask = self._payload_and_non_deleted_mask(scroll_filter)
        value_and_ids: list[tuple[OrderValue, ExtendedPointId, int]] = []

        for external_id, internal_id in self.ids.items():
            if not mask[internal_id]:
                continue

            # get order-by values for id
            payload_values = value_by_key(self.payload[internal_id], order_by.key)
            if payload_values is None:
                continue

            # replicate id for each value it has
            for value in payload_values:
                ordering_value = to_order_value(value)
                if ordering_value is not None:
                    value_and_ids.append((ordering_value, external_id, internal_id))

        direction = order_by.direction if order_by.direction is not None else models.Direction.ASC

        should_reverse = direction == models.Direction.DESC

        # sort by value only
        value_and_ids.sort(key=lambda x: x[0], reverse=should_reverse)

        result: list[types.Record] = []

        start_from = to_order_value(order_by.start_from)

        # dedup by (value, external_id)
        seen_tuples: set[tuple[OrderValue, ExtendedPointId]] = set()

        for value, external_id, internal_id in value_and_ids:
            if start_from is not None:
                if direction == models.Direction.ASC:
                    if value < start_from:
                        continue
                elif direction == models.Direction.DESC:
                    if value > start_from:
                        continue

            if len(result) >= limit:
                break

            if (value, external_id) in seen_tuples:
                continue

            seen_tuples.add((value, external_id))

            result.append(
                models.Record(
                    id=external_id,
                    payload=self._get_payload(internal_id, with_payload),
                    vector=self._get_vectors(internal_id, with_vectors),
                    order_value=value,
                )
            )

        return result, None

    def _sample_randomly(
        self,
        limit: int,
        query_filter: types.Filter | None,
        with_payload: types.WithPayloadInterface = True,
        with_vectors: types.WithVector = False,
    ) -> list[types.ScoredPoint]:
        mask = self._payload_and_non_deleted_mask(query_filter)

        random_scores = np.random.rand(len(self.ids))
        random_order = np.argsort(random_scores)

        result: list[types.ScoredPoint] = []
        for idx in random_order:
            if len(result) >= limit:
                break

            if not mask[idx]:
                continue

            point_id = self.ids_inv[idx]

            scored_point = construct(
                models.ScoredPoint,
                id=point_id,
                score=float(1.0),
                version=0,
                payload=self._get_payload(idx, with_payload),
                vector=self._get_vectors(idx, with_vectors),
            )

            result.append(scored_point)

        return result

    def _search_with_mmr(
        self,
        query_vector: (list[float] | SparseVector | list[list[float]]),
        mmr: types.Mmr,
        using: str | None,
        query_filter: types.Filter | None = None,
        limit: int = 10,
        offset: int | None = None,
        with_payload: types.WithPayloadInterface = True,
        with_vectors: types.WithVector = False,
        score_threshold: float | None = None,
        idf_corpus: types.Filter | None = None,
    ) -> list[models.ScoredPoint]:
        search_limit = mmr.candidates_limit if mmr.candidates_limit is not None else limit
        using = using or DEFAULT_VECTOR_NAME
        # MMR reorders the candidates, so `offset` has to be applied to its output, not to the
        # candidate search: fetch candidates from 0, re-rank `limit + offset` points, then drop
        # the offset. Same order as core. Offsetting the candidate search instead would hide the
        # top `offset` nearest points from MMR, which are exactly the ones it should pick from.
        offset = offset or 0
        search_results = self.search(
            query_vector=(using, query_vector),
            query_filter=query_filter,
            limit=search_limit,
            offset=0,
            with_payload=with_payload,
            with_vectors=with_vectors,
            score_threshold=score_threshold,
            idf_corpus=idf_corpus,
        )

        diversity = mmr.diversity if mmr.diversity is not None else 0.5
        lambda_ = 1.0 - diversity

        return self._mmr(search_results, query_vector, using, lambda_, limit + offset)[offset:]

    def _mmr(
        self,
        search_results: list[models.ScoredPoint],
        query_vector: list[float] | SparseVector | list[list[float]],
        using: str,
        lambda_: float,
        limit: int,
    ) -> list[models.ScoredPoint]:
        if lambda_ < 0.0 or lambda_ > 1.0:
            raise ValueError("MMR lambda must be between 0.0 and 1.0")

        if not search_results:
            return []

        # distance matrix between candidates
        candidate_distance_matrix: dict[
            tuple[models.ExtendedPointId, models.ExtendedPointId], float
        ] = {}

        candidate_vectors = []
        candidate_ids = []
        candidates: list[models.ScoredPoint] = []

        # `with_vectors` might be different from `using`, thus we need to retrieve vectors explicitly
        for point in search_results:
            idx = self.ids[point.id]
            candidate_vector = self._get_vectors(idx, [using])
            if isinstance(candidate_vector, dict):
                candidate_vector = candidate_vector.get(using)

            candidate_vectors.append(candidate_vector)
            candidate_ids.append(point.id)
            candidates.append(point)

        query_raw_similarities: dict[models.ExtendedPointId, float] = {}
        id_to_point = {point.id: point for point in search_results}

        distance = (
            self.get_vector_params(using).distance if using not in self.sparse_vectors else None
        )
        query_vector = (
            np.array(query_vector)
            if not isinstance(query_vector, SparseVector)
            else sort_sparse_vector(query_vector)
        )

        for candidate_id, candidate_vector in zip(candidate_ids, candidate_vectors):
            if isinstance(candidate_vector, list) and isinstance(candidate_vector[0], float):
                candidate_vector_np = np.array(candidate_vector)
                if not isinstance(candidate_vectors, np.ndarray):
                    candidate_vectors = np.array(candidate_vectors)
                nearest_candidates = calculate_distance_core(
                    candidate_vector_np, candidate_vectors, distance
                ).tolist()
                query_raw_similarities[candidate_id] = calculate_distance_core(
                    query_vector, candidate_vector_np[np.newaxis, :], distance
                ).tolist()[0]
            elif isinstance(candidate_vector, SparseVector):
                nearest_candidates = calculate_distance_sparse(
                    candidate_vector,
                    candidate_vectors,
                    empty_is_zero=True,
                ).tolist()
                query_raw_similarities[candidate_id] = calculate_distance_sparse(
                    query_vector,
                    [candidate_vector],
                    empty_is_zero=True,
                ).tolist()[0]
            else:
                candidate_vector_np = np.array(candidate_vector)
                if not isinstance(candidate_vectors[0], np.ndarray):
                    candidate_vectors = [np.array(multivec) for multivec in candidate_vectors]
                nearest_candidates = calculate_multi_distance_core(
                    candidate_vector_np,
                    candidate_vectors,
                    distance,
                ).tolist()
                query_raw_similarities[candidate_id] = calculate_multi_distance_core(
                    query_vector, [candidate_vector_np], distance
                ).tolist()[0]

            for i in range(len(candidate_ids)):
                candidate_distance_matrix[(candidate_id, candidate_ids[i])] = nearest_candidates[i]

        # Core keeps the pending candidates in an insertion-ordered set and removes the chosen
        # one with `swap_remove`, which moves the last element into the freed slot. It then picks
        # the best candidate with `max_by_key`, which returns the *last* maximum on ties (unlike
        # `np.argmax`, which returns the first). Both details are reproduced here, otherwise
        # exact ties in relevance or in MMR score are resolved differently than in core.
        pending = list(range(len(candidate_ids)))

        # first point is the most relevant one
        seed_position = last_argmax(
            [query_raw_similarities[candidate_ids[index]] for index in pending]
        )
        selected = [swap_remove(pending, seed_position)]

        while len(selected) < limit and len(pending) > 0:
            mmr_scores = []

            for pending_index in pending:
                relevance_score = query_raw_similarities[candidate_ids[pending_index]]
                similarities_to_selected = []
                for selected_index in selected:
                    similarities_to_selected.append(
                        candidate_distance_matrix[
                            (candidate_ids[pending_index], candidate_ids[selected_index])
                        ]
                    )
                max_similarity_to_selected = max(similarities_to_selected)
                mmr_score = (
                    lambda_ * relevance_score - (1.0 - lambda_) * max_similarity_to_selected
                )
                mmr_scores.append(mmr_score)

            if all(
                [np.isneginf(sim) for sim in mmr_scores]
            ):  # no points left passing score threshold
                break
            selected.append(swap_remove(pending, last_argmax(mmr_scores)))

        return [id_to_point[candidate_ids[index]] for index in selected]

    def _rescore_with_formula(
        self,
        query: models.FormulaQuery,
        prefetches_results: list[list[models.ScoredPoint]],
        limit: int,
        with_payload: types.WithPayloadInterface,
        with_vectors: types.WithVector,
    ) -> list[models.ScoredPoint]:
        validate_expression(query.formula)
        # REST and gRPC send defaults as JSON, so a `GeoPoint` or a `datetime` default works there
        defaults = parse_defaults(to_jsonable_python(query.defaults or {}))

        # collect prefetches in vec of dicts for faster lookup
        prefetches_scores = [
            dict((point.id, point.score) for point in prefetch) for prefetch in prefetches_results
        ]

        # dedup keeping the prefetch order: set() orders str ids by the hash seed
        points_to_rescore = dict.fromkeys(
            point.id for prefetch in prefetches_results for point in prefetch
        )

        # Evaluate formula for each point
        rescored: list[models.ScoredPoint] = []
        for point_id in points_to_rescore:
            internal_id = self.ids[point_id]
            payload = self._get_payload(internal_id, True) or {}
            has_vector = self._calculate_has_vector(internal_id)
            score = evaluate_expression(
                expression=query.formula,
                point_id=point_id,
                scores=prefetches_scores,
                payload=payload,
                has_vector=has_vector,
                defaults=defaults,
            )
            # Turn score into np.float32 to match core
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                score_f32 = np.float32(score)
                if not np.isfinite(score_f32):
                    raise_non_finite_error(f"{score} as f32 = {score_f32}")
            point = construct(
                models.ScoredPoint,
                id=point_id,
                score=float(score_f32),
                version=0,
                payload=self._get_payload(internal_id, with_payload),
                vector=self._get_vectors(internal_id, with_vectors),
            )
            rescored.append(point)

        rescored.sort(key=lambda x: x.score, reverse=True)

        return rescored[:limit]

    def _relevance_feedback(
        self,
        relevance_feedback: models.RelevanceFeedbackInput,
        using: str | None,
        query_filter: types.Filter | None = None,
        limit: int = 10,
        offset: int | None = None,
        with_payload: types.WithPayloadInterface = True,
        with_vectors: types.WithVector = False,
        score_threshold: float | None = None,
        idf_corpus: types.Filter | None = None,
    ) -> list[models.ScoredPoint]:
        vector_name = using if using is not None else DEFAULT_VECTOR_NAME

        target_vector, target_id = self._preprocess_vector_input(
            relevance_feedback.target, self, vector_name
        )

        mentioned_ids: list[ExtendedPointId] = []
        if target_id is not None:
            mentioned_ids.append(target_id)

        is_sparse = vector_name in self.sparse_vectors
        feedback_items: list[DistFeedbackItem] = []
        sparse_feedback_items: list[SparseFeedbackItem] = []
        for item in relevance_feedback.feedback:
            example_vector, example_id = self._preprocess_vector_input(
                item.example, self, vector_name
            )
            if example_id is not None:
                mentioned_ids.append(example_id)
            if is_sparse:
                sparse_feedback_items.append(
                    SparseFeedbackItem(vector=example_vector, score=item.score)
                )
            else:
                feedback_items.append(DistFeedbackItem(vector=example_vector, score=item.score))

        query_filter = ignore_mentioned_ids_filter(query_filter, mentioned_ids)

        strategy = relevance_feedback.strategy
        if isinstance(strategy, models.NaiveFeedbackStrategy):
            params = strategy.naive
            coefficients = NaiveFeedbackCoefficients(a=params.a, b=params.b, c=params.c)
            naive_query: NaiveFeedbackQuery | SparseNaiveFeedbackQuery | MultiNaiveFeedbackQuery
            if is_sparse:
                naive_query = SparseNaiveFeedbackQuery(
                    target=target_vector,
                    feedback=sparse_feedback_items,
                    coefficients=coefficients,
                )
            elif vector_name in self.multivectors:
                naive_query = MultiNaiveFeedbackQuery(
                    target=target_vector,
                    feedback=feedback_items,
                    coefficients=coefficients,
                )
            else:
                naive_query = NaiveFeedbackQuery(
                    target=target_vector,
                    feedback=feedback_items,
                    coefficients=coefficients,
                )
            return self.search(
                query_vector=(vector_name, naive_query),
                query_filter=query_filter,
                limit=limit,
                offset=offset,
                with_payload=with_payload,
                with_vectors=with_vectors,
                score_threshold=score_threshold,
                idf_corpus=idf_corpus,
            )
        else:
            raise ValueError(f"Unsupported feedback strategy: {strategy}")

    def _update_point(self, point: models.PointStruct) -> None:
        if isinstance(point.id, uuid.UUID):
            point.id = str(point.id)
        idx = self.ids[point.id]
        # `_validate_point` already made a JSON copy of the payload
        self.payload[idx] = point.payload if point.payload is not None else {}

        if isinstance(point.vector, list):
            vectors = {DEFAULT_VECTOR_NAME: point.vector}
        else:
            vectors = point.vector

        # dense vectors
        for vector_name, _named_vectors in self.vectors.items():
            vector = vectors.get(vector_name)
            if vector is not None:
                self.vectors[vector_name][idx] = self._to_stored_vector(vector, vector_name)
                self.deleted_per_vector[vector_name][idx] = 0
            else:
                self.deleted_per_vector[vector_name][idx] = 1

        # sparse vectors
        for vector_name, _named_vectors in self.sparse_vectors.items():
            vector = vectors.get(vector_name)
            # we need to drop it even if the vector exists, because idf is computed over each vector value
            # and if the vector has changed - the idf should be recalculated
            self._drop_idf_contribution(idx, vector_name)

            if vector is not None:
                stored_vector = copy_sparse_vector(vector)
                self.sparse_vectors[vector_name][idx] = stored_vector
                self.deleted_per_vector[vector_name][idx] = 0
                # An upsert revives a deleted point, so this counts even when `deleted[idx]`
                # is still set - it is cleared at the end of this method.
                self._update_idf_append(stored_vector, vector_name)
            else:
                self.deleted_per_vector[vector_name][idx] = 1

        # multivectors
        for vector_name, _named_vector in self.multivectors.items():
            vector = vectors.get(vector_name)
            if vector is not None:
                self.multivectors[vector_name][idx] = self._to_stored_vector(vector, vector_name)
                self.deleted_per_vector[vector_name][idx] = 0
            else:
                self.deleted_per_vector[vector_name][idx] = 1

        self.deleted[idx] = 0

    def _add_point(self, point: models.PointStruct) -> None:
        idx = len(self.ids)
        if isinstance(point.id, uuid.UUID):
            point.id = str(point.id)

        self.ids[point.id] = idx
        self.ids_inv.append(point.id)

        # `_validate_point` already made a JSON copy of the payload
        self.payload.append(point.payload if point.payload is not None else {})
        assert len(self.payload) == len(self.ids_inv), "Payload and ids_inv must be the same size"
        self.deleted = np.append(self.deleted, 0)

        if isinstance(point.vector, list):
            vectors = {DEFAULT_VECTOR_NAME: point.vector}
        else:
            vectors = point.vector

        # dense vectors
        for vector_name, named_vectors in self.vectors.items():
            vector = vectors.get(vector_name)

            if named_vectors.shape[0] <= idx:
                named_vectors = np.resize(named_vectors, (idx * 2 + 1, named_vectors.shape[1]))

            if vector is None:
                # Add fake vector and mark as removed
                fake_vector = np.ones(named_vectors.shape[1])
                named_vectors[idx] = fake_vector
                self.deleted_per_vector[vector_name] = np.append(
                    self.deleted_per_vector[vector_name], 1
                )
            else:
                named_vectors[idx] = self._to_stored_vector(vector, vector_name)
                self.deleted_per_vector[vector_name] = np.append(
                    self.deleted_per_vector[vector_name], 0
                )

            self.vectors[vector_name] = named_vectors

        # sparse vectors
        for vector_name, named_vectors in self.sparse_vectors.items():
            vector = vectors.get(vector_name)
            if len(named_vectors) <= idx:
                diff = idx - len(named_vectors) + 1
                for _ in range(diff):
                    named_vectors.append(empty_sparse_vector())

            if vector is None:
                # Add fake vector and mark as removed
                fake_vector = empty_sparse_vector()
                named_vectors[idx] = fake_vector
                self.deleted_per_vector[vector_name] = np.append(
                    self.deleted_per_vector[vector_name], 1
                )
            else:
                stored_vector = copy_sparse_vector(vector)
                named_vectors[idx] = stored_vector
                self._update_idf_append(stored_vector, vector_name)
                self.deleted_per_vector[vector_name] = np.append(
                    self.deleted_per_vector[vector_name], 0
                )

            self.sparse_vectors[vector_name] = named_vectors

        # multi vectors
        for vector_name, named_vectors in self.multivectors.items():
            vector = vectors.get(vector_name)
            if len(named_vectors) <= idx:
                diff = idx - len(named_vectors) + 1
                for _ in range(diff):
                    named_vectors.append(
                        np.ones((1, self.get_vector_params(vector_name).size), dtype=np.float32)
                    )

            if vector is None:
                # Add fake vector and mark as removed
                named_vectors[idx] = np.ones(
                    (1, self.get_vector_params(vector_name).size), dtype=np.float32
                )
                self.deleted_per_vector[vector_name] = np.append(
                    self.deleted_per_vector[vector_name], 1
                )
            else:
                named_vectors[idx] = self._to_stored_vector(vector, vector_name)
                self.deleted_per_vector[vector_name] = np.append(
                    self.deleted_per_vector[vector_name], 0
                )

            self.multivectors[vector_name] = named_vectors

    def _validate_point(self, point: models.PointStruct) -> models.PointStruct:
        """Validate a point and return a normalized copy, without touching collection state.

        Every write path runs this over all of its points before applying any of them, so a
        rejected point leaves the collection untouched, the way the server does.

        Normalization (sorting sparse vectors, canonicalizing UUID ids, converting the payload to
        JSON values) goes into the returned copy: remote mode does not rewrite the caller's point
        either.
        """
        point_id = normalize_point_id(point.id, validate=True)

        normalized_vector: models.VectorStruct = point.vector

        if isinstance(point.vector, dict):
            normalized_vectors = dict(point.vector)
            for vector_name, vector in point.vector.items():
                if vector_name not in self._all_vectors_keys:
                    raise ValueError(f"Wrong input: Not existing vector name error: {vector_name}")
                self._validate_vector_kind(vector, vector_name)
                if isinstance(vector, SparseVector):
                    # validate sparse vector
                    validate_sparse_vector(vector)
                    # sort sparse vector by indices before persistence
                    normalized_vectors[vector_name] = sort_sparse_vector(vector)
                else:
                    self._validate_dense_or_multivector(vector, vector_name)
            normalized_vector = normalized_vectors
        else:
            vector_names = list(self.vectors.keys())
            multivector_names = list(self.multivectors.keys())
            if (vector_names and vector_names != [""]) or (
                multivector_names and multivector_names != [""]
            ):
                raise ValueError(
                    "Wrong input: Unnamed vectors are not allowed when a collection has named vectors or multivectors: "
                    f"{vector_names}, {multivector_names}"
                )
            if not self.vectors and not self.multivectors:
                raise ValueError("Wrong input: Not existing vector name error")
            self._validate_dense_or_multivector(point.vector, DEFAULT_VECTOR_NAME)

        return construct(
            models.PointStruct,
            id=point_id,
            vector=normalized_vector,
            # the point is stored before it is applied, so a payload that can't be converted
            # must fail here, or it would be stored and break loading the collection
            payload=to_jsonable_python(point.payload),
        )

    def _upsert_point(
        self,
        point: models.PointStruct,
        update_filter: types.Filter | None = None,
        update_mode: types.UpdateMode | None = None,
    ) -> None:
        """Apply a point returned by `_validate_point`, never a caller's own point."""
        if point.id in self.ids:
            idx = self.ids[point.id]
            if self.deleted[idx]:
                if update_mode == models.UpdateMode.UPDATE_ONLY:
                    return None
            elif update_mode == models.UpdateMode.INSERT_ONLY:
                return None
            if not self.deleted[idx] and update_filter is not None:
                if not check_filter(
                    update_filter,
                    self.payload[idx],
                    self.ids_inv[idx],
                    self._calculate_has_vector(idx),
                ):
                    return None
            apply_point = self._update_point
        else:
            if update_mode == models.UpdateMode.UPDATE_ONLY:
                return None
            apply_point = self._add_point

        # Store the point before applying it, see `_persist_by_id`.
        if self.storage is not None:
            self.storage.persist(self._to_stored_point(point))
        apply_point(point)

    @staticmethod
    def _materialize_points(
        points: Sequence[models.PointStruct] | models.Batch,
    ) -> list[models.PointStruct]:
        """Flatten either accepted upsert shape into a plain list of points."""
        if isinstance(points, list):
            return list(points)

        if isinstance(points, models.Batch):
            batch = points
            # indexing the columns below would drop extra values or fail on missing ones
            validate_batch_lengths(batch)
            if isinstance(batch.vectors, list):
                vectors = {DEFAULT_VECTOR_NAME: batch.vectors}
            else:
                vectors = batch.vectors

            return [
                models.PointStruct(
                    id=point_id,
                    payload=batch.payloads[idx] if batch.payloads is not None else None,
                    vector={name: v[idx] for name, v in vectors.items()},
                )
                for idx, point_id in enumerate(batch.ids)
            ]

        raise ValueError(f"Unsupported type: {type(points)}")

    def upsert(
        self,
        points: Sequence[models.PointStruct] | models.Batch,
        update_filter: types.Filter | None = None,
        update_mode: types.UpdateMode | None = None,
    ) -> None:
        validate_filter(update_filter)

        point_structs = self._materialize_points(points)
        if len(point_structs) == 0:
            raise ValueError("Empty update request")

        # Validate everything before writing anything: the server rejects the whole request,
        # so a bad point in the middle of a batch must not leave the earlier ones applied.
        validated_points = [self._validate_point(point) for point in point_structs]

        for point in validated_points:
            self._upsert_point(point, update_filter=update_filter, update_mode=update_mode)

        if len(self.ids) > self.LARGE_DATA_THRESHOLD:
            show_warning_once(
                f"Local mode is not recommended for collections with more than {self.LARGE_DATA_THRESHOLD:,} "
                f"points. Current collection contains {len(self.ids)} points. "
                "Consider using Qdrant in Docker or Qdrant Cloud for better performance with large datasets.",
                category=UserWarning,
                idx="large-local-collection",
                stacklevel=6,
            )

    def _validate_named_vectors(
        self, vectors: dict[str, list[float] | SparseVector | list[list[float]]]
    ) -> list[tuple[str, Any]]:
        """Validate named vectors and normalize them to the form they are stored in, without
        touching collection state."""
        validated: list[tuple[str, Any]] = []
        for vector_name, vector in vectors.items():
            if vector_name not in self._all_vectors_keys:
                raise ValueError(f"Wrong input: Not existing vector name error: {vector_name}")
            self._validate_vector_kind(vector, vector_name)

            if isinstance(vector, SparseVector):
                validate_sparse_vector(vector)
                validated.append((vector_name, sort_sparse_vector(vector)))
                continue

            self._validate_dense_or_multivector(vector, vector_name)
            validated.append((vector_name, self._to_stored_vector(vector, vector_name)))

        return validated

    def _to_stored_vector(self, vector: Any, vector_name: str) -> types.NumpyArray:
        """A dense vector or multivector the way the collection holds it: float32, normalized
        for cosine distance."""
        vector_np = np.array(vector, dtype=np.float32)
        if self.get_vector_params(vector_name).distance == models.Distance.COSINE:
            if vector_name in self.vectors:
                norm = np.linalg.norm(vector_np)
                vector_np = vector_np / norm if norm > EPSILON else vector_np
            else:
                vector_norm = np.linalg.norm(vector_np, axis=-1)[:, np.newaxis]
                vector_np /= np.where(vector_norm != 0.0, vector_norm, EPSILON)
        return vector_np

    def _to_stored_point(self, point: models.PointStruct) -> models.PointStruct:
        """`point` with its vectors as the collection holds them, like `_persist_by_id` stores."""
        if isinstance(point.vector, dict):
            vector: models.VectorStruct = {
                vector_name: (
                    vector
                    if isinstance(vector, SparseVector)
                    else self._to_stored_vector(vector, vector_name).tolist()
                )
                for vector_name, vector in point.vector.items()
            }
        else:
            vector = self._to_stored_vector(point.vector, DEFAULT_VECTOR_NAME).tolist()
        return construct(models.PointStruct, id=point.id, vector=vector, payload=point.payload)

    def _apply_named_vectors(self, idx: int, validated: list[tuple[str, Any]]) -> None:
        """Apply already validated named vectors. Call `_validate_named_vectors` first."""
        for vector_name, vector_np in validated:
            if isinstance(vector_np, SparseVector):
                # this has to come first: the deletion flag is what tells
                # `_drop_idf_contribution` whether this point counts at all, and the stored
                # vector is the one it takes back out of the counters
                self._drop_idf_contribution(idx, vector_name)
                self.deleted_per_vector[vector_name][idx] = 0
                stored_vector = copy_sparse_vector(vector_np)
                self.sparse_vectors[vector_name][idx] = stored_vector
                self._update_idf_append(stored_vector, vector_name)
                continue

            self.deleted_per_vector[vector_name][idx] = 0
            if vector_name in self.vectors:
                self.vectors[vector_name][idx] = vector_np
            else:
                self.multivectors[vector_name][idx] = vector_np

    def update_vectors(
        self, points: Sequence[types.PointVectors], update_filter: types.Filter | None = None
    ) -> None:
        _validate_points_to_update(points)
        validate_filter(update_filter)

        # Same rule as upsert: validate every point in the request before writing any of it.
        # The point ids are looked up in the apply pass, because a request naming one the
        # collection does not hold is not rejected outright: the server writes every other
        # point in it, and only then answers 404 for the first id it could not find.
        prepared = [
            (
                normalize_point_id(point.id),
                self._validate_named_vectors(
                    {DEFAULT_VECTOR_NAME: point.vector}
                    if isinstance(point.vector, list)
                    else point.vector
                ),
            )
            for point in points
        ]

        missing: types.PointId | None = None
        for point_id, validated in prepared:
            idx = self._existing_idx(point_id)
            if idx is None:
                missing = point_id if missing is None else missing
                continue

            if update_filter is not None:
                if not check_filter(
                    update_filter,
                    self.payload[idx],
                    self.ids_inv[idx],
                    self._calculate_has_vector(idx),
                ):
                    continue
            self._persist_by_id(point_id, vectors=dict(validated))
            self._apply_named_vectors(idx, validated)

        if missing is not None:
            raise KeyError(missing)

    def delete_vectors(
        self,
        vectors: Sequence[str],
        selector: (
            models.Filter
            | list[models.ExtendedPointId]
            | models.FilterSelector
            | models.PointIdsList
        ),
    ) -> None:
        _validate_vector_names_to_delete(vectors)
        # the selection is checked before the vector names, as on the server
        ids = self._selector_to_ids(selector)

        # Check every name up front, rather than deleting the ones we recognize and then
        # failing. The server errors either way, but whether it deletes first varies.
        self._validate_vector_names(vectors)

        # Like `update_vectors`, a point the collection does not hold does not stop the rest
        # of the request: everything else is deleted, and the 404 comes afterwards.
        missing: types.PointId | None = None
        for point_id in ids:
            idx = self._existing_idx(point_id)
            if idx is None:
                missing = point_id if missing is None else missing
                continue
            self._persist_by_id(point_id, vectors=dict.fromkeys(vectors))
            for vector_name in vectors:
                if vector_name in self.sparse_vectors:
                    self._drop_idf_contribution(idx, vector_name)
                self.deleted_per_vector[vector_name][idx] = 1

        if missing is not None:
            raise KeyError(missing)

    def _delete_ids(self, ids: list[types.PointId]) -> None:
        for point_id in ids:
            if point_id in self.ids:
                # Remove the stored record before hiding the point: if this fails, the points
                # not reached yet must stay visible so that a retry can select them again.
                if self.storage is not None:
                    self.storage.delete(point_id)
                idx = self.ids[point_id]
                for vector_name in self.sparse_vectors:
                    self._drop_idf_contribution(idx, vector_name)
                self.deleted[idx] = 1

    def _filter_to_ids(self, delete_filter: types.Filter) -> list[models.ExtendedPointId]:
        mask = self._payload_and_non_deleted_mask(delete_filter)
        ids = [point_id for point_id, idx in self.ids.items() if mask[idx]]
        return ids

    def _selector_to_ids(
        self,
        selector: (
            models.Filter
            | list[models.ExtendedPointId]
            | models.FilterSelector
            | models.PointIdsList
        ),
    ) -> list[models.ExtendedPointId]:
        if isinstance(selector, models.PointIdsList):
            selector = selector.points
        if isinstance(selector, list):
            # A filter that matches nothing is fine, an empty id list is not: the server routes
            # ids to shards, and an empty list reaches none of them.
            if len(selector) == 0:
                raise ValueError("Empty update request")
            return [normalize_point_id(id_) for id_ in selector]
        elif isinstance(selector, models.Filter):
            return self._filter_to_ids(selector)
        elif isinstance(selector, models.FilterSelector):
            return self._filter_to_ids(selector.filter)
        else:
            raise ValueError(f"Unsupported selector type: {type(selector)}")

    def delete(
        self,
        selector: (
            models.Filter
            | list[models.ExtendedPointId]
            | models.FilterSelector
            | models.PointIdsList
        ),
    ) -> None:
        ids = self._selector_to_ids(selector)
        self._delete_ids(ids)

    def _persist_by_id(
        self,
        point_id: models.ExtendedPointId,
        payload: models.Payload | None = None,
        vectors: dict[str, Any] | None = None,
    ) -> None:
        """Store a point as memory holds it, with `payload` and `vectors` in place of its own.

        Writers store the new state of a point before applying it in memory. If storing fails,
        memory still matches the storage, so a retry selects the point again. Applied first,
        the point may no longer match the retry's filter, and its stored state comes back on
        reopening. A vector given as `None` is stored as deleted.
        """
        if self.storage is not None:
            idx = self.ids[point_id]
            if payload is None:
                payload = self._get_payload(idx, with_payload=True, return_copy=False)

            vector = self._get_vectors(idx, with_vectors=True)
            if vectors:
                named = vector if isinstance(vector, dict) else {DEFAULT_VECTOR_NAME: vector}
                for vector_name, value in vectors.items():
                    if value is None:
                        named.pop(vector_name, None)
                    else:
                        named[vector_name] = (
                            value.tolist() if isinstance(value, np.ndarray) else value
                        )
                vector = (
                    named[DEFAULT_VECTOR_NAME]
                    if len(named) == 1 and DEFAULT_VECTOR_NAME in named
                    else named
                )

            point = models.PointStruct(id=point_id, payload=payload, vector=vector)
            self.storage.persist(point)

    def set_payload(
        self,
        payload: models.Payload,
        selector: (
            models.Filter
            | list[models.ExtendedPointId]
            | models.FilterSelector
            | models.PointIdsList
        ),
        key: str | None = None,
    ) -> None:
        # A point the collection does not hold does not stop the rest of the request: the
        # server applies every other point in it and answers 404 afterwards, naming the first
        # id it could not find. Deleted points count as missing - writing to one would also
        # persist it, bringing it back the next time the collection is opened.
        ids = self._selector_to_ids(selector)
        base_payload = to_jsonable_python(payload)

        keys: list[JsonPathItem] | None = parse_json_path(key) if key is not None else None

        missing: types.PointId | None = None
        for point_id in ids:
            idx = self._existing_idx(point_id)
            if idx is None:
                missing = point_id if missing is None else missing
                continue
            # Deep-copy per point: a shared object graph here would let a later,
            # differently-scoped set_payload(key=...) call mutate other points'
            # payloads in place via set_value_by_key.
            jsonable_payload = deepcopy(base_payload)
            if keys is None:
                new_payload = merge_payload(dict(self.payload[idx]), jsonable_payload)
            else:
                # copied, so that memory keeps the old payload until the new one is stored
                new_payload = deepcopy(self.payload[idx])
                if new_payload is not None:
                    set_value_by_key(payload=new_payload, value=jsonable_payload, keys=keys)

            self._persist_by_id(point_id, payload=new_payload)
            self.payload[idx] = new_payload

        if missing is not None:
            raise KeyError(missing)

    def overwrite_payload(
        self,
        payload: models.Payload,
        selector: (
            models.Filter
            | list[models.ExtendedPointId]
            | models.FilterSelector
            | models.PointIdsList
        ),
    ) -> None:
        # A point the collection does not hold does not stop the rest of the request: the
        # server applies every other point in it and answers 404 afterwards, naming the first
        # id it could not find. Deleted points count as missing - writing to one would also
        # persist it, bringing it back the next time the collection is opened.
        ids = self._selector_to_ids(selector)
        missing: types.PointId | None = None
        for point_id in ids:
            idx = self._existing_idx(point_id)
            if idx is None:
                missing = point_id if missing is None else missing
                continue
            new_payload = deepcopy(to_jsonable_python(payload)) or {}
            self._persist_by_id(point_id, payload=new_payload)
            self.payload[idx] = new_payload

        if missing is not None:
            raise KeyError(missing)

    def delete_payload(
        self,
        keys: Sequence[str],
        selector: (
            models.Filter
            | list[models.ExtendedPointId]
            | models.FilterSelector
            | models.PointIdsList
        ),
    ) -> None:
        parsed_keys = [parse_json_path(key) for key in keys]
        # A point the collection does not hold does not stop the rest of the request: the
        # server applies every other point in it and answers 404 afterwards, naming the first
        # id it could not find. Deleted points count as missing - writing to one would also
        # persist it, bringing it back the next time the collection is opened.
        ids = self._selector_to_ids(selector)
        missing: types.PointId | None = None
        for point_id in ids:
            idx = self._existing_idx(point_id)
            if idx is None:
                missing = point_id if missing is None else missing
                continue
            # copied, so that memory keeps the old payload until the new one is stored
            new_payload = deepcopy(self.payload[idx])
            for parsed_key in parsed_keys:
                delete_value_by_key(new_payload, parsed_key)
            self._persist_by_id(point_id, payload=new_payload)
            self.payload[idx] = new_payload

        if missing is not None:
            raise KeyError(missing)

    def clear_payload(
        self,
        selector: (
            models.Filter
            | list[models.ExtendedPointId]
            | models.FilterSelector
            | models.PointIdsList
        ),
    ) -> None:
        # A point the collection does not hold does not stop the rest of the request: the
        # server applies every other point in it and answers 404 afterwards, naming the first
        # id it could not find. Deleted points count as missing - writing to one would also
        # persist it, bringing it back the next time the collection is opened.
        ids = self._selector_to_ids(selector)
        missing: types.PointId | None = None
        for point_id in ids:
            idx = self._existing_idx(point_id)
            if idx is None:
                missing = point_id if missing is None else missing
                continue
            self._persist_by_id(point_id, payload={})
            self.payload[idx] = {}

        if missing is not None:
            raise KeyError(missing)

    def _validate_vector_names(self, vector_names: Sequence[str]) -> None:
        for vector_name in vector_names:
            if vector_name not in self._all_vectors_keys:
                raise ValueError(f"Wrong input: Not existing vector name error: {vector_name}")

    def _validate_update_operation(self, update_op: types.UpdateOperation) -> None:
        """Run the checks the server makes while parsing a request, without touching state.

        Empty selections are left to the apply pass: the server rejects them only once it
        reaches the operation, so the operations ahead of it stay applied.

        Filters an operation carries are left to the apply pass, so a batch whose later
        operation holds an invalid filter still applies the operations ahead of it. The
        server rejects the whole request there, but it also disagrees with itself about
        which filters are invalid, so local mode does not try to match it.
        """
        if isinstance(update_op, models.UpsertOperation):
            upsert_struct = update_op.upsert
            if isinstance(upsert_struct, models.PointsBatch):
                points: Sequence[models.PointStruct] | models.Batch = upsert_struct.batch
            elif isinstance(upsert_struct, models.PointsList):
                points = upsert_struct.points
            else:
                raise ValueError(f"Unsupported upsert type: {type(update_op.upsert)}")

            for point in self._materialize_points(points):
                self._validate_point(point)

        elif isinstance(update_op, models.UpdateVectorsOperation):
            _validate_points_to_update(update_op.update_vectors.points)
            for point in update_op.update_vectors.points:
                self._validate_named_vectors(
                    {DEFAULT_VECTOR_NAME: point.vector}
                    if isinstance(point.vector, list)
                    else point.vector
                )

        elif isinstance(update_op, models.SetPayloadOperation):
            _validate_payload_selector(update_op.set_payload)
            if update_op.set_payload.key is not None:
                parse_json_path(update_op.set_payload.key)

        elif isinstance(update_op, models.OverwritePayloadOperation):
            _validate_payload_selector(update_op.overwrite_payload)

        elif isinstance(update_op, models.DeletePayloadOperation):
            _validate_payload_selector(update_op.delete_payload)
            for key in update_op.delete_payload.keys:
                parse_json_path(key)

        elif isinstance(update_op, models.DeleteVectorsOperation):
            _validate_vector_names_to_delete(update_op.delete_vectors.vector)

    def batch_update_points(
        self,
        update_operations: Sequence[types.UpdateOperation],
    ) -> None:
        for update_op in update_operations:
            self._validate_update_operation(update_op)

        for update_op in update_operations:
            if isinstance(update_op, models.UpsertOperation):
                upsert_struct = update_op.upsert
                if isinstance(upsert_struct, models.PointsBatch):
                    self.upsert(
                        upsert_struct.batch,
                        update_filter=upsert_struct.update_filter,
                        update_mode=upsert_struct.update_mode,
                    )
                elif isinstance(upsert_struct, models.PointsList):
                    self.upsert(
                        upsert_struct.points,
                        update_filter=upsert_struct.update_filter,
                        update_mode=upsert_struct.update_mode,
                    )
                else:
                    raise ValueError(f"Unsupported upsert type: {type(update_op.upsert)}")
            elif isinstance(update_op, models.DeleteOperation):
                self.delete(update_op.delete)
            elif isinstance(update_op, models.SetPayloadOperation):
                self.set_payload(
                    update_op.set_payload.payload,
                    _batch_selector(update_op.set_payload),
                    update_op.set_payload.key,
                )
            elif isinstance(update_op, models.OverwritePayloadOperation):
                self.overwrite_payload(
                    update_op.overwrite_payload.payload,
                    _batch_selector(update_op.overwrite_payload),
                )
            elif isinstance(update_op, models.DeletePayloadOperation):
                self.delete_payload(
                    update_op.delete_payload.keys, _batch_selector(update_op.delete_payload)
                )
            elif isinstance(update_op, models.ClearPayloadOperation):
                self.clear_payload(update_op.clear_payload)
            elif isinstance(update_op, models.UpdateVectorsOperation):
                update_vectors = update_op.update_vectors
                self.update_vectors(
                    update_vectors.points, update_filter=update_vectors.update_filter
                )
            elif isinstance(update_op, models.DeleteVectorsOperation):
                # the selection is checked before the vector names, as on the server
                points_selector = _batch_selector(update_op.delete_vectors)
                self.delete_vectors(update_op.delete_vectors.vector, points_selector)
            else:
                raise ValueError(f"Unsupported update operation: {type(update_op)}")

    def create_payload_index(self, field_name: str, field_schema: types.PayloadSchemaType) -> None:
        # like on the server, a new index of a field replaces its previous one
        if isinstance(field_schema, models.TextIndexParams) and field_schema.scoring:
            self.text_indexes[field_name] = deepcopy(field_schema)
        else:
            self.text_indexes.pop(field_name, None)

    def delete_payload_index(self, field_name: str) -> None:
        self.text_indexes.pop(field_name, None)

    def update_sparse_vectors_config(
        self, vector_name: str, new_config: models.SparseVectorParams
    ) -> None:
        if vector_name not in self.sparse_vectors:
            raise ValueError(f"Vector {vector_name} does not exist in the collection")

        # like the server, unset fields keep their values, `index` is merged field by field
        config = to_dict(self.config.sparse_vectors[vector_name], exclude_none=True)
        update = to_dict(new_config, exclude_none=True)
        if "index" in update:
            update["index"] = {**config.get("index", {}), **update["index"]}
        self.config.sparse_vectors[vector_name] = models.SparseVectorParams(**{**config, **update})

    def create_dense_vector_name(self, vector_name: str, config: models.DenseVectorConfig) -> None:
        params = models.VectorParams(
            size=config.size,
            distance=config.distance,
            multivector_config=config.multivector_config,
        )

        if vector_name in self.sparse_vectors:
            raise ValueError(f"Vector {vector_name} already exists as a sparse vector")

        existing = self.vectors_config.get(vector_name) or self.multivectors_config.get(
            vector_name
        )
        if existing is not None:
            # like the server, re-creating a vector with the same schema is a no-op,
            # datatype is not compared: local mode does not apply it
            if (
                existing.size != params.size
                or existing.distance != params.distance
                or existing.multivector_config != params.multivector_config
            ):
                raise ValueError(
                    f"Vector {vector_name} already exists with a different configuration"
                )
            return

        num_points = len(self.ids_inv)

        if config.multivector_config is not None:
            self.multivectors_config[vector_name] = params
            self.multivectors[vector_name] = [
                np.ones((1, config.size), dtype=np.float32) for _ in range(num_points)
            ]
        else:
            self.vectors_config[vector_name] = params
            self.vectors[vector_name] = np.zeros((num_points, config.size), dtype=np.float32)

        self.deleted_per_vector[vector_name] = np.ones(num_points, dtype=bool)
        self._all_vectors_keys.append(vector_name)

        if self.config.vectors is None:
            self.config.vectors = {}
        if isinstance(self.config.vectors, models.VectorParams):
            self.config.vectors = {DEFAULT_VECTOR_NAME: self.config.vectors}
        self.config.vectors[vector_name] = params

    def create_sparse_vector_name(
        self, vector_name: str, config: models.SparseVectorConfig
    ) -> None:
        params = models.SparseVectorParams(
            modifier=config.modifier,
        )

        if vector_name in self.vectors_config or vector_name in self.multivectors_config:
            raise ValueError(f"Vector {vector_name} already exists as a dense vector")

        if vector_name in self.sparse_vectors:
            # like the server, re-creating a vector with the same schema is a no-op,
            # datatype is not compared: local mode does not apply it
            if self.config.sparse_vectors[vector_name].modifier != params.modifier:
                raise ValueError(
                    f"Sparse vector {vector_name} already exists with a different configuration"
                )
            return

        num_points = len(self.ids_inv)

        self.sparse_vectors[vector_name] = [empty_sparse_vector() for _ in range(num_points)]
        self.deleted_per_vector[vector_name] = np.ones(num_points, dtype=bool)
        self._all_vectors_keys.append(vector_name)

        if self.config.sparse_vectors is None:
            self.config.sparse_vectors = {}
        self.config.sparse_vectors[vector_name] = params

    def delete_vector_name(self, vector_name: str) -> None:
        # like the server, deleting a vector that does not exist is a no-op
        if vector_name not in self._all_vectors_keys:
            return

        if vector_name == DEFAULT_VECTOR_NAME and isinstance(
            self.config.vectors, models.VectorParams
        ):
            raise ValueError(
                "Cannot delete the unnamed vector when it is the only dense vector in the collection"
            )

        affected_mask = ~self.deleted_per_vector.get(vector_name, np.ones(0, dtype=bool))

        # Store the points without the vector before dropping it, see `_persist_by_id`.
        if self.storage is not None:
            for idx, point_id in enumerate(self.ids_inv):
                if affected_mask[idx] and not self.deleted[idx]:
                    self._persist_by_id(point_id, vectors={vector_name: None})

        self._all_vectors_keys.remove(vector_name)
        self.deleted_per_vector.pop(vector_name, None)

        if vector_name in self.vectors:
            del self.vectors[vector_name]
            del self.vectors_config[vector_name]
            if isinstance(self.config.vectors, dict):
                self.config.vectors.pop(vector_name, None)
        elif vector_name in self.sparse_vectors:
            if vector_name in self.sparse_vectors_idf:
                del self.sparse_vectors_idf[vector_name]
            del self.sparse_vectors[vector_name]
            if self.config.sparse_vectors is not None:
                self.config.sparse_vectors.pop(vector_name, None)
        elif vector_name in self.multivectors:
            del self.multivectors[vector_name]
            del self.multivectors_config[vector_name]
            if isinstance(self.config.vectors, dict):
                self.config.vectors.pop(vector_name, None)

    def info(self) -> models.CollectionInfo:
        return models.CollectionInfo(
            status=models.CollectionStatus.GREEN,
            optimizer_status=models.OptimizersStatusOneOf.OK,
            indexed_vectors_count=0,  # LocalCollection does not do indexing
            points_count=self.count().count,
            segments_count=1,
            payload_schema={},
            config=models.CollectionConfig(
                params=models.CollectionParams(
                    vectors=deepcopy(self.config.vectors),
                    shard_number=self.config.shard_number,
                    replication_factor=self.config.replication_factor,
                    write_consistency_factor=self.config.write_consistency_factor,
                    on_disk_payload=self.config.on_disk_payload,
                    sparse_vectors=deepcopy(self.config.sparse_vectors),
                ),
                hnsw_config=models.HnswConfig(
                    m=16,
                    ef_construct=100,
                    full_scan_threshold=10000,
                ),
                wal_config=models.WalConfig(
                    wal_capacity_mb=32,
                    wal_segments_ahead=0,
                ),
                optimizer_config=models.OptimizersConfig(
                    deleted_threshold=0.2,
                    vacuum_min_vector_number=1000,
                    default_segment_number=0,
                    indexing_threshold=20000,
                    flush_interval_sec=5,
                    max_optimization_threads=1,
                ),
                quantization_config=None,
                metadata=deepcopy(self.config.metadata),
            ),
        )


def ignore_mentioned_ids_filter(
    query_filter: types.Filter | None, mentioned_ids: list[types.PointId]
) -> types.Filter:
    if len(mentioned_ids) == 0:
        return query_filter

    ignore_mentioned_ids = models.HasIdCondition(has_id=mentioned_ids)

    if query_filter is None:
        query_filter = models.Filter(must_not=[ignore_mentioned_ids])
    else:
        # as of mypy v1.11.0 mypy is complaining on deep-copied structures with None
        query_filter = deepcopy(query_filter)
        assert query_filter is not None  # educating mypy
        if query_filter.must_not is None:
            query_filter.must_not = [ignore_mentioned_ids]
        elif isinstance(query_filter.must_not, list):
            query_filter.must_not.append(ignore_mentioned_ids)
        else:
            query_filter.must_not = [query_filter.must_not, ignore_mentioned_ids]

    return query_filter


def _split_group_ids_by_type(
    group_ids: Iterable[models.GroupId],
) -> list[list[int] | list[str]]:
    """Split group ids into homogeneous lists, as `MatchAny` and `MatchExcept` require.

    Mirrors `values_to_any_variants` on the server, which puts one condition per type into
    `must`. With mixed ids the conditions are therefore ANDed, also for `MatchAny`: only points
    having both an integer and a string id match.
    """
    ints = [group_id for group_id in group_ids if isinstance(group_id, int)]
    strs = [group_id for group_id in group_ids if isinstance(group_id, str)]
    return [ids for ids in (ints, strs) if ids]


def _merge_filters(outer: types.Filter | None, inner: types.Filter | None) -> types.Filter | None:
    """Combine a propagated filter with the filter of a prefetch.

    Mirrors `Filter::merge_opts` on the server: clauses are concatenated field-wise, which
    means `should` clauses of both filters become alternatives of each other rather than
    being ANDed together.
    """
    if outer is None:
        return inner
    if inner is None:
        return outer

    def merge_clause(
        first: list[models.Condition] | models.Condition | None,
        second: list[models.Condition] | models.Condition | None,
    ) -> list[models.Condition] | None:
        if first is None:
            return second if second is None or isinstance(second, list) else [second]
        if second is None:
            return first if isinstance(first, list) else [first]
        first = first if isinstance(first, list) else [first]
        second = second if isinstance(second, list) else [second]
        return [*first, *second]

    if outer.min_should is None:
        min_should = inner.min_should
    elif inner.min_should is None:
        min_should = outer.min_should
    else:
        min_should = models.MinShould(
            conditions=[*outer.min_should.conditions, *inner.min_should.conditions],
            # the union of conditions can satisfy at least the bigger of the two counts
            min_count=max(outer.min_should.min_count, inner.min_should.min_count),
        )

    return models.Filter(
        must=merge_clause(outer.must, inner.must),
        must_not=merge_clause(outer.must_not, inner.must_not),
        should=merge_clause(outer.should, inner.should),
        min_should=min_should,
    )


def _include_ids_in_filter(
    query_filter: types.Filter | None, ids: list[types.PointId]
) -> types.Filter:
    if len(ids) == 0:
        return query_filter

    include_ids = models.HasIdCondition(has_id=ids)

    if query_filter is None:
        query_filter = models.Filter(must=[include_ids])
    else:
        # as of mypy v1.11.0 mypy is complaining on deep-copied structures with None
        query_filter = deepcopy(query_filter)
        assert query_filter is not None  # educating mypy
        if query_filter.must is None:
            query_filter.must = [include_ids]
        elif isinstance(query_filter.must, list):
            query_filter.must.append(include_ids)
        else:
            query_filter.must = [query_filter.must, include_ids]

    return query_filter


def record_to_scored_point(record: types.Record) -> types.ScoredPoint:
    return types.ScoredPoint(
        id=record.id,
        version=0,
        score=1.0,
        payload=record.payload,
        vector=record.vector,
        order_value=record.order_value,
    )


def set_prefetch_limit_iteratively(
    prefetch: types.Prefetch | list[types.Prefetch], limit: int
) -> None:
    """Set .limit on all nested Prefetch objects without recursion."""
    stack: list[types.Prefetch | list[types.Prefetch]] = [prefetch]

    while stack:
        current = stack.pop()

        if isinstance(current, list):
            # add all Prefetch items in the list to the stack
            stack.extend(current)
            continue

        # must be a Prefetch instance
        current.limit = limit

        # process its nested prefetch field
        nested = current.prefetch
        if nested is None:
            continue

        if isinstance(nested, list):
            stack.extend(nested)
        elif isinstance(nested, types.Prefetch):
            stack.append(nested)
