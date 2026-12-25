import numpy as np

from qdrant_client._pydantic_compat import construct
from qdrant_client.http.models import SparseVector


def empty_sparse_vector() -> SparseVector:
    return SparseVector(
        indices=[],
        values=[],
    )


def copy_sparse_vector(vector: SparseVector) -> SparseVector:
    """Return a sparse vector sharing no lists with `vector`.

    Two flat lists, so `deepcopy` is an order of magnitude slower for the same result, and
    this runs per sparse vector per point on every read.
    """
    return construct(SparseVector, indices=list(vector.indices), values=list(vector.values))


def validate_sparse_vector(vector: SparseVector, allow_infinite: bool = True) -> None:
    # these validate user input, so they must not be `assert`s: python -O strips those,
    # which would let a malformed vector into the collection
    if len(vector.indices) != len(vector.values):
        raise ValueError("Indices and values must have the same length")
    if np.isnan(vector.values).any():
        raise ValueError("Values must not contain NaN")
    # the server refuses infinite values in stored vectors but accepts them in queries.
    # It stores values as float32, so values beyond that range are infinite too
    if not allow_infinite and np.isinf(np.asarray(vector.values, dtype=np.float32)).any():
        raise ValueError("Values must not contain infinite values")
    if len(vector.indices) != len(set(vector.indices)):
        raise ValueError("Indices must be unique")
    # the server stores indices as u32
    if vector.indices and (min(vector.indices) < 0 or max(vector.indices) > 2**32 - 1):
        raise ValueError("Indices must be between 0 and 4294967295")


def is_sorted(vector: SparseVector) -> bool:
    for i in range(1, len(vector.indices)):
        if vector.indices[i] < vector.indices[i - 1]:
            return False
    return True


def sort_sparse_vector(vector: SparseVector) -> SparseVector:
    if is_sorted(vector):
        return vector

    sorted_indices = np.argsort(vector.indices)
    return SparseVector(
        indices=[vector.indices[i] for i in sorted_indices],
        values=[vector.values[i] for i in sorted_indices],
    )
