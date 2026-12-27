"""Opt-in adapter for an optional package-local Nytro extension."""

from importlib import import_module
from types import ModuleType
from typing import Callable

import numpy as np

_WIDTH = 128
_ROWS_PER_CALL = 512
_ELEMENTS_PER_CALL = _WIDTH * _ROWS_PER_CALL
_NativeKernel = Callable[[np.ndarray, np.ndarray, np.ndarray], int]


def _load_native() -> tuple[_NativeKernel, _NativeKernel] | None:
    """Load the locally built extension without making it a package dependency."""
    try:
        module: ModuleType = import_module("._nytro_distance_native", package=__package__)
    except (ImportError, OSError):
        return None

    absdiff = getattr(module, "absdiff", None)
    sqdiff = getattr(module, "sqdiff", None)
    if not callable(absdiff) or not callable(sqdiff):
        return None
    return absdiff, sqdiff


def score(query: np.ndarray, vectors: np.ndarray, *, euclidean: bool) -> np.ndarray | None:
    """Score aligned float32 rows, using NumPy for an incomplete final block."""
    if (
        type(query) is not np.ndarray
        or type(vectors) is not np.ndarray
        or query.dtype != np.float64
        or vectors.dtype != np.float32
        or query.ndim != 1
        or vectors.ndim != 2
        or query.shape[0] != _WIDTH
        or vectors.shape[1] != _WIDTH
        or not query.flags.c_contiguous
        or not vectors.flags.c_contiguous
        or not query.flags.aligned
        or not vectors.flags.aligned
    ):
        return None

    error_modes = np.geterr()
    if (
        error_modes["over"] != "ignore"
        or error_modes["under"] != "ignore"
        or error_modes["invalid"] != "ignore"
    ):
        return None

    kernels = _load_native()
    if kernels is None:
        return None

    kernel = kernels[1] if euclidean else kernels[0]
    distances = np.empty(vectors.shape[0], dtype=np.float64)
    differences: np.ndarray = np.empty(_ELEMENTS_PER_CALL, dtype=np.float64)
    full_rows = vectors.shape[0] - vectors.shape[0] % _ROWS_PER_CALL
    for start in range(0, full_rows, _ROWS_PER_CALL):
        block = vectors[start : start + _ROWS_PER_CALL]
        result = kernel(block.reshape(-1), query, differences)
        if result != _ELEMENTS_PER_CALL:
            return None
        block_distances = distances[start : start + _ROWS_PER_CALL]
        np.sum(differences.reshape(_ROWS_PER_CALL, _WIDTH), axis=1, out=block_distances)

    if full_rows < vectors.shape[0]:
        tail = vectors[full_rows:]
        tail_differences = differences[: tail.size].reshape(tail.shape)
        np.subtract(tail, query, out=tail_differences)
        if euclidean:
            np.square(tail_differences, out=tail_differences)
        else:
            np.abs(tail_differences, out=tail_differences)
        np.sum(tail_differences, axis=1, out=distances[full_rows:])

    if euclidean:
        np.sqrt(distances, out=distances)
    return distances
