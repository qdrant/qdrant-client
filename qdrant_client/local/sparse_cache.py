"""Compact, collection-local postings for repeated sparse dot-product queries."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import chain

import numpy as np
import numpy.typing as npt

from qdrant_client.http.models import SparseVector


@dataclass(frozen=True)
class SparsePostingCache:
    """Term-major postings; rows use internal collection slots."""

    terms: np.ndarray
    offsets: np.ndarray
    rows: np.ndarray
    values: np.ndarray
    row_count: int
    nbytes: int

    @classmethod
    def build(cls, vectors: list[SparseVector], max_bytes: int) -> SparsePostingCache | None:
        if len(vectors) > np.iinfo(np.int32).max:
            return None

        posting_count = sum(len(vector.indices) for vector in vectors)
        # Rows and values require 12 bytes per posting. A nonempty snapshot
        # needs at least one term and two offsets; empty snapshots need one offset.
        minimum_bytes = posting_count * 12 + (20 if posting_count else 8)
        if minimum_bytes > max_bytes or posting_count > np.iinfo(np.intp).max:
            return None
        if posting_count == 0:
            terms: npt.NDArray[np.uint32] = np.empty(0, dtype=np.uint32)
            offsets: npt.NDArray[np.int64] = np.zeros(1, dtype=np.int64)
            rows: npt.NDArray[np.int32] = np.empty(0, dtype=np.int32)
            values: npt.NDArray[np.float64] = np.empty(0, dtype=np.float64)
            nbytes = int(terms.nbytes + offsets.nbytes + rows.nbytes + values.nbytes)
            return cls(terms, offsets, rows, values, len(vectors), nbytes)

        keys: npt.NDArray[np.uint32] = np.fromiter(
            chain.from_iterable(vector.indices for vector in vectors),
            dtype=np.uint32,
            count=posting_count,
        )
        values = np.fromiter(
            chain.from_iterable(vector.values for vector in vectors),
            dtype=np.float64,
            count=posting_count,
        )
        if not np.isfinite(values).all():
            return None
        rows = np.repeat(
            np.arange(len(vectors), dtype=np.int32), [len(v.indices) for v in vectors]
        )
        order = np.argsort(keys, kind="stable")
        keys = keys[order]
        rows = rows[order]
        values = values[order]
        starts: npt.NDArray[np.intp] = np.flatnonzero(keys[1:] != keys[:-1]) + 1
        ordered_terms = keys[np.r_[0, starts]] if posting_count else np.empty(0, dtype=np.uint32)
        offsets = np.r_[0, starts, posting_count].astype(np.int64, copy=False)
        rows = np.ascontiguousarray(rows)
        values = np.ascontiguousarray(values)
        nbytes = int(ordered_terms.nbytes + offsets.nbytes + rows.nbytes + values.nbytes)
        if nbytes > max_bytes:
            return None
        return cls(ordered_terms, offsets, rows, values, len(vectors), nbytes)

    def score(
        self, query: SparseVector, dirty_rows: list[int] | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return float32 scores and an overlap mask, preserving query accumulation order."""
        scores: npt.NDArray[np.float64] = np.zeros(self.row_count, dtype=np.float64)
        hits: npt.NDArray[np.bool_] = np.zeros(self.row_count, dtype=bool)
        for term, query_value in zip(query.indices, query.values):
            term_pos = int(np.searchsorted(self.terms, np.uint32(term)))
            if term_pos == len(self.terms) or self.terms[term_pos] != term:
                continue
            start, end = self.offsets[term_pos : term_pos + 2]
            rows = self.rows[start:end]
            with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                scores[rows] += query_value * self.values[start:end]
            hits[rows] = True
        if dirty_rows:
            scores[dirty_rows] = 0.0
        scores = scores.astype(np.float32)
        scores[~hits] = np.float32("-inf")
        return scores, hits
