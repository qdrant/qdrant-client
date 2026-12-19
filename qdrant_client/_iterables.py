"""Non-Sequence iterables for Batch ids/payloads are converted to lists before validation.

``Batch.ids`` and ``Batch.payloads`` are ``Sequence`` so homogeneous lists
type-check (see https://github.com/qdrant/qdrant-client/issues/784), but
pydantic does not accept generators or ``map`` objects for a ``Sequence``
field, which the previous ``List`` fields consumed. Converting other
iterables to a list first preserves that runtime behaviour.
"""

from collections.abc import Iterable, Sequence
from typing import Any

from qdrant_client._pydantic_compat import PYDANTIC_V2


def _iterable_to_list(value: Any) -> Any:
    if value is None or isinstance(value, (str, bytes, dict, Sequence)):
        return value
    if isinstance(value, Iterable):
        return list(value)
    return value


if PYDANTIC_V2:
    from pydantic import BeforeValidator

    IterableToList: Any = BeforeValidator(_iterable_to_list)
else:
    IterableToList = (
        None  # pydantic 1 ignores it, it consumes iterables for List fields anyway
    )
