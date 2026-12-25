"""Non-Sequence iterables for Batch ids/payloads are converted to lists before validation.

``Batch.ids`` and ``Batch.payloads`` are ``Sequence`` so homogeneous lists
type-check (see https://github.com/qdrant/qdrant-client/issues/784), but
pydantic does not accept generators or ``map`` objects for a ``Sequence``
field, which the previous ``List`` fields consumed. Converting other
iterables to a list first preserves that runtime behaviour.
"""

from collections.abc import Iterable
from typing import Any

from pydantic import BaseModel

from qdrant_client._pydantic_compat import PYDANTIC_V2


def _iterable_to_list(value: Any) -> Any:
    # Normalize to a plain list, as the old List fields did: a bounded deque
    # kept as-is would evict its first item on append and silently shift ids
    if value is None or isinstance(value, (str, bytes, dict, list)):
        return value
    if isinstance(value, Iterable):
        return list(value)
    return value


if PYDANTIC_V2:
    from pydantic import BeforeValidator

    IterableToList: Any = BeforeValidator(_iterable_to_list)

    class BatchIterableMixin(BaseModel):
        """No-op on pydantic 2, where ``IterableToList`` does the conversion."""

else:
    from pydantic import validator

    IterableToList = None  # pydantic 1 ignores Annotated metadata

    class BatchIterableMixin(BaseModel):  # type: ignore[no-redef]
        """Convert non-Sequence iterables for ``Batch.ids``/``payloads`` on pydantic 1.

        Without this, a set passed for ``ids`` stays a set (the old ``List``
        field converted it), and generators or ``map`` objects are rejected
        for the ``Sequence`` fields.
        """

        @validator("ids", "payloads", pre=True, allow_reuse=True, check_fields=False)
        def _convert_iterables(cls, value: Any) -> Any:
            return _iterable_to_list(value)
