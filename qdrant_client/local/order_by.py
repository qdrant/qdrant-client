import math
from datetime import date, datetime, timezone
from typing import Any

from qdrant_client.http.models import OrderValue, PayloadSchemaType
from qdrant_client.local.datetime_utils import parse

MICROS_PER_SECOND = 1_000_000
MICROS_PER_DAY = 24 * 60 * 60 * MICROS_PER_SECOND

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_I64_MIN = -(1 << 63)
_I64_MAX = (1 << 63) - 1


def value_to_integer(value: Any) -> int | None:
    """Match qdrant core's `value_to_integer` for integer payload indexes.

    Accepts JSON integers within i64 bounds and exact integer-valued floats that round-trip
    through i64 (e.g. `2.0` -> `2`), while rejecting booleans, fractions, NaN/inf and
    out-of-range numbers.
    """
    if type(value) is int:
        return value if _I64_MIN <= value <= _I64_MAX else None

    if type(value) is float:
        if not math.isfinite(value) or not value.is_integer():
            return None
        as_int = int(value)
        if _I64_MIN <= as_int <= _I64_MAX and float(as_int) == value:
            return as_int

    return None


def datetime_to_microseconds(dt: datetime) -> int:
    # `utcoffset() is None`, not `tzinfo is None`: a tzinfo can be attached and still report
    # no offset, and the subtraction below rejects a naive datetime.
    if dt.utcoffset() is None:
        # A naive datetime means UTC, same as `datetime_utils.parse` and qdrant core. Reading
        # it as local time, which `timestamp()` and `astimezone()` both do, would make order
        # values depend on where the client runs.
        dt = dt.replace(tzinfo=timezone.utc)

    # Exact, unlike `int(dt.timestamp() * MICROS_PER_SECOND)`, which truncates a float that
    # has already lost precision - by up to ~32us near year 9999.
    delta = dt - _EPOCH
    return delta.days * MICROS_PER_DAY + delta.seconds * MICROS_PER_SECOND + delta.microseconds


def _datetime_order_value(value: Any) -> int | None:
    if isinstance(value, datetime):
        return datetime_to_microseconds(value)

    if isinstance(value, date):
        # Must stay below the datetime branch: datetime is a subclass of date. Midnight is
        # naive, so `datetime_to_microseconds` reads it as UTC, like core reads "%Y-%m-%d".
        return datetime_to_microseconds(datetime.combine(value, datetime.min.time()))

    if isinstance(value, str):
        dt = parse(value)
        if dt is not None:
            return datetime_to_microseconds(dt)

    return None


def to_order_value(
    value: str | date | datetime | OrderValue | None,
    schema_type: PayloadSchemaType | None = None,
) -> OrderValue | None:
    if value is None or isinstance(value, bool):
        return None

    if schema_type is None:
        if isinstance(value, (int, float)):
            return value
        return _datetime_order_value(value)

    if schema_type == PayloadSchemaType.INTEGER:
        return value_to_integer(value)

    if schema_type == PayloadSchemaType.FLOAT:
        if isinstance(value, (int, float)):
            return float(value)
        return None

    if schema_type == PayloadSchemaType.DATETIME:
        return _datetime_order_value(value)

    return None
