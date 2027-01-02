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

    Accepts JSON integers within i64 bounds and falls back to f64 with Rust's saturating
    `as i64` round-trip check, rejecting booleans, fractions, NaN/inf and non-round-tripping
    out-of-range numbers.
    """
    if type(value) is int and _I64_MIN <= value <= _I64_MAX:
        return value

    if type(value) in (int, float):
        try:
            as_float = float(value)
        except OverflowError:
            return None
        if not math.isfinite(as_float):
            return None
        as_int = max(_I64_MIN, min(_I64_MAX, math.trunc(as_float)))
        if float(as_int) == as_float:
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
            try:
                as_float = float(value)
            except OverflowError:
                return None
            return as_float if math.isfinite(as_float) else None
        return None

    if schema_type == PayloadSchemaType.DATETIME:
        return _datetime_order_value(value)

    return None
