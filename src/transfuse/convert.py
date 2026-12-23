"""Conversions between standard library types and the integers that represent them in Blood.

An extension that needs these contains this source, and runs it on first use. Blood refers to them
by the numbers in crossing.py's `PARTS`. A function in `GET` returns the integers, or a description
of the expected type if it can't convert a value.
"""

import datetime as dt
import operator

_DAY_ZERO = dt.date(1970, 1, 1).toordinal()
_EPOCH = dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
_HALF = 1 << 64


def _put_time(ns):
    seconds, ns = divmod(ns, 1_000_000_000)
    return dt.time(seconds // 3600, seconds // 60 % 60, seconds % 60, ns // 1000)


def _put_datetime(days, ns):
    return dt.datetime.combine(dt.date.fromordinal(days + _DAY_ZERO), _put_time(ns))


def _put_uuid(high, low):
    import uuid

    return uuid.UUID(int=high % _HALF * _HALF + low % _HALF)


def _put_ipv4(bits):
    import ipaddress

    return ipaddress.IPv4Address(bits)


def _put_ipv6(high, low):
    import ipaddress

    return ipaddress.IPv6Address(high % _HALF * _HALF + low % _HALF)


def _put_slice(start, stop, step, given):
    return slice(*(x if given >> i & 1 else None for i, x in enumerate((start, stop, step))))


PUT = (
    lambda days: dt.date.fromordinal(days + _DAY_ZERO),
    _put_time,
    _put_datetime,
    lambda ns: _EPOCH + dt.timedelta(microseconds=ns // 1000),
    lambda ns: dt.timedelta(microseconds=ns // 1000),
    _put_uuid,
    _put_ipv4,
    _put_ipv6,
    _put_slice,
)


def _get_date(value):
    if not isinstance(value, dt.date) or isinstance(value, dt.datetime):
        return "a date"
    return (value.toordinal() - _DAY_ZERO,)


def _get_time(value):
    if not isinstance(value, dt.time) or value.tzinfo is not None:
        return "a time without a time zone"
    seconds = (value.hour * 60 + value.minute) * 60 + value.second
    return ((seconds * 1_000_000 + value.microsecond) * 1000,)


def _get_datetime(value):
    if not isinstance(value, dt.datetime) or value.tzinfo is not None:
        return "a datetime without a time zone"
    return (*_get_date(value.date()), *_get_time(value.time()))


def _get_timestamp(value):
    if not isinstance(value, dt.datetime) or value.tzinfo is None:
        return "a datetime with a time zone"
    return _get_duration(value - _EPOCH)


def _get_duration(value):
    if not isinstance(value, dt.timedelta):
        return "a timedelta"
    return (((value.days * 86_400 + value.seconds) * 1_000_000 + value.microseconds) * 1000,)


def _get_uuid(value):
    import uuid

    return divmod(value.int, _HALF) if isinstance(value, uuid.UUID) else "a UUID"


def _get_ipv4(value):
    import ipaddress

    return (int(value),) if isinstance(value, ipaddress.IPv4Address) else "an IPv4Address"


def _get_ipv6(value):
    import ipaddress

    ok = isinstance(value, ipaddress.IPv6Address)
    return divmod(int(value), _HALF) if ok else "an IPv6Address"


def _get_slice(value):
    if not isinstance(value, slice):
        return "a slice"
    if value.step == 0:
        raise ValueError("slice step cannot be zero")
    parts = [value.start, value.stop, value.step]
    given = sum((x is not None) << i for i, x in enumerate(parts))
    last = _HALF // 2 - 1
    return *(0 if x is None else max(-last, min(operator.index(x), last)) for x in parts), given


GET = (
    _get_date,
    _get_time,
    _get_datetime,
    _get_timestamp,
    _get_duration,
    _get_uuid,
    _get_ipv4,
    _get_ipv6,
    _get_slice,
)
