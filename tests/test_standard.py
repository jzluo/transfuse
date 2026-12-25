"""Types that both standard libraries have. The Blood side is in packages/standard.blood."""

import datetime as dt
import ipaddress
import math
import uuid
from zoneinfo import ZoneInfo

import numpy as np
import pytest
import standard

NOON = dt.datetime(2024, 2, 29, 12, 30, 15, 250_000, tzinfo=dt.UTC)


def test_dates_and_times():
    assert standard.next_day(dt.date(2024, 2, 28)) == dt.date(2024, 2, 29)
    assert standard.next_day(dt.date(1, 1, 1)) == dt.date(1, 1, 2)
    assert standard.hours(dt.time(23, 59, 59, 999_999)) == (23, dt.time(23, 59, 59, 999_999))
    naive = NOON.replace(tzinfo=None)
    assert standard.split(naive) == (naive.date(), naive.time())
    for moment in (dt.datetime.min, dt.datetime.max, dt.datetime(1969, 12, 31, 23)):
        assert standard.same(moment) == moment
    assert standard.days_apart([dt.date(2024, 1, 1), dt.date(2025, 1, 1)]) == [366]


def test_moments_keep_their_place_in_time():
    later = standard.later(NOON.astimezone(ZoneInfo("Asia/Tokyo")), dt.timedelta(hours=-1))
    assert later == NOON - dt.timedelta(hours=1) and later.tzinfo is dt.UTC
    old = dt.datetime(1900, 1, 1, 0, 0, 0, 1, tzinfo=dt.UTC)
    assert standard.elapsed(old, NOON) == NOON - old


@pytest.mark.parametrize(
    ("call", "error", "message"),
    [
        (lambda: standard.next_day(NOON), TypeError, "'d': expected a date, got datetime"),
        (lambda: standard.same(NOON), TypeError, "expected a datetime without a time zone"),
        (lambda: standard.later(dt.datetime(2024, 1, 1), dt.timedelta()), TypeError, "with a time"),
        (lambda: standard.elapsed(NOON.replace(year=2400), NOON), OverflowError, "out of range"),
        (lambda: standard.next_day(dt.date.max), ValueError, "10000|ordinal"),
        (lambda: standard.version("a"), TypeError, "expected a UUID, got str"),
        (lambda: standard.ip_text("::1"), TypeError, r"expected IPv4Address \| IPv6Address"),
        (lambda: standard.negated(1.5), TypeError, "expected an int, got float"),
        (lambda: standard.weekday(5), TypeError, "expected a datetime64, got int"),
        (lambda: standard.gaps([1, 2]), TypeError, "expected a datetime64, got int"),
        (lambda: standard.gaps(np.arange(3)), TypeError, r"of datetime64\[ns\], got an array of"),
        (lambda: standard.shift(np.zeros(1, "M8[s]"), 1), TypeError, r"got an array of datetime64"),
        (lambda: standard.gaps(np.array(["9999-01-01"], "M8[D]")), OverflowError, "out of range"),
        (lambda: standard.weekday(np.datetime64("9999-01-01")), OverflowError, "out of range"),
        # NumPy turns this into NaT when converting to ns.
        (lambda: standard.weekday(np.datetime64(2**54, "s")), OverflowError, "out of range"),
        (lambda: standard.gaps([dt.date(9999, 1, 1)]), OverflowError, "9999-01-01 is out of range"),
        (
            lambda: standard.shift(np.zeros(1, "M8[ns]"), np.timedelta64(1500, "ps")),
            OverflowError,
            r"out of range for timedelta64\[ns\]",
        ),
        (
            lambda: standard.shift(np.zeros(1, "M8[ns]"), np.timedelta64(2**54, "s")),
            OverflowError,
            r"out of range for timedelta64\[ns\]",
        ),
    ],
)
def test_what_does_not_fit(call, error, message):
    with pytest.raises(error, match=message):
        call()


def test_uuids_and_addresses():
    u = uuid.uuid4()
    assert standard.version(u) == (4, u)
    assert standard.version(uuid.UUID(int=2**128 - 1))[1].int == 2**128 - 1
    assert standard.next_ip(ipaddress.ip_address("10.0.0.255")) == ipaddress.ip_address("10.0.1.0")
    for text in ("127.0.0.1", "2001:db8::ff"):
        assert standard.ip_text(ipaddress.ip_address(text)) == (text, ipaddress.ip_address(text))


def test_integers_of_any_size():
    assert standard.factorial(200) == math.factorial(200)
    for n in (0, 1, -1, 2**63 - 1, -(2**63), 2**63, 2**64, -(2**64), 10**400, True):
        assert standard.negated(n) == -n


def test_choices_among_standard_types():
    assert standard.kind_of(dt.date(2024, 1, 1)) == ("day", dt.date(2024, 1, 1))
    assert standard.kind_of(NOON) == ("moment", NOON)
    assert standard.kind_of(2**80) == ("number", 2**80)
    assert standard.When == dt.date | dt.datetime | int


def test_half_floats():
    assert standard.halved(3.0) == 1.5
    xs = np.linspace(0, 1, 5, dtype=np.float16)
    assert standard.half_total(xs) == 2.5
    assert standard.halves(3).dtype == np.float16 and standard.halves(3).tolist() == [0.5] * 3
    assert standard.halved(xs).tolist() == (xs / 2).tolist()


def test_arrays_of_times():
    days = np.array(["2024-01-01", "2024-01-06", "NaT", "1969-12-31"], "M8[D]")
    assert standard.weekday(days).tolist() == [0, 5, -1, 2]
    assert standard.weekday(np.datetime64("2024-01-02")) == 1
    exact = days[:2].astype("M8[ns]")
    gaps = standard.gaps(exact)
    assert gaps.dtype == "m8[ns]" and gaps[0] == np.timedelta64(5, "D")
    assert standard.gaps(list(days[:2])) == gaps
    standard.shift(exact, np.timedelta64(1, "D"))
    assert exact[0] == np.datetime64("2024-01-02")
    assert standard.first(exact) == exact[0] and standard.first([]) is None
    for unit in "D", "s", "ns", "ps":
        assert standard.weekday(np.datetime64("NaT", unit)) == -1
    assert standard.first([dt.datetime(2024, 1, 1)]) == np.datetime64("2024-01-01")
