"""Exact numbers, compared with Python's own. The Blood side is in packages/exactly.blood."""

import random
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from fractions import Fraction

import exactly
import pytest

numbers = random.Random(7)
FRACTIONS = [
    Fraction(numbers.randint(-(10**size), 10**size), numbers.randint(1, 10**size))
    for size in (1, 3, 40)
    for _ in range(20)
]
DECIMALS = [
    Decimal(numbers.randint(-(10**size), 10**size)).scaleb(numbers.randint(-size, 5))
    for size in (1, 3, 40)
    for _ in range(20)
]


def test_fractions():
    for a, b in zip(FRACTIONS, reversed(FRACTIONS), strict=True):
        b = b or Fraction(1, 3)
        assert exactly.ratios(a, b) == [a + b, a - b, a * b, a / b, -a, abs(a)]
        assert exactly.floor(a) == a // 1
    assert exactly.largest(FRACTIONS) == max(FRACTIONS)
    assert exactly.largest([]) is None


def test_decimals():
    with localcontext(prec=200):
        for a, b in zip(DECIMALS, reversed(DECIMALS), strict=True):
            assert exactly.decimals(a, b) == [a + b, a - b, a * b, -a, abs(a)]
            assert exactly.compare(a, b) == a.compare(b)
            for places in (-2, 0, 3, 50):
                unit = Decimal(1).scaleb(-places)
                assert exactly.rounded(a, places) == a.quantize(unit, ROUND_HALF_EVEN)
                if b:
                    exact = Fraction(a) / Fraction(b) * Fraction(10) ** places
                    assert exactly.quotient(a, b, places) == round(exact) * unit


@pytest.mark.parametrize("text", ["1.50", "0.00", "-0.000001", "1E+5", "1.23E-9", "-12E+3", "7"])
def test_decimals_look_the_same(text):
    assert str(exactly.rounded(Decimal(text), -Decimal(text).as_tuple().exponent)) == str(
        Decimal(text)
    )


def test_equal_decimals_are_one_key():
    sales = [("tea", Decimal("1.5")), ("tea", Decimal("2.25")), ("milk", Decimal("0.99"))]
    assert exactly.totals(sales) == {"tea": Decimal("3.75"), "milk": Decimal("0.99")}


def test_a_type_with_its_own_text():
    assert exactly.half(Fraction(3, 4)) == Fraction(3, 8)
    with pytest.raises(ValueError, match=r"half\(\) argument 'x': Blood can't read the Fraction"):
        exactly.half(Fraction(1, 3))
    with pytest.raises(TypeError, match="expected Fraction, got float"):
        exactly.half(0.5)
    with pytest.raises(ValueError, match="can't read the Decimal"):
        exactly.rounded(Decimal("NaN"), 2)


@pytest.mark.parametrize(
    ("value", "name"), [(3, "int"), (Decimal("0.5"), "decimal"), (Fraction(1, 3), "fraction")]
)
def test_a_choice_of_numbers(value, name):
    assert exactly.which(value) == (name, value)
