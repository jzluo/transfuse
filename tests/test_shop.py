"""Python objects that provide Blood services. The Blood side is in packages/shop.blood."""

import errno
import json
import logging
import re

import pytest
import shop

from transfuse.build import Source, build

ITEMS = [shop.Item("tea", 2), shop.Item("milk", 1)]


class Prices:
    def __init__(self, **prices):
        self.prices = prices
        self.seen = []

    def of(self, name):
        price = self.prices[name]
        if isinstance(price, Exception):
            raise price
        return price

    def sold(self, items, total):
        self.seen.append((items, total))
        return "you" if total < 10 else None


class Till:
    def __init__(self, *answers):
        self.answers = list(answers)

    def charge(self, amount):
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def test_a_python_object_does_what_a_service_does():
    prices = Prices(tea=1.5, milk=2)
    assert shop.total(ITEMS, prices=prices) == 5
    assert shop.receipt(ITEMS, prices=prices) == "you pays 5.0 EUR"
    assert shop.receipt(ITEMS * 3, "USD", prices=prices) == "nobody pays 15.0 USD"
    assert prices.seen == [(ITEMS, 5.0), (ITEMS * 3, 15.0)]
    assert isinstance(prices, shop.Prices) and not isinstance(5, shop.Prices)
    register = shop.Register()
    register.sell("tea", prices=prices)
    assert register.sell("tea", prices=prices) == 3


def test_an_exception_becomes_the_error_that_it_stands_for():
    until_monday = shop.SoldOut(name="tea", until="Monday")
    assert str(until_monday) == "name='tea', until='Monday'"
    assert shop.total(ITEMS, prices=Prices(tea=until_monday, milk=2)) == 2
    assert (
        shop.total(ITEMS, prices=Prices(tea=shop.SoldOut(name="tea", until=None), milk=2)) == 2002
    )
    with pytest.raises(LookupError):
        shop.total(ITEMS, prices=Prices(tea=1))
    full = shop.Refusal("the till is full", variant="TooMany", limit=9)
    assert shop.charge(1, till=Till(full, 5)) == "at most 9, 5"
    assert shop.charge(1, till=Till(shop.Refusal(variant="Closed"), full)) == "closed, -2"
    gone = FileNotFoundError(errno.ENOENT, "gone", "a/b")
    assert shop.charge(1, till=Till(gone, 1)) == "a/b: No such file or directory, 1"
    refused = PermissionError(errno.EPERM, "refused", "a/b")
    assert shop.charge(1, till=Till(refused, 1)) == "a/b: Operation not permitted, 1"
    with pytest.raises(shop.Refusal) as caught:
        shop.Register().sell("tea", prices=Prices(tea=1), till=Till(full))
    assert (caught.value.variant, caught.value.limit) == ("TooMany", 9)


def test_any_other_exception_goes_through():
    with pytest.raises(ZeroDivisionError):
        shop.total(ITEMS, prices=Prices(tea=ZeroDivisionError()))
    with pytest.raises(AttributeError, match="until"):
        shop.total(ITEMS, prices=Prices(tea=shop.SoldOut(name="tea")))
    with pytest.raises(
        TypeError, match=r"total\(\) callback 'prices.of' returned: expected a float"
    ):
        shop.total(ITEMS, prices=Prices(tea="1"))


def test_a_service_with_a_default_can_be_left_out():
    assert shop.charge(1) == shop.charge(1, till=None) == "-1, -1"


def test_a_default_can_need_other_services():
    assert re.fullmatch(r"\d+: rain", shop.note("rain"))

    class Watch:
        def day(self):
            return 5

    class Diary:
        def entry(self, text):
            return text.upper()

    assert shop.dated("sun", watch=Watch()) == "5: sun (5)"
    assert shop.dated("sun", watch=Watch(), diary=Diary()) == "SUN (5)"


def test_threads_can_share_a_stand_in():
    class Scale:
        def weigh(self, name):
            return len(name) * 2

    class Broken:
        def weigh(self, name):
            raise LookupError("no scale")

    names = ["x" * (i % 9) for i in range(3000)]
    assert shop.weigh_all(names) == [len(name) for name in names]
    assert shop.weigh_all(names, scale=Scale()) == [len(name) * 2 for name in names]
    with pytest.raises(LookupError, match="no scale"):
        shop.weigh_all(names, scale=Broken())


def test_a_default_can_be_a_part_of_blood():
    assert shop.processors() >= 1
    effects = {f["name"]: f.get("effects") for f in json.loads(shop.__blood__)["functions"]}
    assert effects["processors"] == ["ffi"] and effects["dated"] == ["clock"]


def test_defaults_that_need_each_other_are_left_out(folder):
    (folder / "round.blood").write_text("""namespace round
pub service A default A.Of { fn a() -> i64 }
pub service B default B.Of { fn b() -> i64 }
pub layer A.Of: A needs { B } { fn a() -> i64 { B.b() } }
pub layer B.Of: B needs { A } { fn b() -> i64 { A.a() } }
pub fn first() -> i64 needs { A } { A.a() }
pub fn other() -> i64 { 1 }
""")
    skipped = build(Source.read(folder / "round.blood")).skipped
    [(name, why)] = skipped.items()
    assert name == "first" and "the default layer of `round.A` needs `round.A` itself" in why


def test_stand_ins_are_checked():
    with pytest.raises(TypeError, match="missing required argument 'prices'"):
        shop.total(ITEMS)
    with pytest.raises(TypeError, match=r"takes 1 positional argument but 2 were given"):
        shop.total(ITEMS, Prices())
    with pytest.raises(TypeError, match="'prices': expected an object with a method `of`, got int"):
        shop.total(ITEMS, prices=5)


def test_the_log_goes_to_logging(caplog):
    with caplog.at_level(logging.DEBUG):
        assert shop.chatty(2) == 1
    assert [(r.name, r.levelname, r.getMessage()) for r in caplog.records] == [
        ("shop", "INFO", 'starting n=2 who="you"'),
        ("shop.detail", "DEBUG", "step 0"),
        ("shop.detail", "DEBUG", "step 1"),
        ("shop", "ERROR", "done 100%"),
    ]
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        shop.chatty(5)
    assert len(caplog.records) == 1
