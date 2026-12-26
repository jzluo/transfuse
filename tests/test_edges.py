"""Calls that fail, or nearly do. The Blood side is in packages/edges.blood."""

import errno
import logging
import threading
import time

import edges
import numpy as np
import pytest


def test_every_element_of_a_broadcast_array_arrives():
    assert edges.total(np.broadcast_to(5.0, 10)) == 50.0
    assert edges.total(np.arange(6.0)[::-2]) == 9.0


@pytest.mark.parametrize("layout", [(4,), (3, 2), (2, -1), (1 << 62, 1 << 62)])
def test_a_view_cannot_reach_past_its_memory(layout):
    assert edges.first(np.arange(3.0), 2, 2).tolist() == [0.0, 2.0]
    with pytest.raises(IndexError, match="a view extending past its buffer"):
        edges.first(np.arange(3.0), *layout)


def test_copies_respect_the_arrays_of_other_calls():
    xs = np.zeros(6)
    for change in (lambda: edges.fill(xs, 1.0), lambda: edges.fill(xs[::-2], 1.0)):
        with pytest.raises(RuntimeError, match="another call is reading this array"):
            edges.while_reading(xs, change)
    assert edges.while_reading(xs, lambda: edges.total(xs[::2])) == 0.0
    whole = np.zeros(6, ">f8")
    for read in (lambda: edges.total(xs[::2]), lambda: edges.total(xs.view(">f8"))):
        with pytest.raises(RuntimeError, match="another call is changing this array"):
            edges.while_filling(xs, 2.0, read)
    edges.while_filling(xs, 3.0, lambda: edges.total(whole))
    edges.fill(xs, 4.0)
    assert xs.tolist() == [4.0] * 6


def test_bools_that_are_neither_0_nor_1():
    odd = np.frombuffer(b"\x02\x00\x01\xff", bool)
    assert edges.count_true(odd) == edges.count_true(odd[::-1]) == 3
    assert edges.true_ones(odd) == [True] * 3
    with pytest.raises(ValueError, match="bools that are neither 0 nor 1"):
        edges.flip(odd.copy())


def test_an_id_does_not_outlive_its_object():
    class Thing:
        pass

    held = Thing()
    assert edges.Loose(held) is not None
    loose = edges.Loose(Thing())
    with pytest.raises(RuntimeError, match="doesn't hold an object"):
        loose.get()


def test_deep_values():
    assert edges.length(edges.chain(900)) == 900
    with pytest.raises(RecursionError, match=r"chain\(\) returned a value that nests too deeply"):
        edges.chain(100_000)


def test_a_generic_type_can_contain_itself():
    tree = edges.Tree(1, [edges.Tree(2, []), edges.Tree(3, [edges.Tree(4, [])])])
    assert edges.grown(tree) == edges.Tree(
        2, [edges.Tree(4, []), edges.Tree(6, [edges.Tree(8, [])])]
    )


def test_a_change_needs_somewhere_to_go():
    with pytest.raises(TypeError, match="'xs': expected a list, got tuple"):
        edges.append((1, 2), 3)


KNOWN = "ENOENT EACCES EPERM EEXIST ENOTDIR EISDIR EINVAL ENOTEMPTY ETIMEDOUT EPIPE EAGAIN EIO"


@pytest.mark.parametrize(
    "code", [-(2**31), -1, 12345, *(getattr(errno, name) for name in KNOWN.split())]
)
def test_error_numbers_of_the_system(code):
    with pytest.raises(OSError) as raised:
        edges.fail_with(code)
    assert raised.value.errno == code


def test_a_broken_contract_consumes_nothing():
    ticket = edges.Ticket(9)
    with pytest.raises(ValueError, match="requires t.number < below"):
        edges.redeem(ticket, 5)
    with pytest.raises(ValueError, match="requires xs.len"):
        ticket.add([])
    ticket.add([2, 3])
    assert ticket.number() == 14 and edges.redeem(ticket, 15) == 14
    with pytest.raises(RuntimeError, match="consumed"):
        ticket.number()


def test_requires_and_defaults_can_use_private_names():
    ticket = edges.Ticket(3)
    ticket.raise_to()
    with pytest.raises(ValueError, match=r"requires t.is_below\(n\)"):
        ticket.raise_to(4)
    assert ticket.number() == 5


def test_threads_that_would_wait_for_each_other(monkeypatch):
    # Slow enough that the calling thread can't do every piece before the other threads start.
    log = logging.getLogger("edges")
    monkeypatch.setattr(log, "isEnabledFor", lambda level: time.sleep(0.01))
    call = threading.Thread(target=lambda: seen.append(run()), daemon=True)
    seen = []

    def run():
        with pytest.raises(RuntimeError, match=r"put the parallel part in python\.release"):
            edges.log_in_parallel([1], 64)
        return True

    call.start()
    call.join(30)
    assert seen == [True]


def test_unusual_names():
    kinds = [edges.Kind.mro_]
    for _ in range(3):
        kinds.append(edges.next_kind(kinds[-1]))
    assert [k.name for k in kinds] == ["mro_", "_x__", "match", "None_"]
    assert edges.swap_shape(edges.Shape.int(x=2)) == edges.Shape.type(y=2)
    with pytest.raises(edges.E, match="no") as raised:
        edges.fail_e()
    assert raised.value.args_ == 3
    assert edges.size() == 5 and edges.size(edges.Box(3)) == 6


def test_a_half_precision_variant_takes_a_float():
    assert repr(edges.doubled(2)) == "4" and repr(edges.doubled(1.5)) == "3.0"
