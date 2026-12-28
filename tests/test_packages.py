"""Packages that depend on others in nearby folders, and the classes that they share."""

import gc
import importlib
import subprocess
import sys
import tarfile

import numpy as np
import pytest

from transfuse import backend
from transfuse.build import BLOOD_VERSION, BuildError, Source, build, find_blood


def _package(folder, name, code, deps=""):
    folder.mkdir(parents=True)
    (folder / "package.blood").write_text(f'Package {{ name: "{name}"{deps} }}\n')
    (folder / f"{name}.blood").write_text(f"namespace {name}\n\n{code}\n")


PLACE = """\
/// @python class Spot
pub struct Place { pub x: f64, pub tags: Vec<str> = [] }
pub enum Side { Left, Right }
pub struct Lost { pub at: f64 }
/// @python class Found(NamedTuple)
pub struct Found { pub at: f64, pub near: Vec<Place> = [] }
pub fn Found.nearest(f: Found) -> Place { f.near[0].clone() }
pub fn Place.moved(p: Place, by: f64) -> Place { Place { x: p.x + by, tags: p.tags.clone() } }
pub fn find(x: f64) -> Place fails { Lost } {
    if x < 0.0 { fail Lost { at: x } }
    Place { x }
}
"""


def test_packages_that_depend_on_a_neighbour(folder):
    _package(folder / "work/lib/place", "place", PLACE)
    path = ', deps: [Dep { name: "place", source: .Path { path: "../work/lib/place" } }]'
    walk = (
        "pub fn step(p: place.Place) -> place.Place fails { place.Lost } { place.find(p.x + 1.0)? }"
        "\npub fn look(p: place.Place) -> place.Found "
        "{ place.Found { at: p.x, near: [p.clone()] } }"
    )
    _package(folder / "walk", "walk", walk, path)
    turn = (
        "pub fn turn(s: place.Side) -> place.Side { match s { .Left => .Right, .Right => .Left } }"
    )
    _package(folder / "work/lib/turn", "turn", turn, ', deps: [Dep { name: "place" }]')
    (folder / "work/workspace.blood").write_text('Workspace { members: ["lib/*"] }\n')
    sys.path.insert(0, str(folder / "work/lib"))
    try:
        import turn
        import walk

        early, (at, near) = walk.Spot(1), walk.look(walk.Spot(1))
        import place

        # Both extensions use the same class, with the methods from the package that defines it.
        assert walk.Spot is place.Spot and early.moved(2) == place.Spot(3)
        assert walk.step(place.find(1)) == place.Spot(2)
        assert place.Found(at, near).nearest() == walk.look(early).nearest() == early
        assert walk.Found(1) == place.Found(1) == (1, [])
        with pytest.raises(place.Lost):
            walk.step(place.Spot(-9))
        assert turn.turn(place.Side.Left) is place.Side.Right
        assert place.Spot.__module__ == "place"
    finally:
        sys.path.remove(str(folder / "work/lib"))


def test_types_from_a_dependency_of_a_dependency(folder):
    _package(folder / "lib/place", "place", PLACE)
    way = (
        "pub struct Way { pub end: place.Place }\n"
        "pub fn Way.to(x: f64) -> Way { Way { end: place.Place { x } } }"
    )
    _package(folder / "lib/way", "way", way, ', deps: [Dep { name: "place" }]')
    trip = "pub fn start(x: f64) -> way.Way { way.Way.to(x) }"
    _package(folder / "lib/trip", "trip", trip, ', deps: [Dep { name: "way" }]')
    (folder / "workspace.blood").write_text('Workspace { members: ["lib/*"] }\n')
    sys.path.insert(0, str(folder / "lib"))
    try:
        import trip

        assert trip.start(2) == trip.Way(trip.Spot(2))
    finally:
        sys.path.remove(str(folder / "lib"))


def test_python_objects_in_the_private_fields_of_a_neighbour(folder):
    deps = ', deps: [Dep { name: "python", allow_ffi: true }%s]'
    stack = (
        "pub struct Stack<T> { priv items: Vec<T> }\n"
        "pub fn Stack.of<T>(move item: T) -> Stack<T> { Stack { items: [move item] } }"
    )
    _package(folder / "lib/stack", "stack", stack, deps % "")
    _package(folder / "lib/plain", "plain", stack)
    more = ', Dep { name: "stack" }, Dep { name: "plain" }'
    code = (
        "pub struct Good { priv kept: stack.Stack<python.Kept> }\n"
        "pub fn Good.new(x: python.Kept) -> Good { Good { kept: stack.Stack.of(x) } }\n"
        "pub struct Bad { priv kept: plain.Stack<python.Kept> }\n"
        "pub fn Bad.new(x: python.Kept) -> Bad { Bad { kept: plain.Stack.of(x) } }"
    )
    _package(folder / "lib/holder", "holder", code, deps % more)
    (folder / "workspace.blood").write_text('Workspace { members: ["lib/*"] }\n')
    sys.path.insert(0, str(folder / "lib"))
    try:
        import holder

        thing = object()
        assert thing in gc.get_referents(holder.Good(thing))
        skipped = build(Source.read(folder / "lib/holder")).skipped
        assert "because `plain` doesn't depend on `python`" in skipped["Bad.new"]
    finally:
        sys.path.remove(str(folder / "lib"))


DSP = """\
@derive(Copy, Eq, Show)
pub struct Complex<R> { pub re: R, pub im: R }
pub trait Number { fn plus(a: Self, b: Self) -> Self }
impl Number for f64 { fn plus(a: f64, b: f64) -> f64 { a + b } }
impl Number for f32 { fn plus(a: f32, b: f32) -> f32 { a + b } }
impl Number for Complex<f64> {
    fn plus(a: Complex<f64>, b: Complex<f64>) -> Complex<f64> {
        Complex { re: a.re + b.re, im: a.im + b.im }
    }
}
impl Number for Complex<f32> {
    fn plus(a: Complex<f32>, b: Complex<f32>) -> Complex<f32> {
        Complex { re: a.re + b.re, im: a.im + b.im }
    }
}
@derive(Eq)
pub struct Signal<N> { priv xs: Vec<N> }
pub fn Signal.of<N>(move xs: Vec<N>) -> Signal<N> { Signal { xs } }
pub fn Signal.xs<N>(s: Signal<N>) -> [N] { s.xs }
pub fn Signal.duplicate<N: std.Copy>(s: Signal<N>) -> Signal<N> { Signal { xs: s.xs.clone() } }
pub fn Signal.sum<N: Number + std.Copy>(s: Signal<N>) -> Signal<N> {
    let sum: N = s.xs[0].clone()
    for i in 1..s.xs.len() { sum = sum.plus(s.xs[i]) }
    Signal { xs: [sum] }
}
"""

RADIO = """\
/// Maps an array element type to its representation `N` in `dsp`.
pub trait Native<N> {
    fn native(a: Self) -> N
    fn back(n: N) -> Self
}
impl Native<f64> for f64 {
    fn native(a: f64) -> f64 { a }
    fn back(n: f64) -> f64 { n }
}
impl Native<f32> for f32 {
    fn native(a: f32) -> f32 { a }
    fn back(n: f32) -> f32 { n }
}
impl Native<dsp.Complex<f64>> for nd.Complex128 {
    fn native(a: nd.Complex128) -> dsp.Complex<f64> { dsp.Complex { re: a.re, im: a.im } }
    fn back(n: dsp.Complex<f64>) -> nd.Complex128 { nd.Complex128 { re: n.re, im: n.im } }
}
impl Native<dsp.Complex<f32>> for nd.Complex64 {
    fn native(a: nd.Complex64) -> dsp.Complex<f32> { dsp.Complex { re: a.re, im: a.im } }
    fn back(n: dsp.Complex<f32>) -> nd.Complex64 { nd.Complex64 { re: n.re, im: n.im } }
}

@derive(Eq)
pub struct Signal<N> { priv inner: dsp.Signal<N> }
pub fn Signal.new<T: Native<N> + nd.Scalar + std.Copy, N>(xs: nd.View1<T>) -> Signal<N> {
    Signal { inner: dsp.Signal.of([xs.at(i).native() for i in 0..xs.len()]) }
}
pub fn Signal.values<T: Native<N> + nd.Scalar + std.Copy, N>(s: Signal<N>) -> nd.Array1<T> {
    let out: Vec<T> = []
    for x in s.inner.xs() { let y: T = Native.back(x); out.push(y.clone()) }
    nd.Array1.from_vec(out)
}
pub fn Signal.plus<T: Native<N> + nd.Scalar + std.Copy, N: dsp.Number>(
    s: Signal<N>, by: nd.View1<T>,
) -> Signal<N> {
    Signal { inner: dsp.Signal.of([s.inner.xs()[i].plus(by.at(i).native()) for i in 0..by.len()]) }
}
pub fn Signal.__len__<N>(s: Signal<N>) -> u64 { s.inner.xs().len() }
pub fn Signal.sum<N: dsp.Number + std.Copy>(s: Signal<N>) -> Signal<N> {
    Signal { inner: s.inner.sum() }
}
pub fn Signal.raw<N: std.Copy>(s: Signal<N>) -> dsp.Signal<N> { s.inner.duplicate() }
pub fn size<N>(raw: dsp.Signal<N>) -> u64 { raw.xs().len() }
pub fn Signal.words(text: str) -> Signal<str> { Signal { inner: dsp.Signal.of(text.split(" ")) } }
"""


def _radio(folder):
    """Writes the `dsp` and `radio` packages to a workspace and returns their parent directory."""
    _package(folder / "lib/dsp", "dsp", DSP)
    deps = ', deps: [Dep { name: "nd" }, Dep { name: "dsp" }]'
    _package(folder / "lib/radio", "radio", RADIO, deps)
    (folder / "workspace.blood").write_text('Workspace { members: ["lib/*"] }\n')
    return folder / "lib"


def test_a_generic_class_wrapping_a_dependency_class(folder):
    sys.path.insert(0, str(_radio(folder)))
    try:
        from radio import Signal, size

        for dtype in "f4", "f8", "c8", "c16":
            samples = [1, 2, 4] if dtype[0] == "f" else [1 + 2j, 2 - 1j, 4j]
            s = Signal(np.array(samples, dtype))
            assert type(s) is Signal and len(s) == 3 and s == Signal(s.values())
            assert (s.values().dtype, s.values().tolist()) == (dtype, samples)
            assert (s.sum().values().dtype, s.sum().values().tolist()) == (dtype, [sum(samples)])
            assert s.plus(samples).values().tolist() == [2 * x for x in samples]
            assert s.plus(np.ones(3, "f4")).values().dtype == dtype
            # The dependency's class has the same name.
            raw = s.raw()
            assert type(raw).__name__ == "Signal" and type(raw) is not Signal and size(raw) == 3
        with pytest.raises(TypeError, match=r"expected a dsp.Signal, got Signal$"):
            size(s)
        words = Signal.words("a b")
        assert len(words) == 2 and words != s
        with pytest.raises(TypeError, match=r"got Signal<str>"):
            words.sum()
        with pytest.raises(TypeError, match="expected an array or list of float32, got an array"):
            Signal(np.ones(3, "f4")).plus(np.ones(3))
    finally:
        sys.path.remove(str(folder / "lib"))


TUNER = """\
/// The number type `N` in `dsp` for each dtype.
pub trait Dtype<N> {}
impl Dtype<f64> for f64 {}
impl Dtype<f32> for f32 {}
impl Dtype<dsp.Complex<f64>> for nd.Complex128 {}
impl Dtype<dsp.Complex<f32>> for nd.Complex64 {}

pub fn mix<T: nd.Scalar + Dtype<N>, N: dsp.Number + std.Copy>(
    a: nd.View2<N>, b: nd.View2<N>,
) -> nd.Array2<N> {
    let out: Vec<N> = []
    for i in 0..a.rows() { for j in 0..a.cols() { out.push(a.at(i, j).plus(b.at(i, j))) } }
    nd.Array2.from_vec(a.rows(), a.cols(), out)
}
pub fn shift(mut a: [dsp.Complex<f64>], at: nd.Layout1, by: dsp.Complex<f64>) {
    for i in 0..at.len { a[at.at(i)] = a[at.at(i)].plus(by) }
}
pub fn conjugate(z: dsp.Complex<f32>) -> dsp.Complex<f32> { dsp.Complex { re: z.re, im: -z.im } }
pub fn paired(xs: Vec<dsp.Complex<f64>>) -> [dsp.Complex<f64>; 2] { [xs[0], xs[1]] }

pub struct Tape<N> { priv xs: Vec<N> }
pub fn Tape.new<T: nd.Scalar + Dtype<N>, N: std.Copy>(xs: nd.View1<N>) -> Tape<N> {
    Tape { xs: xs.to_vec() }
}
pub fn Tape.xs<N>(t: Tape<N>) -> nd.View1<N> { nd.View1.from_slice(t.xs) }
pub fn noise(n: u64) -> Tape<dsp.Complex<f64>> {
    Tape { xs: Vec.filled(n, dsp.Complex { re: 0.0, im: 1.0 }) }
}

/// @python class Point
@repr(C)
pub struct Point { pub re: f64, pub im: f64 }
pub fn point(z: dsp.Complex<f64>) -> Point { Point { re: z.re, im: z.im } }
@repr(C)
pub struct Tagged { pub re: f64, pub im: f64, priv tag: f64 }
pub fn tagged(z: dsp.Complex<f64>) -> Tagged { Tagged { re: z.re, im: z.im, tag: 0.0 } }
"""


def test_a_complex_type_from_a_dependency_is_complex_in_python(folder):
    _package(folder / "lib/dsp", "dsp", f"@repr(C)\n{DSP}")
    deps = ', deps: [Dep { name: "nd" }, Dep { name: "dsp" }]'
    _package(folder / "lib/tuner", "tuner", TUNER, deps)
    (folder / "workspace.blood").write_text('Workspace { members: ["lib/*"] }\n')
    sys.path.insert(0, str(folder / "lib"))
    try:
        import tuner

        for dtype in "f4", "f8", "c8", "c16":
            a = (np.arange(6) * (1 if dtype[0] == "f" else 1 + 2j)).reshape(2, 3).astype(dtype)
            np.testing.assert_array_equal(tuner.mix(a, a[:, ::-1]), a + a[:, ::-1], strict=True)
            xs = tuner.Tape(a[1]).xs()
            assert not xs.flags.writeable
            np.testing.assert_array_equal(xs, a[1], strict=True)
        z = np.array([1 + 2j, 3j, 4])
        tuner.shift(z[::2], 1j)
        assert z.tolist() == [1 + 3j, 3j, 4 + 1j]
        assert tuner.conjugate(1 + 2j) == 1 - 2j
        many = np.arange(100_000) * (1 + 1j)
        np.testing.assert_array_equal(tuner.conjugate(many.astype("c8")), many.conj())
        assert tuner.paired([1, 2j]) == tuner.paired(np.array([1, 2j])) == [1, 2j]
        assert tuner.point(1 + 2j) == tuner.Point(1.0, 2.0)
        assert type(tuner.tagged(1 + 2j)) is tuner.Tagged  # has a third field
        stub = build(Source.read(folder / "lib/tuner")).stubs["tuner.pyi"]
        assert "def noise(n: int) -> Tape[np.complex128]: ..." in stub
    finally:
        sys.path.remove(str(folder / "lib"))


def test_a_source_distribution_has_the_neighbours_too(folder, monkeypatch):
    nested = ', deps: [Dep { name: "steps", source: .Path { path: "steps" } }]'
    size = "pub fn Place.steps(p: Place) -> f64 { steps.count(p.x) }"
    _package(folder / "lib/place", "place", f"{PLACE}{size}", nested)
    _package(folder / "lib/place/steps", "steps", "pub fn count(x: f64) -> f64 { x * 2.0 }")
    path = ', deps: [Dep { name: "place", source: .Path { path: "../lib/place" } }]'
    _package(folder / "walk", "walk", "pub fn back(p: place.Place) -> f64 { -p.steps() }", path)
    (folder / "walk/pyproject.toml").write_text('[project]\nname = "walk"\nversion = "1"\n')
    # These aren't part of `place` or `walk`.
    _package(folder / "lib/place/notes", "notes", "pub fn draft() -> f64 { 1.0 }")
    _package(folder / "walk/examples/hike", "hike", "pub fn far() -> f64 { 1.0 }")
    (folder / "lib/place/workspace.blood").write_text('Workspace { members: [".", "notes"] }\n')
    monkeypatch.chdir(folder / "walk")
    with tarfile.open(folder / backend.build_sdist(str(folder))) as archive:
        names = [name.removeprefix("walk-1/") for name in archive.getnames()]
        assert sorted(name for name in names if name.endswith(".blood")) == [
            ".local/place/package.blood",
            ".local/place/place.blood",
            ".local/steps/package.blood",
            ".local/steps/steps.blood",
            "package.blood",
            "walk.blood",
        ]
        archive.extractall(folder / "out", filter="data")
    monkeypatch.syspath_prepend(str(folder / "out"))
    (folder / "out/walk-1").rename(folder / "out/walk")
    import walk

    assert walk.__file__.startswith(str(folder / "out"))
    assert walk.back(walk.Spot(2)) == -4


def test_packages_from_git_can_use_what_they_are_given(folder, monkeypatch):
    monkeypatch.setenv("BLOOD_CACHE_DIR", str(folder / "cache"))
    monkeypatch.setenv("BLOOD_PKG_ALLOW_LOCAL", "1")

    def run(*command, cwd):
        done = subprocess.run(command, cwd=cwd, capture_output=True, text=True)
        assert done.returncode == 0, done.stdout + done.stderr
        return done.stdout.strip()

    def from_git(name):
        who = ("-c", "user.name=x", "-c", "user.email=x@example.org", "-c", "commit.gpgsign=false")
        for words in ("init", "-q"), ("add", "."), (*who, "commit", "-q", "-m", "x"):
            run("git", *words, cwd=folder / name)
        commit = run("git", "rev-parse", "HEAD", cwd=folder / name)
        place = f'.Git {{ url: "file://{folder}/{name}", rev: "{commit}" }}'
        return f', deps: [Dep {{ name: "{name}", source: {place}, caps: [.Fs] }}]'

    there = "pub fn there(path: str) -> bool needs { std.sys.Fs }"
    _package(
        folder / "disk", "disk", f"{there} {{ std.sys.Fs.exists(path) ?? false }}", ", caps: [.Fs]"
    )
    disk = from_git("disk")
    long = (
        "pub trait Long { fn length(a: Self) -> u64 }\n"
        "impl Long for str { fn length(a: str) -> u64 { a.len() } }"
    )
    _package(
        folder / "look", "look", f"{there} {{ disk.there(path) }}\n{long}", f", caps: [.Fs]{disk}"
    )
    look = from_git("look")
    seek = (
        f"{there} {{ look.there(path) }}\n"
        "pub fn now() -> u64 needs { std.sys.Clock } { std.sys.Clock.now() }\n"
        "pub struct Pile<T> { priv items: Vec<T> }\n"
        'pub fn words(text: str) -> Pile<str> { Pile { items: text.split(" ") } }\n'
        "pub fn counts() -> Pile<u64> { Pile { items: [1, 2] } }\n"
        "pub fn Pile.length<N: look.Long>(p: Pile<N>) -> u64 { p.items[0].length() }"
    )
    _package(folder / "work/seek", "seek", seek, f", caps: [.Clock, .Fs]{look}")
    (folder / "work/seek/pyproject.toml").write_text('[project]\nname = "seek"\nversion = "1"\n')
    (folder / "work/workspace.blood").write_text(
        'Workspace { members: ["seek"], grants: [Grant { via: ["look", "disk"], caps: [.Fs] }] }\n'
    )
    run(find_blood(), "pkg", "lock", cwd=folder / "work")
    monkeypatch.chdir(folder / "work/seek")
    with tarfile.open(folder / backend.build_sdist(str(folder))) as archive:
        archive.extractall(folder / "out", filter="data")
    # A source distribution includes the workspace's settings.
    (folder / "out/seek-1").rename(folder / "out/seek")
    for place in "work", "out":
        monkeypatch.setenv("BLOOD_CACHE_DIR", str(folder / f"{place}-cache"))
        monkeypatch.syspath_prepend(str(folder / place))
        sys.modules.pop("seek", None)
        module = importlib.import_module("seek")
        assert module.__file__.startswith(str(folder / place))
        assert module.there(str(folder)) and not module.there(str(folder / "nothing"))
        assert module.now() > 0
        assert module.words("some words").length() == 4
        with pytest.raises(TypeError, match="expected Pile<str>, got Pile<u64>"):
            module.counts().length()


@pytest.mark.parametrize("place", ["pinned/package.blood", "workspace.blood"])
def test_a_project_can_pin_its_version_of_blood(folder, monkeypatch, place):
    _package(folder / "pinned", "pinned", "pub fn one() -> i64 { 1 }")
    (folder / "pinned/pyproject.toml").write_text('[project]\nname = "pinned"\nversion = "1"\n')
    if place == "workspace.blood":
        (folder / place).write_text('Workspace { members: ["pinned"] }\n')
    manifest = (folder / place).read_text()
    (folder / place).write_text(manifest.replace("{ ", '{ toolchain: "9.9.9", ', 1))
    monkeypatch.chdir(folder / "pinned")
    with tarfile.open(folder / backend.build_sdist(str(folder))) as archive:
        archive.extractall(folder, filter="data")
    monkeypatch.setenv("BLOOD_TOOLCHAIN_AUTO", "0")
    for location in folder / "pinned", folder / "pinned-1":
        with pytest.raises(BuildError, match=r"toolchain 9\.9\.9 is not installed") as raised:
            build(Source.read(location))
        assert f"tested with {BLOOD_VERSION}" in raised.value.__notes__[0]
    monkeypatch.setenv("BLOOD_TOOLCHAIN", BLOOD_VERSION)
    assert build(Source.read(folder / "pinned")).path.exists()
