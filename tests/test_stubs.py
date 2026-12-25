"""Type stubs. The code that uses them is in typed.py."""

import json
import runpy
import subprocess
import sys
import typing
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from test_packages import _radio

from transfuse.build import Source, build

HERE = Path(__file__).parent


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    """Builds a workspace where one package wraps a dependency's generic class."""
    return _radio(tmp_path_factory.mktemp("work"))


def test_pyrefly_checks_generated_stubs(lib, tmp_path):
    pytest.importorskip("pyrefly")
    names = "arrays", "looks", "shapes", "signals"
    for path in [lib / "radio", *(HERE / f"packages/{name}.blood" for name in names)]:
        for name, text in build(Source.read(path)).stubs.items():
            (tmp_path / name).parent.mkdir(exist_ok=True)
            (tmp_path / name).write_text(text)
    code = (HERE / "typed.py").read_text()
    (tmp_path / "typed.py").write_text(code)
    (tmp_path / "pyrefly.toml").write_text('project-includes = ["**/*.py*"]\n')
    command = "-m", "pyrefly", "check", "--output-format", "json"
    done = subprocess.run(
        [sys.executable, *command, "--python-interpreter-path", sys.executable],
        cwd=tmp_path, capture_output=True, text=True,
    )  # fmt: skip
    found = {(e["path"], e["line"]): e["description"] for e in json.loads(done.stdout)["errors"]}
    lines = enumerate(code.splitlines(), 1)
    assert found.keys() == {("typed.py", i) for i, line in lines if line.endswith("# error")}, found


def check(value, hint):
    """Checks that `value` has the type `hint`. Replaces `assert_type` when `typed.py` runs."""
    if typing.get_origin(hint) is tuple:
        for item, of in zip(value, typing.get_args(hint), strict=True):
            check(item, of)
    elif isinstance(value, np.ndarray):
        assert hint in (NDArray[value.dtype.type], NDArray[typing.Any], typing.Any)
    elif hint is not typing.Any:
        assert isinstance(value, typing.get_origin(hint) or hint)


def test_stub_types_match_runtime_values(lib, folder, monkeypatch):
    monkeypatch.setattr(typing, "assert_type", check)
    monkeypatch.syspath_prepend(str(lib))
    runpy.run_path(str(HERE / "typed.py"))
