"""The outside effects that an extension reports."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import tried

from transfuse import audit, backend
from transfuse.build import Source, build

PACKAGES = Path(__file__).parent / "packages"


def _audit(*args, cwd=PACKAGES):
    command = [sys.executable, "-m", "transfuse.cli", "audit", *map(str, args)]
    return subprocess.run(command, cwd=cwd, capture_output=True, text=True)


def test_each_function_says_what_it_can_touch():
    [(module, described)] = audit.read(PACKAGES / "tried.blood")
    found = audit.report(module, described)
    assert (found["module"], found["effects"], found["ffi"]) == (
        "tried",
        ["files", "clock", "threads"],
        [],
    )
    functions = found["functions"]
    assert functions["size"] == {"effects": ["files"], "calls": []}
    assert functions["price"] == {"effects": [], "calls": ["prices"]}
    assert functions["objects"] == {"effects": [], "calls": ["c"]}
    assert functions["squares"]["effects"] == ["threads"]
    assert functions["Meter"] == functions["Meter.add"] == {"effects": [], "calls": []}
    assert json.loads(tried.__blood__) == described
    assert f"{len(functions) - 2} of its {len(functions)} functions" in audit.show(found)


def test_a_wheel_says_it_without_its_sources(folder, monkeypatch):
    project = folder / "clocks"
    project.mkdir()
    (project / "pyproject.toml").write_text(
        '[project]\nname = "clocks"\nversion = "1"\n'
        '[tool.transfuse]\nmodule-name = "clocks._core"\npython-source = "python"\n'
    )
    (project / "python/clocks").mkdir(parents=True)
    (project / "python/clocks/__init__.py").write_text("from ._core import now\n")
    (project / "package.blood").write_text('Package { name: "clocks" }\n')
    (project / "clocks.blood").write_text(
        "namespace clocks\npub fn now() -> u64 needs { std.sys.Clock } { std.sys.Clock.now() }\n"
        "pub fn twice(x: f64) -> f64 { x * 2.0 }\n"
    )
    monkeypatch.chdir(project)
    wheel = folder / backend.build_wheel(str(folder))
    (project / "clocks.blood").unlink()

    done = _audit(wheel, "--json")
    [found] = json.loads(done.stdout)
    assert found["module"] == "clocks._core"
    assert found["functions"]["now"] == {"effects": ["clock"], "calls": []}
    assert done.returncode == _audit(wheel, "--allow", "files", "clock").returncode == 0

    refused = _audit(wheel, "--allow", "files")
    assert refused.returncode == 1
    assert (
        refused.stderr == "error: disallowed effects found\n  clocks._core.now can use the clock\n"
    )


def test_c_code_is_named_as_what_it_cannot_vouch_for(folder):
    (folder / "native").mkdir()
    (folder / "native/native.blood").write_text(
        "namespace native\npub fn next(x: u64) -> u64 { x + 1 }\n"
    )
    (folder / "native/package.blood").write_text('Package { name: "native", ffi: Ffi {} }\n')
    done = _audit("native", "--allow", cwd=folder)
    assert "native can bring C code" in done.stdout
    assert "can't touch anything outside" not in done.stdout
    assert done.returncode == 1
    assert _audit("native", "--allow", "ffi", cwd=folder).returncode == 0


def test_rights_to_c_code_are_found_wherever_they_are_given():
    manifest = b"""Package {
        name: "app"
        deps: [
            Dep { name: "plain", source: .Git { url: "https://example.org/plain", tag: "v1" } }
            Dep { name: "sound", source: .Git { url: "https://x.org", rev: "1" }, allow_ffi : true }
            // Dep { name: "gone", allow_ffi: true }
            Dep { name: "python", allow_ffi: true }
            Dep { name: "near" }
        ]
    }"""
    near = {"package.blood": b'Package { name: "near", ffi : Ffi { symbols: ["near_*"] } }'}
    grants = 'grants: [Grant { via: ["plain", "deeper"], allow_ffi: true }]'
    source = Source(
        "app",
        Path("app"),
        {"package.blood": manifest},
        "app",
        {"near": (Path("near"), near)},
        grants,
    )
    assert audit.ffi_rights(source) == {"sound", "near", "deeper"}


def test_other_extensions_are_refused(tmp_path):
    other = tmp_path / "other.so"
    other.write_bytes(b"\x7fELF something else")
    with pytest.raises(SystemExit, match="transfuse didn't build it"):
        audit.read(other)
    built = build(Source.read(PACKAGES / "tried.blood")).path
    assert audit.read(built)[0][0] == "tried"
