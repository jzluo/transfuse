"""The command line and the build backend, on a project made by `transfuse new`."""

import csv
import email
import os
import shutil
import subprocess
import sys
import tarfile
import venv
import zipfile
from pathlib import Path

import pytest

from transfuse import audit, backend, build, cpu, manylinux


def run(*command, cwd):
    done = subprocess.run(command, cwd=cwd, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    return done.stdout


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    folder = tmp_path_factory.mktemp("projects")
    run(sys.executable, "-m", "transfuse.cli", "new", "blood-stats", cwd=folder)
    return folder / "blood-stats"


@pytest.fixture
def python(tmp_path):
    """The Python of an empty environment."""
    venv.create(tmp_path / "venv", symlinks=True)
    return str(tmp_path / "venv/bin/python")


def install(python, wheel, *options):
    pip = [sys.executable, "-m", "pip", "--python", python]
    run(*pip, "install", "--no-index", *options, str(wheel), cwd=Path(wheel).parent)


def link(python, folder):
    """Make transfuse itself importable in an environment."""
    source = Path(__file__).parent.parent / "src"
    site = run(python, "-c", "import site; print(site.getsitepackages()[0])", cwd=folder).strip()
    Path(site, "_a_transfuse.pth").write_text(f"{source}\n")


USE = "import blood_stats as b; print(b.mean([1, 2, 6]), b.Empty.__name__, b.__name__)"


@pytest.mark.parametrize("name", ["class", "std", "nd", "2d"])
def test_names_that_a_project_cannot_have(name, tmp_path):
    command = [sys.executable, "-m", "transfuse.cli", "new", name]
    done = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert done.returncode == 1 and done.stderr.startswith(f"error: `{name}` ")
    assert not list(tmp_path.iterdir())


def test_a_wheel_works_without_transfuse_or_blood(project, python, tmp_path):
    out = tmp_path / "wheels"
    run(sys.executable, "-m", "transfuse.cli", "build", "--out", str(out), cwd=project)
    [wheel] = out.iterdir()
    assert sys.platform != "linux" or "-manylinux_2_" in wheel.name
    names = zipfile.ZipFile(wheel).namelist()
    assert "blood_stats/__init__.pyi" in names and "blood_stats/py.typed" in names
    install(python, wheel)
    empty = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
    done = subprocess.run(
        [python, "-c", USE], cwd=tmp_path, env=empty, capture_output=True, text=True
    )
    assert done.stdout == "3.0 Empty blood_stats\n", done.stderr


def test_a_wheel_can_hold_a_build_for_each_cpu(project, python, tmp_path, monkeypatch):
    """Here `default` is for a CPU that doesn't exist, so the wheel uses the next build."""
    needs = {"default": ("another CPU", ("magic",)), "generic": ("any CPU", ())}
    # Keep the return value opaque so the compiler doesn't fold the check and strip `tf_module()`.
    refuse = f'''const char *tf_cpu_lacks(void) {{
        static const char *volatile lacks = "{cpu.MESSAGE}another CPU";
        return lacks;
    }}'''
    check = cpu.check_source
    monkeypatch.setitem(cpu.NEEDS, cpu.MACHINE, needs)
    monkeypatch.setattr(build, "check_source", lambda c: refuse if c == "default" else check(c))
    folder = shutil.copytree(project, tmp_path / "copy")
    monkeypatch.chdir(folder)
    before = (folder / "pyproject.toml").read_text()
    for cpus, expected in [
        ('["default", "generic"]', "3.0 Empty blood_stats"),
        ('"default"', "ImportError: this CPU can't run code compiled for another CPU"),
    ]:
        (folder / "pyproject.toml").write_text(f"{before}\n[tool.transfuse]\ncpu = {cpus}\n")
        install(python, tmp_path / backend.build_wheel(str(tmp_path)), "--force-reinstall")
        done = subprocess.run([python, "-c", USE], cwd=tmp_path, capture_output=True, text=True)
        assert (done.stdout + done.stderr).splitlines()[-1] == expected
        assert len(audit.read(next(tmp_path.glob("*.whl")))) == 1


@pytest.mark.skipif(sys.platform != "linux", reason="manylinux is about Linux")
def test_a_module_with_a_library_of_its_own_is_not_manylinux(tmp_path):
    (tmp_path / "own.c").write_text("int own(void) { return 1; }")
    (tmp_path / "module.c").write_text("int own(void);\nint use(void) { return own(); }")
    run("clang", "-shared", "-fPIC", "own.c", "-o", "libown.so", cwd=tmp_path)
    run("clang", "-shared", "-fPIC", "module.c", "-L.", "-lown", "-o", "module.so", cwd=tmp_path)
    with pytest.raises(ValueError, match="libown.so"):
        manylinux.needs((tmp_path / "module.so").read_bytes())


def test_an_editable_install_follows_edits(project, python, tmp_path):
    out = tmp_path / "wheels"
    code = f"import transfuse.backend as b; print(b.build_editable({str(out)!r}))"
    wheel = out / run(sys.executable, "-c", code, cwd=project).strip()
    install(python, wheel, "--no-deps")
    link(python, tmp_path)
    assert run(python, "-c", USE, cwd=tmp_path) == "3.0 Empty blood_stats\n"
    file = project / "blood_stats.blood"
    before = file.read_text()
    file.write_text(before.replace("total / xs", "0.0 - total / xs"))
    try:
        assert run(python, "-c", USE, cwd=tmp_path).startswith("-3.0 ")
    finally:
        file.write_text(before)


def test_a_switch_for_the_whole_environment(python, tmp_path):
    link(python, tmp_path)
    (tmp_path / "loose.blood").write_text("namespace loose\npub fn two() -> i64 { 2 }\n")
    switch = [python, "-m", "transfuse.cli", "hook"]
    use = [python, "-c", "import loose; print(loose.two())"]
    assert run(*switch, cwd=tmp_path).startswith("off: ")
    assert run(*switch, "on", cwd=tmp_path) == run(*switch, cwd=tmp_path)
    assert run(*use, cwd=tmp_path) == "2\n"
    # Uninstalling transfuse leaves the startup file behind.
    [installed] = (tmp_path / "venv").rglob("_a_transfuse.pth")
    away = installed.rename(tmp_path / "away")
    quiet = subprocess.run([python, "-c", "print(1)"], capture_output=True, text=True)
    assert (quiet.stdout, quiet.stderr) == ("1\n", "")
    away.rename(installed)
    # It runs whenever Python starts, so it must not load the modules for builds.
    loaded = "import sys; print('transfuse' in sys.modules, 'transfuse.build' in sys.modules)"
    assert run(python, "-c", loaded, cwd=tmp_path) == "True False\n"
    assert run(*switch, "off", cwd=tmp_path).startswith("off: ")
    done = subprocess.run(use, cwd=tmp_path, capture_output=True, text=True)
    assert "No module named 'loose'" in done.stderr


def test_a_project_can_mix_python_and_blood(python, tmp_path):
    project = tmp_path / "mixed"
    files = {
        "pyproject.toml": """
[project]
name = "mixed"
version = "2.0"
description = "Python and\\nBlood"
readme = { text = "# Both", content-type = "text/markdown" }
license = { text = "Do what\\nyou like." }
entry-points = { "some.plugins" = { mixed = "mixed:two" } }
[tool.transfuse]
python-source = "python"
module-name = "mixed._core"
""",
        "package.blood": 'Package { name: "core" }',
        "core.blood": "namespace core\npub struct P { pub x: i64 }\npub fn p() -> P { P { x: 1 } }",
        "sub/sub.blood": "namespace core.sub\npub fn two() -> i64 { 2 }",
        "python/mixed/__init__.py": "from ._core import P, p\nfrom ._core.sub import two\n",
        "python/mixed/data.txt": "hello",
        "python/mixed/a, b.txt": "hello",
        "LICENSE": "Do what you like.",
    }
    for name, text in files.items():
        (project / name).parent.mkdir(parents=True, exist_ok=True)
        (project / name).write_text(text)
    code = f"import transfuse.backend as b; print(b.build_wheel({str(tmp_path)!r}))"
    wheel = tmp_path / run(sys.executable, "-c", code, cwd=project).strip()
    archive = zipfile.ZipFile(wheel)
    names = set(archive.namelist())
    metadata = email.message_from_bytes(archive.read("mixed-2.0.dist-info/METADATA"))
    assert (metadata["Summary"], metadata.get_payload()) == ("Python and Blood", "# Both")
    assert metadata["License"].split() == "Do what you like.".split()
    record = archive.read("mixed-2.0.dist-info/RECORD").decode().splitlines()
    assert {name for name, _, _ in csv.reader(record)} == names
    assert {"mixed/__init__.py", "mixed/data.txt", "mixed/_core/sub/__init__.pyi"} <= names
    assert "mixed-2.0.dist-info/licenses/LICENSE" in names
    use = "import mixed as m, pickle; print(m.two(), pickle.loads(pickle.dumps(m.p())))"
    install(python, wheel)
    assert run(python, "-c", use, cwd=tmp_path) == "2 P(x=1)\n"
    plugins = "from importlib.metadata import entry_points as e; [p] = e(group='some.plugins')"
    assert run(python, "-c", f"{plugins}; print(p.load()())", cwd=tmp_path) == "2\n"

    code = f"import transfuse.backend as b; print(b.build_editable({str(tmp_path)!r}))"
    wheel = tmp_path / run(sys.executable, "-c", code, cwd=project).strip()
    install(python, wheel, "--no-deps", "--force-reinstall")
    link(python, tmp_path)
    assert run(python, "-c", use, cwd=tmp_path) == "2 P(x=1)\n"


@pytest.mark.skipif(sys.platform != "darwin", reason="only macOS wheels tag an OS version")
def test_a_wheel_is_not_tagged_for_an_unsupported_macos_version(project, tmp_path, monkeypatch):
    monkeypatch.setenv("MACOSX_DEPLOYMENT_TARGET", "11.0")
    run(sys.executable, "-m", "transfuse.cli", "build", "--out", str(tmp_path), cwd=project)
    [wheel] = tmp_path.glob("*.whl")
    assert wheel.stem.endswith("-macosx_15_0_arm64")


def test_an_sdist_holds_what_a_build_needs(project, tmp_path):
    code = f"import transfuse.backend as b; print(b.build_sdist({str(tmp_path)!r}))"
    sdist = tmp_path / run(sys.executable, "-c", code, cwd=project).strip()
    with tarfile.open(sdist) as archive:
        assert {entry.uname for entry in archive} == {""}
        archive.extractall(tmp_path, filter="data")
    unpacked = tmp_path / "blood_stats-0.1.0"
    assert (unpacked / "PKG-INFO").exists()
    code = f"import transfuse.backend as b; print(b.build_wheel({os.fspath(tmp_path)!r}))"
    assert run(sys.executable, "-c", code, cwd=unpacked).startswith("blood_stats-0.1.0-")


def test_blood_tests_run_with_the_bundled_packages():
    deep = Path(__file__).parent / "packages/deep"
    assert "passed=1 failed=0" in run(sys.executable, "-m", "transfuse.cli", "test", cwd=deep)


def test_the_new_projects_own_tests_pass(project):
    command = [sys.executable, "-m", "transfuse.cli", "test", "--", "-k", "mean of"]
    assert "passed=1" in run(*command, cwd=project)
