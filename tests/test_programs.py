"""Blood programs that use Python: `transfuse run`, and executables from `transfuse build --bin`."""

import os
import shutil
import signal
import subprocess
import sys
import sysconfig
import venv
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
TRANSFUSE = [sys.executable, "-m", "transfuse.cli"]
APP = """\
namespace app

pub enum Problem { Odd { n: i64, why: str }, Empty }

pub fn main() -> u8
    needs { python.Python, std.sys.Stdio, std.sys.Env }
    fails { python.Error, std.sys.IoError, Problem }
{
    let args = std.os.args()
    let sys = python.import_module("sys")?
    let print = python.builtin("print")?
    match args[0] {
        "order" => {
            std.sys.Stdio.write_out("one ")?
            let _ = print.call_named([python.str("two")?], [("end", python.str(" ")?)])?
            std.sys.Stdio.write_out("${args[1]}\\n")?
            return 3
        }
        "read" => {
            let text = sys.attr("stdin")?.method("read", [])?
            let _ = print.call([text.method("upper", [])?])?
        }
        "raise" => { let _ = python.run("def f(x): return x[1]\\nf({})")? }
        "exit" => { let _ = sys.method("exit", [python.str("sorry")?])? }
        "fail" => { fail Problem.Odd { n: 3, why: "of ${args[1]}" } }
        "trap" => {
            let xs: Vec<u64> = [1]
            std.sys.Stdio.write_out("${xs[args.len()]}\\n")?
        }
        "write" => {
            let file = python.builtin("open")?.call([python.str(args[1])?, python.str("w")?])?
            let _ = file.method("write", [python.str("kept")?])?
        }
        "later" => { let _ = python.run("import atexit; atexit.register(print, 'at exit')")? }
        "flood" => { for i in 0..100000 { std.sys.Stdio.write_out("$i\\n")? } }
        "sleep" => {
            let _ = python.import_module("subprocess")?
            std.sys.Stdio.write_out("ready\\n")?
            let _ = python.import_module("time")?.method("sleep", [python.int(20)?])?
        }
        "where" => { let _ = print.call([sys.attr("prefix")?])? }
        "beside" => { let _ = print.call([python.import_module("beside")?.attr("x")?])? }
        _ => {}
    }
    0
}
"""


def run(*command, **options):
    return subprocess.run(command, capture_output=True, text=True, timeout=300, **options)


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    """The source of a program whose first argument selects what it does."""
    path = tmp_path_factory.mktemp("programs") / "app.blood"
    path.write_text(APP)
    (path.parent / "beside.py").write_text("x = 'a module beside the program'")
    return path


@pytest.fixture(scope="module")
def binary(app):
    """The same program as an executable."""
    out = app.parent / "out"
    done = run(*TRANSFUSE, "build", "--bin", str(app), "--out", str(out))
    assert done.stdout == f"{out / 'app'}\n", done.stderr
    return str(out / "app")


def test_a_program_runs_in_place(app, tmp_path):
    def start(*arguments, **options):
        return run(*TRANSFUSE, "run", str(app), *arguments, cwd=tmp_path, **options)

    done = start("order", "--three")
    assert (done.stdout, done.returncode) == ("one two --three\n", 3), done.stderr
    assert start("order", "--").stdout == "one two --\n"
    assert start("read", input="abc").stdout == "ABC\n"
    assert start("beside").stdout == "a module beside the program\n"
    assert start("where").stdout == f"{sys.prefix}\n"
    assert f"in app:app.main at {app.resolve()}:28: index 1 " in start("trap").stderr


def test_how_a_program_ends(binary, tmp_path):
    raised = run(binary, "raise")
    assert raised.returncode == 1 and raised.stderr.startswith("Traceback (most recent call last)")
    assert raised.stderr.endswith("in f\nKeyError: 1\n")
    left = run(binary, "exit")
    assert (left.returncode, left.stderr) == (1, "sorry\n")
    failed = run(binary, "fail", "three")
    assert failed.returncode == 1
    assert failed.stderr == "blood failure: Problem.Odd { n: 3, why: of three }\n"
    trapped = run(binary, "trap")
    assert trapped.returncode == 101
    assert trapped.stderr.startswith("blood trap: bounds_check in app:app.main at app.blood:28: ")
    assert run(binary, "write", str(tmp_path / "file")).returncode == 0
    assert (tmp_path / "file").read_text() == "kept"
    assert run(binary, "later").stdout == "at exit\n"


def test_ctrl_c_and_a_closed_pipe_end_a_program_quietly(binary):
    signal.signal(signal.SIGINT, signal.default_int_handler)  # background jobs may ignore SIGINT
    for mode, line in ("sleep", b"ready\n"), ("flood", b"0\n"):
        pipe = subprocess.PIPE
        with subprocess.Popen([binary, mode], stdout=pipe, stderr=pipe) as process:
            assert process.stdout.readline() == line
            if mode == "sleep":
                process.send_signal(signal.SIGINT)
            else:
                process.stdout.close()
            assert process.wait(10) == -(signal.SIGINT if mode == "sleep" else signal.SIGPIPE)
            assert process.stderr.read() == b""


def test_which_environment_a_program_uses(app, tmp_path):
    """The one that it was built in, or if that no longer exists, the active one."""
    for name in "built", "active":
        venv.create(tmp_path / name, symlinks=True)
    environ = os.environ | {"VIRTUAL_ENV": str(tmp_path / "active")}
    python = str(tmp_path / "built/bin/python")
    command = [python, *TRANSFUSE[1:], "build", "--bin", str(app), "--out", str(tmp_path)]
    done = run(*command, env=environ | {"PYTHONPATH": str(ROOT / "src")})
    assert done.returncode == 0, done.stderr
    where = [str(tmp_path / "app"), "where"]
    assert run(*where, env=environ).stdout == f"{tmp_path / 'built'}\n"
    shutil.rmtree(tmp_path / "built")
    assert run(*where, env=environ).stdout == f"{tmp_path / 'active'}\n"
    library = tmp_path / "active/lib" / Path(sysconfig.get_path("stdlib")).name
    library.rename(library.with_name("python2.7"))
    assert run(*where, env=environ).stdout == f"{sys.base_prefix}\n"


def test_a_project_with_packages_of_its_own(tmp_path):
    """Its manifest names the namespace of `main`, which uses arrays and another package."""
    files = {
        "tool/package.blood": """Package {
            name: "tool"
            entry: "tool.cli.main"
            deps: [
                Dep { name: "python", allow_ffi: true }, Dep { name: "nd" }
                Dep { name: "other", source: .Path { path: "../other" } }
            ]
        }""",
        "tool/tool.blood": """namespace tool
            pub fn twice(x: f64) -> f64 { x * 2.0 }""",
        "tool/cli.blood": """namespace tool.cli
            pub fn main()
                needs { std.sys.Stdio, python.Python, std.tasks.Tasks }
                fails { python.Error, std.sys.IoError }
            {
                let a: nd.Array2<f64> = nd.Array2.filled(2, 3, 0.5)
                let numbers = python.f64_array([1.5, 2.5])?.to_f64s()?
                let x = tool.twice(numbers[1])
                std.sys.Stdio.write_out("$x ${a.rows()} ${other.third([1])}\\n")?
            }""",
        "other/package.blood": 'Package { name: "other" }',
        "other/other.blood": "namespace other\npub fn third(xs: [i64]) -> i64 { xs[2] }\n",
    }
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(text)
    done = run(*TRANSFUSE, "run", str(tmp_path / "tool"))
    assert f"other.third at {tmp_path / 'other/other.blood'}:2: index 2 " in done.stderr
    (tmp_path / "other/other.blood").write_text(files["other/other.blood"].replace("[2]", "[0]"))
    done = run(*TRANSFUSE, "run", "tool", cwd=tmp_path)
    assert (done.stdout, done.returncode) == ("5.0 2 1\n", 0), done.stderr


def test_what_cannot_be_a_program(tmp_path):
    path = tmp_path / "wrong.blood"

    def error(text):
        path.write_text(f"namespace wrong\n{text}\n")
        done = run(*TRANSFUSE, "run", str(path))
        assert done.returncode == 1 and "Traceback" not in done.stderr
        return done.stderr

    assert "has no `pub fn main()` in `namespace wrong`" in error("pub fn other() {}")
    assert "`wrong.main` can't have parameters" in error("pub fn main(n: i64) {}")
    needs = "pub service Store { fn get() -> i64 }\npub fn main() needs { Store } {}"
    assert "needs `wrong.Store`, which has no default layer" in error(needs)
    broken = "pub fn main() needs { python.Python } {\n    let x: i64 = true\n}"
    report = error(broken)
    assert f"{path.resolve()}:3" in report and "(wrong.main)" in report


def test_a_program_can_have_a_keyword_name(tmp_path):
    project = tmp_path / "provide"
    project.mkdir()
    (project / "package.blood").write_text('Package { name: "provide", entry: "r#provide.main" }\n')
    (project / "provide.blood").write_text(
        "namespace provide\n\n"
        "pub enum Cause { Bad { code: i64 }, Empty }\n"
        "pub struct Err { pub c: Cause }\n"
        "pub service Svc default Svc.Def { fn check() -> u8 fails { Err } }\n"
        "pub layer Svc.Def: Svc {\n"
        "    fn check() -> u8 fails { Err } { fail Err { c: .Bad { code: 7 } } }\n"
        "}\n"
        "pub fn main() -> u8 needs { Svc } fails { Err } { Svc.check()? }\n"
    )
    done = run(*TRANSFUSE, "run", str(project))
    assert done.returncode == 1 and "Err { c: Bad { code: 7 } }" in done.stderr


def test_the_example_and_its_own_test():
    example, table = (str(ROOT / "examples" / f"weather.{kind}") for kind in ("blood", "csv"))
    done = run(*TRANSFUSE, "run", example, table)
    assert done.stdout.startswith("Harbour: 12.3 °C on average, 14.7 °C on 2026-03-06\n")
    assert run(*TRANSFUSE, "run", example).returncode == 2
    tested = run(*TRANSFUSE, "test", example)
    assert tested.returncode == 0, tested.stdout + tested.stderr
