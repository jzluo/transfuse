"""Runs the examples in the README and the guides, and checks their results.

On each page, a Blood block with a `namespace` line is a file, and one without it continues the
previous file. The Python blocks then run in order. A comment after a line is its result: `# 3.0`,
or `# raises KeyError`. Other comments are for the reader.

A console block has `transfuse` commands after a `$`, each with its output.
"""

import ast
import re
import shlex
import subprocess
import sys
from pathlib import Path

import numpy  # noqa: F401  can be loaded only once, and `folder` forgets what a page imports
import pytest

ROOT = Path(__file__).parent.parent
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]


def blocks(text, language):
    return re.findall(rf"^```{language}\n(.*?)^```$", text, re.MULTILINE | re.DOTALL)


def says(comment):
    """The result in a comment: a value, an exception's name, or nothing."""
    if found := re.match(r"raises ([\w.]+)", comment):
        return "raises", found[1]
    try:
        ast.parse(comment, mode="eval")
    except SyntaxError:
        return "", ""
    return ("gives", comment) if re.search(r"[\d'\"\[({]|True|False|None", comment) else ("", "")


def run(code, names):
    lines = code.splitlines()
    for node in ast.parse(code).body:
        source = "\n".join(lines[node.lineno - 1 : node.end_lineno])
        how, what = says(lines[node.end_lineno - 1][node.end_col_offset :].strip().lstrip("# "))
        if how == "raises":
            with pytest.raises(eval(what, names)):
                exec(source, names)
        elif how == "gives" and isinstance(node, ast.Expr):
            assert repr(eval(source.strip(), names)) == repr(eval(what, names)), source
        else:
            exec(compile(ast.Module([node], []), "example", "exec"), names)


def enter(block, folder):
    for command, printed in re.findall(r"^\$ transfuse (.*\n)((?:[^$].*\n)*)", block, re.M):
        words = [sys.executable, "-m", "transfuse.cli", *shlex.split(command)]
        done = subprocess.run(
            words, cwd=folder, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )
        assert done.stdout == printed, command


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.name)
def test_examples(page, folder, monkeypatch):
    text = page.read_text(encoding="utf-8")
    if any("hypothesis" in block for block in blocks(text, "python")):
        pytest.importorskip("hypothesis")
    name = ""
    for block in blocks(text, "blood"):
        if found := re.search(r"^namespace (\w+)", block, re.M):
            name = found[1]
            # A test package can have the same name.
            monkeypatch.delitem(sys.modules, name, raising=False)
        with (folder / f"{name}.blood").open("a", encoding="utf-8") as file:
            file.write(block + "\n")
    names = {"__name__": "example"}
    for block in blocks(text, "python"):
        run(block, names)
    for block in blocks(text, "console"):
        enter(block, folder)
