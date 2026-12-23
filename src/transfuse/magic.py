"""The `%%blood` cell magic for IPython and Jupyter."""

from __future__ import annotations

import itertools
import linecache
import sys
from dataclasses import replace
from pathlib import Path

from .build import BuildError, Source, build
from .hook import load_extension

_CELL = "cell"
_numbers = itertools.count(1)


def blood(shell, cell: str) -> None:
    """Compile the cell, then add its public functions to the notebook's namespace."""
    # The added line replaces the `%%blood` line, so reported line numbers match the cell.
    text = f"namespace {_CELL}\n{cell}"
    source = Source.from_text(_CELL, Path.cwd() / "%%blood", text)
    name = f"<%%blood cell {next(_numbers)}>"
    try:
        extension = build(source)
    except BuildError as error:
        print(error, *getattr(error, "__notes__", []), sep="\n", file=sys.stderr)
        return
    lines = ["%%blood\n", *text.splitlines(keepends=True)[1:]]
    linecache.cache[name] = (len(text), None, lines, name)  # where tracebacks look for source lines
    module = load_extension(extension, _CELL, replace(source, location=Path(name)).places)
    shell.push({name: value for name, value in vars(module).items() if name[0] != "_"})


def register(shell) -> None:
    shell.register_magic_function(
        lambda line, cell: blood(shell, cell), magic_kind="cell", magic_name="blood"
    )
