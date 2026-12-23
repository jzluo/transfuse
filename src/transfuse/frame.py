"""Synthetic code objects for Blood source lines, so traps appear in Python tracebacks.

Every extension embeds this file and runs it when Blood code traps.
"""


def frame(path, line, name):
    """Build a code object that raises `error` at `path:line` without column info."""
    code = compile("raise error", path, "exec")
    units = len(code.co_code) // 2
    lines = b"".join(bytes([0xE7 + min(units - i, 8), 0]) for i in range(0, units, 8))
    return code.replace(co_name=name, co_qualname=name, co_firstlineno=line, co_linetable=lines)
