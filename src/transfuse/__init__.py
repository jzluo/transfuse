"""Call Blood from Python.

Importing `transfuse` lets `import` find `.blood` files:

    import transfuse
    import physics  # physics.blood
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .hook import install, uninstall

if TYPE_CHECKING:
    from .build import BuildError

__all__ = ["BuildError", "install", "uninstall"]
__version__ = "0.1.0"

install()


def __getattr__(name: str) -> type[BuildError]:
    # Python can import this module each time it starts, and most programs build nothing.
    if name == "BuildError":
        from .build import BuildError

        return BuildError
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def load_ipython_extension(shell) -> None:
    from .magic import register

    register(shell)
