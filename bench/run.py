"""Compare transfuse with PyO3 on the same functions.

cd bench/rust && maturin develop --release && cd ..
python run.py          # how fast calls are
python run.py --edit   # how long it takes to rebuild after an edit
"""

import importlib
import subprocess
import sys
import time
import timeit
from pathlib import Path

HERE = Path(__file__).parent


def calls() -> None:
    import numpy as np
    import rust_side

    import transfuse  # noqa: F401

    sys.path.insert(0, str(HERE))
    import blood_side

    small, large = np.arange(8.0), np.arange(1_000_000.0)
    cases = {
        "add(1, 2)": lambda m: m.add(1, 2),
        "total(8 floats)": lambda m: m.total(small),
        "total(1M floats)": lambda m: m.total(large),
        "scale(1M floats)": lambda m: m.scale(large, 1.0),
        "upper(11 chars)": lambda m: m.upper("hello world"),
        "upper(1M chars)": lambda m: m.upper(TEXT),
        "squares(1000)": lambda m: m.squares(1000),
        "mandelbrot(200, 200, 200)": lambda m: m.mandelbrot(200, 200, 200),
    }
    print(f"{'':28}{'Blood':>12}{'Rust':>12}")
    for name, call in cases.items():
        assert call(blood_side) == call(rust_side), name
        best = {}
        number, _ = timeit.Timer(lambda c=call: c(rust_side)).autorange()
        number = max(1, number // 4)
        for _ in range(9):
            for module in (blood_side, rust_side):
                took = timeit.timeit(lambda c=call, m=module: c(m), number=number) / number
                best[module] = min(took, best.get(module, took))
        print(f"{name:28}{micros(best[blood_side])}{micros(best[rust_side])}")


TEXT = "hello world " * 83_333


def micros(seconds: float) -> str:
    return f"{seconds * 1e6:>9.2f} us"


def edits(rounds: int = 5) -> None:
    import transfuse  # noqa: F401

    sys.path.insert(0, str(HERE))
    import blood_side

    def reload() -> None:
        importlib.reload(blood_side)

    def maturin() -> None:
        command = ["maturin", "develop", "--release", "--quiet"]
        subprocess.run(command, cwd=HERE / "rust", check=True, capture_output=True)

    for name, file, build in (
        ("transfuse: importlib.reload", HERE / "blood_side.blood", reload),
        ("PyO3: maturin develop --release", HERE / "rust/src/lib.rs", maturin),
    ):
        before = file.read_text()
        times = []
        try:
            for i in range(rounds):
                file.write_text(before.replace("* 3.0 - 2.0", f"* 3.0 - 2.{i + 1}"))
                start = time.perf_counter()
                build()
                times.append(time.perf_counter() - start)
        finally:
            file.write_text(before)
            build()
        print(f"{name:34}" + "  ".join(f"{t:.2f}" for t in times) + "  seconds")


if __name__ == "__main__":
    edits() if "--edit" in sys.argv else calls()
