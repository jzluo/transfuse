"""Run Conway's Game of Life in the terminal. Edit life.blood and run this again."""

import random
import time

import transfuse  # noqa: F401

import life  # isort: skip

WIDTH, HEIGHT = 80, 40


def show(cells: bytearray) -> str:
    """Two rows to a line, since a terminal character is about twice as tall as it is wide."""
    rows = [cells[i : i + WIDTH] for i in range(0, len(cells), WIDTH)]
    return "\n".join(
        "".join(" ▀▄█"[top + 2 * bottom] for top, bottom in zip(*pair, strict=True))
        for pair in zip(rows[::2], rows[1::2], strict=True)
    )


def main(generations: int = 300) -> None:
    cells = bytearray(random.choices((0, 1), k=WIDTH * HEIGHT))
    following = bytearray(len(cells))
    print("\033[2J")
    for _ in range(generations):
        print("\033[H" + show(cells))
        life.step(cells, following, WIDTH)
        cells, following = following, cells
        time.sleep(0.05)


if __name__ == "__main__":
    main()
