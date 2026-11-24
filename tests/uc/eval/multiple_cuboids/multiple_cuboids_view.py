"""Interactively rotate the 1+7=8 target scene.

Run from the d4d repository with:
``uv run python -m tests.uc.eval.multiple_cuboids.multiple_cuboids_view``
"""

from .multiple_cuboids_target import make_target
from ... import render_cubset


def main() -> None:
    target = make_target()
    render_cubset(target.cuboids, elev=25.0, azim=-60.0, show=True)


if __name__ == "__main__":
    main()
