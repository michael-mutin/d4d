"""Run SRD optimization on the 1+7=8 multiple-cuboid target.

Run from the d4d repository with:
``uv run python -m tests.uc.eval.multiple_cuboids.multiple_cuboids``
"""

from __future__ import annotations

from d4d import OptimizeArgs, optimize

from ...uc_grammar import CubGrammar
from ..util import UCStep
from .multiple_cuboids_target import make_target


def main() -> None:
    target = make_target()
    grammar = CubGrammar(
        rgb_images=target.rgb_images,
        grayscale_images=target.grayscale_images,
        camera_poses=target.camera_poses,
    )
    args = OptimizeArgs(
        n_steps=700,
        lr=0.01,
        propose_every=70,
        w_simplicity=1e-3,
        visualize_every=70,
        seed=0,
    )
    optimize(grammar, args, [UCStep("multiple_cuboids", target=target.cuboids)])


if __name__ == "__main__":
    main()
