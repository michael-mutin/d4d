"""Measure purple-cuboid gradients while optimizing with nvdiffrast.

Run from the d4d repository, for example:

``uv run python -m tests.uc.eval.purple_cuboid.debug_gradients --steps 100``

The script writes one PNG per measured quantity, with one parameter trace per
subplot.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from ...uc_grammar import CubGrammar
from .purple_cuboid_target import make_target

PARAMETER_NAMES = (
    "x", "y", "z", "half_x", "half_y", "half_z",
    "rotation_x", "rotation_y", "rotation_z", "red", "green", "blue",
)
DEFAULT_OUTPUT_DIR = (
    Path(__file__).resolve().parents[2] / "eval_out" / "purple_cuboid_gradients"
)


class DebugPurpleCuboidGrammar(CubGrammar):
    """Cuboid grammar with no rewrite proposals for gradient measurements."""

    def propose(self, obj, budget):
        return []


def measure(
    *,
    target,
    steps: int,
    lr: float,
    optimizer_name: str,
) -> dict[str, np.ndarray]:
    values = np.zeros((4, steps + 1, len(PARAMETER_NAMES)), dtype=np.float64)
    values[3].fill(np.nan)

    with tqdm(
        total=steps + 1,
        desc="Measuring gradients",
        unit="step",
    ) as progress:
        grammar = DebugPurpleCuboidGrammar(
            rgb_images=target.rgb_images,
            grayscale_images=target.grayscale_images,
            camera_poses=target.camera_poses,
        )
        batch = grammar.collate([grammar.initial()]).requires_grad_()
        parameters = batch.parameters()[0]
        optimizer_class = {"Adam": torch.optim.Adam, "SGD": torch.optim.SGD}[optimizer_name]
        optimizer = optimizer_class(batch.parameters(), lr=lr)

        for step in range(steps + 1):
            optimizer.zero_grad()
            mse, bce = grammar.loss_differentiable_components(batch)
            mse_grad = torch.autograd.grad(mse.sum(), parameters, retain_graph=True)[0]
            bce_grad = torch.autograd.grad(bce.sum(), parameters, retain_graph=True)[0]
            total = mse + bce
            total_grad = torch.autograd.grad(total.sum(), parameters, retain_graph=True)[0]

            values[0, step] = mse_grad.detach().cpu().numpy().reshape(-1)
            values[1, step] = bce_grad.detach().cpu().numpy().reshape(-1)
            values[2, step] = total_grad.detach().cpu().numpy().reshape(-1)

            if step < steps:
                before = parameters.detach().clone()
                total.sum().backward()
                optimizer.step()
                values[3, step] = (
                    parameters.detach() - before
                ).cpu().numpy().reshape(-1)

            progress.update(1)

    return {
        "mse_gradient": values[0],
        "bce_gradient": values[1],
        "total_gradient": values[2],
        "update": values[3],
    }


def save_plots(
    measurements: dict[str, np.ndarray],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    labels = {
        "mse_gradient": "RGB-MSE gradient",
        "bce_gradient": "mask-BCE gradient",
        "total_gradient": "total gradient",
        "update": "parameter update",
    }

    for key, label in labels.items():
        data = measurements[key]
        figure, axes = plt.subplots(3, 4, figsize=(16, 11), constrained_layout=True)
        for parameter_index, (axis, parameter_name) in enumerate(zip(axes.flat, PARAMETER_NAMES)):
            axis.plot(data[:, parameter_index])
            axis.set_title(parameter_name)
            axis.set_xlabel("optimization step")
            axis.set_ylabel("value")

        figure.suptitle(f"Purple cuboid: {label}")
        figure.savefig(output_dir / f"{key}.png", dpi=160)
        plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--optimizer", choices=("Adam", "SGD"), default="Adam")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")

    output_dir = args.output_dir.resolve()
    target = make_target()
    measurements = measure(
        target=target,
        steps=args.steps,
        lr=args.lr,
        optimizer_name=args.optimizer,
    )
    save_plots(measurements, output_dir)
    print(f"Saved {len(measurements)} diagnostic grids to {output_dir}")


if __name__ == "__main__":
    main()
