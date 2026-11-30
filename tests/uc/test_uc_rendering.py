from __future__ import annotations

import torch

from .rendering.uc_rendering import render_cubset_grayscale_image, render_cubset_rgb_image
from .uc_object import CubSet


def test_matplotlib_image_renderers_return_square_images() -> None:
    cubset = CubSet(
        "A",
        torch.tensor([[0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.8, 0.1, 0.6]]),
    )

    rgb_image = render_cubset_rgb_image(cubset)
    grayscale_image = render_cubset_grayscale_image(cubset)

    assert rgb_image.shape[0] == rgb_image.shape[1]
    assert grayscale_image.shape == rgb_image.shape[:2]
