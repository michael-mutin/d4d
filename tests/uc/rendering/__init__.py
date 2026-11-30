"""Rendering interfaces for union-cuboid objects."""

from .uc_differentiable_rendering import (
    render_cubset_differentiable,
    render_cubset_differentiable_grayscale_image,
    render_cubset_differentiable_rgb_image,
    write_cubset_obj,
)
from .uc_rendering import render_cubset, render_cubset_bw, render_cubset_grayscale_image, render_cubset_rgb_image

__all__ = [
    "render_cubset",
    "render_cubset_bw",
    "render_cubset_grayscale_image",
    "render_cubset_rgb_image",
    "render_cubset_differentiable",
    "render_cubset_differentiable_grayscale_image",
    "render_cubset_differentiable_rgb_image",
    "write_cubset_obj",
]
