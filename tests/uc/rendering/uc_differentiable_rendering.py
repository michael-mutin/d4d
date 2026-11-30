"""Differentiable rendering API backed by nvdiffrast."""

from .uc_differentiable_rendering_common import cubset_to_mesh, write_cubset_obj
from .uc_differentiable_rendering_nvdiffrast import (
    DEFAULT_CAMERA_DISTANCE,
    DEFAULT_CAMERA_TARGET,
    DEFAULT_IMAGE_SIZE,
    render_cubset_differentiable,
    render_cubset_differentiable_grayscale_image,
    render_cubset_differentiable_rgb_image,
    render_mesh,
)

__all__ = [
    "DEFAULT_CAMERA_DISTANCE",
    "DEFAULT_CAMERA_TARGET",
    "DEFAULT_IMAGE_SIZE",
    "cubset_to_mesh",
    "render_cubset_differentiable",
    "render_cubset_differentiable_grayscale_image",
    "render_cubset_differentiable_rgb_image",
    "render_mesh",
    "write_cubset_obj",
]
