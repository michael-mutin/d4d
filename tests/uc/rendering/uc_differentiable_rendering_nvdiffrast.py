"""CUDA differentiable rendering interface implemented with nvdiffrast."""

from __future__ import annotations

import math

import torch

from ..uc_object import CubSet
from .uc_differentiable_rendering_common import cubset_to_mesh

DEFAULT_IMAGE_SIZE = (1024, 1024)
DEFAULT_CAMERA_TARGET = (0.0, 1.25, 0.0)
DEFAULT_CAMERA_DISTANCE = 7.0
_CAMERA_FOV_DEGREES = 60.0
_CAMERA_NEAR = 1.0
_CAMERA_FAR = 100.0


def _world_to_clip_matrix(
    reference: torch.Tensor,
    camera_pose: tuple[float | None, float | None],
    image_size: tuple[int, int],
    camera_target: tuple[float, float, float] = DEFAULT_CAMERA_TARGET,
    camera_distance: float = DEFAULT_CAMERA_DISTANCE,
) -> torch.Tensor:
    """Build an OpenGL-convention view-projection matrix matching the UC camera."""
    if camera_pose[0] is None or camera_pose[1] is None:
        raise ValueError("differentiable rendering requires numeric elevation and azimuth")

    elevation, azimuth = torch.deg2rad(reference.new_tensor(camera_pose))
    target = reference.new_tensor(camera_target)
    world_up = reference.new_tensor((0.0, 1.0, 0.0))
    camera_offset = camera_distance * torch.stack(
        (elevation.cos() * azimuth.sin(), elevation.sin(), elevation.cos() * azimuth.cos())
    )
    camera_position = target + camera_offset
    camera_back = torch.nn.functional.normalize(camera_offset, dim=0)
    alternate_up = reference.new_tensor((0.0, 0.0, 1.0))
    right_direction = torch.linalg.cross(world_up, camera_back)
    right_direction = torch.where(
        torch.linalg.vector_norm(right_direction) > 1e-8,
        right_direction,
        torch.linalg.cross(alternate_up, camera_back),
    )
    camera_right = torch.nn.functional.normalize(right_direction, dim=0)
    camera_up = torch.linalg.cross(camera_back, camera_right)

    view = torch.eye(4, dtype=reference.dtype, device=reference.device)
    view[0, :3] = camera_right
    view[1, :3] = camera_up
    view[2, :3] = camera_back
    view[:3, 3] = -(view[:3, :3] @ camera_position)

    height, width = image_size
    focal_length = 1.0 / math.tan(math.radians(_CAMERA_FOV_DEGREES) / 2.0)
    short_side = min(height, width)
    projection = torch.zeros((4, 4), dtype=reference.dtype, device=reference.device)
    projection[0, 0] = focal_length * short_side / width
    projection[1, 1] = focal_length * short_side / height
    projection[2, 2] = -(_CAMERA_FAR + _CAMERA_NEAR) / (_CAMERA_FAR - _CAMERA_NEAR)
    projection[2, 3] = -(2.0 * _CAMERA_FAR * _CAMERA_NEAR) / (_CAMERA_FAR - _CAMERA_NEAR)
    projection[3, 2] = -1.0
    return projection @ view


def _image_dimensions(image_size: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(image_size, int):
        height, width = image_size, image_size
    else:
        if len(image_size) != 2:
            raise ValueError("image_size must be an integer or a (height, width) pair")
        height, width = image_size
    if height <= 0 or width <= 0:
        raise ValueError("image_size must contain positive dimensions")
    return height, width


def render_mesh(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    vertex_colors: torch.Tensor,
    *,
    camera_pose: tuple[float | None, float | None] = (25.0, -60.0),
    image_size: int | tuple[int, int] = DEFAULT_IMAGE_SIZE,
    grayscale: bool = False,
) -> torch.Tensor:
    """Render a mesh as an unlit RGB image or foreground mask with CUDA antialiasing."""
    if vertices.ndim != 2 or vertices.shape[-1] != 3:
        raise ValueError("vertices must have shape (V, 3)")
    if faces.ndim != 2 or faces.shape[-1] != 3:
        raise ValueError("faces must have shape (F, 3)")
    if vertex_colors.shape != vertices.shape:
        raise ValueError("vertex_colors must have the same shape as vertices")
    if faces.dtype not in (torch.int32, torch.int64):
        raise ValueError("faces must have an integer dtype")
    if vertices.device.type != "cuda":
        raise ValueError("nvdiffrast rendering requires CUDA tensors")
    if vertex_colors.device != vertices.device or faces.device != vertices.device:
        raise ValueError("vertices, faces, and vertex_colors must be on the same device")
    if vertices.dtype != torch.float32 or vertex_colors.dtype != torch.float32:
        raise ValueError("nvdiffrast rendering requires float32 vertices and vertex colors")

    height, width = _image_dimensions(image_size)
    if camera_pose[0] is None or camera_pose[1] is None:
        raise ValueError("differentiable rendering requires numeric elevation and azimuth")

    try:
        import nvdiffrast.torch as dr
    except ImportError as error:
        raise RuntimeError(
            "nvdiffrast rendering requires the CUDA backend. Install with "
            "`uv sync --extra nvdiffrast` in a CUDA 13.x environment."
        ) from error

    clip_vertices = torch.cat(
        (
            vertices,
            torch.ones((vertices.shape[0], 1), dtype=vertices.dtype, device=vertices.device),
        ),
        dim=1,
    ) @ _world_to_clip_matrix(vertices, camera_pose, (height, width)).T
    triangles = faces.to(dtype=torch.int32)
    attributes = torch.zeros_like(vertex_colors) if grayscale else vertex_colors

    context = dr.RasterizeCudaContext(device=vertices.device)
    rasterized = dr.rasterize(context, clip_vertices.unsqueeze(0), triangles, resolution=(height, width))
    if isinstance(rasterized, RuntimeError):
        raise rasterized
    rast, _ = rasterized
    interpolated, _ = dr.interpolate(attributes.unsqueeze(0), rast, triangles)
    covered = rast[..., 3:4] > 0
    image = torch.where(covered, interpolated, torch.ones_like(interpolated))
    image = dr.antialias(image, rast, clip_vertices.unsqueeze(0), triangles)[0].flip(0)
    if grayscale:
        return 1.0 - image.mean(dim=-1)
    return image


def render_cubset_differentiable(
    cubset: CubSet,
    camera_pose: tuple[float | None, float | None] = (25.0, -60.0),
    image_size: int | tuple[int, int] = DEFAULT_IMAGE_SIZE,
    *,
    grayscale: bool = False,
) -> torch.Tensor:
    """Create a cuboid mesh and render it through nvdiffrast."""
    vertices, faces, vertex_colors = cubset_to_mesh(cubset)
    return render_mesh(
        vertices,
        faces,
        vertex_colors,
        camera_pose=camera_pose,
        image_size=image_size,
        grayscale=grayscale,
    )


def render_cubset_differentiable_rgb_image(
    cubset: CubSet,
    camera_pose: tuple[float | None, float | None] = (25.0, -60.0),
    image_size: int | tuple[int, int] = DEFAULT_IMAGE_SIZE,
) -> torch.Tensor:
    """Render a cubset as a differentiable RGB image using nvdiffrast."""
    return render_cubset_differentiable(cubset, camera_pose, image_size)


def render_cubset_differentiable_grayscale_image(
    cubset: CubSet,
    camera_pose: tuple[float | None, float | None] = (25.0, -60.0),
    image_size: int | tuple[int, int] = DEFAULT_IMAGE_SIZE,
) -> torch.Tensor:
    """Render a cubset as a differentiable foreground mask using nvdiffrast."""
    return render_cubset_differentiable(cubset, camera_pose, image_size, grayscale=True)
