"""Target scene and differentiably rendered views for 1+7=8 cuboids."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ... import CubSet, render_cubset_differentiable_grayscale_image, render_cubset_differentiable_rgb_image

IMAGE_SIZE = 64
CAMERA_POSES: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),
    (30.0, 45.0),
    (-30.0, 45.0),
    (60.0, 135.0),
    (-60.0, 135.0),
    (20.0, 225.0),
    (45.0, 315.0),
    (-20.0, 315.0),
)


@dataclass(frozen=True)
class MultipleCuboidsTarget:
    """The UC target and its RGB/mask views."""

    cuboids: CubSet
    rgb_images: tuple[torch.Tensor, ...]
    grayscale_images: tuple[torch.Tensor, ...]
    camera_poses: tuple[tuple[float, float], ...]

    @property
    def cuboid(self) -> CubSet:
        """Compatibility name for the single scene object."""
        return self.cuboids


def multiple_cuboids() -> CubSet:
    """Return the equation 1+7=8 as twelve thin cuboids."""
    red = (1.0, 0.0, 0.0)
    green = (0.0, 1.0, 0.0)
    blue = (0.0, 0.0, 1.0)
    gray = (0.5, 0.5, 0.5)
    purple = (0.5, 0.0, 0.5)
    stroke_y = 0.08
    depth_z = 0.06

    def row(
        world_x: float,
        world_y: float,
        half_x: float,
        half_y: float,
        color: tuple[float, float, float],
        angle_degrees: float = 0.0,
    ) -> list[float]:
        return [
            world_x / 2.0,
            (world_y - 1.25) / 2.0,
            0.0,
            half_x / 2.0,
            half_y / 2.0,
            depth_z,
            0.0,
            0.0,
            angle_degrees / 180.0,
            *color,
        ]

    rows: list[list[float]] = []

    # 1: one red vertical cuboid.
    rows.append(row(-1.45, 1.25, 0.09, 0.55, red))

    # +: one horizontal and one vertical blue cuboid.
    rows.append(row(-0.72, 1.25, 0.28, stroke_y, blue))
    rows.append(row(-0.72, 1.25, stroke_y, 0.28, blue))

    # 7: a horizontal green top stroke and a genuinely diagonal green stroke.
    rows.append(row(-0.05, 1.74, 0.31, stroke_y, green))
    rows.append(row(-0.02, 1.43, 0.38, stroke_y, green, angle_degrees=55.0))

    # =: two gray horizontal cuboids.
    rows.append(row(0.58, 1.43, 0.25, stroke_y, gray))
    rows.append(row(0.58, 1.10, 0.25, stroke_y, gray))

    # 8: two purple vertical strokes and three colored horizontal strokes.
    rows.append(row(1.08, 1.42, stroke_y, 0.54, purple))
    rows.append(row(1.48, 1.42, stroke_y, 0.54, purple))
    rows.append(row(1.28, 1.78, 0.20, stroke_y, red))
    rows.append(row(1.28, 1.42, 0.20, stroke_y, green))
    rows.append(row(1.28, 1.06, 0.20, stroke_y, blue))

    params = torch.tensor(rows, dtype=torch.float32)
    if params.shape != (12, 12):
        raise RuntimeError(f"expected 12 cuboids with 12 parameters each, got {tuple(params.shape)}")
    return CubSet(program="A" * 12, params=params)


def make_target(image_size: int = IMAGE_SIZE) -> MultipleCuboidsTarget:
    """Render eight RGB and grayscale target images from spherical camera poses."""
    if not torch.cuda.is_available():
        raise RuntimeError("Multiple Cuboids rendering requires a CUDA device for nvdiffrast.")
    cuboids = multiple_cuboids()
    cuboids = CubSet(cuboids.program, cuboids.params.to(device="cuda"))
    with torch.no_grad():
        rgb_images = tuple(
            render_cubset_differentiable_rgb_image(
                cuboids, pose, image_size
            )
            for pose in CAMERA_POSES
        )
        grayscale_images = tuple(
            (
                render_cubset_differentiable_grayscale_image(
                    cuboids, pose, image_size
                )
                > 0.5
            ).to(torch.float32)
            for pose in CAMERA_POSES
        )
    return MultipleCuboidsTarget(cuboids, rgb_images, grayscale_images, CAMERA_POSES)
