from __future__ import annotations

import torch

from .rendering.uc_differentiable_rendering_nvdiffrast import _world_to_clip_matrix


def _clip_point(
    point: tuple[float, float, float],
    pose: tuple[float, float],
    image_size: tuple[int, int],
) -> torch.Tensor:
    reference = torch.zeros(3, dtype=torch.float64)
    matrix = _world_to_clip_matrix(reference, pose, image_size)
    homogeneous = torch.tensor((*point, 1.0), dtype=torch.float64)
    clip = matrix @ homogeneous
    return clip[:3] / clip[3]


def test_nvdiffrast_camera_points_at_scene_target() -> None:
    for pose in ((25.0, -60.0), (0.0, 0.0), (-45.0, 135.0)):
        ndc = _clip_point((0.0, 1.25, 0.0), pose, (128, 128))
        assert torch.allclose(ndc[:2], torch.zeros(2, dtype=torch.float64), atol=1e-12)
        assert torch.isfinite(ndc).all()


def test_nvdiffrast_camera_supports_polar_and_non_square_views() -> None:
    ndc = _clip_point((0.0, 1.25, 0.0), (90.0, 30.0), (64, 128))
    assert torch.allclose(ndc[:2], torch.zeros(2, dtype=torch.float64), atol=1e-12)
    assert torch.isfinite(ndc).all()


def test_nvdiffrast_camera_maps_world_up_to_top_of_image() -> None:
    ndc = _clip_point((0.0, 1.35, 0.0), (0.0, 0.0), (128, 128))
    assert ndc[1] > 0


def test_nvdiffrast_camera_maps_positive_world_x_to_image_right() -> None:
    ndc = _clip_point((0.1, 1.25, 0.0), (0.0, 0.0), (128, 128))
    assert ndc[0] > 0
