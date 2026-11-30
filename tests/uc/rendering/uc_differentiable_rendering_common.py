"""Backend-independent mesh creation and export helpers for UC objects."""

from __future__ import annotations

from pathlib import Path

import torch

from ..uc_object import CubSet, denormalize_cuboid_params


def cubset_to_mesh(cubset: CubSet) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create differentiable cuboid vertices, faces, and vertex colors."""
    params = denormalize_cuboid_params(cubset.params)
    if params.ndim != 2 or params.shape[1] != 12:
        raise ValueError("CubSet.params must have shape (number_of_cuboids, 12)")
    if len(cubset.program) != params.shape[0]:
        raise ValueError("CubSet.program and CubSet.params must have the same length")

    device, dtype = params.device, params.dtype
    signs = torch.tensor(
        [[x, y, z] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)],
        device=device,
        dtype=dtype,
    )
    face_template = torch.tensor(
        [
            [0, 1, 3],
            [0, 3, 2],
            [4, 6, 7],
            [4, 7, 5],
            [0, 4, 5],
            [0, 5, 1],
            [2, 3, 7],
            [2, 7, 6],
            [0, 2, 6],
            [0, 6, 4],
            [1, 5, 7],
            [1, 7, 3],
        ],
        device=device,
        dtype=torch.int64,
    )

    centers, half_sizes, angles, colors = params[:, :3], params[:, 3:6], params[:, 6:9], params[:, 9:12]
    alpha, beta, gamma = angles.unbind(dim=1)
    zeros = torch.zeros_like(alpha)
    ones = torch.ones_like(alpha)
    rotate_x = torch.stack(
        (
            ones,
            zeros,
            zeros,
            zeros,
            alpha.cos(),
            -alpha.sin(),
            zeros,
            alpha.sin(),
            alpha.cos(),
        ),
        dim=1,
    ).reshape(-1, 3, 3)
    rotate_y = torch.stack(
        (
            beta.cos(),
            zeros,
            beta.sin(),
            zeros,
            ones,
            zeros,
            -beta.sin(),
            zeros,
            beta.cos(),
        ),
        dim=1,
    ).reshape(-1, 3, 3)
    rotate_z = torch.stack(
        (
            gamma.cos(),
            -gamma.sin(),
            zeros,
            gamma.sin(),
            gamma.cos(),
            zeros,
            zeros,
            zeros,
            ones,
        ),
        dim=1,
    ).reshape(-1, 3, 3)
    rotation = rotate_z @ rotate_y @ rotate_x

    vertices = (signs.unsqueeze(0) * half_sizes.unsqueeze(1)) @ rotation.transpose(1, 2) + centers.unsqueeze(1)
    faces = face_template.unsqueeze(0) + 8 * torch.arange(params.shape[0], device=device).view(-1, 1, 1)
    vertex_colors = colors.unsqueeze(1).expand(-1, 8, -1).reshape(-1, 3).clamp(0.0, 1.0)
    return vertices.reshape(-1, 3), faces.reshape(-1, 3), vertex_colors


def write_cubset_obj(cubset: CubSet, path: str | Path) -> None:
    """Write a cubset as a Wavefront OBJ mesh with per-face colors."""
    vertices, faces, vertex_colors = cubset_to_mesh(cubset)
    vertices = vertices.detach().cpu().tolist()
    faces = faces.detach().cpu().tolist()
    vertex_colors = vertex_colors.detach().cpu().tolist()

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as file:
        file.write("# d4d cubset mesh\n")
        for vertex, color in zip(vertices, vertex_colors):
            file.write(
                f"v {vertex[0]:.9g} {vertex[1]:.9g} {vertex[2]:.9g} "
                f"{color[0]:.9g} {color[1]:.9g} {color[2]:.9g}\n"
            )
        for face in faces:
            file.write(f"f {face[0] + 1} {face[1] + 1} {face[2] + 1}\n")
