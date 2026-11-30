# UC rendering

Rendering code for union-cuboid objects is grouped here:

- `uc_rendering.py` provides Matplotlib renderers for visualization and target
  images.
- `uc_differentiable_rendering_common.py` builds cuboid meshes and exports
  them as OBJ files.
- `uc_differentiable_rendering_nvdiffrast.py` implements the differentiable
  rasterizer.
- `uc_differentiable_rendering.py` is the public API used by demos and
  evaluation code; it forwards to the nvdiffrast implementation.
- The Matplotlib image helpers return square images to match the
  differentiable renderer's aspect ratio.

## nvdiffrast behavior

The renderer accepts the existing spherical camera pose `(elevation, azimuth)`
in degrees. It builds an OpenGL-style view/projection matrix while preserving
the camera target `(0, 1.25, 0)`, distance `7.0`, 60-degree field of view, and
short-side aspect handling. Since nvdiffrast returns bottom-up images, output
is flipped vertically for the top-down layout used by the loss code.

PyTorch3D's `blur_radius` has no direct nvdiffrast equivalent: nvdiffrast
performs point rasterization followed by edge antialiasing. It smooths triangle
boundaries and provides visibility gradients but does not support a
configurable soft-fragment radius. The public nvdiffrast API therefore has no
`blur_radius` argument.

## Installation

Use `uv sync --extra nvdiffrast` (add `--extra dev` for development tools).
The extra selects CUDA 13.0 PyTorch wheels and builds nvdiffrast against that
PyTorch installation. It requires an NVIDIA GPU/driver and a CUDA 13.x toolkit
with `nvcc` on `PATH`.

nvdiffrast is distributed under [NVIDIA's separate source code license](https://github.com/NVlabs/nvdiffrast/blob/main/LICENSE.txt).

## References

- [nvdiffrast documentation](https://nvlabs.github.io/nvdiffrast/)
- [nvdiffrast installation instructions](https://github.com/NVlabs/nvdiffrast#readme)
- [PyTorch3D camera documentation](https://pytorch3d.org/docs/cameras)
- [PyTorch3D blur radius semantics](https://github.com/facebookresearch/pytorch3d/blob/main/pytorch3d/renderer/mesh/rasterizer.py)
