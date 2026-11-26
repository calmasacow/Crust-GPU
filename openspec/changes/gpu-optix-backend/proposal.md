## Why

crust renders on the CPU only. A path tracer's work — millions of independent paths
through one acceleration structure — is what GPUs with ray-tracing hardware are built
for, and every current NVIDIA, AMD and Intel discrete GPU has that hardware. The goal is
a GPU backend that is not tied to one vendor in the long run; the only hardware at hand
to test on is NVIDIA (an RTX 5080), so the first backend is CUDA + OptiX, built so the
scene it uploads and the tests that check it serve the backends that follow (HIP/HIPRT
for AMD, Vulkan ray query for Intel and AMD).

## What Changes

- New crate `crust-gpu`. Without features it is vendor-neutral, safe Rust:
  `FlatScene`, the committed scene flattened to `#[repr(C)]` buffers a device uploads
  as-is (world-space triangles with per-vertex shading normals and ray masks, OpenPBR
  base-slab material records, the light sampling tables), and `Unsupported`, the count
  of everything it renders approximately.
- Feature `optix` (off by default; needs `nvcc` and `OPTIX_ROOT`): a megakernel OptiX
  path tracer (`device/kernel.cu`), a C++ host shim (`device/shim.cpp`) and one audited
  FFI call (`crust_gpu::optix::render`).
- `crust-rt`: `Scene::visit_with_normals` — `visit` with each triangle's shading normals
  and ray mask, and spheres, disks and tubes tessellated.
- `crust-core`: `World::visit_with_normals`, `Emissive::has_texture`.
- CLI: `crust render --device <cpu|optix>` (feature `optix` on `crust-render`).

## Impact

- Default builds and CI are unchanged: nothing compiles CUDA without the feature.
- The CPU renderer and its bitwise invariants are untouched. The GPU path is checked by
  tolerance against the CPU (see design.md), never bitwise.
- Adds `unsafe` in one place: the FFI call, behind the feature; `crust-gpu` is
  `deny(unsafe_code)` like `crust-jit`.
