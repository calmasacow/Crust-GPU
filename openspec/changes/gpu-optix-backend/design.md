## Context

The integrator (`tracer/path.rs`) is an iterative, heap-backed recurrence over
`Arc<dyn Material>`, lazy texture caches behind locks and nested `Arc<Scene>`
instances: none of it runs on a GPU as written. What does port is the shape of the
problem — the kernel's Embree-style `intersect`/`occluded` seam, the closed light and
OpenPBR math — so the backend is a second, reduced-feature renderer beside the CPU one,
not a port of it.

## Decisions

**OptiX first, behind a vendor-neutral seam.** Only NVIDIA hardware is available to
test on. OptiX is the fastest path there and brings hardware BVH builds and traversal.
What stays vendor-neutral is `FlatScene` (plain data, no CUDA) and the device code's
dialect: plain CUDA C++ outside the OptiX entry points, which HIP compiles nearly
unchanged. wgpu / Vulkan ray query was weighed as the cross-vendor first step and
deferred: its ray query is still experimental, and no non-NVIDIA card is at hand to
validate it.

**A C++ shim, one FFI call.** The host side (context, GAS/IAS, pipeline, SBT, launch)
is ~250 lines of C++ against OptiX's own headers, behind one `extern "C"` function, so
the Rust crate carries one `unsafe` block and no bindgen. The OptiX headers are NVIDIA's
licence and are not vendored: `OPTIX_ROOT` names them (the SDK or
github.com/NVIDIA/optix-dev).

**Layouts pinned on both sides.** `device/shared.h` and `crust_gpu::scene` describe the
same structs; C `static_assert`s and a Rust `offset_of!` test pin their sizes and the
FFI struct's offsets. A slice is a struct on both sides (`{ptr, len}`), so both pad it
alike — the first version declared it as two loose fields in C and the two sides
disagreed by 8 bytes.

**Two-level instancing, masks as instances.** `crust_rt::Scene::walk_instances` hands
the scene out as OptiX wants it: the top level's own pieces in world space, each distinct
inner scene once in its own space (nested instances baked into it), then every top-level
placement — prototype key, transform at shutter open, ray mask, hit-id rule. `FlatScene`
stores the top level's triangles first, then each prototype's once; every mask run of
either is a GAS, and each `GpuInstance` places one run under the IAS with OptiX's
visibility mask set to the run's mask ANDed with the placement's. A hit reports
`(instanceId, primitiveIndex)`; the kernel's `trace` reads the instance and resolves the
material by `InstanceHitId`'s rule (`id_offset + inner`, else `geom_id`, else the
triangle's own), so a multi-material prototype keeps its materials as the flattened
version did, and transforms the triangle into world space (normals by the signed
cofactor). Prototype charts are read under the first placement's ids; per placement
only `uv_density` changes, by `uv_scale` (the inverse ratio of `cbrt|det|`).
Emitters stay world-space: a placement that resolves to any emitting material is baked
into the top level instead, so the light tables (`emitters`, `tri_pmf`) index only
top-level triangles and NEE never needs an instance transform. nested_instancing stores
80,668 triangles for the 354,904 it places (`instances_reassemble_the_flattened_world`
pins placed ≡ flattened, triangle and material, on cornellbox, instancing and
nested_instancing). Nested levels are baked into their top-level prototype: one IAS
level, not OptiX's IAS-of-IAS.

**Analytic shapes tessellated.** Spheres (128 × 64), disks and tubes arrive as triangles
with exact outward normals from `visit_with_normals`; the sphere's area is within 0.1%.
At 64 × 32 the 0.3% area deficit of rectlight.usda's ball showed once the GPU's noise
matched the CPU's: relMSE 1.6e-5 against a 1.05e-5 floor; at 128 it is 1.04e-5.
Light *sampling* uses the same triangles (uniform area sampling, power-weighted), so a
sphere light's NEE and its bounce hits agree by construction; the CPU's solid-angle
sphere sampler is noise-only better.

**The CPU's sampler, transcribed.** `device/qmc.h` is openqmc-rs 0.2.4's Owen-scrambled
Sobol (`SamplerKind::Sobol`, the default) — state, domain tree, draws — compiled for
the device and for the host; `tests/qmc.rs` pins the host copy to the Rust crate bit
for bit over 630 (pixel, frame, sample, domain path) cases. The kernel derives its
domains as `tracer/path.rs` does (`K_CAMERA`, `K_PATH` → vertex index → `K_NEE`,
`K_BSDF`, `K_RR`, and the 256×256 tile domain at the root), so a GPU sample uses the
numbers the CPU's would. The images still differ per sample — the BSDF's lobe choice,
the light pick's distribution and f32 rounding differ — but the noise *level* now
matches: on cornellbox the GPU's render-to-render relMSE fell from 1.08e-3 (PCG) to
3.5e-4, the CPU's own.

**Textures: the CPU's own mips.** `crust_mtlx::Texture` gained `levels()`, default
`None`: a texture that holds its mip chain resident hands it over decoded to exactly
what `eval` blends — linear RGBA before the gamut — and crust-assets' `UvTexture`
implements it from the very tiles it samples. The kernel repeats `trilinear` (level
from the footprint's texel count, bilinear taps clamped at the edges, rows top-down),
UDIM addressing and the gamut, and tracks ray cones as `tracer/mod.rs` does (primary
`pixel_span`, `footprint_width`'s grazing floor, `lobe_spread` per bounce), so the
filter width — and the image — match. The first test of it passed spuriously: the
test loaded scenes without an asset loader, both sides read every texture's fallback,
and only adding the normal map moved anything; the tests load through
`FileAssets` now.

**MaterialX: the CPU's interpreter and closure evaluator, on the device.** A
material's `Program` (crust-mtlx) is laid out as fixed-size op records and run per
hit by `device/mtlx.h`, a transcription of `apply.rs` op for op; the closure tree it
feeds is walked (with an explicit stack, not recursion) into at most eight prepared
leaves and evaluated and sampled by `device/closure.h`, a transcription of
`closure/mod.rs` and its BSDL lobes, BSDL's energy tables uploaded unchanged. Both
headers compile for the host as well, where `tests/mtlx.rs` pins them to the CPU
code at the level of slots and of `(value, pdf)` toward a sphere of directions,
before any image is compared. Generating CUDA per material through NVRTC was the
alternative; an interpreter is one kernel for every material, and the programs are
short (the largest sample's is 18 slots).

**The integrator mirrors `trace_path` for its subset.** `max_depth` scattering
vertices; the segment after the last collects surface emission but never the
background; Russian roulette from vertex 3 with a 0.05 floor; one light sample per
vertex; power-heuristic MIS on every light with a bounce-side twin (an infinite light
sampled at the last vertex has none, so it keeps full weight); `--indirect-clamp`
applied to everything past the primary vertex. BSDF: EON diffuse, isotropic GGX
dielectric specular and F82-tint metal, sampled by a specular/diffuse mix with VNDF.
Lights: emitter triangles by power, the dome baked to a 1024×512 lat-long map with a 2D
piecewise-constant table, distant lights as uniform cones.

## Verification

GPU and CPU renders of the same scene, both unbiased, cannot match bitwise (different
samples, FMA contraction). The test renders each side twice with different seeds: two
independent unbiased estimates differ by `σ²_gpu + σ²_cpu` per pixel on average, and
each side's two renders measure twice its own variance, so the cross error must sit at
the mean of the two floors. A bias, a misplaced image or a wrong MIS weight puts it
orders of magnitude above. Measured on an RTX 5080 (128×96, `--indirect-clamp 0`):

| scene | relMSE GPU–CPU | expected (noise) | frame mean GPU / CPU |
|-------|----------------|------------------|----------------------|
| cornellbox (dome, 1024 spp) | 3.14e-4 | 3.50e-4 | 0.55556 / 0.55559 |
| rectlight (rect light, 512 spp) | 9.95e-6 | 1.02e-5 | 0.05950 / 0.05951 |
| nested_instancing (512 spp) | 2.89e-5 | 4.92e-5 | (0.77111, 0.78785, 0.74441) / (0.77113, 0.78786, 0.74442) |
| usdlux (cone, focus, IES, textured rect; 128×72, 512 spp) | 1.53e-2 | 1.48e-2 | (0.23004, 0.15534, 0.12424) / (0.23015, 0.15543, 0.12428) |
| materialx_cutout (leaf-card mask, translucent ghost; 128×72, 512 spp) | 3.58e-3 | 4.15e-3 | (0.42463, 0.42636, 0.44787) / (0.42493, 0.42660, 0.44803) |
| domelight (HDRI + sun, 512 spp) | 4.80e-3 | 3.97e-2 | (0.8504, 0.7919, 0.7470) / (0.8519, 0.7933, 0.7481) |
| openpbr_coat (coat, fuzz, metal; 512 spp) | 2.50e-4 | 3.89e-4 | (1.0997, 0.6258, 0.6263) / (1.0998, 0.6258, 0.6263) |
| usdpreview_textured (UDIM, EXR, masks, normal map; 512 spp) | 1.07e-5 | 2.19e-4 | (0.36755, 0.25849, 0.26327) / (0.36756, 0.25849, 0.26327) |
| materialx_basic (layered dielectric, conductor, mix, images; 512 spp) | 1.03e-5 | 2.46e-4 | (0.35089, 0.25987, 0.34010) / (0.35086, 0.25985, 0.34008) |
| materialx_surfaces less its volume (OpenPBR, standard, glTF; 512 spp) | 1.34e-2 | 1.84e-2 | (0.8763, 0.8692, 0.9384) / (0.8759, 0.8682, 0.9373) |
| materialx_emissive (EDFs found by bounces; 512 spp) | 9.86e-3 | 9.95e-3 | (2.5950, 1.9017, 1.1135) / (2.5945, 1.9014, 1.1134) |
| materialx_subsurface (random-walk skin, marble, jade; 1024 spp) | 1.07e-3 | 2.63e-3 | (0.4706, 0.5047, 0.4828) / (0.4707, 0.5050, 0.4829) |
| materialx_surfaces with its absorbing ruby (512 spp) | 1.82e-2 | 3.04e-2 | (0.8561, 0.8088, 0.8782) / (0.8562, 0.8083, 0.8777) |
| glass (thick, dispersive, thin pane; 1024 spp) | 5.87e-4 | 9.33e-4 | (0.6254, 0.4716, 0.3588) / (0.6243, 0.4712, 0.3590) |

Speed, CLI end to end at 2048 spp with adaptive sampling off on the CPU (wall clock of
the render phase; single runs, so indicative only), with every lobe and the openqmc
sampler in the kernel: cornellbox 640×360, 1.02 s on the GPU vs 17.7 s on 32 CPU
threads (17×); domelight 480×270, 0.50 s vs 6.3 s (13×); glass 320×180, 0.66 s vs 5.9 s
(9×). The first measurement, before the sampler and lobes, was 0.70 s / 0.40 s: Sobol
and the fuller BSDF cost ~30%, the price of matching the CPU's noise per sample.

## Known gaps

- Materials: OpenPBR's base slab, coat, fuzz, transmission and emission;
  `UsdPreviewSurface` with its textures and normal map; MaterialX with every
  BSDF leaf, thin films, subsurface and absorbing interiors. Native OpenPBR
  drops subsurface and thin film (MaterialX keeps them), and its scattering
  transmission interior keeps only its absorption. A MaterialX material whose
  interior scatters shades grey, as does one whose program needs more than 128
  slots; MaterialX curves and primvars read their defaults; anisotropy is ignored (isotropic GGX at the authored roughness);
  Ptex, streamed `.tx` and procedural textures read their fallbacks.
- Geometry: one instance level — a nested prototype is baked into its top-level one, so
  a deeply nested scene stores more than the CPU does (IAS-of-IAS is the fix). Emitting
  placements are baked to world space (an instanced light field costs its full count).
  No motion blur, no curves, no displacement beyond what import bakes. Cutouts
  (OpenPBR / preview constant opacity, a MaterialX opacity program) are passed by
  a coin on paths and attenuate shadow rays by `1 − opacity`, as on the CPU; a
  `UsdPreviewSurface` textured opacity mask is still ignored (reported).
- Every `--device optix` run pays ~330 MiB of host RSS for the CUDA context and the
  driver's OptiX module, whatever the scene.
- Lights: light linking ignored. Shaping (focus, cone, IES) and `RectLight`
  textures are evaluated as `lux.rs` does (`GpuShape`, `shape_factor`), and a
  shaped light is selected by its shaped power (`Light::power`), but still
  sampled by area, not by its cone, so a narrow spot is noisier than on the CPU
  (usdlux: GPU noise floor 2.2e-2 against the CPU's 6.7e-3); the dome is
  resampled onto the largest dome map's own grid (texel for texel with
  the CPU for one unrotated map; several or rotated domes are resampled
  nearest-texel), and a constant dome alone takes 1024 × 512.
- Subsurface walks diverge: one thread walks hundreds of steps while its warp
  waits. materialx_subsurface renders in 1.38 s on the GPU against 0.76 s on
  the CPU at 1024 spp. A wavefront split (walks queued and run as their own
  launch) is the fix.
- Transmission interiors don't nest: a path inside one glass ignores a second
  glass's front face rather than tracking an enclosure stack.
- Output: beauty only (no AOVs, no light path expressions, no region), no adaptive
  sampling, no guiding, no volumes, no progressive preview.
- One launch per sample with a host round-trip for the sample index; fine at these
  sizes, measurable at low spp on large frames.
