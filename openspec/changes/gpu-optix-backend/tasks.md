## 1. Flat scene (vendor-neutral)

- [x] 1.1 `crust-gpu::FlatScene` from a scene or its parts; `Unsupported` counts.
- [x] 1.2 `crust-rt::Scene::visit_with_normals`: shading normals, ray masks, analytic
      shapes tessellated (winding and area pinned by `tessellation_winds_outward`).
- [x] 1.3 Light tables: emitter power CDF, dome map + 2D table (normalised, tested),
      distant cones.

## 2. OptiX backend

- [x] 2.1 Kernel: OpenPBR base slab, NEE + MIS, Russian roulette, depth cap, clamp.
- [x] 2.2 Host shim: per-mask GAS under one IAS, pipeline, per-sample launches.
- [x] 2.3 FFI layout pinned on both sides.
- [x] 2.4 GPU-vs-CPU tolerance tests (`#[ignore]`, need a GPU): cornellbox, rectlight,
      domelight.

## 3. CLI and docs

- [x] 3.1 `--device`, refusals and approximation warnings.
- [x] 3.2 `site/.../command-line.md`, `docs/architecture.md`.

## 4. Next

- [x] 4.1 openqmc Sobol on the device, keyed by the same `K_*` domains (pinned bitwise
      by `tests/qmc.rs`).
- [x] 4.2 Two-level instancing (GAS per prototype, IAS of placements).
- [x] 4.3 Lobes beyond the base slab.
  - [x] 4.3a Coat: GGX lobe, passage absorption, darkening, emission through it; the
        CPU's `LobePmf` for lobe choice. Verified by `optix::coat` on
        `tests/scenes/openpbr_coat.usda` (coat over metal, tinted coat).
  - [x] 4.3b Fuzz: Zeltner LTC sheen from crust-core's own table
        (`FUZZ_LTC_TABLE`, uploaded as-is), its view-side attenuation of every
        layer beneath and of emission, the coat roughened under it, the CPU's
        fuzz-weighted lobe pmf. Verified by `optix::coat` (velvet and
        fuzz-over-coat spheres in `tests/scenes/openpbr_coat.usda`).
  - [x] 4.3c Transmission: thick (Walter BTDF, per-channel dispersion, the
        interior's Beer-Lambert absorption carried from front face to back) and
        thin-walled (the window's straight transmittance, passed or met by the
        CPU's coin, evaluated exactly on shadow rays). Verified by
        `optix::glass` on `tests/scenes/glass.usda`. A scattering interior
        keeps only its absorption.
- [x] 4.4 `UsdPreviewSurface` textures: every input (`diffuseColor`, `emissiveColor`,
      `metallic`, `roughness`, `opacity`, `ior`, `clearcoat`,
      `clearcoatRoughness`) and the normal map, from the same decoded mips the
      CPU filters (`Texture::levels`, a new hook with a `None` default), UDIM
      or wrapped, trilinear by ray cones (`CRUST_RAY_CONES`), gamut after.
      Verified by `optix::textured` on `samples/usdpreview_textured.usda`.
      Streamed `.tx` and Ptex stay CPU-only (reported, fallback read); cutouts
      and non-`st` charts are ignored (reported).
- [x] 4.5 MaterialX, core BSDFs: the pattern program interpreted on the device
      (`device/mtlx.h`, pinned to crust-mtlx's interpreter over every sample
      program: 244,704 slots, 244,546 bitwise) and the closure tree resolved,
      evaluated and sampled as crust-core's `ResolvedClosure` does
      (`device/closure.h`: diffuse, dielectric, conductor, Schlick, sheen,
      layer/mix/add/multiply, EDFs; BSDL's tables uploaded as-is; 19,152
      value/density pairs agree). End to end: `optix::materialx_basic`,
      `materialx_surfaces` (less its volume sphere), `materialx_emissive`.
  - [x] 4.5b Translucent and Chiang hair leaves, Airy thin films, absorbing
        interior volumes, and subsurface as crust-core's random walk
        (`device/sss.h`: Chiang remap, channel MIS, Dwivedi guiding,
        similarity relation, the walk traced against its own geometry, a white
        Lambertian exit). Closure test: 35,568 pairs over every sample material,
        none refused. End to end: `optix::materialx_subsurface`,
        `optix::materialx_volume_absorption`. Hair renders only on curves,
        which the device does not draw; its lobe is pinned by the closure test.
        A scattering interior still shades grey.
- [ ] 4.6 A second backend on the same `FlatScene` (HIP/HIPRT or Vulkan ray query).
