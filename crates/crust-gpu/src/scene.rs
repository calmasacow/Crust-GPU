use bytemuck::{Pod, Zeroable};
use crust_core::{Camera, Light, LightKind, LightList, Scene, Vec3A, World};
use std::f32::consts::{PI, TAU};

/// One world-space triangle: positions, per-vertex shading normals (the
/// face normal three times on a mesh without them), the material table
/// index, and the ray mask it was attached with (`crust_rt::RayMask` bits:
/// camera 1, shadow 2, indirect 4), its UV chart corners and density.
/// `#[repr(C)]`: the device reads the same 112 bytes (`device/shared.h`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GpuTriangle {
    pub p: [[f32; 3]; 3],
    pub n: [[f32; 3]; 3],
    pub material: u32,
    pub mask: u32,
    /// The chart's corners in vertex order (zero without one).
    pub uv: [[f32; 2]; 3],
    /// Chart units per world unit (`World::uv_density`): turns a ray cone's
    /// footprint into a texture width. 0 reads as point-sample.
    pub uv_density: f32,
    pub _pad: f32,
}

/// One OptiX instance (`device/shared.h`): triangles `[first, first + count)`
/// placed by `xf`, a hit on them naming its material by the placement's
/// rule — `id_offset + triangle.material` when `id_offset` is not
/// [`NO_ID`], else `geom_id` when that is not, else the triangle's own
/// (`crust_rt::InstanceHitId`'s three cases). The top level's own
/// triangles are instances too, `identity`, one per ray-mask run.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GpuInstance {
    /// Local-to-world, row-major 3×4 (OptiX's `OptixInstance::transform`).
    pub xf: [[f32; 4]; 3],
    pub first: u32,
    pub count: u32,
    /// The OptiX visibility mask: the run's `RayMask` and the placement's.
    pub mask: u32,
    pub geom_id: u32,
    pub id_offset: u32,
    /// Non-zero: `xf` is the identity, the triangles already world-space.
    pub identity: u32,
    /// Turns a prototype triangle's local `uv_density` into world units:
    /// `1 / cbrt|det|` of `xf` (hydra's `placement_scale`), 1 at the top.
    pub uv_scale: f32,
    pub _pad: u32,
}

/// A UsdLux light's directional and positional factors (`lux.rs`
/// `Shaping::factor`, `RectTexture::at`), multiplied into its surface's
/// emission. Tables live in [`FlatLights::shape_data`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct GpuShape {
    pub axis: [f32; 3],
    /// ≤ 0: no focus.
    pub focus: f32,
    pub focus_tint: [f32; 3],
    /// Radians; π or more: no cone.
    pub cone_angle: f32,
    pub cone_softness: f32,
    /// IES: `angle_scale`, `1 / norm` (0: the profile emits nothing),
    /// `n_v`, `n_h`, and where its polar angles start in `shape_data`
    /// (azimuths follow, then `intensity[h][v]`); `n_v == 0`: no IES.
    pub ies_angle_scale: f32,
    pub ies_inv_norm: f32,
    pub ies_n_v: u32,
    pub ies_n_h: u32,
    pub ies_first: u32,
    /// World → light-local, row-major (columns of `Mat3A` as rows' entries).
    pub world_to_light: [[f32; 3]; 3],
    /// Texture: RGB texels at `tex_first` in `shape_data`, `tex_w × tex_h`
    /// (0: none), read at `(p − origin)·dual_u`, `1 − (p − origin)·dual_v`.
    pub tex_w: u32,
    pub tex_h: u32,
    pub tex_first: u32,
    pub origin: [f32; 3],
    pub dual_u: [f32; 3],
    pub dual_v: [f32; 3],
}

/// "None" in [`GpuInstance::geom_id`] / [`GpuInstance::id_offset`].
pub const NO_ID: u32 = u32::MAX;

/// Emits only toward the outward (winding) side.
pub const MAT_ONE_SIDED: u32 = 1;
/// A bounce ray passes through after collecting its emission
/// (`World::is_transparent_emitter`).
pub const MAT_TRANSPARENT: u32 = 2;
/// A plain emitter: black BSDF, a path ends on it.
pub const MAT_EMITTER_ONLY: u32 = 4;

/// The OpenPBR parameters the device integrator shades. A subset by design:
/// anything a scene authors beyond it is reported in
/// [`FlatScene::unsupported`], never silently dropped.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct GpuMaterial {
    pub base_color: [f32; 3],
    pub base_weight: f32,
    pub specular_color: [f32; 3],
    pub base_metalness: f32,
    pub emission: [f32; 3], // emission_color * emission_luminance
    pub specular_roughness: f32,
    pub specular_ior: f32,
    pub specular_weight: f32,
    pub base_diffuse_roughness: f32,
    pub flags: u32,
    pub coat_color: [f32; 3],
    pub coat_weight: f32,
    pub coat_roughness: f32,
    pub coat_ior: f32,
    pub coat_darkening: f32,
    pub fuzz_weight: f32,
    pub fuzz_color: [f32; 3],
    pub fuzz_roughness: f32,
    pub transmission_color: [f32; 3],
    pub transmission_weight: f32,
    /// Per-channel interior IORs (`transmission_iors`): all `specular_ior`
    /// without dispersion.
    pub transmission_iors: [f32; 3],
    /// Beer-Lambert extinction of the interior (`Medium::from_transmission`,
    /// σₐ + σₛ per unit length); zero at `transmission_depth` 0, where the
    /// colour tints the interface instead.
    pub interior_sigma_t: [f32; 3],
    /// Non-zero: dispersion on, sample a channel's IOR.
    pub dispersion: u32,
    /// Textured inputs `[first_input, first_input + n_inputs)` in
    /// [`FlatTextures::inputs`], applied over the constants at each hit.
    pub first_input: u32,
    pub n_inputs: u32,
    /// Index into [`FlatScene::mtlx`]'s materials; `u32::MAX` for none.
    pub mtlx: u32,
    /// Index into [`FlatLights::shapes`] for a shaped or textured light's
    /// surface; `u32::MAX` for none.
    pub shape: u32,
    /// `1 − geometry_opacity`: 0 opaque (the default), up to 1 absent.
    pub transparency: f32,
}

/// A thin-walled transmissive sheet: straight through, no interior.
pub const MAT_THIN_WALLED: u32 = 8;

/// One mip level of one tile: where its texels start in
/// [`FlatTextures::texels`], and its size.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct GpuLevel {
    pub offset: u32,
    pub width: u32,
    pub height: u32,
    pub _pad: u32,
}

/// One tile of a texture: its UDIM number and its levels
/// `[first_level, first_level + n_levels)` in [`FlatTextures::levels`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct GpuTile {
    pub number: u32,
    pub first_level: u32,
    pub n_levels: u32,
    pub _pad: u32,
}

/// One texture: tiles `[first_tile, first_tile + n_tiles)`, UDIM or a
/// single wrapping image, and the gamut into the working space applied
/// after filtering (identity flagged by `has_gamut = 0`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct GpuTexture {
    pub first_tile: u32,
    pub n_tiles: u32,
    pub tiled: u32,
    pub has_gamut: u32,
    /// Row-major 3×3, each row padded to 4.
    pub gamut: [[f32; 4]; 3],
}

/// A `UsdPreviewSurface` textured input (`preview_surface::UvInput`) and
/// the OpenPBR field it writes (`preview_surface::Target`, as `target`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct GpuTexInput {
    pub scale: [f32; 4],
    pub bias: [f32; 4],
    pub fallback: [f32; 4],
    /// Index into [`FlatTextures::textures`]; `u32::MAX` for none (the
    /// fallback alone).
    pub texture: u32,
    pub target: u32,
    /// 0 r, 1 g, 2 b, 3 a, 4 rgb.
    pub output: u32,
    /// Per axis: 0 repeat, 1 clamp, 2 mirror, 3 black.
    pub wrap: [u32; 2],
    pub tiled: u32,
    pub _pad: [u32; 2],
}

/// One MaterialX material on the device: its program's ranges in
/// [`FlatMtlx`]'s pools, and its closure tree's.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct GpuMtlx {
    pub first_const: u32,
    pub n_consts: u32,
    pub first_op: u32,
    pub n_ops: u32,
    pub root: u32,
    pub first_node: u32,
    pub first_emission: u32,
    pub n_emission: u32,
    pub thin_walled: u32,
    pub can_emit: u32,
    /// The interior volume's absorption slot; `u32::MAX` for none.
    pub absorption: u32,
    /// The program's opacity slot (a cutout); `u32::MAX` for none.
    pub opacity: u32,
}

/// Every MaterialX material the device shades, pooled. Node, op and slot
/// indices inside a material stay its own; the kernel offsets them.
#[derive(Debug, Default)]
pub struct FlatMtlx {
    pub materials: Vec<GpuMtlx>,
    pub consts: Vec<crate::mtlx::MxVal>,
    pub ops: Vec<crate::mtlx::MxOp>,
    pub imms: Vec<crate::mtlx::MxImm>,
    pub nodes: Vec<crate::mtlx::MxNode>,
    pub emission: Vec<crate::mtlx::MxEmission>,
    /// The most slots any one material's program fills.
    pub max_slots: usize,
}

/// The slots a device program may fill (`device/kernel.cu` `MX_MAX_SLOTS`).
pub const MX_MAX_SLOTS: usize = 128;

/// [`GpuTexInput::target`] for a `UsdPreviewSurface` normal map (after the
/// eight `preview_surface::Target`s).
pub const NORMAL_MAP: u32 = 8;

/// Every texture the device samples, flattened.
#[derive(Debug, Default)]
pub struct FlatTextures {
    pub texels: Vec<[f32; 4]>,
    pub levels: Vec<GpuLevel>,
    pub tiles: Vec<GpuTile>,
    pub textures: Vec<GpuTexture>,
    pub inputs: Vec<GpuTexInput>,
}

impl FlatTextures {
    /// Appends one texture's tiles and levels; its index.
    fn add(&mut self, t: &crust_core::TextureLevels) -> u32 {
        let first_tile = self.tiles.len() as u32;
        for tile in &t.tiles {
            let first_level = self.levels.len() as u32;
            for l in &tile.levels {
                self.levels.push(GpuLevel {
                    offset: self.texels.len() as u32,
                    width: l.width,
                    height: l.height,
                    _pad: 0,
                });
                self.texels.extend_from_slice(&l.rgba);
            }
            self.tiles.push(GpuTile {
                number: tile.number,
                first_level,
                n_levels: tile.levels.len() as u32,
                _pad: 0,
            });
        }
        let g = t
            .gamut
            .unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        self.textures.push(GpuTexture {
            first_tile,
            n_tiles: t.tiles.len() as u32,
            tiled: u32::from(t.tiled),
            has_gamut: u32::from(t.gamut.is_some()),
            gamut: g.map(|r| [r[0], r[1], r[2], 0.0]),
        });
        self.textures.len() as u32 - 1
    }
}

/// A distant light: a uniform cone about `dir` (toward the light).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct GpuDistant {
    pub dir: [f32; 3],
    pub cos_max: f32,
    pub radiance: [f32; 3],
    pub pdf: f32,
}

/// What a device backend cannot render yet, counted so a host refuses the
/// scene (or warns) instead of rendering something plausible and wrong.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Unsupported {
    /// Geometries whose material the device cannot shade — a MaterialX one
    /// with an interior volume that scatters, or more slots than the device
    /// holds: shaded as the default grey.
    pub materials: usize,
    /// Curves: dropped. (Spheres, disks and tubes arrive tessellated.)
    pub non_triangles: usize,
    /// OpenPBR lobes set that `GpuMaterial` does not carry: subsurface,
    /// thin-film, and a transmission interior that scatters (its absorption
    /// is kept). Base slab, coat, fuzz and transmission it does.
    pub lobes: usize,
    /// An orthographic or depth-of-field camera: rendered as a pinhole.
    pub camera: bool,
    /// Moving geometry: rendered at shutter open.
    pub motion: bool,
    /// Textures the device cannot take (streamed `.tx`, Ptex, procedural):
    /// their inputs read their fallback.
    pub textures: usize,
    /// `UsdPreviewSurface` textured cutout masks or non-`st` charts: ignored
    /// (a constant opacity is a cutout the device takes).
    pub preview_extras: usize,
}

impl Unsupported {
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

/// The scene's lights as the device samples them: one light-selection
/// distribution over {all emissive triangles, the dome, each distant light},
/// each with its own sampler, MIS'd per light against BSDF sampling.
#[derive(Debug, Default)]
pub struct FlatLights {
    /// Emissive triangle indices, and the CDF over them by power
    /// (`len + 1` entries, `0 … 1`).
    pub emitters: Vec<u32>,
    pub emitter_cdf: Vec<f32>,
    /// Per triangle: its selection probability within the emitters, 0 for
    /// one that emits nothing. What a bounce hit's MIS weight reads.
    pub tri_pmf: Vec<f32>,
    /// Every dome summed into one lat-long RGB map (`environment.rs`
    /// convention), `env_w × env_h`; empty when there is none.
    pub env: Vec<[f32; 3]>,
    pub env_w: usize,
    pub env_h: usize,
    /// Row-major piecewise-constant sampling tables over `env`: marginal CDF
    /// over rows (`env_h + 1`), conditional CDF per row (`env_h × (env_w+1)`),
    /// and each texel's density in (u, v) (`env_w × env_h`).
    pub env_marginal: Vec<f32>,
    pub env_conditional: Vec<f32>,
    pub env_pdf_uv: Vec<f32>,
    pub distant: Vec<GpuDistant>,
    /// Shaped and textured lights' factors, and the floats their IES tables
    /// and texels take.
    pub shapes: Vec<GpuShape>,
    pub shape_data: Vec<f32>,
    /// Selection probabilities: the emitters as one light, then each light
    /// at infinity (the dome first when there is one).
    pub p_emitters: f32,
    pub p_infinite: f32,
}

#[derive(Debug, Default)]
pub struct FlatScene {
    /// The top level's own triangles in world space, then each instanced
    /// prototype's once in its own space (its `material` the inner id the
    /// placement's rule resolves). Only the top level's are emitters.
    pub triangles: Vec<GpuTriangle>,
    /// How many of [`FlatScene::triangles`] are the top level's (world space).
    pub top_triangles: usize,
    /// What the device traces: every run of [`FlatScene::triangles`] placed.
    pub instances: Vec<GpuInstance>,
    pub textures: FlatTextures,
    pub mtlx: FlatMtlx,
    /// Indexed by `geom_id`.
    pub materials: Vec<GpuMaterial>,
    pub lights: FlatLights,
    /// Pinhole camera: `origin`, lower-left corner, horizontal, vertical,
    /// so a ray through raster `(u, v)` is `llc + u·h + v·v − origin`.
    pub camera: [[f32; 3]; 4],
    pub unsupported: Unsupported,
}

// ponytail: the dome is resampled at a fixed size, nearest-texel, so a map
// finer than this loses detail. Upload the dome's own texels (and one table
// per dome) when large HDRIs target the GPU.
/// The dome grid when no dome brings a map of its own (constant domes).
pub const ENV_W: usize = 1024;
pub const ENV_H: usize = 512;

const LUMA: [f32; 3] = [0.2126, 0.7152, 0.0722];

fn luminance(c: [f32; 3]) -> f32 {
    c[0] * LUMA[0] + c[1] * LUMA[1] + c[2] * LUMA[2]
}

impl FlatScene {
    // ponytail: triangle soup (no index buffers), and one instance level:
    // nested instances are baked into their top-level prototype. Go
    // multi-level (OptiX's IAS-of-IAS) when a nested scene outgrows memory.
    pub fn from_scene(scene: &Scene) -> Self {
        Self::from_view(&scene.camera, &scene.world, &scene.lights)
    }

    /// [`FlatScene::from_scene`] from the parts a host holds once it has
    /// taken the scene apart.
    pub fn from_view(camera: &Camera, world: &World, lights: &LightList) -> Self {
        let mut out = FlatScene::default();
        let ids = 0..world.count() as u32;
        // A texture shared by many inputs is uploaded once: keyed by its
        // `Arc`'s address, kept alive by the world for this call.
        let mut seen = std::collections::HashMap::new();
        for id in ids.clone() {
            let mat = world.material(id);
            let preview = mat.as_preview_surface();
            out.materials
                .push(match mat.as_openpbr().or(preview.map(|p| p.base())) {
                    Some(m) => {
                        let lobes = [m.subsurface_weight, m.thin_film_weight];
                        // ponytail: a scattering interior (murky glass, honey) is
                        // dropped to its absorption alone; add free-flight sampling
                        // in the device integrator when one targets the GPU.
                        let interior = crust_core::Medium::from_transmission(
                            m.transmission_color,
                            m.transmission_depth,
                            m.transmission_scatter,
                            m.transmission_scatter_anisotropy,
                        );
                        if m.transmission_weight > 0.0 && interior.is_scattering() {
                            out.unsupported.lobes += 1;
                        }
                        let iors = dispersive_iors(
                            m.specular_ior,
                            m.transmission_dispersion_abbe_number,
                            m.transmission_dispersion_scale,
                        );
                        // Anisotropy is dropped too, but counts as no lobe.
                        out.unsupported.lobes += lobes.iter().filter(|w| **w > 0.0).count();
                        GpuMaterial {
                            base_color: m.base_color.into(),
                            base_weight: m.base_weight,
                            specular_color: m.specular_color.into(),
                            base_metalness: m.base_metalness,
                            emission: (m.emission_color * m.emission_luminance).into(),
                            specular_roughness: m.specular_roughness,
                            specular_ior: m.specular_ior,
                            specular_weight: m.specular_weight,
                            base_diffuse_roughness: m.base_diffuse_roughness,
                            flags: 0,
                            coat_color: m.coat_color.into(),
                            coat_weight: m.coat_weight,
                            coat_roughness: m.coat_roughness,
                            coat_ior: m.coat_ior,
                            coat_darkening: m.coat_darkening,
                            fuzz_weight: m.fuzz_weight,
                            fuzz_color: m.fuzz_color.into(),
                            fuzz_roughness: m.fuzz_roughness,
                            transmission_color: m.transmission_color.into(),
                            transmission_weight: m.transmission_weight,
                            transmission_iors: iors,
                            interior_sigma_t: (interior.sigma_a + interior.sigma_s).into(),
                            dispersion: u32::from(m.transmission_dispersion_scale > 0.0),
                            ..Default::default()
                        }
                    }
                    None if mat.kind() == "Emissive" => GpuMaterial {
                        emission: mat.emitted().into(),
                        specular_ior: 1.0,
                        specular_roughness: 1.0,
                        flags: MAT_EMITTER_ONLY,
                        ..Default::default()
                    },
                    // A MaterialX material is its program and tree (`mtlx`,
                    // set below); the constants here are never read.
                    None if mat.as_mtlx().is_some() => GpuMaterial {
                        specular_ior: 1.5,
                        ..Default::default()
                    },
                    None => {
                        out.unsupported.materials += 1;
                        GpuMaterial {
                            base_color: [0.18; 3],
                            base_weight: 1.0,
                            specular_ior: 1.5,
                            specular_roughness: 0.3,
                            specular_weight: 1.0,
                            ..Default::default()
                        }
                    }
                });
            out.materials[id as usize].mtlx = u32::MAX;
            out.materials[id as usize].shape = u32::MAX;
            if let Some(m) = mat.as_openpbr().or(preview.map(|p| p.base()))
                && m.geometry_opacity.is_finite()
            {
                out.materials[id as usize].transparency = 1.0 - m.geometry_opacity.clamp(0.0, 1.0);
            }
            if let Some(m) = mat.as_openpbr().or(preview.map(|p| p.base()))
                && m.geometry_thin_walled
                && m.transmission_weight > 0.0
            {
                out.materials[id as usize].flags |= MAT_THIN_WALLED;
            }
            if let Some(p) = preview {
                out.add_preview_inputs(id as usize, p, &mut seen);
            }
            if let Some(m) = mat.as_mtlx() {
                out.add_mtlx(id as usize, m, &mut seen);
            }
            if world.is_transparent_emitter(id) {
                out.materials[id as usize].flags |= MAT_TRANSPARENT;
            }
        }
        for light in lights.lights() {
            if let LightKind::Area(a) = light
                && let Some(id) = light.geom_id()
            {
                let e = a.emitter();
                if e.is_one_sided() {
                    out.materials[id as usize].flags |= MAT_ONE_SIDED;
                }
                if e.shaping().is_some() || e.has_texture() {
                    let shape = out.lights.add_shape(e);
                    out.materials[id as usize].shape = shape;
                }
            }
        }

        out.add_geometry(world);
        out.camera = camera_basis(camera);
        out.unsupported.camera = camera.is_orthographic() || camera.has_depth_of_field();
        out.unsupported.motion = world.has_motion();
        out.build_lights(lights);
        out
    }

    /// The world's triangles and instances: the top level's own in world
    /// space, each prototype once in its own, every placement an instance
    /// of its prototype's mask runs. A placement that resolves to an
    /// emitting material is baked into the top level instead, so its
    /// triangles stay light-list entries (NEE samples top-level triangles).
    /// The world's triangles and instances. The top level's own triangles
    /// come first, in world space, sorted by mask; then each prototype once,
    /// in its own space, its `material` the inner id a placement's rule
    /// resolves. A placement that resolves to an emitting material is baked
    /// into the top level instead, so emitters stay top-level triangles NEE
    /// can index (`build_lights` reads only those).
    fn add_geometry(&mut self, world: &World) {
        use crust_core::Affine3A;
        use crust_core::rt::{Piece, RayMask};
        use std::cell::{Cell, RefCell};
        /// A triangle as walked: positions, normals (`None`: flat), mask,
        /// id, prim id.
        type Raw = ([Vec3A; 3], Option<[Vec3A; 3]>, u32, u32, u32);

        // Both callbacks see a triangle: the piece first, its normals next.
        // An analytic piece reports its bounds, then its tessellation: only
        // curves stay bounds alone.
        let pending = Cell::new(None::<(u32, [Vec3A; 3])>);
        let last_bounds = Cell::new(false);
        let non_triangles = Cell::new(0usize);
        let on_piece = |id: u32, piece: Piece| match piece {
            Piece::Triangle(v) => pending.set(Some((id, v))),
            Piece::Bounds(_) => {
                non_triangles.set(non_triangles.get() + 1);
                last_bounds.set(true);
            }
        };
        let take = |n: Option<[Vec3A; 3]>, mask: RayMask, prim: u32| -> Raw {
            if last_bounds.replace(false) {
                non_triangles.set(non_triangles.get() - 1);
            }
            let (id, p) = pending.take().expect("a normal call follows its triangle");
            (p, n, mask.0 & 0xff, id, prim)
        };
        let top = RefCell::new(Vec::<Raw>::new());
        let mut protos: Vec<Vec<Raw>> = Vec::new();
        /// A placement: prototype key, local-to-world, mask, hit-id rule.
        type Place = (usize, Affine3A, u32, (u32, Option<u32>));
        let mut places: Vec<Place> = Vec::new();
        world.walk_instances(
            RayMask::ALL,
            on_piece,
            |n, m, p| top.borrow_mut().push(take(n, m, p)),
            |_, visit| {
                let tris = RefCell::new(Vec::new());
                visit(&mut |i, p| on_piece(i, p), &mut |n, m, p| {
                    tris.borrow_mut().push(take(n, m, p))
                });
                protos.push(tris.into_inner());
            },
            |k, l2w, mask, rule| places.push((k, l2w, mask.0 & 0xff, rule)),
        );
        self.unsupported.non_triangles += non_triangles.get();

        let resolve = |rule: (u32, Option<u32>), inner: u32| match rule {
            (_, Some(offset)) => offset + inner,
            (geom, None) => geom,
        };
        // Triangle `r` placed by `xf`, named `id` (its chart read under it).
        let gpu = |(p, n, mask, _, prim): Raw, id: u32, xf: &Affine3A| {
            let p = p.map(|v| xf.transform_point3a(v));
            let [a, b, c] = p;
            let face = (b - a).cross(c - a).normalize_or_zero();
            let nm = xf.matrix3.inverse().transpose();
            let n = n.map_or([face; 3], |n| n.map(|v| (nm * v).normalize_or(face)));
            let (uv, uv_density) = if prim == u32::MAX {
                ([[0.0; 2]; 3], 0.0)
            } else {
                let uv = world.uv_corners(id, prim).unwrap_or_default();
                (uv, world.uv_density(id, prim))
            };
            GpuTriangle {
                p: p.map(Into::into),
                n: n.map(Into::into),
                material: id,
                mask,
                uv,
                uv_density,
                _pad: 0.0,
            }
        };
        // `cbrt|det|`, hydra's `placement_scale`: what a chart's density is
        // divided by, per placement.
        let scale = |xf: &Affine3A| {
            let d = xf.matrix3.determinant().abs();
            if d > 0.0 { d.cbrt() } else { 1.0 }
        };
        let emits = |id: u32| {
            self.materials
                .get(id as usize)
                .is_some_and(|m| luminance(m.emission) > 0.0)
        };

        let mut tris: Vec<GpuTriangle> = top
            .into_inner()
            .into_iter()
            .filter(|r| r.2 != 0)
            .map(|r| gpu(r, r.3, &Affine3A::IDENTITY))
            .collect();
        let mut kept = Vec::new();
        for &(k, xf, mask, rule) in &places {
            if protos[k].iter().any(|r| emits(resolve(rule, r.3))) {
                for r in protos[k].iter().filter(|r| r.2 & mask != 0) {
                    let mut t = gpu(*r, resolve(rule, r.3), &xf);
                    t.mask &= mask;
                    tris.push(t);
                }
            } else {
                kept.push((k, xf, mask, rule));
            }
        }
        tris.sort_by_key(|t| t.mask);
        self.top_triangles = tris.len();

        let row = |xf: &Affine3A, i: usize| {
            let m = xf.matrix3;
            [m.x_axis[i], m.y_axis[i], m.z_axis[i], xf.translation[i]]
        };
        // Instances of `[start, tris.len())`'s mask runs.
        let runs = |tris: &[GpuTriangle], start: usize| {
            let mut out = Vec::new();
            let mut at = start;
            while at < tris.len() {
                let end = at
                    + tris[at..]
                        .iter()
                        .take_while(|t| t.mask == tris[at].mask)
                        .count();
                out.push((at as u32, (end - at) as u32, tris[at].mask));
                at = end;
            }
            out
        };
        let top_runs = runs(&tris, 0);
        for (first, count, mask) in top_runs {
            self.instances.push(GpuInstance {
                xf: [0, 1, 2].map(|i| row(&Affine3A::IDENTITY, i)),
                first,
                count,
                mask,
                geom_id: NO_ID,
                id_offset: NO_ID,
                identity: 1,
                uv_scale: 1.0,
                _pad: 0,
            });
        }
        // Each prototype a placement keeps, once: its triangles' charts read
        // under its first placement's ids, scaled per placement after.
        /// A laid-out prototype: its `(first, count, mask)` runs, and the
        /// scale of the placement its charts were read under.
        type Laid = (Vec<(u32, u32, u32)>, f32);
        let mut laid: Vec<Option<Laid>> = vec![None; protos.len()];
        for (k, xf, mask, rule) in kept {
            let (proto_runs, s0) = laid[k].get_or_insert_with(|| {
                let start = tris.len();
                let mut local: Vec<GpuTriangle> = protos[k]
                    .iter()
                    .filter(|r| r.2 != 0)
                    .map(|r| {
                        let mut t = gpu(*r, resolve(rule, r.3), &Affine3A::IDENTITY);
                        t.material = r.3;
                        t
                    })
                    .collect();
                local.sort_by_key(|t| t.mask);
                tris.extend(local);
                (runs(&tris, start), scale(&xf))
            });
            for &(first, count, run_mask) in proto_runs.iter() {
                if run_mask & mask == 0 {
                    continue;
                }
                self.instances.push(GpuInstance {
                    xf: [0, 1, 2].map(|i| row(&xf, i)),
                    first,
                    count,
                    mask: run_mask & mask,
                    geom_id: rule.0,
                    id_offset: rule.1.unwrap_or(NO_ID),
                    identity: 0,
                    uv_scale: *s0 / scale(&xf),
                    _pad: 0,
                });
            }
        }
        self.triangles = tris;
    }

    /// A MaterialX material's program and closure tree onto material `id`,
    /// or the grey fallback (counted) when the device cannot take it.
    fn add_mtlx(
        &mut self,
        id: usize,
        m: &crust_core::MtlxMaterial,
        seen: &mut std::collections::HashMap<usize, u32>,
    ) {
        let grey = |out: &mut FlatScene| {
            out.unsupported.materials += 1;
            out.materials[id] = GpuMaterial {
                base_color: [0.18; 3],
                base_weight: 1.0,
                specular_ior: 1.5,
                specular_roughness: 0.3,
                specular_weight: 1.0,
                mtlx: u32::MAX,
                shape: u32::MAX,
                ..Default::default()
            };
        };
        let Ok(closures) = crate::mtlx::EncodedClosures::new(m.closures(), m.program()) else {
            return grey(self);
        };
        let textures = &mut self.textures;
        let unsupported = &mut self.unsupported;
        let program = crate::mtlx::Encoded::new(m.program(), |t| {
            let key = std::sync::Arc::as_ptr(&t.0) as *const () as usize;
            if let Some(&i) = seen.get(&key) {
                return (i != u32::MAX).then_some(i);
            }
            let i = match t.0.levels() {
                Some(levels) => textures.add(&levels),
                None => {
                    unsupported.textures += 1;
                    u32::MAX
                }
            };
            seen.insert(key, i);
            (i != u32::MAX).then_some(i)
        });
        if program.slots() > MX_MAX_SLOTS {
            return grey(self);
        }
        let x = &mut self.mtlx;
        x.max_slots = x.max_slots.max(program.slots());
        x.materials.push(GpuMtlx {
            first_const: x.consts.len() as u32,
            n_consts: program.consts.len() as u32,
            first_op: x.ops.len() as u32,
            n_ops: program.ops.len() as u32,
            root: closures.root,
            first_node: x.nodes.len() as u32,
            first_emission: x.emission.len() as u32,
            n_emission: closures.emission.len() as u32,
            thin_walled: closures.thin_walled,
            can_emit: u32::from(crust_core::Material::may_emit(m)),
            absorption: closures.absorption,
            opacity: m.closures().opacity.unwrap_or(u32::MAX),
        });
        // An op's immediate index is the material's own; pool them.
        let first_imm = x.imms.len() as u32;
        x.consts.extend(program.consts);
        x.ops.extend(program.ops.into_iter().map(|mut o| {
            o.imm += first_imm;
            o
        }));
        x.imms.extend(program.imms);
        x.nodes.extend(closures.nodes);
        x.emission.extend(closures.emission);
        self.materials[id].mtlx = x.materials.len() as u32 - 1;
    }

    /// A `UsdPreviewSurface`'s textured inputs onto material `id`.
    fn add_preview_inputs(
        &mut self,
        id: usize,
        p: &crust_core::PreviewSurface,
        seen: &mut std::collections::HashMap<usize, u32>,
    ) {
        use crust_core::preview_surface::{TexOutput, Wrap};
        if p.has_extras() {
            self.unsupported.preview_extras += 1;
        }
        let first = self.textures.inputs.len() as u32;
        // The normal map rides along as one more input, target `NORMAL_MAP`:
        // the kernel reads it into the shading frame rather than a field.
        let normal = p.normal_input().map(|n| (NORMAL_MAP, n));
        let fields = p.inputs().iter().map(|(t, i)| (*t as u32, i));
        for (target, input) in fields.chain(normal) {
            let texture = match &input.tex {
                None => u32::MAX,
                Some(t) => {
                    let key = std::sync::Arc::as_ptr(&t.0) as *const () as usize;
                    match seen.get(&key) {
                        Some(&i) => i,
                        None => {
                            let i = match t.0.levels() {
                                Some(levels) => self.textures.add(&levels),
                                None => {
                                    self.unsupported.textures += 1;
                                    u32::MAX
                                }
                            };
                            seen.insert(key, i);
                            i
                        }
                    }
                }
            };
            let wrap = |w: Wrap| match w {
                Wrap::Repeat => 0,
                Wrap::Clamp => 1,
                Wrap::Mirror => 2,
                Wrap::Black => 3,
            };
            self.textures.inputs.push(GpuTexInput {
                scale: input.scale,
                bias: input.bias,
                fallback: input.fallback,
                texture,
                target,
                output: match input.output {
                    TexOutput::R => 0,
                    TexOutput::G => 1,
                    TexOutput::B => 2,
                    TexOutput::A => 3,
                    TexOutput::Rgb => 4,
                },
                wrap: input.wrap.map(wrap),
                tiled: u32::from(input.tiled),
                _pad: [0; 2],
            });
        }
        let m = &mut self.materials[id];
        m.first_input = first;
        m.n_inputs = self.textures.inputs.len() as u32 - first;
    }

    fn build_lights(&mut self, lights: &LightList) {
        let l = &mut self.lights;
        // Emitters by power: luminance × area × (π or 2π). A shaped or
        // textured light's triangles are then rescaled so they sum to the
        // light's own power (`Light::power`, its shaping integrated): a
        // narrow spot is picked as rarely as it lights.
        l.tri_pmf = vec![0.0; self.top_triangles];
        let mut powers = Vec::new();
        let mut scale_of = std::collections::HashMap::<u32, f32>::new();
        for (i, t) in self.triangles[..self.top_triangles].iter().enumerate() {
            let m = &self.materials[t.material as usize];
            let [a, b, c] = t.p.map(Vec3A::from);
            let area = 0.5 * (b - a).cross(c - a).length();
            let sides = if m.flags & MAT_ONE_SIDED != 0 {
                1.0
            } else {
                2.0
            };
            let power = luminance(m.emission) * area * sides * PI;
            if power > 0.0 && power.is_finite() {
                l.emitters.push(i as u32);
                powers.push(power);
                if m.shape != u32::MAX {
                    *scale_of.entry(t.material).or_default() += power;
                }
            }
        }
        // Unshaped sum per shaped material → its light's shaped power.
        for light in lights.lights() {
            if let Some(id) = light.geom_id()
                && let Some(sum) = scale_of.get_mut(&id)
            {
                let shaped = light.power(crust_core::Luma::REC709).unwrap_or(*sum);
                *sum = if *sum > 0.0 && shaped.is_finite() {
                    shaped.max(0.0) / *sum
                } else {
                    1.0
                };
            }
        }
        for (k, &i) in l.emitters.iter().enumerate() {
            if let Some(s) = scale_of.get(&self.triangles[i as usize].material) {
                powers[k] *= s;
            }
        }
        // A light whose shaping leaves it no power is never drawn: out of the
        // table, its triangles' pmf 0 (a bounce hit then takes weight 1).
        (l.emitters, powers) = l
            .emitters
            .iter()
            .zip(&powers)
            .filter(|(_, p)| **p > 0.0)
            .map(|(&i, &p)| (i, p))
            .unzip();
        let total: f32 = powers.iter().sum();
        l.emitter_cdf = std::iter::once(0.0)
            .chain(powers.iter().scan(0.0, |acc, p| {
                *acc += p / total;
                Some(*acc)
            }))
            .collect();
        if let Some(last) = l.emitter_cdf.last_mut() {
            *last = 1.0;
        }
        for (&i, p) in l.emitters.iter().zip(&powers) {
            l.tri_pmf[i as usize] = p / total;
        }

        // Lights at infinity: domes baked into one map, distants kept apart.
        let lights = lights.lights();
        let domes: Vec<_> = lights.iter().filter(|l| l.is_dome()).collect();
        for d in lights.iter().filter(|l| l.at_infinity() && !l.is_dome()) {
            // `DistantLight::sample_li` at u = 0 is the cone's axis, and its
            // pdf is 1 / solid angle.
            if let Some(s) = d.sample_li(Vec3A::ZERO, 0.0, 0.0) {
                let pdf = s.pdf.get();
                l.distant.push(GpuDistant {
                    dir: s.direction.into(),
                    cos_max: 1.0 - 1.0 / (TAU * pdf),
                    radiance: s.radiance.into(),
                    pdf,
                });
            }
        }
        if !domes.is_empty() {
            // The grid of the largest map, so a single unrotated dome lands
            // texel for texel on the CPU's (both read it nearest-texel);
            // constant domes alone take ENV_W × ENV_H.
            let (w, h) = domes
                .iter()
                .filter_map(|d| match d {
                    LightKind::Dome(d) => d.map().map(|m| (m.width(), m.height())),
                    _ => None,
                })
                .max_by_key(|&(w, h)| w * h)
                .unwrap_or((ENV_W, ENV_H));
            (l.env_w, l.env_h) = (w, h);
            l.env = (0..w * h)
                .map(|i| {
                    let d = texel_direction(i % w, i / w, w, h);
                    domes
                        .iter()
                        .filter_map(|l| l.escaped(Vec3A::ZERO, d))
                        .fold(Vec3A::ZERO, |acc, (le, _)| acc + le)
                        .into()
                })
                .collect();
            l.build_env_tables();
        }

        let n_inf = usize::from(!l.env_pdf_uv.is_empty()) + l.distant.len();
        l.p_emitters = match (l.emitters.is_empty(), n_inf) {
            (true, _) => 0.0,
            (false, 0) => 1.0,
            // ponytail: an even split between the emitters and the sky. Weigh
            // by estimated power (a dome's needs the scene's radius) when a
            // scene with both shows the imbalance.
            (false, _) => 0.5,
        };
        l.p_infinite = if n_inf == 0 {
            0.0
        } else {
            (1.0 - l.p_emitters) / n_inf as f32
        };
    }

    /// `Camera::pixel_span` at `width × height`, 0 with `CRUST_RAY_CONES`
    /// off: the launch's ray-cone width per pixel.
    pub fn pixel_span(&self, width: u32, height: u32) -> f32 {
        if !crust_core::config().ray_cones {
            return 0.0;
        }
        // `Camera::pixel_span`: the mean of a pixel's two edges.
        let len = |v: [f32; 3]| Vec3A::from(v).length();
        0.5 * (len(self.camera[2]) / width.max(1) as f32
            + len(self.camera[3]) / height.max(1) as f32)
    }

    /// The triangle buffer as bytes, ready for a device upload.
    pub fn triangle_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.triangles)
    }

    pub fn material_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.materials)
    }
}

impl FlatLights {
    /// `e`'s shaping and texture as a [`GpuShape`]; returns its index.
    fn add_shape(&mut self, e: &crust_core::Emissive) -> u32 {
        let mut g = GpuShape {
            cone_angle: 4.0,
            ..Default::default()
        };
        if let Some(s) = e.shaping() {
            g.axis = s.axis().into();
            g.focus = s.focus;
            g.focus_tint = s.focus_tint.into();
            g.cone_angle = s.cone_angle_deg.to_radians();
            g.cone_softness = s.cone_softness.clamp(0.0, 1.0);
            let m = s.world_to_light();
            g.world_to_light = [0, 1, 2].map(|r| [m.x_axis[r], m.y_axis[r], m.z_axis[r]]);
            if let Some(ies) = &s.ies {
                let p = &ies.profile;
                let norm = if ies.normalize { p.power() } else { 1.0 };
                g.ies_angle_scale = ies.angle_scale;
                g.ies_inv_norm = if norm > 0.0 { 1.0 / norm } else { 0.0 };
                g.ies_n_v = p.v_angles().len() as u32;
                g.ies_n_h = p.h_angles().len() as u32;
                g.ies_first = self.shape_data.len() as u32;
                self.shape_data.extend_from_slice(p.v_angles());
                self.shape_data.extend_from_slice(p.h_angles());
                self.shape_data.extend(p.intensity().iter().flatten());
            }
        }
        if let Some(t) = e.texture() {
            let (img, origin, du, dv) = t.parts();
            g.tex_w = img.width() as u32;
            g.tex_h = img.height() as u32;
            g.tex_first = self.shape_data.len() as u32;
            self.shape_data
                .extend(img.pixels().iter().flat_map(|p| p.to_array()));
            (g.origin, g.dual_u, g.dual_v) = (origin.into(), du.into(), dv.into());
        }
        self.shapes.push(g);
        (self.shapes.len() - 1) as u32
    }

    /// Piecewise-constant 2D tables: texel weight `luminance × sin θ`. A
    /// black map keeps empty tables, and the device never samples it.
    fn build_env_tables(&mut self) {
        let (w, h) = (self.env_w, self.env_h);
        let weight = |x: usize, y: usize| {
            let sin = ((y as f32 + 0.5) / h as f32 * PI).sin();
            luminance(self.env[y * w + x]).max(0.0) * sin
        };
        let mut conditional = Vec::with_capacity(h * (w + 1));
        let mut rows = Vec::with_capacity(h);
        for y in 0..h {
            let row: f32 = (0..w).map(|x| weight(x, y)).sum();
            rows.push(row);
            let mut acc = 0.0;
            conditional.push(0.0);
            for x in 0..w {
                acc += weight(x, y);
                conditional.push(if row > 0.0 {
                    acc / row
                } else {
                    (x + 1) as f32 / w as f32
                });
            }
            *conditional.last_mut().unwrap() = 1.0;
        }
        let total: f32 = rows.iter().sum();
        if !(total > 0.0 && total.is_finite()) {
            return;
        }
        let mut marginal = vec![0.0];
        let mut acc = 0.0;
        for r in &rows {
            acc += r / total;
            marginal.push(acc);
        }
        *marginal.last_mut().unwrap() = 1.0;
        let texels = (w * h) as f32;
        self.env_pdf_uv = (0..w * h)
            .map(|i| weight(i % w, i / w) / total * texels)
            .collect();
        self.env_marginal = marginal;
        self.env_conditional = conditional;
    }
}

/// Per-channel IORs of a dispersive dielectric (`openpbr/transmission.rs`
/// `dispersive_ior` over `brdf.rs` `cauchy_ior`): Cauchy's two terms fitted
/// to `n_d` and the Abbe number, at the sRGB primaries' wavelengths.
fn dispersive_iors(n_d: f32, abbe: f32, scale: f32) -> [f32; 3] {
    if scale <= 0.0 || n_d == 1.0 {
        return [n_d; 3];
    }
    const LAMBDA_RGB: [f32; 3] = [615.0, 545.0, 465.0];
    const C: f32 = 656.3;
    const D: f32 = 587.6;
    const F: f32 = 486.1;
    let inverted = n_d < 1.0;
    let n = if inverted { 1.0 / n_d } else { n_d };
    let v_d = (abbe.max(1.0) / scale).max(1.0);
    let b = (n - 1.0) / (v_d * (1.0 / (F * F) - 1.0 / (C * C)));
    let a = n - b / (D * D);
    LAMBDA_RGB.map(|l| {
        let n = a + b / (l * l);
        if inverted { 1.0 / n } else { n }
    })
}

/// The centre of lat-long texel `(x, y)`: the inverse of
/// `EnvironmentMap::direction_to_uv`.
fn texel_direction(x: usize, y: usize, w: usize, h: usize) -> Vec3A {
    let u = (x as f32 + 0.5) / w as f32;
    let v = (y as f32 + 0.5) / h as f32;
    let (theta, phi) = (v * PI, (0.5 - u) * TAU);
    Vec3A::new(
        theta.sin() * phi.sin(),
        theta.cos(),
        theta.sin() * phi.cos(),
    )
}

/// Recover the pinhole basis from three camera rays (the fields are private
/// to crust-core; `get_ray`'s direction is `llc + s·h + t·v − origin`,
/// unnormalised, with no lens offset at the `lens_uv` centre).
fn camera_basis(cam: &Camera) -> [[f32; 3]; 4] {
    let centre = [0.5, 0.5];
    let r00 = cam.get_ray(0.0, 0.0, centre, 0.0);
    let d10 = cam.get_ray(1.0, 0.0, centre, 0.0).direction();
    let d01 = cam.get_ray(0.0, 1.0, centre, 0.0).direction();
    let o = r00.origin();
    let d00 = r00.direction();
    [
        o.into(),
        (o + d00).into(),
        (d10 - d00).into(),
        (d01 - d00).into(),
    ]
}
