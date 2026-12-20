//! The OptiX backend: hands a [`FlatScene`] to the C++ shim
//! (`device/shim.cpp`) and returns the mean of `spp` samples per pixel.
use crate::FlatScene;
use crate::scene::{
    GpuDistant, GpuInstance, GpuLevel, GpuMaterial, GpuTexInput, GpuTexture, GpuTile, GpuTriangle,
};
use crust_core::{Buffer, Vec3A};
use std::ffi::c_char;

static MODULE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/kernel.optixir"));

/// A borrowed slice as the shim reads it (`SLICE` in `device/shared.h`).
#[repr(C)]
struct Slice<T> {
    ptr: *const T,
    len: u32,
}

fn slice<T>(v: &[T], what: &str) -> Result<Slice<T>, String> {
    Ok(Slice {
        ptr: if v.is_empty() {
            std::ptr::null()
        } else {
            v.as_ptr()
        },
        len: u32::try_from(v.len()).map_err(|_| format!("too many {what}"))?,
    })
}

/// `CrustOptixScene` in `device/shared.h`, field for field.
#[repr(C)]
struct CScene {
    tris: Slice<GpuTriangle>,
    mats: Slice<GpuMaterial>,
    instances: Slice<GpuInstance>,
    emitters: Slice<u32>,
    emitter_cdf: Slice<f32>,
    tri_pmf: Slice<f32>,
    env: Slice<f32>,
    env_marginal: Slice<f32>,
    env_conditional: Slice<f32>,
    env_pdf_uv: Slice<f32>,
    distant: Slice<GpuDistant>,
    shapes: Slice<crate::scene::GpuShape>,
    shape_data: Slice<f32>,
    fuzz_ltc: Slice<f32>,
    texels: Slice<f32>,
    levels: Slice<GpuLevel>,
    tiles: Slice<GpuTile>,
    textures: Slice<GpuTexture>,
    inputs: Slice<GpuTexInput>,
    mtlx: Slice<crate::scene::GpuMtlx>,
    mx_consts: Slice<crate::mtlx::MxVal>,
    mx_ops: Slice<crate::mtlx::MxOp>,
    mx_imms: Slice<crate::mtlx::MxImm>,
    mx_nodes: Slice<crate::mtlx::MxNode>,
    mx_emission: Slice<crate::mtlx::MxEmission>,
    bsdl: Slice<f32>,
    p_emitters: f32,
    p_infinite: f32,
    env_w: u32,
    env_h: u32,
    cam: [[f32; 3]; 4],
    width: u32,
    height: u32,
    spp: u32,
    max_depth: u32,
    seed: u32,
    clamp: f32,
    pixel_span: f32,
    module: *const c_char,
    module_len: u64,
}

#[allow(unsafe_code)] // the shim's one entry point, called once below
unsafe extern "C" {
    fn crust_optix_render(s: *const CScene, out: *mut f32, err: *mut c_char, err_len: usize)
    -> i32;
}

#[allow(unsafe_code)] // the shim's host copy of the device sampler
unsafe extern "C" {
    fn crust_qmc_probe(
        x: i32,
        y: i32,
        frame: i32,
        sample: i32,
        keys: *const i32,
        n: u32,
        out: *mut u32,
    );
}

/// The device sampler (`device/qmc.h`) run on the host: the 4D
/// `draw_sample` and first `draw_rnd` of domain `keys` (from the root) at
/// pixel `(x, y)`, `frame`, `sample`. What pins it to openqmc-rs.
pub fn qmc_probe(x: i32, y: i32, frame: i32, sample: i32, keys: &[i32]) -> ([u32; 4], u32) {
    let mut out = [0u32; 5];
    // SAFETY: `keys` is read for its length, `out` holds the five words the
    // shim writes; nothing is kept past the call.
    #[allow(unsafe_code)]
    unsafe {
        crust_qmc_probe(
            x,
            y,
            frame,
            sample,
            keys.as_ptr(),
            keys.len() as u32,
            out.as_mut_ptr(),
        )
    };
    ([out[0], out[1], out[2], out[3]], out[4])
}

#[allow(unsafe_code)] // the shim's host copy of the device MaterialX evaluator
unsafe extern "C" {
    fn crust_mtlx_probe(
        consts: *const crate::mtlx::MxVal,
        n_consts: u32,
        ops: *const crate::mtlx::MxOp,
        n_ops: u32,
        imm: *const crate::mtlx::MxImm,
        ctx: *const MxCtx,
        slots: *mut crate::mtlx::MxVal,
    );
}

/// `MxCtx` in `device/mtlx.h`: what a program reads at a hit.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct MxCtx {
    pub uv: [f32; 2],
    pub normal: [f32; 3],
    pub tangent: [f32; 3],
    pub view: [f32; 3],
    pub position: [f32; 3],
    pub uv_width: f32,
}

thread_local! {
    static PROBE_TEXTURES: std::cell::RefCell<Vec<crust_core::TextureRef>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// The device's texture callback when the evaluator runs on the host.
#[unsafe(no_mangle)]
#[allow(unsafe_code)] // called by the shim only, with `out` four floats
extern "C" fn crust_mtlx_texture(index: u32, u: f32, v: f32, width: f32, out: *mut f32) {
    let rgba = PROBE_TEXTURES.with(|t| {
        t.borrow()
            .get(index as usize)
            .map_or([0.0, 0.0, 0.0, 1.0], |t| t.eval(u, v, width))
    });
    // SAFETY: the shim passes four writable floats.
    unsafe { std::ptr::copy_nonoverlapping(rgba.as_ptr(), out, 4) };
}

/// The device's MaterialX evaluator (`device/mtlx.h`) run on the host over
/// `program`, with textures sampled through their own `eval`: every slot,
/// for comparison with `Program::eval`. What pins the encoding and the
/// device's op semantics to crust-mtlx.
pub fn mtlx_probe(program: &crust_core::mtlx::Program, ctx: MxCtx) -> Vec<crust_core::mtlx::Val> {
    let mut textures = Vec::new();
    let e = crate::mtlx::Encoded::new(program, |t| {
        textures.push(t.clone());
        Some(textures.len() as u32 - 1)
    });
    PROBE_TEXTURES.with(|t| *t.borrow_mut() = textures);
    let mut slots = vec![crate::mtlx::MxVal::default(); e.slots().max(1)];
    // SAFETY: every pointer borrows a live Vec of the count passed beside
    // it; `slots` holds the `slots()` values the evaluator writes; operands
    // are earlier slots (`Program::is_well_formed`).
    #[allow(unsafe_code)]
    unsafe {
        crust_mtlx_probe(
            e.consts.as_ptr(),
            e.consts.len() as u32,
            e.ops.as_ptr(),
            e.ops.len() as u32,
            e.imms.as_ptr(),
            &ctx,
            slots.as_mut_ptr(),
        )
    };
    slots
        .iter()
        .take(e.slots())
        .map(|s| crust_core::mtlx::Val {
            v: s.v,
            arity: s.arity as u8,
        })
        .collect()
}

#[allow(unsafe_code)] // the shim's host copy of the device closure evaluator
unsafe extern "C" {
    fn crust_closure_probe(
        nodes: *const crate::mtlx::MxNode,
        root: u32,
        emission: *const crate::mtlx::MxEmission,
        n_emission: u32,
        thin_walled: u32,
        slots: *const crate::mtlx::MxVal,
        tables: *const f32,
        ltc: *const f32,
        geom: *const f32,
        dirs: *const f32,
        n_dirs: u32,
        out: *mut f32,
    );
}

/// The BSDL tables as the device reads them, concatenated.
pub fn bsdl_tables() -> Vec<f32> {
    crust_core::bsdl_energy_tables().concat()
}

/// The device's closure evaluator (`device/closure.h`) run on the host:
/// `closures` resolved over `slots` at a shading point (`normal`, `tangent`,
/// `v_world` toward the viewer, `front`), then `(Σ wᵢ fᵢ |cos|, mixture pdf)`
/// toward each of `dirs`. What pins the device's tree walk and lobes to
/// crust-core's `ResolvedClosure`.
#[allow(clippy::too_many_arguments)]
pub fn closure_probe(
    closures: &crate::mtlx::EncodedClosures,
    slots: &[crust_core::mtlx::Val],
    normal: [f32; 3],
    tangent: [f32; 3],
    v_world: [f32; 3],
    luma: [f32; 3],
    front: bool,
    dirs: &[[f32; 3]],
) -> Vec<([f32; 3], f32)> {
    let slots: Vec<_> = slots
        .iter()
        .map(|v| crate::mtlx::MxVal {
            v: v.v,
            arity: u32::from(v.arity),
        })
        .collect();
    let tables = bsdl_tables();
    let geom = [
        normal[0],
        normal[1],
        normal[2],
        tangent[0],
        tangent[1],
        tangent[2],
        v_world[0],
        v_world[1],
        v_world[2],
        luma[0],
        luma[1],
        luma[2],
        f32::from(u8::from(front)),
    ];
    let mut out = vec![0.0f32; dirs.len() * 4];
    // SAFETY: every pointer borrows a live slice of the count passed beside
    // it (or a fixed-size array the shim reads within); `out` holds the
    // `4 · dirs.len()` floats it writes; slot and node indices come from a
    // well-formed program and tree.
    #[allow(unsafe_code)]
    unsafe {
        crust_closure_probe(
            closures.nodes.as_ptr(),
            closures.root,
            closures.emission.as_ptr(),
            closures.emission.len() as u32,
            closures.thin_walled,
            slots.as_ptr(),
            tables.as_ptr(),
            crust_core::FUZZ_LTC_TABLE.as_ptr().cast(),
            geom.as_ptr(),
            dirs.as_ptr().cast(),
            dirs.len() as u32,
            out.as_mut_ptr(),
        )
    };
    out.as_chunks::<4>()
        .0
        .iter()
        .map(|c| ([c[0], c[1], c[2]], c[3]))
        .collect()
}

/// What one OptiX render takes besides the scene.
#[derive(Clone, Copy, Debug)]
pub struct Launch {
    pub width: u32,
    pub height: u32,
    pub spp: u32,
    pub max_depth: u32,
    pub seed: u32,
    /// The indirect clamp (`RenderSettings::indirect_clamp`); `None` is
    /// the unbiased estimator.
    pub clamp: Option<f32>,
    /// `Camera::pixel_span` for ray-cone texture filtering, as the CPU uses
    /// it with `CRUST_RAY_CONES` on (the default); 0 point-samples.
    pub pixel_span: f32,
}

/// Render `flat` on the first CUDA device: rows bottom-up, as a CPU
/// render's [`Buffer`] holds them. `Err` carries the CUDA/OptiX message
/// (no device, no driver, a module that failed to compile).
pub fn render(flat: &FlatScene, launch: Launch) -> Result<Buffer, String> {
    let (w, h) = (launch.width as usize, launch.height as usize);
    if w == 0 || h == 0 {
        return Err("nothing to render: an empty image".into());
    }
    let l = &flat.lights;
    let bsdl = if flat.mtlx.materials.is_empty() {
        Vec::new()
    } else {
        bsdl_tables()
    };
    let scene = CScene {
        tris: slice(&flat.triangles, "triangles")?,
        mats: slice(&flat.materials, "materials")?,
        instances: slice(&flat.instances, "instances")?,
        emitters: slice(&l.emitters, "emitters")?,
        emitter_cdf: slice(&l.emitter_cdf, "emitters")?,
        tri_pmf: slice(&l.tri_pmf, "triangles")?,
        env: slice(bytemuck::cast_slice(&l.env), "texels")?,
        env_marginal: slice(&l.env_marginal, "rows")?,
        env_conditional: slice(&l.env_conditional, "texels")?,
        env_pdf_uv: slice(&l.env_pdf_uv, "texels")?,
        distant: slice(&l.distant, "distant lights")?,
        shapes: slice(&l.shapes, "light shapes")?,
        shape_data: slice(&l.shape_data, "light shape tables")?,
        fuzz_ltc: slice(bytemuck::cast_slice(crust_core::FUZZ_LTC_TABLE), "table")?,
        texels: slice(bytemuck::cast_slice(&flat.textures.texels), "texels")?,
        levels: slice(&flat.textures.levels, "levels")?,
        tiles: slice(&flat.textures.tiles, "tiles")?,
        textures: slice(&flat.textures.textures, "textures")?,
        inputs: slice(&flat.textures.inputs, "texture inputs")?,
        mtlx: slice(&flat.mtlx.materials, "MaterialX materials")?,
        mx_consts: slice(&flat.mtlx.consts, "MaterialX constants")?,
        mx_ops: slice(&flat.mtlx.ops, "MaterialX ops")?,
        mx_imms: slice(&flat.mtlx.imms, "MaterialX immediates")?,
        mx_nodes: slice(&flat.mtlx.nodes, "closure nodes")?,
        mx_emission: slice(&flat.mtlx.emission, "EDF terms")?,
        bsdl: slice(&bsdl, "BSDL tables")?,
        p_emitters: l.p_emitters,
        p_infinite: l.p_infinite,
        env_w: l.env_w as u32,
        env_h: l.env_h as u32,
        cam: flat.camera,
        width: launch.width,
        height: launch.height,
        spp: launch.spp.max(1),
        max_depth: launch.max_depth,
        seed: launch.seed,
        clamp: launch.clamp.unwrap_or(0.0),
        pixel_span: launch.pixel_span,
        module: MODULE.as_ptr().cast(),
        module_len: MODULE.len() as u64,
    };
    let mut rgba = vec![0.0f32; w * h * 4];
    let mut err = [0 as c_char; 512];
    // SAFETY: every `Slice` in `scene` borrows a live slice of `flat` with
    // its own length (`env` counts floats: env_w*env_h RGB triples, or 0),
    // `tri_pmf` matches `tris` and every index in `emitters` is a triangle
    // (`FlatScene::build_lights`); `rgba` holds the w*h float4s the shim
    // writes; `err` is NUL-terminated by the shim's snprintf within its
    // length. The shim keeps no pointer past the call.
    #[allow(unsafe_code)]
    let code =
        unsafe { crust_optix_render(&scene, rgba.as_mut_ptr(), err.as_mut_ptr(), err.len()) };
    if code != 0 {
        let msg: Vec<u8> = err
            .iter()
            .take_while(|c| **c != 0)
            .map(|c| *c as u8)
            .collect();
        return Err(String::from_utf8_lossy(&msg).into_owned());
    }
    let mut buf = Buffer::new(w, h);
    for (i, px) in rgba.as_chunks::<4>().0.iter().enumerate() {
        let c = Vec3A::new(px[0], px[1], px[2]) / px[3].max(1.0);
        buf.set_pixel(i % w, i / w, c);
    }
    Ok(buf)
}

#[cfg(test)]
mod tests {
    /// The Rust mirror of `CrustOptixScene` lays out as the C one does
    /// (offsets printed by g++ from `device/shared.h`, whose size the C side
    /// pins with a `static_assert`).
    #[test]
    fn scene_layout_matches_c() {
        use std::mem::{offset_of, size_of};
        assert_eq!(offset_of!(super::CScene, cam), 432);
        assert_eq!(offset_of!(super::CScene, width), 480);
        assert_eq!(offset_of!(super::CScene, clamp), 500);
        assert_eq!(offset_of!(super::CScene, module), 512);
        assert_eq!(size_of::<super::CScene>(), 528);
    }
}
