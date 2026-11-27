//! The device's MaterialX evaluator (`device/mtlx.h`), run on the host, fills
//! every slot of every fixture program as crust-mtlx's interpreter does, so
//! a GPU shading point reads the pattern values the CPU's would.
#![cfg(feature = "optix")]
use crust_gpu::optix::{MxCtx, mtlx_probe};
use crust_mtlx::{Compiled, Doc, Host, Program, ShadeCtx, Texture, TextureRef, Val, compile};
use glam::Vec3A;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// crust-jit's procedural texture: values outside [0, 1] and every channel.
struct Procedural;
impl Texture for Procedural {
    fn eval(&self, u: f32, v: f32, width: f32) -> [f32; 4] {
        let s = (u * 7.3).sin();
        [
            s * 1.5,
            (v * 5.1).fract() - 0.25,
            if (u * 3.0).fract() < 0.2 {
                0.0
            } else {
                u * v * 3.0 - 1.0
            },
            0.5 + width - (v * 2.0).cos(),
        ]
    }
}
fn procedural(_: &str, _: crust_mtlx::TexelSpace<'_>) -> Option<TextureRef> {
    Some(TextureRef(Arc::new(Procedural)))
}

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn points() -> Vec<ShadeCtx<'static>> {
    (0..96)
        .map(|i| {
            let t = i as f32 / 96.0;
            ShadeCtx {
                uv: (t * 2.0 - 0.3, (t * 13.0).fract()),
                normal: Vec3A::new((t * 7.0).sin(), (t * 5.0).cos(), 1.0).normalize(),
                tangent: if i % 5 == 0 { Vec3A::ZERO } else { Vec3A::X },
                view: -Vec3A::new(0.2, (t * 3.0).sin(), 1.0).normalize(),
                position: Vec3A::new(t, 1.0 - t, t * t),
                uv_width: if i % 3 == 0 { 0.0 } else { t * 0.01 },
                curve: None,
                primvars: &[],
            }
        })
        .collect()
}

/// Lanes past the arity are don't-cares (both sides leave them as they
/// fall); every live lane agrees to a few ulp — libm's `sin`/`exp`/`pow`
/// differ between the CPU's Rust and the GPU's CUDA, so not bitwise.
fn close(a: &Val, b: &Val) -> bool {
    a.arity == b.arity
        && (0..a.arity as usize).all(|k| {
            let (x, y) = (a.v[k], b.v[k]);
            x.to_bits() == y.to_bits()
                || (x.is_nan() && y.is_nan())
                || (x - y).abs() <= 2e-6 * x.abs().max(y.abs()).max(1.0)
        })
}

fn check(program: &Program, what: &str) -> usize {
    let mut cpu = Vec::new();
    let mut checked = 0;
    let mut exact = 0usize;
    for ctx in points() {
        program.eval(&ctx, &mut cpu);
        let gpu = mtlx_probe(
            program,
            MxCtx {
                uv: [ctx.uv.0, ctx.uv.1],
                normal: ctx.normal.into(),
                tangent: ctx.tangent.into(),
                view: ctx.view.into(),
                position: ctx.position.into(),
                uv_width: ctx.uv_width,
            },
        );
        assert_eq!(cpu.len(), gpu.len(), "{what}: slot count");
        for (i, (c, g)) in cpu.iter().zip(&gpu).enumerate() {
            assert!(
                close(c, g),
                "{what}: slot {i} at uv {:?}: cpu {c:?} gpu {g:?}",
                ctx.uv
            );
            checked += 1;
            exact +=
                usize::from((0..c.arity as usize).all(|k| c.v[k].to_bits() == g.v[k].to_bits()));
        }
    }
    EXACT.fetch_add(exact, std::sync::atomic::Ordering::Relaxed);
    checked
}

static EXACT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn check_file(path: &Path) -> usize {
    let doc = Doc::open(path).unwrap();
    let mut n = 0;
    for node in doc.by_category("surfacematerial") {
        let c: Compiled = compile(path, Some(&node.name), &Host::new(&procedural)).unwrap();
        n += check(&c.program, &format!("{} (compiled)", node.name));
        let mut o: Compiled = compile(path, Some(&node.name), &Host::new(&procedural)).unwrap();
        o.optimize();
        n += check(&o.program, &format!("{} (optimised)", node.name));
    }
    n
}

#[test]
fn the_device_evaluator_matches_the_interpreter() {
    let mut n = 0;
    for f in [
        "samples/materialx_basic.mtlx",
        "samples/materialx_emissive.mtlx",
        "samples/materialx_surfaces.mtlx",
        "samples/hair.mtlx",
        "samples/materialx_cutout.mtlx",
        "samples/materialx_subsurface.mtlx",
        "samples/materialx_thin_walled.mtlx",
        "samples/hair_variation.mtlx",
    ] {
        n += check_file(&repo().join(f));
    }
    let looks = repo().join("samples/MaterialXTeapotLion-1.0");
    for f in [
        "Lion/Looks/lion_ldX.mtlx",
        "Teapot/Looks/teapot_ceramic_ldX.mtlx",
        "Teapot/Looks/teapot_metal_ldX.mtlx",
    ] {
        let p = looks.join(f);
        if p.exists() {
            n += check_file(&p);
        }
    }
    let exact = EXACT.load(std::sync::atomic::Ordering::Relaxed);
    eprintln!("{n} slot values agree, {exact} of them bit for bit");
    assert!(n > 1000);
}
