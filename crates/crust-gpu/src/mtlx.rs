//! A MaterialX pattern program encoded for the device (`device/mtlx.h`):
//! crust-mtlx's `Op`s as fixed-size records, every `Val` an immediate, so a
//! kernel runs `Program::eval` as a loop over a buffer.
use bytemuck::{Pod, Zeroable};
use crust_core::mtlx::Val;
use crust_core::mtlx::{BinOp, CmpOp, Op, Program, UnOp};

/// `MxVal` in `device/mtlx.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct MxVal {
    pub v: [f32; 4],
    pub arity: u32,
}

/// `MxOp`: an opcode, a sub-opcode, up to five slot operands, an immediate.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct MxOp {
    pub code: u32,
    pub sub: u32,
    pub a: [u32; 5],
    pub imm: u32,
}

/// `MxImm`: a value, and a texture op's parameters.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct MxImm {
    pub v: [f32; 4],
    pub scale: [f32; 2],
    pub offset: [f32; 2],
    pub arity: u32,
    pub texture: u32,
    pub coord: u32,
    pub shift: [f32; 2],
    pub _pad: [u32; 3],
}

/// No texture / no `texcoord` connection.
pub const NONE: u32 = u32::MAX;

/// A program, encoded.
#[derive(Clone, Debug, Default)]
pub struct Encoded {
    pub consts: Vec<MxVal>,
    pub ops: Vec<MxOp>,
    pub imms: Vec<MxImm>,
}

fn val(v: &Val) -> MxVal {
    MxVal {
        v: v.v,
        arity: u32::from(v.arity),
    }
}

fn imm_of(v: &Val) -> MxImm {
    MxImm {
        v: v.v,
        arity: u32::from(v.arity),
        texture: NONE,
        coord: NONE,
        ..Default::default()
    }
}

impl Encoded {
    /// `program`, its textures resolved by `texture` (the index the device
    /// samples, or `None` for one it cannot take, which then reads the op's
    /// fallback). Every op encodes; curves and primvars, which the device
    /// does not carry, read their `default` there.
    pub fn new(
        program: &Program,
        mut texture: impl FnMut(&crust_core::TextureRef) -> Option<u32>,
    ) -> Encoded {
        let mut e = Encoded {
            consts: program.consts.iter().map(val).collect(),
            ..Default::default()
        };
        for op in &program.ops {
            let mut o = MxOp {
                imm: e.imms.len() as u32,
                ..Default::default()
            };
            let mut im = MxImm {
                texture: NONE,
                coord: NONE,
                ..Default::default()
            };
            let set = |o: &mut MxOp, xs: &[u32]| o.a[..xs.len()].copy_from_slice(xs);
            o.code = match op {
                Op::Const(v) => {
                    im = imm_of(v);
                    0
                }
                Op::Texture {
                    tex,
                    fallback,
                    scale,
                    offset,
                    arity,
                    shift,
                    coord,
                } => {
                    im = imm_of(fallback);
                    im.arity = u32::from(*arity);
                    im.texture = tex.as_ref().and_then(&mut texture).unwrap_or(NONE);
                    if im.texture == NONE {
                        // Declined: the fallback at its own arity, as the CPU.
                        im.arity = u32::from(fallback.arity);
                    }
                    im.scale = *scale;
                    im.offset = *offset;
                    im.shift = *shift;
                    im.coord = coord.unwrap_or(NONE);
                    1
                }
                Op::TexCoord { shift } => {
                    im.shift = *shift;
                    2
                }
                Op::Curve { fallback, .. } => {
                    im = imm_of(fallback);
                    3
                }
                Op::Primvar { fallback, .. } => {
                    im = imm_of(fallback);
                    4
                }
                Op::Normal => 5,
                Op::ViewDirection => 6,
                Op::Position => 7,
                Op::Unary { op, a } => {
                    o.sub = match op {
                        UnOp::Abs => 0,
                        UnOp::Ln => 1,
                        UnOp::Exp => 2,
                        UnOp::Sin => 3,
                        UnOp::Cos => 4,
                        UnOp::Asin => 5,
                        UnOp::Acos => 6,
                        UnOp::Sqrt => 7,
                        UnOp::Sign => 8,
                        UnOp::Floor => 9,
                        UnOp::Ceil => 10,
                        UnOp::Normalize => 11,
                    };
                    set(&mut o, &[*a]);
                    8
                }
                Op::Binary { op, a, b } => {
                    o.sub = match op {
                        BinOp::Add => 0,
                        BinOp::Sub => 1,
                        BinOp::Mul => 2,
                        BinOp::Div => 3,
                        BinOp::Pow => 4,
                        BinOp::Min => 5,
                        BinOp::Max => 6,
                        BinOp::Modulo => 7,
                    };
                    set(&mut o, &[*a, *b]);
                    9
                }
                Op::Mix { fg, bg, m } => {
                    set(&mut o, &[*fg, *bg, *m]);
                    10
                }
                Op::Clamp { a, low, high } => {
                    set(&mut o, &[*a, *low, *high]);
                    11
                }
                Op::Contrast { a, amount, pivot } => {
                    set(&mut o, &[*a, *amount, *pivot]);
                    12
                }
                Op::Remap {
                    a,
                    in_low,
                    in_high,
                    out_low,
                    out_high,
                } => {
                    set(&mut o, &[*a, *in_low, *in_high, *out_low, *out_high]);
                    13
                }
                Op::Invert { a, amount } => {
                    set(&mut o, &[*a, *amount]);
                    14
                }
                Op::Convert { a, arity } => {
                    o.sub = u32::from(*arity);
                    set(&mut o, &[*a]);
                    15
                }
                Op::Extract { a, index } => {
                    o.sub = *index as u32;
                    set(&mut o, &[*a]);
                    16
                }
                Op::Combine3 { a, b, c } => {
                    set(&mut o, &[*a, *b, *c]);
                    17
                }
                Op::Combine2 { a, b } => {
                    set(&mut o, &[*a, *b]);
                    18
                }
                Op::DotProduct { a, b } => {
                    set(&mut o, &[*a, *b]);
                    19
                }
                Op::Luminance { a, coeffs } => {
                    set(&mut o, &[*a, *coeffs]);
                    20
                }
                Op::NormalMap { a, scale } => {
                    set(&mut o, &[*a, *scale]);
                    21
                }
                Op::ArtisticIor {
                    reflectivity,
                    edge,
                    extinction,
                } => {
                    o.sub = u32::from(*extinction);
                    set(&mut o, &[*reflectivity, *edge]);
                    22
                }
                Op::Smoothstep { a, low, high } => {
                    set(&mut o, &[*a, *low, *high]);
                    23
                }
                Op::HsvAdjust { a, amount } => {
                    set(&mut o, &[*a, *amount]);
                    24
                }
                Op::RgbToHsv { a } => {
                    set(&mut o, &[*a]);
                    25
                }
                Op::HsvToRgb { a } => {
                    set(&mut o, &[*a]);
                    26
                }
                Op::Select {
                    cmp,
                    value1,
                    value2,
                    in1,
                    in2,
                } => {
                    o.sub = match cmp {
                        CmpOp::Greater => 0,
                        CmpOp::GreaterEq => 1,
                        CmpOp::Equal => 2,
                    };
                    set(&mut o, &[*value1, *value2, *in1, *in2]);
                    27
                }
                Op::CellNoise2 { a } => {
                    set(&mut o, &[*a]);
                    28
                }
                Op::HeightToNormal {
                    xp,
                    xm,
                    yp,
                    ym,
                    scale,
                } => {
                    set(&mut o, &[*xp, *xm, *yp, *ym, *scale]);
                    29
                }
            };
            e.imms.push(im);
            e.ops.push(o);
        }
        e
    }

    /// Slots a program fills: its constants, then one per op.
    pub fn slots(&self) -> usize {
        self.consts.len() + self.ops.len()
    }
}

/// `MxNode` in `device/closure.h`: one closure-tree node, a leaf's BSDF
/// inline.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct MxNode {
    pub kind: u32,
    pub a: u32,
    pub b: u32,
    pub slot: u32,
    pub bsdf: u32,
    pub sub: u32,
    pub weight: u32,
    pub normal: u32,
    pub tangent: u32,
    pub rotation: u32,
    pub p: [u32; 5],
    pub film_thickness: u32,
    pub film_ior: u32,
    /// A hair leaf's last four slots.
    pub q: [u32; 4],
}

/// `MxEmission`: an EDF term, `f0 = NONE` without a falloff.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct MxEmission {
    pub color: u32,
    pub weight: u32,
    pub f0: u32,
    pub f90: u32,
    pub exponent: u32,
}

/// A closure tree, encoded, or why the device cannot take it.
#[derive(Clone, Debug, Default)]
pub struct EncodedClosures {
    pub nodes: Vec<MxNode>,
    pub root: u32,
    pub emission: Vec<MxEmission>,
    pub thin_walled: u32,
    /// An absorbing interior volume's absorption slot; `NONE` without one.
    pub absorption: u32,
}

/// What keeps a MaterialX material off the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused {
    /// An interior volume that scatters (an absorbing one is taken).
    ScatteringVolume,
}

impl EncodedClosures {
    /// `c`, whose slots `program` fills. The program decides one thing
    /// here: whether an interior volume scatters (a slot that is not a
    /// constant zero counts as scattering).
    pub fn new(
        c: &crust_core::mtlx::Closures,
        program: &crust_core::mtlx::Program,
    ) -> Result<EncodedClosures, Refused> {
        let scattering_is_zero = |slot: u32| {
            let n = program.consts.len();
            let v = match (slot as usize).checked_sub(n) {
                None => program.consts.get(slot as usize).copied(),
                Some(i) => match program.ops.get(i) {
                    Some(Op::Const(v)) => Some(*v),
                    _ => None,
                },
            };
            v.is_some_and(|v| v.v[..v.arity.max(1) as usize].iter().all(|x| *x == 0.0))
        };
        use crust_core::mtlx::{Bsdf, Closure, DiffuseModel, ScatterMode, SheenMode};
        // An interior that only absorbs is Beer-Lambert along the path, as
        // a native glass's is; one that scatters needs free flights the
        // device does not take. Decided on the slots' constants: a volume
        // whose scattering is computed per hit is refused.
        let absorption = match &c.volume {
            None => NONE,
            Some(v) => match scattering_is_zero(v.scattering) {
                true => v.absorption,
                false => return Err(Refused::ScatteringVolume),
            },
        };
        let mode = |m: &ScatterMode| match m {
            ScatterMode::R => 0,
            ScatterMode::T => 1,
            ScatterMode::RT => 2,
        };
        let mut nodes = Vec::with_capacity(c.nodes.len());
        for n in &c.nodes {
            let mut o = MxNode {
                normal: NONE,
                tangent: NONE,
                rotation: NONE,
                film_thickness: NONE,
                film_ior: NONE,
                ..Default::default()
            };
            match n {
                Closure::Leaf(leaf) => {
                    o.kind = 0;
                    o.weight = leaf.weight;
                    o.normal = leaf.normal.unwrap_or(NONE);
                    o.tangent = leaf.tangent.unwrap_or(NONE);
                    o.rotation = leaf.rotation.unwrap_or(NONE);
                    let film = |o: &mut MxNode, f: &Option<crust_core::mtlx::ThinFilm>| {
                        if let Some(t) = f {
                            (o.film_thickness, o.film_ior) = (t.thickness, t.ior);
                        }
                    };
                    match &leaf.bsdf {
                        Bsdf::Diffuse {
                            model,
                            color,
                            roughness,
                        } => {
                            o.bsdf = 0;
                            o.sub = match model {
                                DiffuseModel::OrenNayar => 0,
                                DiffuseModel::Eon => 1,
                                DiffuseModel::Burley => 2,
                            };
                            o.p[..2].copy_from_slice(&[*color, *roughness]);
                        }
                        Bsdf::Dielectric {
                            tint,
                            ior,
                            roughness,
                            mode: m,
                            thin_film,
                            ..
                        } => {
                            film(&mut o, thin_film);
                            o.bsdf = 1;
                            o.sub = mode(m);
                            o.p[..3].copy_from_slice(&[*tint, *ior, *roughness]);
                        }
                        Bsdf::Conductor {
                            ior,
                            extinction,
                            roughness,
                            thin_film,
                        } => {
                            film(&mut o, thin_film);
                            o.bsdf = 2;
                            o.p[..3].copy_from_slice(&[*ior, *extinction, *roughness]);
                        }
                        Bsdf::Schlick {
                            color0,
                            color82,
                            color90,
                            exponent,
                            roughness,
                            mode: m,
                            thin_film,
                        } => {
                            film(&mut o, thin_film);
                            o.bsdf = 3;
                            o.sub = mode(m);
                            o.p = [*color0, *color82, *color90, *exponent, *roughness];
                        }
                        Bsdf::Sheen {
                            color,
                            roughness,
                            mode: m,
                        } => {
                            o.bsdf = 4;
                            o.sub = u32::from(*m == SheenMode::Zeltner);
                            o.p[..2].copy_from_slice(&[*color, *roughness]);
                        }
                        Bsdf::Subsurface {
                            color,
                            radius,
                            anisotropy,
                        } => {
                            o.bsdf = 6;
                            o.p[..3].copy_from_slice(&[*color, *radius, *anisotropy]);
                        }
                        Bsdf::Hair {
                            tint_r,
                            tint_tt,
                            tint_trt,
                            ior,
                            roughness_r,
                            roughness_tt,
                            roughness_trt,
                            cuticle_angle,
                            absorption,
                        } => {
                            o.bsdf = 7;
                            o.p = [*tint_r, *tint_tt, *tint_trt, *ior, *roughness_r];
                            o.q = [*roughness_tt, *roughness_trt, *cuticle_angle, *absorption];
                        }
                        Bsdf::Translucent { color } => {
                            o.bsdf = 5;
                            o.p[0] = *color;
                        }
                    }
                }
                Closure::Layer { top, base } => {
                    o.kind = 1;
                    (o.a, o.b) = (*top, *base);
                }
                Closure::Mix { fg, bg, mix } => {
                    o.kind = 2;
                    (o.a, o.b, o.slot) = (*fg, *bg, *mix);
                }
                Closure::Add { a, b } => {
                    o.kind = 3;
                    (o.a, o.b) = (*a, *b);
                }
                Closure::Multiply { input, weight } => {
                    o.kind = 4;
                    (o.a, o.slot) = (*input, *weight);
                }
                Closure::Empty => o.kind = 5,
            }
            nodes.push(o);
        }
        Ok(EncodedClosures {
            nodes,
            root: c.root.unwrap_or(NONE),
            emission: c
                .emission
                .iter()
                .map(|e| MxEmission {
                    color: e.color,
                    weight: e.weight,
                    f0: e.falloff.map_or(NONE, |f| f.color0),
                    f90: e.falloff.map_or(NONE, |f| f.color90),
                    exponent: e.falloff.map_or(NONE, |f| f.exponent),
                })
                .collect(),
            thin_walled: c.thin_walled.unwrap_or(NONE),
            absorption,
        })
    }
}
