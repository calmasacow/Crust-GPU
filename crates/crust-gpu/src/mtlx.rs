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
