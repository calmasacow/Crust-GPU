// The trait lives in `material/material.rs` beside its implementations;
// renaming the file to satisfy the lint would only churn the history.
#[allow(clippy::module_inception)]
mod material;
pub use material::{
    BsdfDraw, CurveNeeds, Material, Resolution, ScatterSample, ShadingPoint, SubsurfaceEntry,
};
mod emissive;
pub use emissive::Emissive;
pub(crate) mod brdf;
pub mod closure;
pub mod lobe;
mod ltc_sheen_table;
mod openpbr;
mod pattern;
pub use openpbr::{InteriorCache, OpenPBR, ResolvedOpenPBR};
pub mod materialx;
pub use materialx::MtlxMaterial;
pub mod displacement;
pub mod preview_surface;
pub use closure::ResolvedClosure;
pub use displacement::{DispRemap, Displacement, DisplacementValue, VertexCtx, VertexField};
pub use preview_surface::PreviewSurface;

/// Zeltner's sheen LTC table (OpenPBR's fuzz), `[α][cosθo]` on
/// `FUZZ_LTC_N × FUZZ_LTC_N` steps, each `[a⁻¹, b⁻¹, R]`: what a device
/// backend uploads to evaluate the fuzz exactly as the CPU does.
pub const FUZZ_LTC_N: usize = ltc_sheen_table::N;
pub static FUZZ_LTC_TABLE: &[[f32; 3]] = &ltc_sheen_table::LTC_SHEEN_VOLUME;

/// BSDL's baked energy tables, in the order a device backend uploads them:
/// GGX (`16 × 16`), then the dielectric reflect-front, reflect-back,
/// both-front and both-back tables (`32 × 16 × 16` each). Layout and axes:
/// `closure::bsdl_tables`.
pub fn bsdl_energy_tables() -> [&'static [f32]; 5] {
    closure::bsdl_energy_tables()
}
