//! The GPU seam: a committed [`crust_core::Scene`] flattened into plain-data
//! buffers any device backend uploads unchanged. Vendor-neutral and safe:
//! OptiX (first), HIP/HIPRT and Vulkan ray query all read the same tables.
//!
//! `deny(unsafe_code)`, not `forbid`: the `optix` feature's one FFI call
//! (`optix::render`) is the crate's only audited `unsafe` block.
#![deny(unsafe_code)]

pub mod mtlx;
#[cfg(feature = "optix")]
pub mod optix;
mod scene;

pub use scene::{
    ENV_H, ENV_W, FlatLights, FlatMtlx, FlatScene, GpuDistant, GpuInstance, GpuMaterial, GpuMtlx,
    GpuTriangle, MAT_EMITTER_ONLY, MAT_ONE_SIDED, MAT_THIN_WALLED, MAT_TRANSPARENT, MX_MAX_SLOTS,
    NO_ID, Unsupported,
};
