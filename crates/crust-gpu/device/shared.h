// Layouts shared by the Rust host (crust_gpu::scene), the C++ shim and the
// device kernel. Change all three together; both sides assert the sizes.
#pragma once
#include <stdint.h>

struct GpuTriangle {
    float p[3][3];
    float n[3][3];  // per-vertex shading normals (face normal when none)
    uint32_t material;
    uint32_t mask;  // crust_rt::RayMask: camera 1, shadow 2, indirect 4
    float uv[3][2];  // UV chart corners, vertex order (zero without one)
    float uv_density;  // chart units per world unit; 0 = point-sample
    float _pad;
};

#define MAT_ONE_SIDED 1u
#define MAT_TRANSPARENT 2u
#define MAT_EMITTER_ONLY 4u
#define MAT_THIN_WALLED 8u

#define MASK_CAMERA 1u
#define MASK_SHADOW 2u
#define MASK_INDIRECT 4u

struct GpuMaterial {
    float base_color[3];
    float base_weight;
    float specular_color[3];
    float base_metalness;
    float emission[3];
    float specular_roughness;
    float specular_ior;
    float specular_weight;
    float base_diffuse_roughness;
    uint32_t flags;
    float coat_color[3];
    float coat_weight;
    float coat_roughness;
    float coat_ior;
    float coat_darkening;
    float fuzz_weight;
    float fuzz_color[3];
    float fuzz_roughness;
    float transmission_color[3];
    float transmission_weight;
    float transmission_iors[3];
    float interior_sigma_t[3];
    uint32_t dispersion;
    uint32_t first_input, n_inputs;
    uint32_t mtlx;  // index into the MaterialX table, ~0: none
    uint32_t shape; // index into the light shapes, ~0: none
    float transparency;  // 1 - geometry_opacity; 0 opaque
};

// A UsdLux light's shaping and texture (lux.rs `Shaping::factor`,
// `RectTexture::at`); tables in `shape_data`.
struct GpuShape {
    float axis[3];
    float focus;  // <= 0: none
    float focus_tint[3];
    float cone_angle;  // radians
    float cone_softness;
    float ies_angle_scale, ies_inv_norm;
    uint32_t ies_n_v, ies_n_h, ies_first;  // n_v == 0: no IES
    float world_to_light[3][3];
    uint32_t tex_w, tex_h, tex_first;  // tex_w == 0: no texture
    float origin[3], dual_u[3], dual_v[3];
};

struct GpuLevel { uint32_t offset, width, height, _pad; };
struct GpuTile { uint32_t number, first_level, n_levels, _pad; };
struct GpuTexture {
    uint32_t first_tile, n_tiles, tiled, has_gamut;
    float gamut[3][4];
};
struct GpuTexInput {
    float scale[4], bias[4], fallback[4];
    uint32_t texture, target, output;
    uint32_t wrap[2];
    uint32_t tiled;
    uint32_t _pad[2];
};

// One OptiX instance: triangles [first, first + count) placed by `xf`
// (row-major 3x4). A hit names material `id_offset + tri.material` when
// `id_offset` is not ~0, else `geom_id` when that is not, else the
// triangle's own. `identity`: world-space triangles, nothing to transform.
struct GpuInstance {
    float xf[3][4];
    uint32_t first, count, mask, geom_id, id_offset, identity;
    float uv_scale;  // multiplies a prototype triangle's uv_density
    uint32_t _pad;
};

struct GpuDistant {
    float dir[3];  // toward the light
    float cos_max;
    float radiance[3];
    float pdf;
};

#include "closure.h"

// One MaterialX material: its program's ranges in the shared constant, op
// and immediate pools, its closure tree's in the node and EDF pools.
struct GpuMtlx {
    uint32_t first_const, n_consts, first_op, n_ops;
    uint32_t root, first_node, first_emission, n_emission;
    uint32_t thin_walled, can_emit, absorption, opacity;  // volume / opacity slots, ~0 none
};

// A borrowed host slice: a struct of its own, as Rust's `Slice<T>` is, so
// the two pad alike.
#define SLICE(T, name) struct { const T* ptr; uint32_t len; } name

// What the Rust host hands the shim: borrowed buffers plus the render setup.
struct CrustOptixScene {
    SLICE(GpuTriangle, tris);
    SLICE(GpuMaterial, mats);
    SLICE(GpuInstance, instances);
    SLICE(uint32_t, emitters);
    SLICE(float, emitter_cdf);
    SLICE(float, tri_pmf);
    SLICE(float, env);  // RGB triples
    SLICE(float, env_marginal);
    SLICE(float, env_conditional);
    SLICE(float, env_pdf_uv);
    SLICE(GpuDistant, distant);
    SLICE(GpuShape, shapes);
    SLICE(float, shape_data);
    SLICE(float, fuzz_ltc);  // FUZZ_LTC_N² × [a⁻¹, b⁻¹, R]
    SLICE(float, texels);  // RGBA
    SLICE(GpuLevel, levels);
    SLICE(GpuTile, tiles);
    SLICE(GpuTexture, textures);
    SLICE(GpuTexInput, inputs);
    SLICE(GpuMtlx, mtlx);
    SLICE(MxVal, mx_consts);
    SLICE(MxOp, mx_ops);
    SLICE(MxImm, mx_imms);
    SLICE(MxNode, mx_nodes);
    SLICE(MxEmission, mx_emission);
    SLICE(float, bsdl);
    float p_emitters, p_infinite;
    uint32_t env_w, env_h;
    float cam[4][3];  // origin, lower-left corner, horizontal, vertical
    uint32_t width, height, spp, max_depth, seed;
    float clamp;  // indirect clamp, 0 = off
    float pixel_span;  // Camera::pixel_span; 0 = no ray cones (point-sample)
    const char* module;
    uint64_t module_len;
};

#ifdef __cplusplus
static_assert(sizeof(GpuTriangle) == 112, "GpuTriangle layout");
static_assert(sizeof(GpuMaterial) == 176, "GpuMaterial layout");
static_assert(sizeof(GpuDistant) == 32, "GpuDistant layout");
static_assert(sizeof(GpuInstance) == 80, "GpuInstance layout");
static_assert(sizeof(GpuShape) == 140, "GpuShape layout");
static_assert(sizeof(GpuTexture) == 64, "GpuTexture layout");
static_assert(sizeof(GpuTexInput) == 80, "GpuTexInput layout");
static_assert(sizeof(MxVal) == 20, "MxVal layout");
static_assert(sizeof(MxOp) == 32, "MxOp layout");
static_assert(sizeof(MxImm) == 64, "MxImm layout");
static_assert(sizeof(MxNode) == 84, "MxNode layout");
static_assert(sizeof(MxEmission) == 20, "MxEmission layout");
static_assert(sizeof(GpuMtlx) == 48, "GpuMtlx layout");
static_assert(sizeof(CrustOptixScene) == 528, "CrustOptixScene layout: see optix.rs");
#endif
