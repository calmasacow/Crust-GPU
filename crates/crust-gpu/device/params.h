// Launch parameters: the shim fills them, the kernel reads `params`.
#pragma once
#include <optix_types.h>
#include <vector_types.h>
#include "shared.h"

struct Params {
    OptixTraversableHandle handle;
    const GpuTriangle* tris;
    const GpuMaterial* mats;
    const GpuInstance* instances;
    const uint32_t* emitters;
    const float* emitter_cdf;
    const float* tri_pmf;
    const float* env;
    const float* env_marginal;
    const float* env_conditional;
    const float* env_pdf_uv;
    const GpuDistant* distant;
    const GpuShape* shapes;
    const float* shape_data;
    const float* fuzz_ltc;
    const float4* texels;
    const GpuLevel* levels;
    const GpuTile* tiles;
    const GpuTexture* textures;
    const GpuTexInput* inputs;
    const GpuMtlx* mtlx;
    const MxVal* mx_consts;
    const MxOp* mx_ops;
    const MxImm* mx_imms;
    const MxNode* mx_nodes;
    const MxEmission* mx_emission;
    const float* bsdl;
    uint32_t n_emitters, n_distant, n_tri_pmf;
    float p_emitters, p_infinite;
    unsigned env_w, env_h;
    float cam[4][3];
    unsigned width, height, max_depth, seed, sample;
    float clamp;
    float pixel_span;
    unsigned has_thin_walls, has_cutouts;
    float4* accum;
};
