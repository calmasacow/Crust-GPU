// Host side of the OptiX backend: one C entry point the Rust crate calls.
// Builds a GAS over the triangle soup, a raygen/miss/closest-hit pipeline,
// launches once per sample (accumulating), and copies the mean back.
#include <cuda_runtime.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stack_size.h>
#include <optix_stubs.h>
#include <cstdio>
#include <cstring>
#include <vector>
#include "params.h"
#include "qmc.h"
#include "mtlx.h"
#include "closure.h"

namespace {
struct Fail {
    char msg[512];
};

#define CU(x)                                                                                  \
    do {                                                                                       \
        cudaError_t e_ = (x);                                                                  \
        if (e_ != cudaSuccess) {                                                               \
            Fail f; snprintf(f.msg, sizeof f.msg, "%s: %s", #x, cudaGetErrorString(e_));       \
            throw f;                                                                           \
        }                                                                                      \
    } while (0)
#define OX(x)                                                                                  \
    do {                                                                                       \
        OptixResult r_ = (x);                                                                  \
        if (r_ != OPTIX_SUCCESS) {                                                             \
            Fail f; snprintf(f.msg, sizeof f.msg, "%s: %s (%s)", #x, optixGetErrorName(r_), oxlog); \
            throw f;                                                                           \
        }                                                                                      \
    } while (0)

// Device allocations freed however the render ends.
struct Arena {
    std::vector<void*> ptrs;
    template <class T> T* alloc(size_t bytes) {
        void* p = nullptr;
        CU(cudaMalloc(&p, bytes ? bytes : 1));
        ptrs.push_back(p);
        return static_cast<T*>(p);
    }
    template <class T> T* upload(const T* src, size_t n) {
        T* d = alloc<T>(n * sizeof(T));
        if (n) CU(cudaMemcpy(d, src, n * sizeof(T), cudaMemcpyHostToDevice));
        return d;
    }
    ~Arena() { for (void* p : ptrs) cudaFree(p); }
};

template <class T> struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) Record {
    char header[OPTIX_SBT_RECORD_HEADER_SIZE];
    T data;
};
struct Empty {};

char oxlog[2048];
size_t oxlog_len = sizeof oxlog;

void render(const CrustOptixScene& s, float* out) {
    Arena arena;
    CU(cudaFree(nullptr));  // create the primary context
    OX(optixInit());
    OptixDeviceContext ctx = nullptr;
    OptixDeviceContextOptions copts = {};
    // Driver messages (levels 1-2: fatal, error) land in the error text.
    copts.logCallbackFunction = [](unsigned, const char* tag, const char* msg, void*) {
        size_t n = strlen(oxlog);
        snprintf(oxlog + n, sizeof oxlog - n, "[%s] %s ", tag, msg);
    };
    copts.logCallbackLevel = 2;
    OX(optixDeviceContextCreate(nullptr, &copts, &ctx));
    struct CtxGuard { OptixDeviceContext c; ~CtxGuard() { optixDeviceContextDestroy(c); } } cg{ctx};

    // ---- geometry: one GAS per triangle run the host lays out (a mask run
    // of the top level, or of one prototype), shared by every instance that
    // places it; one IAS over the instances. An instance's OptiX id is its
    // index: the kernel reads its run, rule and transform from `instances`.
    GpuTriangle* d_tris = s.tris.len ? arena.upload(s.tris.ptr, s.tris.len) : nullptr;
    GpuMaterial* d_mats = arena.upload(s.mats.ptr, s.mats.len);
    GpuInstance* d_insts = s.instances.len ? arena.upload(s.instances.ptr, s.instances.len) : nullptr;

    auto build = [&](const OptixBuildInput& bi, OptixBuildFlags flags) {
        OptixAccelBuildOptions ao = {};
        ao.buildFlags = flags;
        ao.operation = OPTIX_BUILD_OPERATION_BUILD;
        OptixAccelBufferSizes sizes;
        OX(optixAccelComputeMemoryUsage(ctx, &ao, &bi, 1, &sizes));
        void* temp = arena.alloc<char>(sizes.tempSizeInBytes);
        void* out = arena.alloc<char>(sizes.outputSizeInBytes);
        OptixTraversableHandle h = 0;
        OX(optixAccelBuild(ctx, 0, &ao, &bi, 1, reinterpret_cast<CUdeviceptr>(temp), sizes.tempSizeInBytes,
                           reinterpret_cast<CUdeviceptr>(out), sizes.outputSizeInBytes, &h, nullptr, 0));
        return h;
    };

    std::vector<OptixInstance> instances;
    std::vector<std::pair<uint32_t, OptixTraversableHandle>> gas;  // by run start
    uint32_t flags = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
    for (uint32_t i = 0; i < s.instances.len; ++i) {
        const GpuInstance& gi = s.instances.ptr[i];
        OptixTraversableHandle h = 0;
        for (auto& g : gas)
            if (g.first == gi.first) h = g.second;
        if (!h) {
            // GpuTriangle is 112B; OptiX wants packed float3 positions.
            std::vector<float> packed(size_t(gi.count) * 9);
            for (uint32_t t = 0; t < gi.count; ++t) memcpy(&packed[9 * size_t(t)], s.tris.ptr[gi.first + t].p, 36);
            CUdeviceptr verts = reinterpret_cast<CUdeviceptr>(arena.upload(packed.data(), packed.size()));
            OptixBuildInput bi = {};
            bi.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
            bi.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
            bi.triangleArray.vertexStrideInBytes = 12;
            bi.triangleArray.numVertices = gi.count * 3;
            bi.triangleArray.vertexBuffers = &verts;
            bi.triangleArray.flags = &flags;
            bi.triangleArray.numSbtRecords = 1;
            h = build(bi, OPTIX_BUILD_FLAG_PREFER_FAST_TRACE);
            gas.push_back({gi.first, h});
        }
        OptixInstance inst = {};
        memcpy(inst.transform, gi.xf, sizeof inst.transform);
        inst.instanceId = i;
        inst.visibilityMask = gi.mask & 0xff;
        inst.flags = OPTIX_INSTANCE_FLAG_NONE;
        inst.traversableHandle = h;
        instances.push_back(inst);
    }
    // No triangles (a scene of curves alone, or of lights at infinity): a
    // null handle, which optixTrace treats as a miss everywhere.
    OptixTraversableHandle handle = 0;
    if (!instances.empty()) {
        OptixInstance* d_inst = arena.upload(instances.data(), instances.size());
        OptixBuildInput ib = {};
        ib.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
        ib.instanceArray.instances = reinterpret_cast<CUdeviceptr>(d_inst);
        ib.instanceArray.numInstances = uint32_t(instances.size());
        handle = build(ib, OPTIX_BUILD_FLAG_NONE);
    }

    // ---- pipeline
    OptixModuleCompileOptions mo = {};
    OptixPipelineCompileOptions po = {};
    po.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING;
    po.numPayloadValues = 6;
    po.numAttributeValues = 2;
    po.pipelineLaunchParamsVariableName = "params";
    po.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;
    OptixModule module = nullptr;
    oxlog[0] = 0;
    oxlog_len = sizeof oxlog;
    OX(optixModuleCreate(ctx, &mo, &po, s.module, s.module_len, oxlog, &oxlog_len, &module));

    OptixProgramGroupDesc desc[3] = {};
    desc[0].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    desc[0].raygen = {module, "__raygen__path"};
    desc[1].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    desc[1].miss = {module, "__miss__none"};
    desc[2].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    desc[2].hitgroup.moduleCH = module;
    desc[2].hitgroup.entryFunctionNameCH = "__closesthit__tri";
    OptixProgramGroupOptions pgo = {};
    OptixProgramGroup groups[3];
    oxlog_len = sizeof oxlog;
    OX(optixProgramGroupCreate(ctx, desc, 3, &pgo, oxlog, &oxlog_len, groups));

    OptixPipelineLinkOptions lo = {};
    lo.maxTraceDepth = 1;
    OptixPipeline pipe = nullptr;
    oxlog_len = sizeof oxlog;
    OX(optixPipelineCreate(ctx, &po, &lo, groups, 3, oxlog, &oxlog_len, &pipe));
    OptixStackSizes ss = {};
    for (auto g : groups) OX(optixUtilAccumulateStackSizes(g, &ss, pipe));
    unsigned dcT, dcS, cont;
    OX(optixUtilComputeStackSizes(&ss, 1, 0, 0, &dcT, &dcS, &cont));
    OX(optixPipelineSetStackSize(pipe, dcT, dcS, cont, 2));  // IAS over GASes

    // ---- SBT: one empty record per group
    Record<Empty> recs[3];
    for (int i = 0; i < 3; ++i) OX(optixSbtRecordPackHeader(groups[i], &recs[i]));
    Record<Empty>* d_recs = arena.upload(recs, 3);
    OptixShaderBindingTable sbt = {};
    sbt.raygenRecord = reinterpret_cast<CUdeviceptr>(&d_recs[0]);
    sbt.missRecordBase = reinterpret_cast<CUdeviceptr>(&d_recs[1]);
    sbt.missRecordStrideInBytes = sizeof(Record<Empty>);
    sbt.missRecordCount = 1;
    sbt.hitgroupRecordBase = reinterpret_cast<CUdeviceptr>(&d_recs[2]);
    sbt.hitgroupRecordStrideInBytes = sizeof(Record<Empty>);
    sbt.hitgroupRecordCount = 1;

    // ---- launch
    size_t npix = size_t(s.width) * s.height;
    float4* d_acc = arena.alloc<float4>(npix * sizeof(float4));
    CU(cudaMemset(d_acc, 0, npix * sizeof(float4)));
    Params p = {};
    p.handle = handle;
    p.tris = d_tris;
    p.mats = d_mats;
    p.instances = d_insts;
    auto opt = [&](auto* src, size_t n) { return n ? arena.upload(src, n) : nullptr; };
    p.emitters = opt(s.emitters.ptr, s.emitters.len);
    p.emitter_cdf = opt(s.emitter_cdf.ptr, s.emitter_cdf.len);
    p.tri_pmf = opt(s.tri_pmf.ptr, s.tri_pmf.len);
    p.env = opt(s.env.ptr, s.env.len);
    p.env_marginal = opt(s.env_marginal.ptr, s.env_marginal.len);
    p.env_conditional = opt(s.env_conditional.ptr, s.env_conditional.len);
    p.env_pdf_uv = opt(s.env_pdf_uv.ptr, s.env_pdf_uv.len);
    p.shapes = opt(s.shapes.ptr, s.shapes.len);
    p.shape_data = opt(s.shape_data.ptr, s.shape_data.len);
    p.distant = opt(s.distant.ptr, s.distant.len);
    p.fuzz_ltc = opt(s.fuzz_ltc.ptr, s.fuzz_ltc.len);
    p.texels = reinterpret_cast<const float4*>(opt(s.texels.ptr, s.texels.len));
    p.levels = opt(s.levels.ptr, s.levels.len);
    p.tiles = opt(s.tiles.ptr, s.tiles.len);
    p.textures = opt(s.textures.ptr, s.textures.len);
    p.inputs = opt(s.inputs.ptr, s.inputs.len);
    p.mtlx = opt(s.mtlx.ptr, s.mtlx.len);
    p.mx_consts = opt(s.mx_consts.ptr, s.mx_consts.len);
    p.mx_ops = opt(s.mx_ops.ptr, s.mx_ops.len);
    p.mx_imms = opt(s.mx_imms.ptr, s.mx_imms.len);
    p.mx_nodes = opt(s.mx_nodes.ptr, s.mx_nodes.len);
    p.mx_emission = opt(s.mx_emission.ptr, s.mx_emission.len);
    p.bsdl = opt(s.bsdl.ptr, s.bsdl.len);
    p.n_emitters = s.emitters.len;
    p.n_distant = s.distant.len;
    p.n_tri_pmf = s.tri_pmf.len;
    p.p_emitters = s.p_emitters;
    p.p_infinite = s.p_infinite;
    p.env_w = s.env_w;
    p.env_h = s.env_h;
    memcpy(p.cam, s.cam, sizeof p.cam);
    p.width = s.width;
    p.height = s.height;
    p.max_depth = s.max_depth;
    p.seed = s.seed;
    p.clamp = s.clamp;
    p.pixel_span = s.pixel_span;
    for (uint32_t i = 0; i < s.mats.len; ++i) {
        const GpuMaterial& m = s.mats.ptr[i];
        p.has_thin_walls |= (m.flags & MAT_THIN_WALLED) != 0;
        p.has_cutouts |= m.transparency > 0.f || (m.mtlx != 0xffffffffu && s.mtlx.ptr[m.mtlx].opacity != 0xffffffffu);
    }
    p.accum = d_acc;
    Params* d_p = arena.alloc<Params>(sizeof(Params));
    oxlog[0] = 0;
    for (uint32_t i = 0; i < s.spp; ++i) {
        p.sample = i;
        CU(cudaMemcpy(d_p, &p, sizeof p, cudaMemcpyHostToDevice));
        OX(optixLaunch(pipe, 0, reinterpret_cast<CUdeviceptr>(d_p), sizeof(Params), &sbt, s.width, s.height, 1));
    }
    CU(cudaDeviceSynchronize());
    CU(cudaMemcpy(out, d_acc, npix * sizeof(float4), cudaMemcpyDeviceToHost));

    optixPipelineDestroy(pipe);
    for (auto g : groups) optixProgramGroupDestroy(g);
    optixModuleDestroy(module);
}
}  // namespace

// Renders `s` into `out` (width*height RGBA, rows bottom-up, A = sample
// count). Returns 0, or non-zero with a message in `err`.
extern "C" int crust_optix_render(const CrustOptixScene* s, float* out, char* err, size_t err_len) {
    oxlog[0] = 0;
    try {
        render(*s, out);
        return 0;
    } catch (const Fail& f) {
        snprintf(err, err_len, "%s", f.msg);
        return 1;
    }
}

// The device sampler, run on the host: `tests/qmc.rs` pins it to
// openqmc-rs bit for bit. Draws `draw_sample::<4>` (out[0..4]) and the
// first `draw_rnd` (out[4]) of the domain `keys[0..n]` below the root of
// pixel (x, y), frame, sample.
extern "C" void crust_qmc_probe(int32_t x, int32_t y, int32_t frame, int32_t sample, const int32_t* keys,
                                uint32_t n, uint32_t* out) {
    QmcState s = qmc_pixel(x, y, frame, sample);
    for (uint32_t i = 0; i < n; ++i) s = qmc_domain(s, keys[i]);
    qmc_draw(s, out);
    out[4] = qmc_pcg_output(qmc_pcg_transition(s.pattern_id + s.sample_id));
}

// The device's MaterialX evaluator, run on the host: `tests/mtlx.rs` pins it
// to crust-mtlx's interpreter. Textures call back into Rust.
extern "C" void crust_mtlx_texture(uint32_t index, float u, float v, float width, float* out);
void mx_texture(uint32_t index, float u, float v, float width, float out[4]) {
    crust_mtlx_texture(index, u, v, width, out);
}
extern "C" void crust_mtlx_probe(const MxVal* consts, uint32_t n_consts, const MxOp* ops, uint32_t n_ops,
                                 const MxImm* imm, const MxCtx* ctx, MxVal* slots) {
    mx_eval(consts, n_consts, ops, n_ops, imm, *ctx, slots);
}

// The device's closure evaluator, run on the host (`tests/mtlx.rs`): the
// tree resolved over `slots` at one shading point, then its value and
// mixture density toward each of `n_dirs` world directions.
extern "C" void crust_closure_probe(const MxNode* nodes, uint32_t root, const MxEmission* emission,
                                    uint32_t n_emission, uint32_t thin_walled, const MxVal* slots,
                                    const float* tables, const float* ltc, const float* geom, const float* dirs,
                                    uint32_t n_dirs, float* out) {
    MxClosures cl = {nodes, root, emission, n_emission, thin_walled};
    // geom: normal[3], tangent[3], v_world[3], luma[3], front
    MxWalk w;
    w.s = slots;
    w.tables = tables;
    w.ltc = ltc;
    w.normal = c3(geom[0], geom[1], geom[2]);
    w.tangent = c3(geom[3], geom[4], geom[5]);
    w.v_world = c3(geom[6], geom[7], geom[8]);
    w.luma = c3(geom[9], geom[10], geom[11]);
    w.front = geom[12] > 0.5f;
    w.thin_walled = thin_walled != 0xffffffffu && slots[thin_walled].v[0] > 0.5f;
    MxResolved r;
    mx_resolve(cl, w, r);
    for (uint32_t i = 0; i < n_dirs; ++i) {
        float pdf;
        C3 v = mx_eval(r, c3(dirs[3 * i], dirs[3 * i + 1], dirs[3 * i + 2]), pdf);
        out[4 * i] = v.x; out[4 * i + 1] = v.y; out[4 * i + 2] = v.z; out[4 * i + 3] = pdf;
    }
}
