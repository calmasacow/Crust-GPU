// Megakernel path tracer: OpenPBR base slab (EON diffuse, GGX dielectric
// specular, F82 metal), emission, one lat-long dome. Mirrors
// crust-core's tracer/path.rs and material/openpbr/lobes.rs for that subset.
#include <optix.h>
#include "shared.h"
#include "params.h"
#include "qmc.h"
#include "sss.h"

extern "C" { __constant__ Params params; }

#define PI 3.14159265358979f
#define TAU 6.28318530717959f
#define T_MIN 1e-3f  // crust_core::TRACE_T_MIN

struct V3 { float x, y, z; };
__device__ __forceinline__ V3 v3(float x, float y, float z) { return {x, y, z}; }
__device__ __forceinline__ V3 v3s(float s) { return {s, s, s}; }
__device__ __forceinline__ V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
__device__ __forceinline__ V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
__device__ __forceinline__ V3 operator*(V3 a, V3 b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
__device__ __forceinline__ V3 operator*(V3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
__device__ __forceinline__ V3 operator/(V3 a, V3 b) { return {a.x / b.x, a.y / b.y, a.z / b.z}; }
__device__ __forceinline__ float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ V3 cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
__device__ __forceinline__ V3 normalize(V3 a) { return a * rsqrtf(dot(a, a)); }
__device__ __forceinline__ V3 ld(const float* p) { return {p[0], p[1], p[2]}; }
__device__ __forceinline__ V3 clamp01(V3 a) { return {fminf(fmaxf(a.x, 0.f), 1.f), fminf(fmaxf(a.y, 0.f), 1.f), fminf(fmaxf(a.z, 0.f), 1.f)}; }
__device__ __forceinline__ float maxc(V3 a) { return fmaxf(a.x, fmaxf(a.y, a.z)); }
__device__ __forceinline__ float pow5(float x) { float x2 = x * x; return x2 * x2 * x; }

// The CPU's domain keys (tracer/path.rs `K_*`): the GPU draws the samples the
// CPU draws, from the same openqmc Sobol domains (`qmc.h`).
#define K_CAMERA 0
#define K_PATH 1
#define K_NEE 0
#define K_BSDF 2
#define K_RR 5
#define K_CUTOUT 9
#define K_THIN 10
#define K_SSS 8

// The slots one MaterialX program may fill (`crust_gpu::MX_MAX_SLOTS`).
#define MX_MAX_SLOTS 128

// ---- OpenPBR base slab (brdf.rs / openpbr/lobes.rs) ------------------------
#define EON_A (0.5f - 2.0f / (3.0f * PI))
#define EON_B (2.0f / 3.0f - 28.0f / (15.0f * PI))

__device__ float f0_from_ior(float ior) { float r = (ior - 1.f) / (ior + 1.f); return r * r; }

__device__ float eon_albedo(float mu, float r) {
    float m = 1.f - fminf(fmaxf(mu, 0.f), 1.f);
    float g = m * (0.05710853f + m * (0.49188187f + m * (-0.33218144f + m * 0.07144299f)));
    return (1.f + r * g) / (1.f + EON_A * r);
}

__device__ V3 eon_diffuse(V3 rho, float r, V3 v, V3 l) {
    rho = clamp01(rho);
    float s = dot(v, l) - v.z * l.z;
    float s_over_t = s > 0.f ? s / fmaxf(fmaxf(v.z, l.z), 1e-6f) : s;
    float af = 1.f / (1.f + EON_A * r);
    V3 f_ss = rho * (af / PI * (1.f + r * s_over_t));
    float e_o = eon_albedo(l.z, r), e_i = eon_albedo(v.z, r);
    float avg_e = af * (1.f + EON_B * r);
    V3 rho_ms = (rho * rho * avg_e) / (v3s(1.f) - rho * (1.f - avg_e));
    const float EPS = 1e-7f;
    return f_ss + rho_ms * ((1.f / PI) * fmaxf(1.f - e_o, EPS) * fmaxf(1.f - e_i, EPS) / fmaxf(1.f - avg_e, EPS));
}

__device__ V3 schlick(float c, V3 f0) { return f0 + (v3s(1.f) - f0) * pow5(1.f - c); }

__device__ V3 f82_tint(float c, V3 f0, V3 tint) {
    const float MU_BAR = 1.f / 7.f;
    float mu = fminf(fmaxf(c, 0.f), 1.f);
    float omb = 1.f - MU_BAR, omb6 = omb * omb * omb; omb6 *= omb6;
    V3 a = schlick(MU_BAR, f0) * (v3s(1.f) - tint) * (1.f / (MU_BAR * omb6));
    float om = 1.f - mu, om6 = om * om * om; om6 *= om6;
    return clamp01(schlick(mu, f0) - a * (mu * om6));
}

__device__ float alpha_of(const GpuMaterial& m) { return fmaxf(m.specular_roughness * m.specular_roughness, 1e-4f); }

__device__ float ggx_d(V3 h, float a) {
    float tx = h.x / a, ty = h.y / a, nz = fmaxf(h.z, 1e-4f);
    float t = tx * tx + ty * ty + nz * nz;
    return 1.f / (PI * a * a * t * t);
}
__device__ float lambda(V3 w, float a) {
    float a2 = (w.x * a) * (w.x * a) + (w.y * a) * (w.y * a);
    float n2 = fmaxf(w.z * w.z, 1e-8f);
    return (-1.f + sqrtf(1.f + a2 / n2)) * 0.5f;
}

// ---- Textures (crust-assets uv_texture + mip_filter, preview_surface) ------
struct V4 { float x, y, z, w; };
__device__ __forceinline__ V4 v4lerp(V4 a, V4 b, float t) {
    return {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t, a.w + (b.w - a.w) * t};
}
__device__ __forceinline__ V4 texel(const GpuLevel& L, unsigned x, unsigned y) {
    float4 t = params.texels[L.offset + y * L.width + x];
    return {t.x, t.y, t.z, t.w};
}

// mip_filter `Taps` + uv_texture `bilinear`: texel centres at integers, rows
// top-down (row 0 is v = 1), taps clamped to the level's edges.
__device__ V4 tex_bilinear(const GpuLevel& L, float u, float v) {
    float x = u * L.width - 0.5f, y = (1.f - v) * L.height - 0.5f;
    float x0 = floorf(x), y0 = floorf(y);
    auto ci = [](float i, unsigned n) { return min((unsigned)fmaxf(i, 0.f), n - 1); };
    unsigned xa = ci(x0, L.width), xb = ci(x0 + 1.f, L.width), ya = ci(y0, L.height), yb = ci(y0 + 1.f, L.height);
    float fx = x - x0, fy = y - y0;
    V4 top = v4lerp(texel(L, xa, ya), texel(L, xb, ya), fx);
    V4 bot = v4lerp(texel(L, xa, yb), texel(L, xb, yb), fx);
    return v4lerp(top, bot, fy);
}

// mip_filter `trilinear`: the level whose texels match the footprint.
__device__ V4 tex_trilinear(const GpuTile& t, float u, float v, float width) {
    const GpuLevel* L = params.levels + t.first_level;
    if (t.n_levels == 1 || !(width > 0.f)) return tex_bilinear(L[0], u, v);
    float texels = width * (float)max(L[0].width, L[0].height);
    if (texels <= 1.f) return tex_bilinear(L[0], u, v);
    float lod = fminf(fmaxf(log2f(texels), 0.f), (float)(t.n_levels - 1));
    float lo = floorf(lod), frac = lod - lo;
    V4 a = tex_bilinear(L[(unsigned)lo], u, v);
    if (frac <= 0.f) return a;
    return v4lerp(a, tex_bilinear(L[min((unsigned)lo + 1, t.n_levels - 1)], u, v), frac);
}

// `UvTexture::eval`: UDIM addressing or a wrapping image, then the gamut.
__device__ V4 tex_eval(const GpuTexture& tx, float u, float v, float width) {
    V4 out = {0.f, 0.f, 0.f, 1.f};
    if (!isfinite(u) || !isfinite(v)) return out;
    if (!isfinite(width)) width = 0.f;
    const GpuTile* tiles = params.tiles + tx.first_tile;
    if (tx.tiled) {
        float tu = floorf(u), tv = floorf(v);
        if (!(tu >= 0.f && tu < 10.f && tv >= 0.f && tv < 10.f)) return out;
        unsigned number = 1001u + (unsigned)tu + 10u * (unsigned)tv;
        unsigned i = 0;
        while (i < tx.n_tiles && tiles[i].number != number) ++i;
        if (i == tx.n_tiles) return out;
        out = tex_trilinear(tiles[i], u - tu, v - tv, width);
    } else {
        out = tex_trilinear(tiles[0], u - floorf(u), v - floorf(v), width);
    }
    if (tx.has_gamut) {
        const float(*g)[4] = tx.gamut;
        float r = g[0][0] * out.x + g[0][1] * out.y + g[0][2] * out.z;
        float gg = g[1][0] * out.x + g[1][1] * out.y + g[1][2] * out.z;
        float b = g[2][0] * out.x + g[2][1] * out.y + g[2][2] * out.z;
        out = {fmaxf(r, 0.f), fmaxf(gg, 0.f), fmaxf(b, 0.f), out.w};
    }
    return out;
}

// The MaterialX evaluator's texture hook (`device/mtlx.h`): `Texture::eval`
// of texture `index`, as the CPU's `UvTexture` answers it.
__host__ __device__ void mx_texture(uint32_t index, float u, float v, float width, float out[4]) {
#ifdef __CUDA_ARCH__
    V4 t = tex_eval(params.textures[index], u, v, width);
    out[0] = t.x; out[1] = t.y; out[2] = t.z; out[3] = t.w;
#else
    out[0] = out[1] = out[2] = 0.f; out[3] = 1.f;
#endif
}

// `Wrap::apply`; false for `black` outside [0, 1].
__device__ bool wrap_apply(unsigned w, float& x) {
    const float TOP = 1.f - 1.1920929e-7f;
    switch (w) {
        case 1: x = fminf(fmaxf(x, 0.f), TOP); return true;
        case 2: { float t = fmodf(x, 2.f); if (t < 0.f) t += 2.f; x = fminf(t > 1.f ? 2.f - t : t, TOP); return true; }
        case 3: if (!(x >= 0.f && x <= 1.f)) return false; x = fminf(x, TOP); return true;
        default: return true;
    }
}

// `UvInput::sample_at` then `Target::apply`, over `m` in place.
__device__ void apply_input(const GpuTexInput& in, float u, float v, float width, GpuMaterial& m) {
    float s[4];
    if (in.texture == 0xffffffffu) {
        for (int k = 0; k < 4; ++k) s[k] = in.fallback[k];
    } else {
        V4 t = {0.f, 0.f, 0.f, 0.f};
        float uu = u, vv = v;
        if (in.tiled || (wrap_apply(in.wrap[0], uu) && wrap_apply(in.wrap[1], vv)))
            t = tex_eval(params.textures[in.texture], uu, vv, width);
        float tv[4] = {t.x, t.y, t.z, t.w};
        for (int k = 0; k < 4; ++k) s[k] = tv[k] * in.scale[k] + in.bias[k];
    }
    float sc = in.output == 1 ? s[1] : in.output == 2 ? s[2] : in.output == 3 ? s[3] : s[0];
    float c[3] = {sc, sc, sc};
    if (in.output == 4) { c[0] = s[0]; c[1] = s[1]; c[2] = s[2]; }
    float unit = isfinite(sc) ? fminf(fmaxf(sc, 0.f), 1.f) : 0.f;
    bool cfin = isfinite(c[0]) && isfinite(c[1]) && isfinite(c[2]);
    switch (in.target) {
        case 0: for (int k = 0; k < 3; ++k) m.base_color[k] = cfin ? fminf(fmaxf(c[k], 0.f), 1.f) : 0.f; break;
        case 1: for (int k = 0; k < 3; ++k) m.emission[k] = cfin ? fmaxf(c[k], 0.f) : 0.f; break;
        case 2: m.base_metalness = unit; break;
        case 3: m.specular_roughness = unit; break;
        case 4: m.transmission_weight = 1.f - unit; break;
        case 5:
            if (isfinite(sc) && sc >= 1.f) {
                m.specular_ior = sc;
                for (int k = 0; k < 3; ++k) m.transmission_iors[k] = sc;
            }
            break;
        case 6: m.coat_weight = unit; break;
        case 7: m.coat_roughness = unit; break;
    }
}

// rt_world.rs `tangent_of`: the chart's +u direction across the triangle.
__device__ V3 tri_tangent(const GpuTriangle& t) {
    V3 e1 = ld(t.p[1]) - ld(t.p[0]), e2 = ld(t.p[2]) - ld(t.p[0]);
    float du1 = t.uv[1][0] - t.uv[0][0], dv1 = t.uv[1][1] - t.uv[0][1];
    float du2 = t.uv[2][0] - t.uv[0][0], dv2 = t.uv[2][1] - t.uv[0][1];
    float det = du1 * dv2 - du2 * dv1;
    if (!(fabsf(det) > 1e-20f)) return v3s(0.f);
    V3 tan = (e1 * dv2 - e2 * dv1) * (1.f / det);
    return dot(tan, tan) > 1e-30f ? normalize(tan) : v3s(0.f);
}

// A UsdPreviewSurface normal map over shading normal `n` (preview_surface.rs
// `shading_normal` through crust_mtlx `perturb_normal`); `n` when there is
// none or the result would turn away from it.
__device__ V3 normal_mapped(const GpuMaterial& m, const GpuTriangle& t, float b1, float b2, float width, V3 n) {
    for (unsigned i = 0; i < m.n_inputs; ++i) {
        const GpuTexInput& in = params.inputs[m.first_input + i];
        if (in.target != 8u) continue;
        if (in.texture == 0xffffffffu && in.fallback[0] == 0.f && in.fallback[1] == 0.f && in.fallback[2] == 1.f)
            return n;
        float b0 = 1.f - b1 - b2;
        float u = b0 * t.uv[0][0] + b1 * t.uv[1][0] + b2 * t.uv[2][0];
        float v = b0 * t.uv[0][1] + b1 * t.uv[1][1] + b2 * t.uv[2][1];
        float s[4];
        if (in.texture == 0xffffffffu) {
            for (int k = 0; k < 4; ++k) s[k] = in.fallback[k];
        } else {
            V4 tx = {0.f, 0.f, 0.f, 0.f};
            float uu = u, vv = v;
            if (in.tiled || (wrap_apply(in.wrap[0], uu) && wrap_apply(in.wrap[1], vv)))
                tx = tex_eval(params.textures[in.texture], uu, vv, width);
            float tv[4] = {tx.x, tx.y, tx.z, tx.w};
            for (int k = 0; k < 4; ++k) s[k] = tv[k] * in.scale[k] + in.bias[k];
        }
        V3 c = in.output == 4 ? v3(s[0], s[1], s[2]) : v3s(in.output == 1 ? s[1] : in.output == 2 ? s[2] : in.output == 3 ? s[3] : s[0]);
        if (!isfinite(c.x) || !isfinite(c.y) || !isfinite(c.z)) return n;
        V3 local = v3(c.x, c.y, fmaxf(c.z, 1e-4f));
        V3 tan = tri_tangent(t);
        if (dot(tan, tan) < 1e-20f) return n;
        V3 tt = tan - n * dot(n, tan);
        if (dot(tt, tt) < 1e-20f) return n;
        tt = normalize(tt);
        V3 w = tt * local.x + cross(n, tt) * local.y + n * local.z;
        if (!(dot(w, w) > 1e-20f)) return n;
        w = normalize(w);
        return dot(w, n) > 1e-3f ? w : n;
    }
    return n;
}

// The material at a hit: its constants, its textured inputs over them.
__device__ GpuMaterial shade_material(const GpuMaterial& m, const GpuTriangle& t, float b1, float b2, float width) {
    GpuMaterial s = m;
    if (m.n_inputs == 0) return s;
    float b0 = 1.f - b1 - b2;
    float u = b0 * t.uv[0][0] + b1 * t.uv[1][0] + b2 * t.uv[2][0];
    float v = b0 * t.uv[0][1] + b1 * t.uv[1][1] + b2 * t.uv[2][1];
    for (unsigned i = 0; i < m.n_inputs; ++i) {
        const GpuTexInput& in = params.inputs[m.first_input + i];
        if (in.target != 8u) apply_input(in, u, v, width, s);
    }
    return s;
}

// ---- Coat (openpbr/lobes.rs: eval_coat, coat_passage, coat_darkening) -----
__device__ float schlick1(float c, float f0) { return f0 + (1.f - f0) * pow5(1.f - c); }

// ---- Fuzz (brdf.rs `ZeltnerSheen`, openpbr/lobes.rs `FuzzLayer`) -----------
#define FUZZ_LTC_N 32

struct Sheen { float a_inv, b_inv, r; };

// The LTC at sheen roughness `rough` seen at `cos_o`, bilinear in the table.
__device__ Sheen sheen_at(float rough, float cos_o) {
    const float BELOW_ONE = 0.99999994f;
    float row = fminf(fmaxf(rough, 0.f), BELOW_ONE) * (FUZZ_LTC_N - 1);
    float col = fminf(fmaxf(cos_o, 0.f), BELOW_ONE) * (FUZZ_LTC_N - 1);
    float r = floorf(row), c = floorf(col), rf = row - r, cf = col - c;
    int ri = (int)r, ci = (int)c;
    const float* T = params.fuzz_ltc;
    float k[3];
    for (int i = 0; i < 3; ++i) {
        float a = T[3 * (ri * FUZZ_LTC_N + ci) + i] * (1.f - cf) + T[3 * (ri * FUZZ_LTC_N + ci + 1) + i] * cf;
        float b = T[3 * ((ri + 1) * FUZZ_LTC_N + ci) + i] * (1.f - cf) + T[3 * ((ri + 1) * FUZZ_LTC_N + ci + 1) + i] * cf;
        k[i] = a * (1.f - rf) + b * rf;
    }
    return {k[0], k[1], k[2]};
}

// Rotates `v` about +z by the azimuth of (x, y); `v` when that is zero.
__device__ V3 rotate_azimuth(V3 v, float x, float y) {
    float r2 = x * x + y * y;
    if (r2 == 0.f) return v;
    float ir = rsqrtf(r2), sp = y * ir, cp = x * ir;
    return v3(cp * v.x - sp * v.y, cp * v.y + sp * v.x, v.z);
}

// The LTC density toward `wi` (cosine included): the lobe's shape and pdf.
__device__ float sheen_density(Sheen sh, V3 wo, V3 wi) {
    if (wo.z <= 0.f || wi.z <= 0.f) return 0.f;
    wi = rotate_azimuth(wi, wo.x, -wo.y);
    V3 o = v3(sh.a_inv * wi.x + sh.b_inv * wi.z, sh.a_inv * wi.y, wi.z);
    float len2 = dot(o, o);
    if (len2 == 0.f || sh.a_inv == 0.f) return 0.f;
    float q = sh.a_inv / len2;
    return (1.f / PI) * (wi.z * q) * q;
}

__device__ bool sheen_sample(Sheen sh, V3 wo, float u0, float u1, V3& wi) {
    if (wo.z <= 0.f || sh.a_inv == 0.f) return false;
    float phi = TAU * u0, z = sqrtf(u1), sn = sqrtf(1.f - u1);
    V3 o = v3(cosf(phi) * sn, sinf(phi) * sn, z);
    float a = 1.f / sh.a_inv;
    wi = normalize(rotate_azimuth(normalize(v3(o.x * a - o.z * sh.b_inv * a, o.y * a, o.z)), wo.x, wo.y));
    return wi.z > 0.f;
}

// What the fuzz passes to every layer beneath, viewed at `cos_v`: 1 − w·R.
__device__ float fuzz_atten(const GpuMaterial& m, float cos_v) {
    if (m.fuzz_weight <= 0.f) return 1.f;
    float w = fminf(m.fuzz_weight, 1.f);
    return fminf(fmaxf(1.f - w * sheen_at(m.fuzz_roughness, cos_v).r, 0.f), 1.f);
}

// The coat's roughness under the fuzz (lobes.rs `coat_roughness`).
__device__ float coat_rough(const GpuMaterial& m) {
    if (m.fuzz_weight <= 0.f) return m.coat_roughness;
    V3 c = ld(m.fuzz_color);
    float f = (c.x + c.y + c.z) * (1.f / 3.f) * m.fuzz_roughness * 0.005f;
    float r4 = m.coat_roughness * m.coat_roughness, f4 = m.fuzz_roughness * m.fuzz_roughness;
    float raised = sqrtf(sqrtf(fminf(r4 * r4 + f * f4 * f4, 1.f)));
    float w = fminf(m.fuzz_weight, 1.f);
    return m.coat_roughness * (1.f - w) + raised * w;
}

__device__ float coat_alpha(const GpuMaterial& m) { float r = coat_rough(m); return fmaxf(r * r, 1e-4f); }

// One passage through the coat at `cos_theta` to the normal.
__device__ V3 coat_passage(const GpuMaterial& m, float cos_theta) {
    float ci = fminf(fmaxf(cos_theta, 1e-4f), 1.f);
    float eta = fmaxf(m.coat_ior, 1e-4f);
    float cos_t = sqrtf(fmaxf(0.f, 1.f - (1.f - ci * ci) / (eta * eta)));
    float e = 0.5f / fmaxf(cos_t, 1e-3f);
    V3 cc = clamp01(ld(m.coat_color));
    V3 one = v3(powf(cc.x, e), powf(cc.y, e), powf(cc.z, e));
    V3 absorb = v3s(1.f) + (one - v3s(1.f)) * m.coat_weight;
    return absorb * (1.f - m.coat_weight * schlick1(ci, f0_from_ior(m.coat_ior)));
}

__device__ V3 coat_darkening(const GpuMaterial& m) {
    if (m.coat_weight <= 0.f) return v3s(1.f);
    float f0 = f0_from_ior(m.coat_ior), eta = fmaxf(m.coat_ior, 1.f);
    float k = 1.f - (1.f - f0) / (eta * eta);
    V3 e = clamp01(ld(m.base_color));
    V3 den = v3s(1.f) - e * k;
    den = v3(fmaxf(den.x, 1e-4f), fmaxf(den.y, 1e-4f), fmaxf(den.z, 1e-4f));
    V3 delta = v3s(1.f - k) / den;
    float t = fminf(fmaxf(m.coat_weight * m.coat_darkening, 0.f), 1.f);
    return v3s(1.f) + (delta - v3s(1.f)) * t;
}

// The OpenPBR stack's BRDF (no cosine), v and l in the local frame (n = +z):
// fuzz over coat over (darkened diffuse + metal) and the dielectric specular,
// as lobes.rs `eval_all` composes them.
__device__ bool thick_transmission(const GpuMaterial& m);
__device__ V3 eval_transmission(const GpuMaterial& m, V3 v, V3 l, bool entering, float& pdf);

__device__ V3 eval_bsdf(const GpuMaterial& m, V3 v, V3 l, bool entering) {
    if (v.z <= 0.f) return v3s(0.f);
    if (l.z <= 0.f) {
        // Below the ray-facing hemisphere only a thick transmission lobe
        // answers, beneath the fuzz (lobes.rs `eval_all`).
        if (!thick_transmission(m)) return v3s(0.f);
        float pdf;
        return eval_transmission(m, v, l, entering, pdf) * fuzz_atten(m, v.z);
    }
    V3 bc = ld(m.base_color), sc = ld(m.specular_color);
    float f0d = f0_from_ior(m.specular_ior);
    V3 diffuse = v3s(0.f);
    // Transmission displaces the diffuse base.
    float presence = m.base_weight * (1.f - m.base_metalness) * (1.f - m.transmission_weight);
    if (presence > 0.f) diffuse = eon_diffuse(bc * presence, m.base_diffuse_roughness, v, l) * (1.f - f0d);
    V3 h = normalize(v + l);
    float nv = fmaxf(v.z, 1e-4f), nl = fmaxf(l.z, 1e-4f), vh = fmaxf(dot(v, h), 1e-4f);
    float a = alpha_of(m);
    float brdf = ggx_d(h, a) / (1.f + lambda(v, a) + lambda(l, a)) / (4.f * nv * nl);
    V3 diel = v3s(0.f);
    if (m.base_metalness < 1.f) {
        V3 fd = schlick(vh, sc * f0d);
        // A thin wall's window reflects from both faces: 2R/(1+R).
        if ((m.flags & MAT_THIN_WALLED) && m.transmission_weight > 0.f)
            fd = fd * (1.f + (2.f / (1.f + schlick1(vh, f0d)) - 1.f) * m.transmission_weight);
        diel = fd * ((1.f - m.base_metalness) * m.specular_weight);
    }
    V3 metal = m.base_metalness > 0.f ? f82_tint(vh, bc * m.base_weight, sc) * m.base_metalness : v3s(0.f);
    V3 under;
    if (m.coat_weight <= 0.f) {
        under = diffuse + (diel + metal) * brdf;
    } else {
        float ac = coat_alpha(m);
        float coat = m.coat_weight * schlick1(vh, f0_from_ior(m.coat_ior)) * ggx_d(h, ac) /
                     (1.f + lambda(v, ac) + lambda(l, ac)) / (4.f * nv * nl);
        V3 atten = coat_passage(m, v.z) * coat_passage(m, l.z);
        under = v3s(coat) + atten * (coat_darkening(m) * (diffuse + metal * brdf) + diel * brdf);
    }
    if (m.fuzz_weight <= 0.f) return under;
    Sheen sh = sheen_at(m.fuzz_roughness, v.z);
    float w = fminf(m.fuzz_weight, 1.f);
    V3 fuzz = ld(m.fuzz_color) * (w * sh.r * sheen_density(sh, v, l) / l.z);
    return fuzz + under * fminf(fmaxf(1.f - w * sh.r, 0.f), 1.f);
}

// openpbr/lobes.rs `LobePmf::weighing` without the thin wall's straight
// lobe (which the walk carries, `exclude_straight`), at view cosine
// `cos_v` (the fuzz weighs itself by what it reflects toward the view, and
// everything beneath by what it lets through).
struct LobePmf { float diffuse, specular, coat, fuzz, transmission; };
__device__ float luma(V3 c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; }
__device__ LobePmf lobe_pmf(const GpuMaterial& m, float cos_v) {
    V3 bc = ld(m.base_color);
    float wf = 0.f, beneath = 1.f;
    if (m.fuzz_weight > 0.f) {
        float w = fminf(m.fuzz_weight, 1.f), r = sheen_at(m.fuzz_roughness, cos_v).r;
        wf = fmaxf(w * r * maxc(ld(m.fuzz_color)), 1e-6f);
        beneath = fminf(fmaxf(1.f - w * r, 0.f), 1.f);
    }
    float f0d = f0_from_ior(m.specular_ior);
    float w_metal = m.base_metalness * fmaxf(luma(bc * m.base_weight), 0.02f);
    float w_diel = (1.f - m.base_metalness) * m.specular_weight * fmaxf(luma(ld(m.specular_color)), 0.02f) * f0d;
    float ws = fmaxf(w_metal + w_diel, 1e-4f);
    float wd = fmaxf((1.f - m.base_metalness) * (1.f - m.transmission_weight) * m.base_weight * fmaxf(luma(bc), 0.02f) *
                         (1.f - f0d),
                     1e-4f);
    float wt = m.transmission_weight > 0.f && !(m.flags & MAT_THIN_WALLED)
                   ? fmaxf((1.f - m.base_metalness) * m.transmission_weight * fmaxf(luma(ld(m.transmission_color)), 0.02f), 1e-4f)
                   : 0.f;
    // The CPU's 1e-6 coat floor puts a near-delta lobe in every mixture; an
    // absent coat gets none here, which is unbiased the same way.
    float wc = m.coat_weight > 0.f ? fmaxf(m.coat_weight * f0_from_ior(m.coat_ior), 1e-6f) : 0.f;
    // An absent fuzz likewise: the CPU floors it at 1e-6, sampled cosine.
    ws *= beneath;
    wd *= beneath;
    wc *= beneath;
    wt *= beneath;
    float t = wd + ws + wc + wf + wt;
    return {wd / t, ws / t, wc / t, wf / t, wt / t};
}

// Heitz 2018 visible-normal sampling, isotropic.
__device__ V3 sample_vndf(V3 v, float a, float u1, float u2) {
    V3 vh = normalize(v3(a * v.x, a * v.y, v.z));
    float len2 = vh.x * vh.x + vh.y * vh.y;
    V3 t1 = len2 > 0.f ? v3(-vh.y, vh.x, 0.f) * rsqrtf(len2) : v3(1.f, 0.f, 0.f);
    V3 t2 = cross(vh, t1);
    float r = sqrtf(u1), phi = TAU * u2;
    float p1 = r * cosf(phi), p2 = r * sinf(phi);
    float s = 0.5f * (1.f + vh.z);
    p2 = (1.f - s) * sqrtf(1.f - p1 * p1) + s * p2;
    V3 nh = t1 * p1 + t2 * p2 + vh * sqrtf(fmaxf(0.f, 1.f - p1 * p1 - p2 * p2));
    return normalize(v3(a * nh.x, a * nh.y, fmaxf(1e-6f, nh.z)));
}

__device__ float pdf_vndf(V3 v, V3 h, float a) {
    return dot(v, h) > 0.f ? ggx_d(h, a) / (1.f + lambda(v, a)) / (4.f * fmaxf(v.z, 1e-4f)) : 0.f;
}

// ---- Transmission (openpbr/transmission.rs) --------------------------------
__device__ bool thick_transmission(const GpuMaterial& m) {
    return m.transmission_weight > 0.f && !(m.flags & MAT_THIN_WALLED);
}

__device__ float fresnel_dielectric(float ci, float ei, float et) {
    ci = fminf(fmaxf(ci, 0.f), 1.f);
    float r = ei / et, s2 = r * r * (1.f - ci * ci);
    if (s2 >= 1.f) return 1.f;
    float ct = sqrtf(1.f - s2);
    float rp = (et * ci - ei * ct) / (et * ci + ei * ct), rs = (ei * ci - et * ct) / (ei * ci + et * ct);
    return 0.5f * (rp * rp + rs * rs);
}

__device__ float trans_alpha(const GpuMaterial& m) {
    float r = fmaxf(m.specular_roughness, 0.01f);
    return fmaxf(r * r, 1e-4f);
}

// One channel's Walter BTDF (no cosine) and its sampling pdf, at interior
// IOR `ior`, `entering` from the front face.
__device__ void btdf_channel(const GpuMaterial& m, V3 v, V3 l, bool entering, float ior, float& btdf, float& pdf) {
    btdf = pdf = 0.f;
    float ei = entering ? 1.f : ior, et = entering ? ior : 1.f;
    V3 h = (v * ei + l * et) * -1.f;
    if (dot(h, h) < 1e-12f) return;
    h = normalize(h);
    if (h.z < 0.f) h = h * -1.f;
    float vh = dot(v, h), lh = dot(l, h);
    if (vh <= 1e-6f || lh >= -1e-6f) return;
    float a = trans_alpha(m);
    float nv = fmaxf(v.z, 1e-6f), nl = fmaxf(-l.z, 1e-6f);
    float d = ggx_d(h, a);
    // ggx_g2_smith_aniso(n_dot_v, v.x, v.y, n_dot_l, l.x, l.y): l's own x, y.
    float lv = lambda(v, a), ll = lambda(v3(l.x, l.y, nl), a);
    float g = 1.f / (1.f + lv + ll);
    float f = fresnel_dielectric(vh, ei, et);
    float den = ei * vh + et * lh, den2 = den * den;
    if (den2 < 1e-10f) return;
    btdf = fmaxf((vh * -lh) / (nv * nl) * (et * et * (1.f - f) * d * g / den2), 0.f);
    float ph = d / (1.f + lambda(v3(v.x, v.y, nv), a)) * fmaxf(vh, 0.f) / nv;
    pdf = ph * et * et * -lh / den2;
}

// The tinted BTDF value (no cosine) and pdf, below the hemisphere.
__device__ V3 eval_transmission(const GpuMaterial& m, V3 v, V3 l, bool entering, float& pdf) {
    // A depth>0 interior owns the colour; at depth 0 it tints the interface.
    bool interior = m.interior_sigma_t[0] > 0.f || m.interior_sigma_t[1] > 0.f || m.interior_sigma_t[2] > 0.f;
    V3 tint = (interior ? v3s(1.f) : ld(m.transmission_color)) * (m.transmission_weight * (1.f - m.base_metalness));
    const float* io = m.transmission_iors;
    if (!m.dispersion) {
        float b;
        btdf_channel(m, v, l, entering, io[1], b, pdf);
        return tint * b;
    }
    float b[3], p[3];
    for (int c = 0; c < 3; ++c) btdf_channel(m, v, l, entering, io[c], b[c], p[c]);
    pdf = (p[0] + p[1] + p[2]) / 3.f;
    return tint * v3(b[0], b[1], b[2]);
}

__device__ bool sample_transmission(const GpuMaterial& m, V3 v, bool entering, float ud, float u1, float u2, V3& l) {
    const float* io = m.transmission_iors;
    float ior = !m.dispersion ? io[1] : (ud < 1.f / 3.f ? io[0] : ud < 2.f / 3.f ? io[1] : io[2]);
    float ei = entering ? 1.f : ior, et = entering ? ior : 1.f, eta = ei / et;
    V3 h = sample_vndf(v, trans_alpha(m), u1, u2);
    float ci = dot(v, h);
    if (ci <= 1e-6f) return false;
    float s2 = eta * eta * (1.f - ci * ci);
    if (s2 >= 1.f) return false;
    l = normalize(v * -eta + h * (eta * ci - sqrtf(1.f - s2)));
    return l.z < -1e-6f;
}

// A thin wall's straight transmittance seen at `cos_i`: the window's both
// faces and every internal bounce, the colour along the slanted path, under
// the fuzz (`sample_transmission_thin`).
__device__ V3 thin_transmittance(const GpuMaterial& m, float cos_i) {
    cos_i = fminf(fmaxf(cos_i, 0.f), 1.f);
    float eta = fmaxf(m.specular_ior, 1e-4f), s2 = (1.f - cos_i * cos_i) / (eta * eta);
    if (s2 >= 1.f) return v3s(0.f);
    float f = fresnel_dielectric(cos_i, 1.f, eta), e = 1.f / fmaxf(sqrtf(1.f - s2), 1e-4f);
    V3 c = clamp01(ld(m.transmission_color));
    V3 tr = v3(powf(c.x, e), powf(c.y, e), powf(c.z, e)) * ((1.f - f) / (1.f + f) * m.transmission_weight);
    return tr * fuzz_atten(m, cos_i);
}

__device__ float pdf_bsdf(const GpuMaterial& m, V3 v, V3 l, bool entering) {
    if (v.z <= 0.f) return 0.f;
    LobePmf p = lobe_pmf(m, v.z);
    if (l.z <= 0.f) {
        if (!thick_transmission(m)) return 0.f;
        float pdf;
        eval_transmission(m, v, l, entering, pdf);
        return p.transmission * pdf;
    }
    V3 h = normalize(v + l);
    float pdf = p.diffuse * l.z / PI + p.specular * pdf_vndf(v, h, alpha_of(m));
    if (p.coat > 0.f) pdf += p.coat * pdf_vndf(v, h, coat_alpha(m));
    if (p.fuzz > 0.f) pdf += p.fuzz * sheen_density(sheen_at(m.fuzz_roughness, v.z), v, l);
    return pdf;
}

// ---- Frame, lights -------------------------------------------------------
struct Frame { V3 t, b, n; };
__device__ Frame frame_of(V3 n) {  // Duff et al. 2017
    float s = copysignf(1.f, n.z), a = -1.f / (s + n.z), b = n.x * n.y * a;
    return {v3(1.f + s * n.x * n.x * a, s * b, -s * n.x), v3(b, s + n.y * n.y * a, -n.y), n};
}
__device__ V3 to_local(const Frame& f, V3 w) { return v3(dot(w, f.t), dot(w, f.b), dot(w, f.n)); }
__device__ V3 to_world(const Frame& f, V3 w) { return f.t * w.x + f.b * w.y + f.n * w.z; }

__device__ float power_heuristic(float a, float b) {
    if (isinf(a)) return 1.f;
    a *= a; b *= b;
    return a + b > 0.f ? a / (a + b) : 0.f;
}

// Bin i of a CDF with n + 1 entries holding u, and u's place within it.
__device__ unsigned find_bin(const float* cdf, unsigned n, float u, float& t) {
    unsigned lo = 0, hi = n;
    while (lo < hi) {
        unsigned mid = (lo + hi) / 2;
        if (cdf[mid + 1] <= u) lo = mid + 1; else hi = mid;
    }
    lo = min(lo, n - 1);
    float w = cdf[lo + 1] - cdf[lo];
    t = w > 0.f ? fminf((u - cdf[lo]) / w, 0.99999994f) : 0.5f;
    return lo;
}

// environment.rs: v = acos(d.y)/π, u = 0.5 − atan2(d.x, d.z)/2π, nearest texel.
__device__ unsigned env_texel(V3 d) {
    float v = acosf(fminf(fmaxf(d.y, -1.f), 1.f)) / PI;
    float u = 0.5f - atan2f(d.x, d.z) / TAU;
    u -= floorf(u);
    unsigned x = min((unsigned)(u * params.env_w), params.env_w - 1);
    unsigned y = min((unsigned)(v * params.env_h), params.env_h - 1);
    return y * params.env_w + x;
}
__device__ V3 env_radiance(V3 d) { return params.env ? ld(params.env + 3 * env_texel(d)) : v3s(0.f); }
__device__ float env_pdf(V3 d) {
    if (!params.env_pdf_uv) return 0.f;
    float s = sqrtf(fmaxf(0.f, 1.f - d.y * d.y));
    return s > 0.f ? params.env_pdf_uv[env_texel(d)] / (2.f * PI * PI * s) : 0.f;
}

// tent (radius r) inverse CDF, filter.rs `Triangle`: offset in pixel, weight 1.
__device__ float tent(float u, float r) {
    return 0.5f + (u < 0.5f ? r * (sqrtf(2.f * u) - 1.f) : r * (1.f - sqrtf(2.f * (1.f - u))));
}

// A hit: `w` is its triangle in world space under the material its
// placement names; `tri` indexes the light tables (top-level triangles
// only, ~0 inside a placement: no emitter lives there, the host bakes those).
struct Hit { bool hit; float t; unsigned tri; float b1, b2; GpuTriangle w; };

__device__ V3 xf_point(const float (*m)[4], V3 p) {
    return v3(m[0][0] * p.x + m[0][1] * p.y + m[0][2] * p.z + m[0][3],
              m[1][0] * p.x + m[1][1] * p.y + m[1][2] * p.z + m[1][3],
              m[2][0] * p.x + m[2][1] * p.y + m[2][2] * p.z + m[2][3]);
}

// ponytail: copies the 112-byte triangle per hit (and transforms it inside
// a placement). Read through a pointer and transform lazily if the copy
// shows up in a profile.
__device__ Hit trace(V3 o, V3 d, unsigned mask, float tmax = 1e30f) {
    unsigned p0 = 0, p1 = 0, p2 = 0, p3 = 0, p4 = 0, p5 = 0;
    optixTrace(params.handle, make_float3(o.x, o.y, o.z), make_float3(d.x, d.y, d.z), T_MIN, tmax, 0.f,
               OptixVisibilityMask(mask), OPTIX_RAY_FLAG_NONE, 0, 1, 0, p0, p1, p2, p3, p4, p5);
    Hit h;
    h.hit = p2 != 0;
    h.t = __uint_as_float(p0);
    h.b1 = __uint_as_float(p3);
    h.b2 = __uint_as_float(p4);
    h.tri = ~0u;
    if (!h.hit) return h;
    const GpuInstance& gi = params.instances[p1];
    const unsigned i = gi.first + p5;
    h.w = params.tris[i];
    if (gi.identity) {
        h.tri = i;
        return h;
    }
    h.w.material = gi.id_offset != ~0u ? gi.id_offset + h.w.material : gi.geom_id != ~0u ? gi.geom_id : h.w.material;
    h.w.uv_density *= gi.uv_scale;
    // Normals by the inverse transpose: the cofactor matrix over det, whose
    // magnitude normalising drops but whose sign (a mirror) it must keep.
    const float (*m)[4] = gi.xf;
    V3 c0 = cross(v3(m[0][1], m[1][1], m[2][1]), v3(m[0][2], m[1][2], m[2][2]));
    V3 c1 = cross(v3(m[0][2], m[1][2], m[2][2]), v3(m[0][0], m[1][0], m[2][0]));
    V3 c2 = cross(v3(m[0][0], m[1][0], m[2][0]), v3(m[0][1], m[1][1], m[2][1]));
    const float sgn = dot(c0, v3(m[0][0], m[1][0], m[2][0])) < 0.f ? -1.f : 1.f;
    for (int k = 0; k < 3; ++k) {
        V3 p = xf_point(m, ld(h.w.p[k]));
        V3 n = ld(h.w.n[k]);
        n = normalize(c0 * n.x + c1 * n.y + c2 * n.z) * sgn;
        h.w.p[k][0] = p.x; h.w.p[k][1] = p.y; h.w.p[k][2] = p.z;
        h.w.n[k][0] = n.x; h.w.n[k][1] = n.y; h.w.n[k][2] = n.z;
    }
    return h;
}

__device__ bool occluded(V3 o, V3 d, float tmax) {
    unsigned p0 = 0, p1 = 0, p2 = 1, p3 = 0, p4 = 0, p5 = 0;
    optixTrace(params.handle, make_float3(o.x, o.y, o.z), make_float3(d.x, d.y, d.z), T_MIN, tmax, 0.f,
               OptixVisibilityMask(MASK_SHADOW),
               OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT, 0, 1, 0, p0, p1, p2, p3,
               p4, p5);
    return p2 != 0;
}

__device__ V3 thin_transmittance(const GpuMaterial& m, float cos_i);
__device__ V3 tri_shading_normal(const GpuTriangle& t, float b1, float b2) {
    return normalize(ld(t.n[0]) * (1.f - b1 - b2) + ld(t.n[1]) * b1 + ld(t.n[2]) * b2);
}

// How much light a shadow ray from `o` along `d` carries to `tmax`: thin
// walls pass their straight transmittance, anything else blocks
// (path.rs `through_boundaries`). Exact, no coin: a shadow ray's thin
// walls are evaluated, not sampled. Plain occlusion when no thin walls.
__device__ float opacity_at(const GpuMaterial& m, const GpuTriangle& t, const Hit& h, V3 o, V3 d,
                           const MxVal* slots);
__device__ V3 shadow(V3 o, V3 d, float tmax) {
    if (!params.has_thin_walls && !params.has_cutouts) return occluded(o, d, tmax) ? v3s(0.f) : v3s(1.f);
    V3 kept = v3s(1.f);
    for (int crossing = 0; crossing < 256; ++crossing) {
        Hit h = trace(o, d, MASK_SHADOW, tmax);
        if (!h.hit) return kept;
        const GpuTriangle& t = h.w;
        const GpuMaterial& m = params.mats[t.material];
        // A cutout passes 1 − opacity, a thin wall its transmittance where
        // present (path.rs `cutout_through`, presence and transmission
        // combined); anything else blocks.
        const float op = params.has_cutouts ? opacity_at(m, t, h, o, d, nullptr) : 1.f;
        const bool thin = (m.flags & MAT_THIN_WALLED) != 0;
        if (op >= 1.f && !thin) return v3s(0.f);
        float c = fabsf(dot(d, tri_shading_normal(t, h.b1, h.b2)));
        kept = kept * (v3s(1.f - op) + (thin ? thin_transmittance(m, c) : v3s(0.f)) * op);
        if (!(maxc(kept) > 0.f)) return v3s(0.f);
        // Resume just past the wall (path.rs `resume_before`).
        float step = h.t + fmaxf(h.t, 1.f) * 1e-4f;
        o = o + d * step;
        tmax -= step;
        if (tmax <= T_MIN) return kept;
    }
    return v3s(0.f);
}

// The walk's per-object trace (subsurface.rs `trace_owner`): every
// surface along the segment stepped past until one of the owner's, whose
// record the walk reads — `t` from `pos`, its facing, the interpolated
// outward normal.
__device__ V3 tri_shading_normal(const GpuTriangle& t, float b1, float b2);
__device__ float tri_area(const GpuTriangle& t, V3& ng);
__device__ bool sss_trace_owner(uint32_t owner, C3 pos0, C3 dir0, float t_min, float t_max, SssHit& out) {
    if (!isfinite(t_max)) return false;
    V3 pos = v3(pos0.x, pos0.y, pos0.z), dir = v3(dir0.x, dir0.y, dir0.z);
    for (int guard = 0; guard < 1024 && t_min < t_max; ++guard) {
        float shift = t_min - T_MIN;
        Hit h = trace(pos + dir * shift, dir, 0xffu);
        if (!h.hit) return false;
        float t = h.t + shift;
        if (t >= t_max) return false;
        const GpuTriangle& tri = h.w;
        if (tri.material == owner) {
            V3 ns = tri_shading_normal(tri, h.b1, h.b2), ng;
            tri_area(tri, ng);
            bool front = dot(dir, ng) < 0.f;
            V3 face = front ? ns : ns * -1.f;  // facing the ray, as the CPU's record
            V3 p = pos + dir * t;
            out = {t, front, c3(-face.x, -face.y, -face.z), c3(p.x, p.y, p.z)};
            return true;
        }
        t_min = t + fmaxf(1e-4f, fabsf(t) * 1e-6f);
    }
    return false;
}

__device__ float tri_area(const GpuTriangle& t, V3& ng) {
    V3 c = cross(ld(t.p[1]) - ld(t.p[0]), ld(t.p[2]) - ld(t.p[0]));
    float len = sqrtf(dot(c, c));
    ng = c * (1.f / len);
    return 0.5f * len;
}



// Radiance triangle `t` emits along `w` (pointing away) at barycentrics
// (b1, b2): the one answer for NEE and for a bounce that hits it, as
// `Emissive::radiance_toward` is on the CPU. A coat attenuates it on the
// way out, at the shading normal's cosine (openpbr `emitted_through_layers`).
// lux.rs `IesProfile::eval`'s interval `[a[i], a[i+1])` holding x.
__device__ bool ies_bracket(const float* a, unsigned n, float x, unsigned& i, float& t) {
    unsigned upper = 0;
    while (upper < n && a[upper] <= x) ++upper;
    if (upper == 0 || upper >= n) return false;
    i = upper - 1;
    float span = a[i + 1] - a[i];
    t = span > 0.f ? fminf(fmaxf((x - a[i]) / span, 0.f), 1.f) : 0.f;
    return true;
}

// lux.rs `IesShaping::eval`: the profile toward emission direction `e`.
__device__ float ies_eval(const GpuShape& s, V3 e) {
    const float(*m)[3] = s.world_to_light;
    V3 w = v3(-(m[0][0] * e.x + m[0][1] * e.y + m[0][2] * e.z), -(m[1][0] * e.x + m[1][1] * e.y + m[1][2] * e.z),
              -(m[2][0] * e.x + m[2][1] * e.y + m[2][2] * e.z));
    float len = sqrtf(dot(w, w));
    if (!(len > 0.f) || s.ies_inv_norm == 0.f) return 0.f;
    w = w * (1.f / len);
    float theta = acosf(fminf(fmaxf(w.z, -1.f), 1.f));
    float phi = atan2f(w.y, w.x);
    if (phi < 0.f) phi += TAU;
    const float* va = params.shape_data + s.ies_first;
    const float* ha = va + s.ies_n_v;
    const float* in = ha + s.ies_n_h;
    unsigned nv = s.ies_n_v, nh = s.ies_n_h, hi, vi;
    float dh, dv;
    phi = fmodf(phi, TAU);
    if (!ies_bracket(ha, nh, phi, hi, dh)) return 0.f;
    float sc = s.ies_angle_scale;
    theta = sc > 0.f ? theta / sc : sc < 0.f ? (PI - theta) / sc + PI : theta;
    float last = va[nv - 1];
    if (theta < 0.f) return 0.f;
    if (theta >= last) {
        if (!(theta == last || last >= PI - 1e-4f)) return 0.f;
        vi = nv - 2;
        dv = 1.f;
    } else if (!ies_bracket(va, nv, theta, vi, dv)) {
        return 0.f;
    }
    float i0 = in[hi * nv + vi] + dv * (in[hi * nv + vi + 1] - in[hi * nv + vi]);
    float i1 = in[(hi + 1) * nv + vi] + dv * (in[(hi + 1) * nv + vi + 1] - in[(hi + 1) * nv + vi]);
    return (i0 + dh * (i1 - i0)) * s.ies_inv_norm;
}

__device__ float smoothstep_lux(float t, float lo, float hi) {
    float len = hi - lo;
    if (len == 0.f) return t <= lo ? 0.f : 1.f;
    t = fminf(fmaxf((t - lo) / len, 0.f), 1.f);
    return t * t * (3.f - 2.f * t);
}

// lux.rs `Shaping::factor` times `RectTexture::at`: what a shaped or
// textured light's emission at `p` leaving along `e` is multiplied by.
__device__ V3 shape_factor(const GpuShape& s, V3 e, V3 p) {
    V3 f = v3s(1.f);
    float cos_off = fminf(fmaxf(dot(e, ld(s.axis)), -1.f), 1.f);
    if (s.focus > 0.f) {
        float ff = powf(fabsf(cos_off), s.focus);
        f = f * (ld(s.focus_tint) * (1.f - ff) + v3s(ff));
    }
    float soft = (1.f - s.cone_softness) * s.cone_angle;
    f = f * (1.f - smoothstep_lux(acosf(cos_off), soft, s.cone_angle));
    if (s.ies_n_v) f = f * ies_eval(s, e);
    if (s.tex_w) {
        V3 d = p - ld(s.origin);
        float u = dot(d, ld(s.dual_u)), v = 1.f - dot(d, ld(s.dual_v));
        int x = min(max((int)(u * s.tex_w), 0), (int)s.tex_w - 1);
        int y = min(max((int)(v * s.tex_h), 0), (int)s.tex_h - 1);
        f = f * ld(params.shape_data + s.tex_first + 3 * (y * s.tex_w + x));
    }
    return f;
}

__device__ V3 emitted(const GpuTriangle& t, const GpuMaterial& m, V3 ng, V3 w, float b1, float b2) {
    if ((m.flags & MAT_ONE_SIDED) && dot(ng, w) <= 0.f) return v3s(0.f);
    V3 Le = ld(m.emission);
    if (m.shape != 0xffffffffu) {
        V3 p = ld(t.p[0]) * (1.f - b1 - b2) + ld(t.p[1]) * b1 + ld(t.p[2]) * b2;
        Le = Le * shape_factor(params.shapes[m.shape], w, p);
    }
    if (m.coat_weight > 0.f && !(m.flags & MAT_EMITTER_ONLY)) {
        V3 n = normalize(ld(t.n[0]) * (1.f - b1 - b2) + ld(t.n[1]) * b1 + ld(t.n[2]) * b2);
        Le = Le * coat_passage(m, fabsf(dot(w, n))) * coat_darkening(m);
    }
    if (m.fuzz_weight > 0.f && !(m.flags & MAT_EMITTER_ONLY)) {
        V3 n = normalize(ld(t.n[0]) * (1.f - b1 - b2) + ld(t.n[1]) * b1 + ld(t.n[2]) * b2);
        Le = Le * fuzz_atten(m, fabsf(dot(w, n)));
    }
    return Le;
}

// Solid-angle density NEE gives emitter triangle `i` hit at distance `dist`
// along `d` from the shading point.
__device__ float emitter_pdf(unsigned i, V3 d, float dist) {
    if (!params.tri_pmf || i >= params.n_tri_pmf || params.tri_pmf[i] <= 0.f) return 0.f;
    V3 ng;
    float area = tri_area(params.tris[i], ng);
    float cos_l = fabsf(dot(ng, d));
    return cos_l > 0.f ? params.p_emitters * params.tri_pmf[i] * dist * dist / (area * cos_l) : 0.f;
}

struct LightSample { V3 wi; float dist; V3 Le; float pdf; bool infinite; };

// One light sample (selection included in `pdf`); pdf 0 when none.
// One light sample from the NEE draw `u` (pick, then the light's 2D sample,
// then a spare); selection included in `pdf`, 0 when none.
__device__ LightSample sample_light(V3 p, const float* nee) {
    LightSample s = {v3s(0.f), 0.f, v3s(0.f), 0.f, false};
    float u = nee[0];
    if (u < params.p_emitters) {
        // The pick's own residue chooses the triangle: one dimension, two
        // nested choices, as a light list's pick does.
        float t;
        unsigned k = find_bin(params.emitter_cdf, params.n_emitters, u / params.p_emitters, t);
        unsigned i = params.emitters[k];
        const GpuTriangle& tri = params.tris[i];
        float su = sqrtf(nee[1]), b1 = nee[2] * su, b0 = 1.f - su;
        V3 x = ld(tri.p[0]) * b0 + ld(tri.p[1]) * (su - b1) + ld(tri.p[2]) * b1;
        V3 to = x - p;
        float d2 = dot(to, to);
        if (!(d2 > 0.f)) return s;
        s.dist = sqrtf(d2);
        s.wi = to * (1.f / s.dist);
        V3 ng;
        tri_area(tri, ng);
        // x = p0·b0 + p1·(su − b1) + p2·b1: OptiX's barycentrics (b1, b2).
        s.Le = emitted(tri, params.mats[tri.material], ng, s.wi * -1.f, su - b1, b1);
        s.pdf = emitter_pdf(i, s.wi, s.dist);
        return s;
    }
    s.infinite = true;
    s.dist = 1e30f;
    unsigned j = min((unsigned)((u - params.p_emitters) / params.p_infinite), 1000000u);
    if (params.env_pdf_uv) {
        if (j == 0) {
            float tv, tu;
            unsigned y = find_bin(params.env_marginal, params.env_h, nee[2], tv);
            unsigned x = find_bin(params.env_conditional + y * (params.env_w + 1), params.env_w, nee[1], tu);
            float theta = (y + tv) / params.env_h * PI, phi = (0.5f - (x + tu) / params.env_w) * TAU;
            float st = sinf(theta);
            s.wi = v3(st * sinf(phi), cosf(theta), st * cosf(phi));
            s.Le = ld(params.env + 3 * (y * params.env_w + x));
            s.pdf = st > 0.f ? params.p_infinite * params.env_pdf_uv[y * params.env_w + x] / (2.f * PI * PI * st) : 0.f;
            return s;
        }
        j -= 1;
    }
    if (j >= params.n_distant) return s;
    const GpuDistant& dl = params.distant[j];
    float c = 1.f - nee[1] * (1.f - dl.cos_max), sn = sqrtf(fmaxf(0.f, 1.f - c * c)), ph = TAU * nee[2];
    s.wi = normalize(to_world(frame_of(ld(dl.dir)), v3(sn * cosf(ph), sn * sinf(ph), c)));
    s.Le = ld(dl.radiance);
    s.pdf = params.p_infinite * dl.pdf;
    return s;
}

// What an escaped ray finds: every light at infinity along `d`, each MIS'd
// against the BSDF pdf `bsdf_pdf` (0 = no MIS, full weight).
__device__ V3 escaped(V3 d, float bsdf_pdf) {
    V3 L = v3s(0.f);
    if (params.env) {
        float w = bsdf_pdf > 0.f && params.env_pdf_uv ? power_heuristic(bsdf_pdf, params.p_infinite * env_pdf(d)) : 1.f;
        L = L + env_radiance(d) * w;
    }
    for (unsigned j = 0; j < params.n_distant; ++j) {
        const GpuDistant& dl = params.distant[j];
        if (dot(d, ld(dl.dir)) >= dl.cos_max) {
            float w = bsdf_pdf > 0.f ? power_heuristic(bsdf_pdf, params.p_infinite * dl.pdf) : 1.f;
            L = L + ld(dl.radiance) * w;
        }
    }
    return L;
}

// A hit's opacity, clamped to [0, 1], non-finite opaque (material.rs
// `opacity`): the MaterialX program's opacity slot when it has one — read
// from `slots` when the caller ran the program already, else run here,
// point-sampled — else the constant `1 − transparency`.
__device__ float opacity_at(const GpuMaterial& m, const GpuTriangle& t, const Hit& h, V3 o, V3 d,
                           const MxVal* slots) {
    float op = 1.f - m.transparency;
    if (m.mtlx != 0xffffffffu && params.mtlx[m.mtlx].opacity != 0xffffffffu) {
        const GpuMtlx& gm = params.mtlx[m.mtlx];
        MxVal own[MX_MAX_SLOTS];
        if (!slots) {
            V3 si = tri_shading_normal(t, h.b1, h.b2);
            V3 n = dot(si, d) < 0.f ? si : si * -1.f, tg = tri_tangent(t), pm = o + d * h.t;
            float b0 = 1.f - h.b1 - h.b2;
            MxCtx c = {{b0 * t.uv[0][0] + h.b1 * t.uv[1][0] + h.b2 * t.uv[2][0],
                        b0 * t.uv[0][1] + h.b1 * t.uv[1][1] + h.b2 * t.uv[2][1]},
                       {n.x, n.y, n.z}, {tg.x, tg.y, tg.z}, {d.x, d.y, d.z}, {pm.x, pm.y, pm.z}, 0.f};
            mx_eval(params.mx_consts + gm.first_const, gm.n_consts, params.mx_ops + gm.first_op, gm.n_ops,
                    params.mx_imms, c, own);
            slots = own;
        }
        op = slots[gm.opacity].v[0];
    }
    return isfinite(op) ? fminf(fmaxf(op, 0.f), 1.f) : 1.f;
}

// ---- Programs ---------------------------------------------------------------
// Mirrors tracer/path.rs: `max_depth` scattering vertices; the ray after the
// last collects surface emission but never the background; Russian roulette
// from vertex 3, floor 0.05; one light sample per vertex, power-heuristic
// MIS; the indirect clamp on everything past the primary vertex.
extern "C" __global__ void __raygen__path() {
    const uint3 idx = optixGetLaunchIndex();
    const unsigned pix = idx.y * params.width + idx.x;
    // tracer/mod.rs: the root per (pixel, frame, sample), one more domain per
    // 256×256 tile; launch rows count bottom-up, as the CPU's `j` does.
    const int tile = (int)(idx.x >> 8) + (int)(idx.y >> 8) * 4096;
    const QmcState root = qmc_domain(qmc_pixel(idx.x, idx.y, (int)params.seed, (int)params.sample), tile);
    const QmcState path = qmc_domain(root, K_PATH);
    float cam[4];
    qmc_draw_f32(qmc_domain(root, K_CAMERA), cam);

    float u = (idx.x + tent(cam[0], 1.f)) / params.width;
    float vv = (idx.y + tent(cam[1], 1.f)) / params.height;
    V3 o = ld(params.cam[0]);
    V3 d = ld(params.cam[1]) + ld(params.cam[2]) * u + ld(params.cam[3]) * vv - o;
    // The texture-filtering cone (tracer/mod.rs, `Camera::primary_cone`):
    // a pixel's width per unit of the unnormalised ray, per world unit.
    float cone_w = 0.f, cone_s = params.pixel_span / fmaxf(sqrtf(dot(d, d)), 1e-9f);
    d = normalize(d);

    V3 Ld = v3s(0.f), Li = v3s(0.f), beta = v3s(1.f);
    float prev_pdf = 0.f;  // BSDF pdf of the segment being traced; 0 on the camera ray
    unsigned mask = MASK_CAMERA, passes = 0, walls = 0, cuts = 0;
    // The interior a refracted path travels in (tracer `cross_boundary`):
    // entered through a thick dielectric's front face, left through its back.
    V3 sigma_t = v3s(0.f);
    int owner = -1;
    for (unsigned depth = 0;;) {
        // Contributions found by the segment leaving vertex `depth - 1`:
        // direct up to the primary vertex's (depth ≤ 1), indirect after.
        V3& L = depth <= 1 ? Ld : Li;
        Hit h = trace(o, d, mask);
        if (!h.hit) {
            if (depth < params.max_depth) L = L + beta * escaped(d, prev_pdf);
            break;
        }
        // The segment pays the interior's Beer-Lambert absorption (path.rs
        // `medium_arrival`, non-scattering).
        if (owner >= 0)
            beta = beta * v3(expf(-sigma_t.x * h.t), expf(-sigma_t.y * h.t), expf(-sigma_t.z * h.t));
        const GpuTriangle& tri = h.w;
        // The cone's footprint here, across the surface (rt_world.rs
        // `footprint_width`, the grazing stretch floored at cos 0.2), in
        // chart units: the textures' filter width.
        const float width_hit = cone_w + cone_s * h.t;
        float uv_width = 0.f;
        if (width_hit > 0.f && tri.uv_density > 0.f) {
            float c = fabsf(dot(d, tri_shading_normal(tri, h.b1, h.b2)));
            uv_width = width_hit / fmaxf(c, 0.2f) * tri.uv_density;
        }
        const GpuMaterial m = shade_material(params.mats[tri.material], tri, h.b1, h.b2, uv_width);
        // A MaterialX material: its program run at the hit, as
        // materialx.rs `run_at` fills `ShadeCtx` — the interpolated normal
        // turned toward the ray, the chart's tangent, the incoming direction.
        const bool is_mx = m.mtlx != 0xffffffffu;
        MxVal mxs[MX_MAX_SLOTS];
        V3 mx_n = v3s(0.f), mx_t = v3s(0.f);
        bool mx_front = true;
        if (is_mx) {
            const GpuMtlx& gm = params.mtlx[m.mtlx];
            V3 si = tri_shading_normal(tri, h.b1, h.b2);
            mx_front = dot(si, d) < 0.f;
            mx_n = mx_front ? si : si * -1.f;
            mx_t = tri_tangent(tri);
            float b0m = 1.f - h.b1 - h.b2;
            V3 pm = o + d * h.t;
            MxCtx c = {{b0m * tri.uv[0][0] + h.b1 * tri.uv[1][0] + h.b2 * tri.uv[2][0],
                        b0m * tri.uv[0][1] + h.b1 * tri.uv[1][1] + h.b2 * tri.uv[2][1]},
                       {mx_n.x, mx_n.y, mx_n.z}, {mx_t.x, mx_t.y, mx_t.z}, {d.x, d.y, d.z}, {pm.x, pm.y, pm.z},
                       uv_width};
            mx_eval(params.mx_consts + gm.first_const, gm.n_consts, params.mx_ops + gm.first_op, gm.n_ops,
                    params.mx_imms, c, mxs);
        }
        // A cutout: present by a coin against its opacity, else the path
        // passes untouched — no vertex, no depth (path.rs `pass_cutouts`).
        if (params.has_cutouts && cuts < 256) {
            const float op = opacity_at(m, tri, h, o, d, is_mx ? mxs : nullptr);
            if (op < 1.f &&
                qmc_rnd(qmc_domain(qmc_domain(qmc_domain(path, (int)depth), K_CUTOUT), (int)cuts)) >= op) {
                ++cuts;
                float step = h.t + fmaxf(h.t, 1.f) * 1e-4f;
                o = o + d * step;
                cone_w += cone_s * step;
                continue;
            }
        }
        V3 ng;
        tri_area(tri, ng);
        // A thin wall the path could pass: pass or meet, by the coin the CPU
        // tosses (path.rs `pass_cutouts`), its weight on whichever it does.
        if ((m.flags & MAT_THIN_WALLED) && walls < 256) {
            const QmcState draws = qmc_domain(qmc_domain(qmc_domain(path, (int)depth), K_THIN), (int)walls);
            ++walls;
            V3 tr = thin_transmittance(m, fabsf(dot(d, tri_shading_normal(tri, h.b1, h.b2))));
            float q = fminf(fmaxf(maxc(tr), 0.f), 1.f);
            if (!isfinite(q)) q = 0.f;
            if (qmc_rnd(qmc_domain(draws, 1)) < q) {
                beta = beta * tr * (1.f / q);
                float step = h.t + fmaxf(h.t, 1.f) * 1e-4f;
                o = o + d * step;
                cone_w += cone_s * step;
                continue;
            }
            beta = beta * (1.f / (1.f - q));
        }
        V3 Le = emitted(tri, m, ng, d * -1.f, h.b1, h.b2);
        if (is_mx && params.mtlx[m.mtlx].can_emit) {
            // Never a light-list entry: found by bounces alone, at full weight
            // (MtlxMaterial's `emitted_at`).
            const GpuMtlx& gm = params.mtlx[m.mtlx];
            MxClosures cl = {params.mx_nodes + gm.first_node, gm.root, params.mx_emission + gm.first_emission,
                             gm.n_emission, gm.thin_walled};
            C3 e = mx_emission(cl, mxs, fabsf(dot(d, mx_n)));
            Le = Le + v3(e.x, e.y, e.z);
        }
        if (Le.x > 0.f || Le.y > 0.f || Le.z > 0.f) {
            float w = prev_pdf > 0.f ? power_heuristic(prev_pdf, emitter_pdf(h.tri, d, h.t)) : 1.f;
            L = L + beta * Le * w;
        }
        V3 p = o + d * h.t;
        if ((m.flags & MAT_TRANSPARENT) && passes < 16) {  // a bounce passes through
            ++passes;
            o = p;
            cone_w = width_hit;
            continue;
        }
        if (depth >= params.max_depth || (m.flags & MAT_EMITTER_ONLY)) break;

        // Shading frame: interpolated normal, both on the ray's side.
        float b0 = 1.f - h.b1 - h.b2;
        V3 ns = normalize(ld(tri.n[0]) * b0 + ld(tri.n[1]) * h.b1 + ld(tri.n[2]) * h.b2);
        // Hit from the front (the winding side): entering a thick interior.
        const bool front = dot(ng, d) < 0.f;
        if (!front) ng = ng * -1.f;
        if (dot(ns, ng) < 0.f) ns = ns * -1.f;
        // A normal map bends the ray-facing shading normal (the CPU's
        // `rec.normal`, already flipped toward the ray).
        if (m.n_inputs) ns = normal_mapped(m, tri, h.b1, h.b2, uv_width, ns);
        Frame f = frame_of(ns);
        V3 vl = to_local(f, d * -1.f);
        V3& Lv = depth == 0 ? Ld : Li;  // what this vertex adds
        // This vertex's domain: its index along the path (no medium crossings
        // on the GPU, so `records.len() + crossings` is the depth).
        const QmcState vtx = qmc_domain(path, (int)depth);

        float spread = 1.f;
        bool refracted = false;
        if (is_mx) {
            const GpuMtlx& gm = params.mtlx[m.mtlx];
            MxClosures cl = {params.mx_nodes + gm.first_node, gm.root, params.mx_emission + gm.first_emission,
                             gm.n_emission, gm.thin_walled};
            MxWalk w;
            w.s = mxs;
            w.tables = params.bsdl;
            w.ltc = params.fuzz_ltc;
            w.normal = c3(mx_n.x, mx_n.y, mx_n.z);
            w.tangent = c3(mx_t.x, mx_t.y, mx_t.z);
            w.v_world = c3(-d.x, -d.y, -d.z);
            w.luma = c3(0.2126f, 0.7152f, 0.0722f);
            w.front = mx_front;
            w.thin_walled = gm.thin_walled != 0xffffffffu && mxs[gm.thin_walled].v[0] > 0.5f;
            MxResolved r;
            mx_resolve(cl, w, r);
            if (r.len == 0) break;
            if (params.p_emitters + params.p_infinite > 0.f) {
                float nee[4];
                qmc_draw_f32(qmc_domain(vtx, K_NEE), nee);
                LightSample ls = sample_light(p, nee);
                if (ls.pdf > 0.f) {
                    float bp;
                    C3 fv = mx_eval(r, c3(ls.wi.x, ls.wi.y, ls.wi.z), bp);
                    if (fv.x > 0.f || fv.y > 0.f || fv.z > 0.f) {
                        V3 vis = shadow(p, ls.wi, ls.infinite ? 1e30f : ls.dist * (1.f - 1e-4f) - T_MIN);
                        if (vis.x > 0.f || vis.y > 0.f || vis.z > 0.f) {
                            bool twin = !ls.infinite || depth + 1 < params.max_depth;
                            float wgt = twin ? power_heuristic(ls.pdf, fmaxf(bp, 1e-4f)) : 1.f;
                            Lv = Lv + beta * v3(fv.x, fv.y, fv.z) * vis * ls.Le * (wgt / ls.pdf);
                        }
                    }
                }
            }
            float bs[4];
            qmc_draw_f32(qmc_domain(vtx, K_BSDF), bs);
            MxSample smp = mx_sample(r, bs);
            if (!smp.ok) break;
            if (smp.sss >= 0) {
                // A walk through the object (path.rs `walk_subsurface`): the
                // exit is the next vertex, a white Lambertian seen from outside.
                const MxLeaf& Ls = r.leaves[smp.sss];
                SssExit ex;
                if (!sss_walk(tri.material, c3(p.x, p.y, p.z), c3(mx_n.x, mx_n.y, mx_n.z), mx_front, smp.dir, Ls.color,
                              Ls.radius, Ls.anisotropy, qmc_domain(vtx, K_SSS), ex))
                    break;
                beta = beta * v3(smp.value.x, smp.value.y, smp.value.z) * v3(ex.weight.x, ex.weight.y, ex.weight.z);
                if (!(maxc(beta) > 0.f)) break;
                // The exit vertex: NEE and a cosine bounce off a white Lambertian.
                ++depth;
                if (depth >= params.max_depth) break;
                V3 xp = v3(ex.p.x, ex.p.y, ex.p.z), xn = v3(ex.normal.x, ex.normal.y, ex.normal.z);
                const QmcState xv = qmc_domain(path, (int)depth);
                Frame xf = frame_of(xn);
                if (params.p_emitters + params.p_infinite > 0.f) {
                    float nee[4];
                    qmc_draw_f32(qmc_domain(xv, K_NEE), nee);
                    LightSample ls = sample_light(xp, nee);
                    float c = dot(ls.wi, xn);
                    if (ls.pdf > 0.f && c > 0.f) {
                        V3 vis = shadow(xp, ls.wi, ls.infinite ? 1e30f : ls.dist * (1.f - 1e-4f) - T_MIN);
                        if (vis.x > 0.f || vis.y > 0.f || vis.z > 0.f) {
                            bool twin = !ls.infinite || depth + 1 < params.max_depth;
                            float bp = fmaxf(c * (1.f / PI), 1e-4f);
                            float wgt = twin ? power_heuristic(ls.pdf, bp) : 1.f;
                            Li = Li + beta * vis * ls.Le * (c * (1.f / PI) * wgt / ls.pdf);
                        }
                    }
                }
                float xb[4];
                qmc_draw_f32(qmc_domain(xv, K_BSDF), xb);
                float rr = sqrtf(xb[1]), ph = TAU * xb[0];
                // utils `cosine_hemisphere([u0, u1])`.
                V3 xl = v3(cosf(ph) * sqrtf(xb[1]), sinf(ph) * sqrtf(xb[1]), sqrtf(1.f - xb[1]));
                (void)rr;
                if (!(xl.z > 0.f)) break;
                d = normalize(to_world(xf, xl));
                prev_pdf = xl.z * (1.f / PI);
                o = xp + xn * (1e-4f * fmaxf(1.f, sqrtf(dot(xp, xp)) * 1e-3f));
                mask = MASK_INDIRECT;
                passes = 0;
                walls = 0;
                cone_w = width_hit;
                cone_s = 1.f;
                ++depth;
                continue;
            }
            d = normalize(v3(smp.dir.x, smp.dir.y, smp.dir.z));
            refracted = dot(d, ng) < 0.f;
            if (!(smp.pdf > 0.f)) break;
            // `ResolvedClosure::ray`: refracting into a thick surface from its
            // front carries the interior; leaving through its back drops it.
            if (refracted && r.transmits && !w.thin_walled) {
                if (mx_front && owner < 0) {
                    C3 st = mx_volume_sigma_t(gm.absorption, mxs);
                    if (maxe(st) > 0.f) {
                        owner = (int)tri.material;
                        sigma_t = v3(st.x, st.y, st.z);
                    }
                } else if (!mx_front && owner == (int)tri.material) {
                    owner = -1;
                }
            }
            beta = beta * v3(smp.value.x, smp.value.y, smp.value.z) * (1.f / smp.pdf);
            // A delta (a thin wall's straight transmission) has no density
            // to weigh a light it finds against.
            prev_pdf = smp.delta ? 0.f : smp.pdf;
            spread = smp.spread;
        } else {
        // Next-event estimation. An infinite light at the last vertex has no
        // bounce-side twin (that bounce never collects the background).
        if (params.p_emitters + params.p_infinite > 0.f) {
            float nee[4];
            qmc_draw_f32(qmc_domain(vtx, K_NEE), nee);
            LightSample ls = sample_light(p, nee);
            // A light below the surface reaches it only through a thick
            // transmission lobe.
            if (ls.pdf > 0.f && (dot(ls.wi, ng) > 0.f || thick_transmission(m))) {
                V3 ll = to_local(f, ls.wi);
                V3 fv = eval_bsdf(m, vl, ll, front) * fabsf(ll.z);
                if (fv.x > 0.f || fv.y > 0.f || fv.z > 0.f) {
                    V3 vis = shadow(p, ls.wi, ls.infinite ? 1e30f : ls.dist * (1.f - 1e-4f) - T_MIN);
                    if (vis.x > 0.f || vis.y > 0.f || vis.z > 0.f) {
                        bool twin = !ls.infinite || depth + 1 < params.max_depth;
                        float w = twin ? power_heuristic(ls.pdf, pdf_bsdf(m, vl, ll, front)) : 1.f;
                        Lv = Lv + beta * fv * vis * ls.Le * (w / ls.pdf);
                    }
                }
            }
        }

        // BSDF sample.
        // One 4D block, as OpenPBR's: [0] picks the lobe, [1..3] the direction.
        float bs[4];
        qmc_draw_f32(qmc_domain(vtx, K_BSDF), bs);
        V3 ll;
        LobePmf lp = lobe_pmf(m, vl.z);
        // Lobes in `Lobe::ALL` order: diffuse, specular, coat, fuzz.
        float c1 = lp.diffuse, c2 = c1 + lp.specular, c3 = c2 + lp.coat, c4 = c3 + lp.fuzz;
        // The angular width the sampled lobe adds to the cone
        // (transmission.rs `lobe_spread`: 2·alpha, saturating at 1).
        if (bs[0] < c1) {
            float r = sqrtf(bs[1]), phi = TAU * bs[2];
            ll = v3(r * cosf(phi), r * sinf(phi), sqrtf(fmaxf(0.f, 1.f - r * r)));
        } else if (bs[0] < c3 || (lp.fuzz <= 0.f && lp.transmission <= 0.f)) {
            float a = bs[0] < c2 ? alpha_of(m) : coat_alpha(m);
            spread = fminf(2.f * a, 1.f);
            V3 hv = sample_vndf(vl, a, bs[1], bs[2]);
            ll = hv * (2.f * dot(vl, hv)) - vl;
        } else if (bs[0] < c4 || lp.transmission <= 0.f) {
            if (!sheen_sample(sheen_at(m.fuzz_roughness, vl.z), vl, bs[1], bs[2], ll)) break;
        } else {
            spread = fminf(2.f * trans_alpha(m), 1.f);
            if (!sample_transmission(m, vl, front, bs[3], bs[1], bs[2], ll)) break;
        }
        prev_pdf = pdf_bsdf(m, vl, ll, front);
        d = normalize(to_world(f, ll));
        refracted = ll.z < 0.f;
        // A direction on the wrong side of the true surface is lost (the
        // shading normal's leak), whichever side it was meant for.
        if (!(prev_pdf > 0.f) || (dot(d, ng) > 0.f) == refracted) break;
        beta = beta * eval_bsdf(m, vl, ll, front) * (fabsf(ll.z) / prev_pdf);
        if (refracted) {
            // Into the interior through a front face, out through the back.
            if (front && owner < 0) {
                owner = (int)tri.material;
                sigma_t = ld(m.interior_sigma_t);
                if (!(maxc(sigma_t) > 0.f)) owner = -1;
            } else if (!front && owner == (int)tri.material) {
                owner = -1;
            }
        }

        }
        if (depth >= 3) {
            float q = fminf(fmaxf(maxc(beta), 0.05f), 1.f);
            if (q < 1.f) {
                if (qmc_rnd(qmc_domain(vtx, K_RR)) >= q) break;
                beta = beta * (1.f / q);
            }
        }
        if (!(maxc(beta) > 0.f)) break;
        // Leave from just off the surface on the side the ray goes (T_MIN is
        // not enough on a refracted grazing exit).
        o = p + ng * (refracted ? -1e-4f : 1e-4f) * fmaxf(1.f, fabsf(h.t));
        // RayCone::scattered: the width it arrived with, the lobe's spread added.
        cone_w = width_hit;
        cone_s = fminf(cone_s + spread, 1.f);
        mask = MASK_INDIRECT;
        passes = 0;
        walls = 0;
        ++depth;
    }
    // path.rs `clamp_indirect`: scale the whole colour, keep a non-finite one.
    float peak = maxc(Li);
    if (params.clamp > 0.f && peak > params.clamp && isfinite(peak)) Li = Li * (params.clamp / peak);
    V3 L = Ld + Li;
    float4& acc = params.accum[pix];
    acc.x += L.x; acc.y += L.y; acc.z += L.z; acc.w += 1.f;
}

extern "C" __global__ void __miss__none() { optixSetPayload_2(0); }

extern "C" __global__ void __closesthit__tri() {
    const float2 b = optixGetTriangleBarycentrics();
    optixSetPayload_0(__float_as_uint(optixGetRayTmax()));
    optixSetPayload_1(optixGetInstanceId());
    optixSetPayload_5(optixGetPrimitiveIndex());
    optixSetPayload_2(1);
    optixSetPayload_3(__float_as_uint(b.x));
    optixSetPayload_4(__float_as_uint(b.y));
}
