// crust-mtlx's pattern program (`Program::eval`, eval/apply.rs), run on the
// device: the same straight-line ops over the same 4-lane values, so a slot
// holds what the CPU's would. Compiled for the host too (`MTLX_HOST`), where
// `tests/mtlx.rs` pins it to the interpreter.
#pragma once
#include <math.h>
#include <stdint.h>

#ifdef __CUDACC__
#define MX_FN __host__ __device__ __forceinline__
#else
#define MX_FN inline
#endif

// One `Val`: four lanes and how many of them are live.
struct MxVal {
    float v[4];
    uint32_t arity;
};

// One encoded `Op` (`crust_gpu::mtlx::encode`): an opcode, up to five slot
// operands, a sub-opcode or small integer, and an index into the immediates
// (a `Val` fallback, texture parameters).
struct MxOp {
    uint32_t code, sub;
    uint32_t a[5];
    uint32_t imm;
};

// Immediates an op points at: four lanes and an arity, padded to 32 bytes.
struct MxImm {
    float v[4];
    float w[2], x[2];  // texture: scale, offset — or shift for TexCoord
    uint32_t arity, texture, coord;  // texture index, coord slot (~0 = chart)
    float shift[2];
    uint32_t _pad[3];
};

enum MxCode : uint32_t {
    MX_CONST = 0, MX_TEXTURE, MX_TEXCOORD, MX_CURVE, MX_PRIMVAR, MX_NORMAL, MX_VIEW, MX_POSITION,
    MX_UNARY, MX_BINARY, MX_MIX, MX_CLAMP, MX_CONTRAST, MX_REMAP, MX_INVERT, MX_CONVERT,
    MX_EXTRACT, MX_COMBINE3, MX_COMBINE2, MX_DOT, MX_LUMINANCE, MX_NORMALMAP, MX_ARTISTIC_IOR,
    MX_SMOOTHSTEP, MX_HSVADJUST, MX_RGB2HSV, MX_HSV2RGB, MX_SELECT, MX_CELLNOISE2, MX_HEIGHT2NORMAL,
};
enum MxUn : uint32_t { MU_ABS, MU_LN, MU_EXP, MU_SIN, MU_COS, MU_ASIN, MU_ACOS, MU_SQRT, MU_SIGN, MU_FLOOR, MU_CEIL, MU_NORMALIZE };
enum MxBin : uint32_t { MB_ADD, MB_SUB, MB_MUL, MB_DIV, MB_POW, MB_MIN, MB_MAX, MB_MOD };

// What a program reads at a hit (`ShadeCtx`), less primvars and curves.
struct MxCtx {
    float uv[2];
    float normal[3], tangent[3], view[3], position[3];
    float uv_width;
};

MX_FN MxVal mx_float(float x) { return {{x, x, x, x}, 1}; }
MX_FN MxVal mx_vec2(float x, float y) { return {{x, y, 0.f, 0.f}, 2}; }
MX_FN MxVal mx_vec3(float x, float y, float z) { return {{x, y, z, 0.f}, 3}; }
MX_FN MxVal mx_vec4(float x, float y, float z, float w) { return {{x, y, z, w}, 4}; }
MX_FN MxVal mx_v3(const float* p) { return mx_vec3(p[0], p[1], p[2]); }

MX_FN MxVal mx_broadcast(MxVal a, uint32_t n) {
    if (a.arity == 1 && n > 1) { MxVal r = {{a.v[0], a.v[0], a.v[0], a.v[0]}, n}; return r; }
    return a;
}
MX_FN uint32_t mx_max(uint32_t a, uint32_t b) { return a > b ? a : b; }
MX_FN float mx_fmin(float a, float b) { return a < b ? a : (b < a ? b : (a != a ? b : a)); }  // Rust f32::min: NaN loses
MX_FN float mx_fmax(float a, float b) { return a > b ? a : (b > a ? b : (a != a ? b : a)); }

// `rgb()`: a float broadcasts.
MX_FN void mx_rgb(MxVal a, float o[3]) {
    if (a.arity == 1) { o[0] = o[1] = o[2] = a.v[0]; } else { o[0] = a.v[0]; o[1] = a.v[1]; o[2] = a.v[2]; }
}

MX_FN MxVal mx_convert(MxVal a, uint32_t arity) {
    arity = arity < 1 ? 1 : (arity > 4 ? 4 : arity);
    if (a.arity == 1) { a.arity = arity; return a; }
    if (arity == 1) return mx_float(a.v[0]);
    for (uint32_t i = a.arity; i < 4; ++i) a.v[i] = i == 3 ? 1.f : 0.f;
    a.arity = arity;
    return a;
}

MX_FN float mx_safe_pow(float x, float y) {
    if (y == 0.f) return 1.f;
    if (x == 0.f) return 0.f;
    if (x < 0.f && y != floorf(y)) return 0.f;
    float r = powf(x, y);
    const float M = 3.40282347e+38f;
    return r < -M ? -M : (r > M ? M : r);
}
MX_FN float mx_floored_mod(float x, float y) {
    if (y == 0.f) return x;
    float q = floorf(x / y);
    if (isfinite(q)) return x - y * q;
    float r = fmodf(x, y);
    return (r != 0.f && ((r < 0.f) != (y < 0.f))) ? r + y : r;
}
MX_FN float mx_bin(uint32_t op, float x, float y) {
    switch (op) {
        case MB_ADD: return x + y;
        case MB_SUB: return x - y;
        case MB_MUL: return x * y;
        case MB_DIV: return fabsf(y) > 1e-20f ? x / y : 0.f;
        case MB_POW: return mx_safe_pow(x, y);
        case MB_MIN: return mx_fmin(x, y);
        case MB_MAX: return mx_fmax(x, y);
        default: return mx_floored_mod(x, y);
    }
}
MX_FN MxVal mx_zip(MxVal a, MxVal b, uint32_t op) {
    uint32_t n = mx_max(a.arity, b.arity);
    a = mx_broadcast(a, n); b = mx_broadcast(b, n);
    MxVal r; r.arity = n;
    for (int i = 0; i < 4; ++i) r.v[i] = mx_bin(op, a.v[i], b.v[i]);
    return r;
}
MX_FN MxVal mx_add(MxVal a, MxVal b) { return mx_zip(a, b, MB_ADD); }
MX_FN MxVal mx_sub(MxVal a, MxVal b) { return mx_zip(a, b, MB_SUB); }
MX_FN MxVal mx_mul(MxVal a, MxVal b) { return mx_zip(a, b, MB_MUL); }

MX_FN float mx_un(uint32_t op, float x) {
    switch (op) {
        case MU_ABS: return fabsf(x);
        case MU_LN: return logf(mx_fmax(x, 1.17549435e-38f));
        case MU_EXP: return expf(x < -88.f ? -88.f : (x > 88.f ? 88.f : x));
        case MU_SIN: return sinf(x);
        case MU_COS: return cosf(x);
        case MU_ASIN: return asinf(x < -1.f ? -1.f : (x > 1.f ? 1.f : x));
        case MU_ACOS: return acosf(x < -1.f ? -1.f : (x > 1.f ? 1.f : x));
        case MU_SQRT: return sqrtf(mx_fmax(x, 0.f));
        case MU_SIGN: return x > 0.f ? 1.f : (x < 0.f ? -1.f : x);
        case MU_FLOOR: return floorf(x);
        default: return ceilf(x);
    }
}

MX_FN MxVal mx_normalize(MxVal a) {
    if (a.arity == 4) {
        float n = sqrtf(a.v[0] * a.v[0] + a.v[1] * a.v[1] + a.v[2] * a.v[2] + a.v[3] * a.v[3]);
        if (n > 1e-20f) return mx_vec4(a.v[0] / n, a.v[1] / n, a.v[2] / n, a.v[3] / n);
        return a;
    }
    float c[3];
    if (a.arity == 2) { c[0] = a.v[0]; c[1] = a.v[1]; c[2] = 0.f; } else mx_rgb(a, c);
    float n = sqrtf(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]);
    if (!(n > 1e-20f)) return a;
    return a.arity == 2 ? mx_vec2(c[0] / n, c[1] / n) : mx_vec3(c[0] / n, c[1] / n, c[2] / n);
}
MX_FN MxVal mx_dot(MxVal a, MxVal b) {
    uint32_t n = mx_max(a.arity, b.arity);
    float x[3], y[3];
    if (n == 2) { x[0] = a.v[0]; x[1] = a.v[1]; x[2] = 0.f; y[0] = b.v[0]; y[1] = b.v[1]; y[2] = 0.f; }
    else { mx_rgb(a, x); mx_rgb(b, y); }
    float d = x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
    return mx_float(n == 4 ? d + a.v[3] * b.v[3] : d);
}
MX_FN MxVal mx_combine2(MxVal a, MxVal b) {
    MxVal r = {{0.f, 0.f, 0.f, 0.f}, 0};
    uint32_t na = a.arity, nb = b.arity, room = 4 - (na < 4 ? na : 4);
    if (nb > room) nb = room;
    for (uint32_t i = 0; i < na; ++i) r.v[i] = a.v[i];
    for (uint32_t i = 0; i < nb; ++i) r.v[na + i] = b.v[i];
    r.arity = na + nb;
    return r;
}
MX_FN float mx_smoothstep(float x, float lo, float hi) {
    if (x < lo) return 0.f;
    if (x >= hi) return 1.f;
    float t = (x - lo) / (hi - lo);
    return t * t * (3.f - 2.f * t);
}

MX_FN void mx_rgb_to_hsv(const float c[3], float o[3]) {
    float r = c[0], g = c[1], b = c[2];
    float mn = mx_fmin(r, mx_fmin(g, b)), mxv = mx_fmax(r, mx_fmax(g, b)), d = mxv - mn;
    float s = mxv > 0.f ? d / mxv : 0.f, h = 0.f;
    if (s > 0.f) {
        h = (r >= mxv ? (g - b) / d : (g >= mxv ? 2.f + (b - r) / d : 4.f + (r - g) / d)) * (1.f / 6.f);
        if (h < 0.f) h += 1.f;
    }
    o[0] = h; o[1] = s; o[2] = mxv;
}
MX_FN void mx_hsv_to_rgb(const float hsv[3], float o[3]) {
    float h = hsv[0], s = hsv[1], v = hsv[2];
    if (s < 0.0001f) { o[0] = o[1] = o[2] = v; return; }
    h = 6.f * (h - floorf(h));
    float hi = truncf(h), f = h - hi, p = v * (1.f - s), q = v * (1.f - s * f), t = v * (1.f - s * (1.f - f));
    switch ((int)hi) {
        case 0: o[0] = v; o[1] = t; o[2] = p; break;
        case 1: o[0] = q; o[1] = v; o[2] = p; break;
        case 2: o[0] = p; o[1] = v; o[2] = t; break;
        case 3: o[0] = p; o[1] = q; o[2] = v; break;
        case 4: o[0] = t; o[1] = p; o[2] = v; break;
        default: o[0] = v; o[1] = p; o[2] = q; break;
    }
}
MX_FN MxVal mx_with_alpha_hsv(MxVal a, bool to_hsv) {
    float c[3], o[3];
    mx_rgb(a, c);
    if (to_hsv) mx_rgb_to_hsv(c, o); else mx_hsv_to_rgb(c, o);
    return a.arity == 4 ? mx_vec4(o[0], o[1], o[2], a.v[3]) : mx_vec3(o[0], o[1], o[2]);
}

MX_FN uint32_t mx_rotl(uint32_t x, uint32_t k) { return (x << k) | (x >> (32u - k)); }
MX_FN float mx_cell_noise(float x, float y) {
    int ix = (int)floorf(x), iy = (int)floorf(y);
    uint32_t seed = 0xdeadbeefu + ((2u << 2) + 13u);
    uint32_t a = seed + (uint32_t)ix, b = seed + (uint32_t)iy, c = seed;
    c ^= b; c -= mx_rotl(b, 14);
    a ^= c; a -= mx_rotl(c, 11);
    b ^= a; b -= mx_rotl(a, 25);
    c ^= b; c -= mx_rotl(b, 16);
    a ^= c; a -= mx_rotl(c, 4);
    b ^= a; b -= mx_rotl(a, 14);
    c ^= b; c -= mx_rotl(b, 24);
    return (float)c / 4294967295.f;
}

// crust_mtlx `perturb_normal`.
MX_FN void mx_perturb(const float l[3], const float n[3], const float t0[3], float o[3]) {
    float tl = t0[0] * t0[0] + t0[1] * t0[1] + t0[2] * t0[2];
    o[0] = n[0]; o[1] = n[1]; o[2] = n[2];
    if (tl < 1e-20f) return;
    float nd = n[0] * t0[0] + n[1] * t0[1] + n[2] * t0[2];
    float t[3] = {t0[0] - n[0] * nd, t0[1] - n[1] * nd, t0[2] - n[2] * nd};
    // glam `normalize_or_zero`: times 1/length when that is finite and > 0.
    float rcp = 1.f / sqrtf(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]);
    if (!(isfinite(rcp) && rcp > 0.f)) return;
    for (int k = 0; k < 3; ++k) t[k] *= rcp;
    if (t[0] * t[0] + t[1] * t[1] + t[2] * t[2] < 1e-20f) return;
    float b[3] = {n[1] * t[2] - n[2] * t[1], n[2] * t[0] - n[0] * t[2], n[0] * t[1] - n[1] * t[0]};
    float w[3];
    for (int k = 0; k < 3; ++k) w[k] = t[k] * l[0] + b[k] * l[1] + n[k] * l[2];
    float wl = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    if (!(wl > 1e-20f)) return;
    // glam `normalize`: times 1/length.
    float wr = 1.f / sqrtf(wl);
    for (int k = 0; k < 3; ++k) o[k] = w[k] * wr;
}

MX_FN void mx_artistic_ior(const float r0[3], const float e0[3], float n[3], float k[3]) {
    for (int c = 0; c < 3; ++c) {
        float r = r0[c] < 0.f ? 0.f : (r0[c] > 0.99f ? 0.99f : r0[c]);
        float rs = sqrtf(r);
        float n_min = (1.f - r) / (1.f + r);
        float n_max = (1.f + rs) / mx_fmax(1.f - rs, 1e-6f);
        float e = e0[c] < 0.f ? 0.f : (e0[c] > 1.f ? 1.f : e0[c]);
        n[c] = n_max * (1.f - e) + n_min * e;
        float np1 = n[c] + 1.f, nm1 = n[c] - 1.f;
        float k2 = mx_fmax((np1 * np1 * r - nm1 * nm1) / mx_fmax(1.f - r, 1e-6f), 0.f);
        k[c] = sqrtf(k2);
    }
}

MX_FN void mx_height_to_normal(float du, float dv, float scale, float o[3]) {
    float dx = -du, dy = -dv;
    float dz = mx_fmax(scale, 1e-5f) * sqrtf(mx_fmax(1.f - dx * dx - dy * dy, 1e-5f));
    // glam `normalize_or(Z)`.
    float rcp = 1.f / sqrtf(dx * dx + dy * dy + dz * dz);
    float v[3] = {0.f, 0.f, 1.f};
    if (isfinite(rcp) && rcp > 0.f) { v[0] = dx * rcp; v[1] = dy * rcp; v[2] = dz * rcp; }
    for (int k = 0; k < 3; ++k) o[k] = v[k] * 0.5f + 0.5f;
}

// The host's texture lookup, which the device and the host each supply:
// `Texture::eval(u, v, width)` of texture `index` (linear RGBA).
#ifdef __CUDACC__
__host__ __device__ void mx_texture(uint32_t index, float u, float v, float width, float out[4]);
#else
void mx_texture(uint32_t index, float u, float v, float width, float out[4]);
#endif

// `apply_op`: op `op`, over the slots computed so far.
MX_FN MxVal mx_apply(const MxOp& op, const MxImm* imm, const MxVal* s, const MxCtx& c) {
    const MxImm* im = imm + op.imm;
    MxVal a = s[op.a[0]], b = s[op.a[1]];
    switch (op.code) {
        case MX_CONST: { MxVal r = {{im->v[0], im->v[1], im->v[2], im->v[3]}, im->arity}; return r; }
        case MX_TEXTURE: {
            MxVal fb = {{im->v[0], im->v[1], im->v[2], im->v[3]}, im->arity};
            if (im->texture == 0xffffffffu) return fb;
            float u, vv;
            if (im->coord != 0xffffffffu) {
                MxVal k = s[im->coord];
                u = k.v[0];
                vv = k.arity == 1 ? k.v[0] : k.v[1];
            } else if (im->shift[0] == 0.f && im->shift[1] == 0.f) {
                u = c.uv[0]; vv = c.uv[1];
            } else {
                u = c.uv[0] + im->shift[0] * c.uv_width;
                vv = c.uv[1] + im->shift[1] * c.uv_width;
            }
            u = u * im->w[0] + im->x[0];
            vv = vv * im->w[1] + im->x[1];
            float w = c.uv_width * 0.5f * (fabsf(im->w[0]) + fabsf(im->w[1]));
            MxVal r;
            mx_texture(im->texture, u, vv, w, r.v);
            r.arity = im->arity;
            return r;
        }
        case MX_TEXCOORD:
            if (im->shift[0] == 0.f && im->shift[1] == 0.f) return mx_vec2(c.uv[0], c.uv[1]);
            return mx_vec2(c.uv[0] + im->shift[0] * c.uv_width, c.uv[1] + im->shift[1] * c.uv_width);
        case MX_CURVE:
        case MX_PRIMVAR: {
            // No curves and no primvars on the device: the default.
            MxVal fb = {{im->v[0], im->v[1], im->v[2], im->v[3]}, im->arity};
            return fb;
        }
        case MX_NORMAL: return mx_v3(c.normal);
        case MX_VIEW: return mx_v3(c.view);
        case MX_POSITION: return mx_v3(c.position);
        case MX_UNARY: {
            if (op.sub == MU_NORMALIZE) return mx_normalize(a);
            MxVal r = a;
            for (int i = 0; i < 4; ++i) r.v[i] = mx_un(op.sub, a.v[i]);
            return r;
        }
        case MX_BINARY: return mx_zip(a, b, op.sub);
        case MX_MIX: {
            MxVal m = s[op.a[2]], inv = m;
            for (int i = 0; i < 4; ++i) inv.v[i] = 1.f - m.v[i];
            return mx_add(mx_mul(b, inv), mx_mul(a, m));  // a = fg, b = bg
        }
        case MX_CLAMP: return mx_zip(mx_zip(a, s[op.a[2]], MB_MIN), b, MB_MAX);  // a, low=b, high=a[2]
        case MX_CONTRAST: { MxVal p = s[op.a[2]]; return mx_add(mx_mul(mx_sub(a, p), b), p); }
        case MX_REMAP: {
            MxVal il = b, ih = s[op.a[2]], ol = s[op.a[3]], oh = s[op.a[4]];
            MxVal t = mx_zip(mx_sub(a, il), mx_sub(ih, il), MB_DIV);
            return mx_add(ol, mx_mul(mx_sub(oh, ol), t));
        }
        case MX_INVERT: return mx_sub(b, a);  // amount − in
        case MX_CONVERT: return mx_convert(a, op.sub);
        case MX_EXTRACT: return mx_float(a.v[op.sub < 3 ? op.sub : 3]);
        case MX_COMBINE3: return mx_vec3(a.v[0], b.v[0], s[op.a[2]].v[0]);
        case MX_COMBINE2: return mx_combine2(a, b);
        case MX_DOT: return mx_dot(a, b);
        case MX_LUMINANCE: {
            float x[3], k[3];
            mx_rgb(a, x); mx_rgb(b, k);
            float l = x[0] * k[0] + x[1] * k[1] + x[2] * k[2];
            if (a.arity == 4) return mx_vec4(l, l, l, a.v[3]);
            return mx_broadcast(mx_float(l), a.arity);
        }
        case MX_NORMALMAP: {
            float e[3];
            mx_rgb(a, e);
            // A float scale is both axes.
            float sx = b.v[0], sy = b.arity >= 2 ? b.v[1] : b.v[0];
            if (!isfinite(sx)) sx = 1.f;
            if (!isfinite(sy)) sy = 1.f;
            float l[3] = {(e[0] * 2.f - 1.f) * sx, (e[1] * 2.f - 1.f) * sy, mx_fmax(e[2] * 2.f - 1.f, 1e-4f)};
            float o[3];
            mx_perturb(l, c.normal, c.tangent, o);
            return mx_vec3(o[0], o[1], o[2]);
        }
        case MX_ARTISTIC_IOR: {
            float r[3], e[3], n[3], k[3];
            mx_rgb(a, r); mx_rgb(b, e);
            mx_artistic_ior(r, e, n, k);
            return op.sub ? mx_vec3(k[0], k[1], k[2]) : mx_vec3(n[0], n[1], n[2]);
        }
        case MX_SMOOTHSTEP: {
            MxVal hi = s[op.a[2]];
            uint32_t n = mx_max(mx_max(a.arity, b.arity), hi.arity);
            a = mx_broadcast(a, n); b = mx_broadcast(b, n); hi = mx_broadcast(hi, n);
            MxVal r; r.arity = n;
            for (int i = 0; i < 4; ++i) r.v[i] = mx_smoothstep(a.v[i], b.v[i], hi.v[i]);
            return r;
        }
        case MX_HSVADJUST: {
            float x[3], h[3], m[3], o[3];
            mx_rgb(a, x); mx_rgb_to_hsv(x, h); mx_rgb(b, m);
            float t[3] = {h[0] + m[0], h[1] * m[1], h[2] * m[2]};
            mx_hsv_to_rgb(t, o);
            return mx_vec3(o[0], o[1], o[2]);
        }
        case MX_RGB2HSV: return mx_with_alpha_hsv(a, true);
        case MX_HSV2RGB: return mx_with_alpha_hsv(a, false);
        case MX_SELECT: {
            float x = a.v[0], y = b.v[0];
            bool take = op.sub == 0 ? x > y : (op.sub == 1 ? x >= y : x == y);
            MxVal i1 = s[op.a[2]], i2 = s[op.a[3]];
            uint32_t n = mx_max(i1.arity, i2.arity);
            MxVal pick = take ? i1 : i2;
            return pick.arity == 1 ? mx_broadcast(pick, n) : mx_convert(pick, n);
        }
        case MX_CELLNOISE2: {
            float x = a.v[0], y = a.arity == 1 ? a.v[0] : a.v[1];
            return mx_float(mx_cell_noise(x, y));
        }
        case MX_HEIGHT2NORMAL: {
            float o[3];
            mx_height_to_normal(a.v[0] - b.v[0], s[op.a[2]].v[0] - s[op.a[3]].v[0], s[op.a[4]].v[0], o);
            return mx_vec3(o[0], o[1], o[2]);
        }
    }
    return mx_float(0.f);
}

// `Program::eval`: constants into slots 0..n_consts, then every op in order.
MX_FN void mx_eval(const MxVal* consts, uint32_t n_consts, const MxOp* ops, uint32_t n_ops, const MxImm* imm,
                   const MxCtx& c, MxVal* slots) {
    for (uint32_t i = 0; i < n_consts; ++i) slots[i] = consts[i];
    for (uint32_t i = 0; i < n_ops; ++i) slots[n_consts + i] = mx_apply(ops[i], imm, slots, c);
}
