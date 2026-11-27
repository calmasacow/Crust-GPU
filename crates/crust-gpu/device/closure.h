// crust-core's MaterialX closure evaluator (material/closure/mod.rs, its
// BSDL lobes in bsdl.rs and MaterialX's Fresnel in mx.rs), on the device:
// the tree walked into at most MX_MAX_LEAVES prepared leaves, then evaluated
// and sampled as `ResolvedClosure` does. The five lobes open_pbr_surface,
// standard_surface and gltf_pbr expand into: diffuse (Oren-Nayar, EON,
// Burley), dielectric, conductor, generalized Schlick and sheen (both
// modes). Subsurface, translucent and hair leaves are refused on the host.
#pragma once
#include "mtlx.h"

#define MX_MAX_LEAVES 8
#define MX_PI 3.14159265358979f
#define MX_1_PI 0.318309886183791f

// ---- Encoded closures (`crust_gpu::mtlx::EncodedClosures`) ----------------
// Kinds of node and leaf; slot fields name `Program` slots (~0: absent).
enum MxNodeKind : uint32_t { MXN_LEAF, MXN_LAYER, MXN_MIX, MXN_ADD, MXN_MULTIPLY, MXN_EMPTY };
enum MxBsdfKind : uint32_t { MXB_DIFFUSE, MXB_DIELECTRIC, MXB_CONDUCTOR, MXB_SCHLICK, MXB_SHEEN };
enum MxMode : uint32_t { MXM_R, MXM_T, MXM_RT };

struct MxNode {
    uint32_t kind;
    uint32_t a, b;  // children (layer: top, base; mix: fg, bg; add; multiply: input)
    uint32_t slot;  // mix amount, multiply weight
    // A leaf:
    uint32_t bsdf, sub;  // MxBsdfKind; diffuse model / scatter mode / sheen mode
    uint32_t weight, normal, tangent, rotation;
    uint32_t p[5];  // the BSDF's slots, in `Bsdf`'s field order
    uint32_t film_thickness, film_ior;
};

struct MxEmission { uint32_t color, weight, f0, f90, exponent; };  // f0 = ~0: no falloff

struct MxClosures {
    const MxNode* nodes;
    uint32_t root;  // ~0: no BSDF
    const MxEmission* emission;
    uint32_t n_emission;
    uint32_t thin_walled;  // slot, ~0 = never
};

// ---- Small vector helpers --------------------------------------------------
struct C3 { float x, y, z; };
MX_FN C3 c3(float x, float y, float z) { return {x, y, z}; }
MX_FN C3 c3s(float s) { return {s, s, s}; }
MX_FN C3 operator+(C3 a, C3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
MX_FN C3 operator-(C3 a, C3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
MX_FN C3 operator*(C3 a, C3 b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
MX_FN C3 operator*(C3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
MX_FN C3 operator*(float s, C3 a) { return a * s; }
MX_FN C3 operator/(C3 a, C3 b) { return {a.x / b.x, a.y / b.y, a.z / b.z}; }
MX_FN C3 operator-(C3 a) { return {-a.x, -a.y, -a.z}; }
MX_FN float dot3(C3 a, C3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
MX_FN C3 cross3(C3 a, C3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
MX_FN float len3(C3 a) { return sqrtf(dot3(a, a)); }
// glam `normalize`: times 1/length.
MX_FN C3 norm3(C3 a) { float r = 1.f / len3(a); return a * r; }
MX_FN C3 cmin(C3 a, C3 b) { return {mx_fmin(a.x, b.x), mx_fmin(a.y, b.y), mx_fmin(a.z, b.z)}; }
MX_FN C3 cmax(C3 a, C3 b) { return {mx_fmax(a.x, b.x), mx_fmax(a.y, b.y), mx_fmax(a.z, b.z)}; }
MX_FN C3 cclamp(C3 a, float lo, float hi) { return cmin(cmax(a, c3s(lo)), c3s(hi)); }
MX_FN float maxe(C3 a) { return mx_fmax(a.x, mx_fmax(a.y, a.z)); }
MX_FN float sq(float x) { return x * x; }
MX_FN float clampf(float x, float lo, float hi) { return mx_fmin(mx_fmax(x, lo), hi); }
MX_FN C3 slot3(const MxVal* s, uint32_t i) { float o[3]; mx_rgb(s[i], o); return {o[0], o[1], o[2]}; }
MX_FN C3 sanitize(C3 v) {
    auto f = [](float x) { return isfinite(x) ? mx_fmax(x, 0.f) : 0.f; };
    return {f(v.x), f(v.y), f(v.z)};
}
MX_FN float luma3(C3 l, C3 c) { return l.x * c.x + l.y * c.y + l.z * c.z; }

// ---- Frame (closure/mod.rs `Frame`) ---------------------------------------
struct MxFrame { C3 t, b, n; };
MX_FN MxFrame mx_frame(C3 n, C3 tangent) {
    C3 t = tangent - n * dot3(n, tangent);
    if (dot3(t, t) > 1e-10f) {
        t = norm3(t);
        return {t, cross3(n, t), n};
    }
    // brdf.rs `tangent_frame`.
    float sign = n.z >= 0.f ? 1.f : -1.f, a = -1.f / (sign + n.z), b = n.x * n.y * a;
    return {c3(1.f + sign * n.x * n.x * a, sign * b, -sign * n.x), c3(b, sign + n.y * n.y * a, -n.y), n};
}
MX_FN MxFrame mx_rotated(MxFrame f, float angle) {
    if (!isfinite(angle)) return f;
    float sn = sinf(angle), cs = cosf(angle);
    C3 t = f.t * cs + cross3(f.n, f.t) * sn;
    return {t, cross3(f.n, t), f.n};
}
MX_FN C3 to_loc(const MxFrame& f, C3 v) { return {dot3(v, f.t), dot3(v, f.b), dot3(v, f.n)}; }
MX_FN C3 to_wld(const MxFrame& f, C3 v) { return f.t * v.x + f.b * v.y + f.n * v.z; }

// ---- BSDL GGX ----------------------------------------------------------------
struct GGX { float ax, ay; };
MX_FN GGX ggx_new(float rough, float aniso, bool flip) {
    if (flip) aniso = -aniso;
    float a = sq(rough);
    return {mx_fmax(a * (1.f + aniso), 1e-5f), mx_fmax(a * (1.f - aniso), 1e-5f)};
}
// `GGXDist::from_alphas`: the distribution and BSDL's roughness.
MX_FN GGX ggx_from_alphas(float rx, float ry, float& roughness) {
    float ax = mx_fmax(rx, ry), ay = mx_fmin(rx, ry), b = ay / ax, aniso = (1.f - b) / (1.f + b);
    roughness = sqrtf(ax / (1.f + aniso));
    return ggx_new(roughness, aniso, rx < ry);
}
MX_FN float ggx_d(GGX g, C3 h) {
    float c = sq(h.x / g.ax), s = sq(h.y / g.ay), z = sq(h.z);
    return 1.f / (MX_PI * g.ax * g.ay * sq(z + c + s));
}
MX_FN float ggx_g1(GGX g, C3 w) { C3 v = c3(w.x * g.ax, w.y * g.ay, w.z); return 2.f * v.z / (v.z + len3(v)); }
MX_FN float ggx_g2(GGX g, C3 wi, C3 wo) {
    C3 i = c3(wi.x * g.ax, wi.y * g.ay, wi.z), o = c3(wo.x * g.ax, wo.y * g.ay, wo.z);
    float nl = len3(i), nv = len3(o);
    return (i.z * (o.z + nv) / (o.z * nl + i.z * nv)) * ggx_g1(g, wo);
}
MX_FN C3 ggx_sample_refl(GGX g, C3 wo, float u, float v) {
    C3 is = norm3(c3(wo.x * g.ax, wo.y * g.ay, wo.z));
    float phi = 2.f * MX_PI * u, a = clampf(mx_fmin(g.ax, g.ay), 0.f, 1.f);
    float s = 1.f + sqrtf(sq(wo.x) + sq(wo.y)), a2 = sq(a), s2 = sq(s);
    float k = (1.f - a2) * s2 / (s2 + a2 * sq(wo.z)), b = k * is.z;
    float z = (1.f - v) * (1.f + b) - b, st = sqrtf(clampf(1.f - sq(z), 0.f, 1.f));
    C3 m = is + c3(st * cosf(phi), st * sinf(phi), z);
    return norm3(c3(m.x * g.ax, m.y * g.ay, m.z));
}
MX_FN float ggx_d_refl_d(GGX g, C3 wo) {
    float t = sqrtf(sq(wo.x * g.ax) + sq(wo.y * g.ay) + sq(wo.z));
    float a = clampf(mx_fmin(g.ax, g.ay), 0.f, 1.f), s = 1.f + sqrtf(sq(wo.x) + sq(wo.y));
    float a2 = sq(a), s2 = sq(s), k = (1.f - a2) * s2 / (s2 + a2 * sq(wo.z));
    return 2.f * wo.z / (k * wo.z + t);
}
MX_FN C3 bsdl_reflect(C3 e, C3 n) { return n * (2.f * dot3(n, e)) - e; }
MX_FN C3 bsdl_refract(C3 e, C3 n, float eta) {
    if (eta == 0.f) return c3s(0.f);
    float ci = dot3(e, n), neta;
    C3 nn;
    if (ci > 0.f) { neta = 1.f / eta; nn = n; } else { ci = -ci; neta = eta; nn = -n; }
    float arg = 1.f - neta * neta * (1.f - ci * ci);
    if (arg < 0.f) return c3s(0.f);
    return norm3(e * -neta + nn * (neta * ci - sqrtf(arg)));
}
MX_FN float refl_prob(C3 f) { return (f.x + f.y + f.z) / 3.f; }

// brdf.rs `sample_vndf_ggx_aniso_local` / `pdf_vndf_ggx_aniso_local`.
MX_FN C3 vndf_sample(C3 v, float ax, float ay, float u1, float u2) {
    C3 vh = norm3(c3(ax * v.x, ay * v.y, v.z));
    float l2 = vh.x * vh.x + vh.y * vh.y;
    C3 t1 = l2 > 0.f ? c3(-vh.y / sqrtf(l2), vh.x / sqrtf(l2), 0.f) : c3(1.f, 0.f, 0.f);
    C3 t2 = cross3(vh, t1);
    float r = sqrtf(u1), phi = 2.f * MX_PI * u2, a = r * cosf(phi), bp = r * sinf(phi), s = 0.5f * (1.f + vh.z);
    float b = (1.f - s) * sqrtf(mx_fmax(1.f - a * a, 0.f)) + s * bp;
    C3 nh = t1 * a + t2 * b + vh * sqrtf(mx_fmax(1.f - a * a - b * b, 0.f));
    return norm3(c3(ax * nh.x, ay * nh.y, mx_fmax(nh.z, 0.f)));
}
MX_FN float aniso_d(float nh, float hx, float hy, float ax, float ay) {
    float tx = hx / ax, ty = hy / ay, t = tx * tx + ty * ty + nh * nh;
    return 1.f / (MX_PI * ax * ay * t * t);
}
MX_FN float aniso_lambda(float vn, float vx, float vy, float ax, float ay) {
    float a2 = sq(vx * ax) + sq(vy * ay), n2 = mx_fmax(vn * vn, 1e-8f);
    return (-1.f + sqrtf(1.f + a2 / n2)) * 0.5f;
}
MX_FN float vndf_pdf(C3 v, C3 h, float ax, float ay) {
    float nv = mx_fmax(v.z, 1e-6f), nh = mx_fmax(h.z, 1e-6f);
    return aniso_d(nh, h.x, h.y, ax, ay) * (1.f / (1.f + aniso_lambda(nv, v.x, v.y, ax, ay))) / (4.f * nv);
}

// ---- BSDL energy tables -----------------------------------------------------
// Uploaded as-is (crust-core `closure::bsdl_tables`): GGX [16×16], then the
// four dielectric tables [32×16×16] — refl front, refl back, both front,
// both back.
#define MX_NF 32
#define MX_NR 16
#define MX_NC 16
enum MxTable : uint32_t { MXT_GGX, MXT_REFL_FRONT, MXT_REFL_BACK, MXT_BOTH_FRONT, MXT_BOTH_BACK };

MX_FN const float* mx_table(const float* tables, uint32_t t) {
    return t == MXT_GGX ? tables : tables + MX_NR * MX_NC + (t - 1) * (MX_NF * MX_NR * MX_NC);
}
MX_FN float bsdl_lerp(float f, float a, float b) { f = clampf(f, 0.f, 1.f); return (1.f - f) * a + f * b; }
MX_FN float tab_cos(uint32_t t, int i) { float c = i * (1.f / (MX_NC - 1)); return mx_fmax(t == MXT_GGX ? c * c : c, 1e-6f); }

// `TabulatedEnergyCurve::new(..).emiss_eval(c)`.
MX_FN float tab_emiss(const float* tables, uint32_t t, float roughness, float fresnel_index, float c) {
    const float* d = mx_table(tables, t);
    float rf = clampf(roughness, 0.f, 1.f) * (MX_NR - 1);
    int ra = (int)rf, rb = ra + 1 < MX_NR ? ra + 1 : MX_NR - 1;
    rf -= ra;
    int fa = 0, fb = 0;
    float ff = 0.f;
    bool one = t == MXT_GGX;
    if (!one) {
        ff = clampf(fresnel_index, 0.f, 1.f) * (MX_NF - 1);
        fa = (int)ff;
        fb = fa + 1 < MX_NF ? fa + 1 : MX_NF - 1;
        ff -= fa;
    }
    auto row = [](int f, int r) { return (f * MX_NR + r) * MX_NC; };
    int aa = row(fa, ra), ab = row(fa, rb), ba = row(fb, ra), bb = row(fb, rb);
    auto at = [&](int i) {
        float a = bsdl_lerp(rf, d[aa + i], d[ab + i]);
        return one ? a : bsdl_lerp(ff, a, bsdl_lerp(rf, d[ba + i], d[bb + i]));
    };
    if (c <= tab_cos(t, 0)) return at(0);
    float x = t == MXT_GGX ? sqrtf(c) : c;
    int i = (int)(x * (MX_NC - 1)) + 1;
    i = i < 1 ? 1 : (i > MX_NC ? MX_NC : i);
    while (i > 1 && c < tab_cos(t, i - 1)) --i;
    while (i < MX_NC && c >= tab_cos(t, i)) ++i;
    if (i == MX_NC) return at(MX_NC - 1);
    float c0 = tab_cos(t, i - 1), c1 = tab_cos(t, i);
    return bsdl_lerp((c - c0) / (c1 - c0), at(i - 1), at(i));
}

// ---- Fresnel (bsdl.rs, mx.rs) ----------------------------------------------
#define MX_IOR_MIN 1.001f
#define MX_IOR_MAX 5.f
MX_FN float diel_eta(float eta, bool back) {
    if (back) eta = 1.f / eta;
    return eta >= 1.f ? clampf(eta, MX_IOR_MIN, MX_IOR_MAX) : clampf(eta, 1.f / MX_IOR_MAX, 1.f / MX_IOR_MIN);
}
MX_FN float diel_fresnel(float c, float eta) {
    float g = (eta - 1.f) * (eta + 1.f) + c * c;
    if (!(g > 0.f)) return 1.f;
    g = sqrtf(g);
    float a = (g - c) / (g + c), b = (c * (g + c) - 1.f) / (c * (g - c) + 1.f);
    return 0.5f * a * a * (1.f + b * b);
}
MX_FN float table_index(float eta) {
    float s = clampf(eta < 1.f ? 1.f / eta : eta, MX_IOR_MIN, MX_IOR_MAX);
    return sqrtf((s - MX_IOR_MIN) * (1.f / (MX_IOR_MAX - MX_IOR_MIN)));
}
MX_FN float refl_back_axis(float c, float eta) {
    const float knee = 7.f / (MX_NC - 1);
    float cc = eta < 1.f ? sqrtf(1.f - sq(eta)) : 0.f;
    c = clampf(c, 0.f, 1.f);
    return c < cc ? knee * (1.f - sqrtf(1.f - c / cc)) : knee + (1.f - knee) * sqrtf((c - cc) / (1.f - cc));
}
MX_FN C3 cond_fresnel(float cosv, C3 n, C3 k) {
    float c = clampf(cosv, 0.f, 1.f);
    C3 cos2 = c3s(c * c), sin2 = c3s(1.f) - cos2, n2 = n * n, k2 = k * k, t0 = n2 - k2 - sin2;
    C3 ab = t0 * t0 + 4.f * n2 * k2;
    ab = c3(sqrtf(ab.x), sqrtf(ab.y), sqrtf(ab.z));
    C3 t1 = ab + cos2, aa = 0.5f * (ab + t0);
    C3 a = c3(sqrtf(aa.x), sqrtf(aa.y), sqrtf(aa.z));
    C3 t2 = (2.f * c) * a;
    auto cl = [](C3 v) { return cclamp(v, 1.17549435e-38f, 1e12f); };
    C3 rs = (t1 - t2) / cl(t1 + t2), t3 = cos2 * ab + sin2 * sin2, t4 = t2 * sin2;
    C3 rp = rs * (t3 - t4) / cl(t3 + t4);
    return 0.5f * cclamp(rp + rs, 0.f, 2.f);
}
MX_FN float bsdl_powf(float x, float y) { return x < 1.17549435e-38f ? 0.f : powf(x, y); }
MX_FN C3 schlick_fresnel(float c, C3 f0, C3 f90, float e, float tir) {
    c = clampf(c, 0.f, 1.f);
    if (c < tir) return c3s(1.f);
    float t = clampf(bsdl_powf(1.f - c, e), 0.f, 1.f);
    return (1.f - t) * f0 + t * f90;
}
MX_FN C3 c3lerp(C3 a, C3 b, float t) { return a + (b - a) * t; }  // glam lerp
MX_FN C3 hoffman_schlick(float cosv, C3 f0, C3 f82, C3 f90, float e) {
    const float CM = 1.f / 7.f;
    float om = 1.f - CM, om6 = om * om * om; om6 *= om6;
    float factor = 1.f / (CM * om6), x = clampf(cosv, 0.f, 1.f);
    C3 a = c3lerp(f0, f90, powf(1.f - CM, e)) * (c3s(1.f) - f82) * factor;
    float y = 1.f - x, y6 = y * y * y; y6 *= y6;
    return c3lerp(f0, f90, powf(1.f - x, e)) - a * (x * y6);
}

// A leaf's Fresnel (`mx::Fresnel`, without its thin film: reported unsupported).
enum MxFresnelKind : uint32_t { MXF_DIEL, MXF_COND, MXF_SCHLICK };
struct MxFresnel { uint32_t kind; C3 a, b, c; float ior, exponent, tir; };
MX_FN C3 fresnel_eval(const MxFresnel& f, float cosv) {
    switch (f.kind) {
        case MXF_DIEL: return c3s(diel_fresnel(cosv, f.ior));
        case MXF_COND: return cond_fresnel(cosv, f.a, f.b);
        default: {
            // a = f0, b = f82, c = f90
            bool plain = f.b.x == 1.f && f.b.y == 1.f && f.b.z == 1.f;
            if (plain || clampf(cosv, 0.f, 1.f) < f.tir) return schlick_fresnel(cosv, f.a, f.c, f.exponent, f.tir);
            return hoffman_schlick(cosv, f.a, f.b, f.c, f.exponent);
        }
    }
}

// ---- Zeltner sheen (brdf.rs `ZeltnerSheen`), table passed in ---------------
struct MxSheen { float a_inv, b_inv, r; };
MX_FN MxSheen mx_sheen_at(const float* ltc, float rough, float cos_o) {
    const float BELOW = 0.99999994f;
    const int N = 32;
    float row = clampf(rough, 0.f, BELOW) * (N - 1), col = clampf(cos_o, 0.f, BELOW) * (N - 1);
    float r = floorf(row), c = floorf(col), rf = row - r, cf = col - c;
    int ri = (int)r, ci = (int)c;
    float k[3];
    for (int i = 0; i < 3; ++i) {
        float a = ltc[3 * (ri * N + ci) + i] * (1.f - cf) + ltc[3 * (ri * N + ci + 1) + i] * cf;
        float b = ltc[3 * ((ri + 1) * N + ci) + i] * (1.f - cf) + ltc[3 * ((ri + 1) * N + ci + 1) + i] * cf;
        k[i] = a * (1.f - rf) + b * rf;
    }
    return {k[0], k[1], k[2]};
}
MX_FN C3 mx_rot_az(C3 v, float x, float y) {
    float r2 = x * x + y * y;
    if (r2 == 0.f) return v;
    float ir = 1.f / sqrtf(r2), sp = y * ir, cp = x * ir;
    return c3(cp * v.x + sp * -v.y, cp * v.y + sp * v.x, v.z);
}
MX_FN float mx_sheen_density(MxSheen s, C3 wo, C3 wi) {
    if (wo.z <= 0.f || wi.z <= 0.f) return 0.f;
    wi = mx_rot_az(wi, wo.x, -wo.y);
    C3 o = c3(s.a_inv * wi.x + s.b_inv * wi.z, s.a_inv * wi.y, wi.z);
    float z = mx_fmax(wi.z, 0.f), l2 = dot3(o, o);
    if (l2 == 0.f || s.a_inv == 0.f || z == 0.f) return 0.f;
    float q = s.a_inv / l2;
    return MX_1_PI * (z * q) * q;
}
MX_FN bool mx_sheen_sample(MxSheen s, C3 wo, float u0, float u1, C3& wi) {
    if (wo.z <= 0.f || s.a_inv == 0.f) return false;
    float phi = 2.f * MX_PI * u0, z = sqrtf(u1), sn = sqrtf(1.f - u1);
    C3 o = c3(cosf(phi) * sn, sinf(phi) * sn, z);
    float a = 1.f / s.a_inv;
    wi = norm3(mx_rot_az(norm3(c3(o.x * a - o.z * s.b_inv * a, o.y * a, o.z)), wo.x, wo.y));
    return wi.z > 0.f;
}

// ---- Diffuse and Conty-Kulla sheen (bsdl.rs) -------------------------------
#define CONTY_KULLA_MIN 0.06f
#define ZELTNER_MIN 0.02f
MX_FN float e_fon(float sigma, float mu) {
    const float C1 = 0.5f - 2.f / (3.f * MX_PI);
    float af = 1.f / (1.f + C1 * sigma), bf = sigma * af, si = sqrtf(mx_fmax(1.f - mu * mu, 0.f));
    float g = si * (acosf(mu) - si * mu) + 2.f * ((si / mx_fmax(mu, 1e-7f)) * (1.f - si * si * si) - si) * (1.f / 3.f);
    return af + (bf * MX_1_PI) * g;
}
MX_FN C3 oren_nayar(C3 albedo, float sigma, bool eon, C3 wo, C3 wi) {
    float ci = clampf(wi.z, 0.f, 1.f), co = clampf(wo.z, 0.f, 1.f);
    if (ci <= 0.f || co <= 0.f) return c3s(0.f);
    float cio = clampf(dot3(wo, wi), -1.f, 1.f), s = cio - ci * co;
    if (!eon) {
        float s2 = sq(sigma), a = 1.f - 0.50f * s2 / (s2 + 0.33f), b = 0.45f * s2 / (s2 + 0.09f);
        float st = s > 0.f ? s / mx_fmax(ci, co) : 0.f;
        return albedo * ((a + b * st) * MX_1_PI);
    }
    const float C1 = 0.5f - 2.f / (3.f * MX_PI), C2 = 2.f / 3.f - 28.f / (15.f * MX_PI);
    float af = 1.f / (1.f + C1 * sigma), st = s > 0.f ? s / mx_fmax(ci, co) : s;
    float f_ss = af * (1.f + sigma * st), efo = e_fon(sigma, co), efi = e_fon(sigma, ci);
    float avg = af * (1.f + C2 * sigma);
    C3 rho_ms = albedo * albedo * avg / (c3s(1.f) - albedo * mx_fmax(1.f - avg, 0.f));
    float f_ms = mx_fmax(1.f - efo, 1e-7f) * mx_fmax(1.f - efi, 1e-7f) / mx_fmax(1.f - avg, 1e-7f);
    return (albedo * f_ss + rho_ms * f_ms) * MX_1_PI;
}
MX_FN C3 burley(C3 albedo, float rough, C3 wo, C3 wi) {
    if (wo.z <= 0.f || wi.z <= 0.f) return c3s(0.f);
    C3 h = wi + wo;
    if (mx_fmax(fabsf(h.x), mx_fmax(fabsf(h.y), fabsf(h.z))) < 1e-4f) return c3s(0.f);
    C3 hn = norm3(h);
    float chi = clampf(dot3(wi, hn), 0.f, 1.f), co = clampf(wo.z, 0.f, 1.f), ci = clampf(wi.z, 0.f, 1.f);
    float f90 = 0.5f + 2.f * rough * sq(chi);
    auto fr = [&](float c) { float x = clampf(1.f - c, 0.f, 1.f); return bsdl_lerp(sq(sq(x)) * x, 1.f, f90); };
    return albedo * (fr(ci) * fr(co) * MX_1_PI);
}
MX_FN float conty_kulla(float rough, C3 wo, C3 wi) {
    float a = clampf(rough, CONTY_KULLA_MIN, 1.f), co = wo.z, ci = wi.z;
    if (ci <= 1e-5f || co <= 1e-5f) return 0.f;
    float ct = clampf(norm3(wo + wi).z, 0.f, 1.f), st = sqrtf(1.f - sq(ct));
    float d = bsdl_powf(st, 1.f / a) * (2.f + 1.f / a) * 0.5f * MX_1_PI;
    if (d < 1e-6f) return 0.f;
    float i = mx_fmin(ci, 1.f), o = mx_fmin(co, 1.f);
    return d * ((i * o) / (i + o - i * o)) / (4.f * co * ci);
}
MX_FN float conty_kulla_albedo(float r, float c) {
    float x = 13.67300f - 68.78018f * c + 799.08825f * r - 905.00061f * c * r + 60.28956f * c * c + 1086.96473f * r * r;
    float y = 1.f + 61.57746f * c + 442.78211f * r + 2597.49308f * c * r + 121.81241f * c * c + 3045.55075f * r * r;
    return clampf(x / y, 0.f, 1.f);
}

// ---- Specular lobe values (bsdl.rs) -----------------------------------------
MX_FN C3 turquin_refl(GGX g, const MxFresnel& fr, float e_ms, C3 wo, C3 wi) {
    if (wi.z <= 0.f || wo.z <= 0.f) return c3s(0.f);
    C3 m = norm3(wo + wi);
    C3 f = fresnel_eval(fr, dot3(m, wo));
    float msf = e_ms / mx_fmax(1.f - e_ms, 0.01f);
    return f * (c3s(1.f) + f * msf) * (ggx_d(g, m) * ggx_g2(g, wi, wo) / (4.f * wo.z * wi.z));
}
MX_FN C3 diel_refl(GGX g, const MxFresnel& fr, C3 wo, C3 wi) {
    if (wi.z <= 0.f || wo.z <= 0.f) return c3s(0.f);
    C3 m = norm3(wo + wi);
    float cmo = dot3(m, wo);
    if (cmo <= 0.f) return c3s(0.f);
    return fresnel_eval(fr, cmo) * (ggx_d(g, m) * ggx_g2(g, wi, wo) / (4.f * wo.z * wi.z));
}
MX_FN C3 diel_refr(GGX g, const MxFresnel& fr, float eta, C3 wo, C3 wi) {
    if (wi.z >= 0.f || wo.z <= 0.f) return c3s(0.f);
    C3 ht = norm3(eta * wi + wo) * (eta > 1.f ? -1.f : 1.f);
    float cho = dot3(ht, wo), chi = dot3(ht, wi);
    if (cho <= 0.f || chi >= 0.f || ht.z <= 0.f) return c3s(0.f);
    C3 ft = c3s(1.f) - fresnel_eval(fr, cho);
    float j = (-chi * cho * sq(eta)) / (wo.z * sq(chi * eta + cho));
    return ft * (ggx_d(g, ht) * ggx_g2(g, c3(wi.x, wi.y, -wi.z), wo) * j / -wi.z);
}

// ---- Prepared leaves (closure/mod.rs `Prepared`, `Lobe`) ---------------------
enum MxLobe : uint32_t { MXL_DIFFUSE, MXL_SPECULAR, MXL_SHEEN };
struct MxLeaf {
    uint32_t lobe, model;  // diffuse model (0 OrenNayar, 1 Eon, 2 Burley) / scatter mode
    C3 color;              // diffuse / sheen colour
    float roughness;       // diffuse / sheen
    bool zeltner;
    MxSheen sheen;
    MxFresnel fresnel;
    C3 refl_tint, refr_tint;
    GGX g;
    float eta, e_ms, renorm;
    bool thin_walled;
    C3 weight;
    MxFrame frame;
    C3 v;
    float select;
};

struct MxResolved {
    MxLeaf leaves[MX_MAX_LEAVES];
    uint32_t len;
    float select_total;
    bool transmits;
};

// What every `prepare_*` reads.
struct MxWalk {
    const MxVal* s;
    const float* tables;
    const float* ltc;
    C3 normal, tangent, v_world, luma;
    bool front, thin_walled;
};

MX_FN void alphas_of(MxVal v, float& ax, float& ay) {
    auto f = [](float a) { return isfinite(a) ? clampf(a, 1e-4f, 1.f) : 1.f; };
    ax = f(v.v[0]);
    ay = f(v.arity >= 2 ? v.v[1] : v.v[0]);
}

// `interface_energy`: (e_ms, renorm, filter, albedo).
MX_FN void interface_energy(const MxWalk& w, float nv, float r, float eta, C3 rt, C3 tt, float& e_ms,
                            float& renorm, C3& filter, C3& albedo) {
    float fi = table_index(eta);
    if (maxe(tt) > 0.f) {
        uint32_t both = !w.front ? MXT_BOTH_BACK : MXT_BOTH_FRONT;
        renorm = w.thin_walled ? 1.f : 1.f / mx_fmax(1.f - tab_emiss(w.tables, both, r, fi, nv), 0.01f);
        e_ms = 0.f;
        filter = c3s(0.f);
        albedo = c3s(1.f);
        return;
    }
    e_ms = tab_emiss(w.tables, MXT_GGX, r, 0.f, nv);
    float f = 0.f;
    if (maxe(rt) > 0.f)
        f = !w.front ? tab_emiss(w.tables, MXT_REFL_BACK, r, fi, refl_back_axis(nv, eta))
                     : tab_emiss(w.tables, MXT_REFL_FRONT, r, fi, nv);
    renorm = 1.f;
    filter = c3s(f);
    albedo = rt * (1.f - f);
}

// `prepare`: one leaf at this vertex, its layering filter out.
MX_FN MxLeaf prepare(const MxNode& nd, const MxWalk& w, C3& filter) {
    MxLeaf L = {};
    const MxVal* s = w.s;
    C3 n = w.normal;
    if (nd.normal != 0xffffffffu) {
        C3 m = slot3(s, nd.normal);
        if (isfinite(m.x) && isfinite(m.y) && isfinite(m.z) && dot3(m, m) > 1e-12f) {
            m = norm3(m);
            if (dot3(m, w.normal) > 1e-3f) n = m;
        }
    }
    C3 t = w.tangent;
    if (nd.tangent != 0xffffffffu) {
        C3 m = slot3(s, nd.tangent);
        if (isfinite(m.x) && isfinite(m.y) && isfinite(m.z)) t = m;
    }
    L.frame = mx_frame(n, t);
    if (nd.rotation != 0xffffffffu) L.frame = mx_rotated(L.frame, s[nd.rotation].v[0]);
    L.v = to_loc(L.frame, w.v_world);
    float nv = clampf(L.v.z, 1e-6f, 1.f);
    C3 albedo = c3s(0.f);
    filter = c3s(0.f);
    switch (nd.bsdf) {
        case MXB_DIFFUSE: {
            L.lobe = MXL_DIFFUSE;
            L.model = nd.sub;
            L.color = sanitize(slot3(s, nd.p[0]));
            L.roughness = clampf(s[nd.p[1]].v[0], 0.f, 1.f);
            albedo = L.color;
            break;
        }
        case MXB_SHEEN: {
            L.lobe = MXL_SHEEN;
            C3 color = sanitize(slot3(s, nd.p[0]));
            float r = clampf(s[nd.p[1]].v[0], 0.f, 1.f), e;
            if (nd.sub == 0) {  // conty_kulla
                L.roughness = mx_fmax(r, CONTY_KULLA_MIN);
                e = conty_kulla_albedo(L.roughness, nv);
            } else {
                L.roughness = mx_fmax(sqrtf(r), ZELTNER_MIN);
                L.zeltner = true;
                L.sheen = mx_sheen_at(w.ltc, L.roughness, nv);
                e = L.sheen.r;
            }
            float emiss;
            if (!w.front) { color = c3s(0.f); emiss = 1.f; }
            else emiss = 1.f - mx_fmin(e * maxe(color), 1.f);
            L.color = color;
            albedo = color * (1.f - emiss);
            filter = c3s(emiss);
            break;
        }
        case MXB_DIELECTRIC: {
            L.lobe = MXL_SPECULAR;
            float ior = s[nd.p[1]].v[0];
            ior = (isfinite(ior) && ior > 0.f) ? clampf(ior, MX_IOR_MIN, MX_IOR_MAX) : 1.5f;
            float rx, ry, r;
            alphas_of(s[nd.p[2]], rx, ry);
            L.g = ggx_from_alphas(rx, ry, r);
            C3 tint = sanitize(slot3(s, nd.p[0]));
            L.model = nd.sub;
            L.refl_tint = nd.sub == MXM_T ? c3s(0.f) : tint;
            L.refr_tint = nd.sub == MXM_R ? c3s(0.f) : tint;
            L.eta = diel_eta(ior, !w.front);
            L.fresnel = {MXF_DIEL, c3s(0.f), c3s(0.f), c3s(0.f), L.eta, 0.f, 0.f};
            interface_energy(w, nv, r, L.eta, L.refl_tint, L.refr_tint, L.e_ms, L.renorm, filter, albedo);
            L.thin_walled = w.thin_walled;
            break;
        }
        case MXB_CONDUCTOR: {
            L.lobe = MXL_SPECULAR;
            float rx, ry, r;
            alphas_of(s[nd.p[2]], rx, ry);
            L.g = ggx_from_alphas(rx, ry, r);
            L.fresnel = {MXF_COND, sanitize(slot3(s, nd.p[0])), sanitize(slot3(s, nd.p[1])), c3s(0.f), 1.f, 0.f, 0.f};
            L.e_ms = tab_emiss(w.tables, MXT_GGX, r, 0.f, nv);
            C3 f = fresnel_eval(L.fresnel, nv);
            albedo = f * (1.f - L.e_ms) + f * f * L.e_ms;
            L.refl_tint = c3s(1.f);
            L.refr_tint = c3s(0.f);
            L.model = MXM_R;
            L.eta = 1.f;
            L.renorm = 1.f;
            break;
        }
        default: {  // MXB_SCHLICK: color0, color82, color90, exponent, roughness
            L.lobe = MXL_SPECULAR;
            float rx, ry, r;
            alphas_of(s[nd.p[4]], rx, ry);
            L.g = ggx_from_alphas(rx, ry, r);
            C3 f0 = sanitize(slot3(s, nd.p[0]));
            float avg = clampf((f0.x + f0.y + f0.z) / 3.f, 0.f, 0.99f), sq0 = sqrtf(avg);
            L.eta = diel_eta((1.f + sq0) / (1.f - sq0), !w.front);
            float tir = L.eta >= 1.f ? 0.f : sqrtf(1.f - sq(L.eta));
            L.fresnel = {MXF_SCHLICK, cmin(f0, c3s(1.f)), sanitize(slot3(s, nd.p[1])),
                         cmin(sanitize(slot3(s, nd.p[2])), c3s(1.f)), 0.f, mx_fmax(s[nd.p[3]].v[0], 0.f), tir};
            L.model = nd.sub;
            L.refl_tint = nd.sub == MXM_T ? c3s(0.f) : c3s(1.f);
            L.refr_tint = nd.sub != MXM_R ? c3s(1.f) : c3s(0.f);
            interface_energy(w, nv, r, L.eta, L.refl_tint, L.refr_tint, L.e_ms, L.renorm, filter, albedo);
            L.thin_walled = w.thin_walled;
            break;
        }
    }
    L.select = mx_fmax(luma3(w.luma, albedo), 0.02f);
    return L;
}

// `walk`, without recursion: an explicit stack of (node, weight) visits,
// with each node's continuation (the layer's base after its top, the mix
// and add's combination) handled when its children's opacities return.
struct MxFrameStack {
    uint32_t node, stage;
    C3 weight, o1;
};

MX_FN void mx_resolve(const MxClosures& cl, const MxWalk& w, MxResolved& out) {
    out.len = 0;
    out.select_total = 0.f;
    out.transmits = false;
    if (cl.root == 0xffffffffu) return;
    MxFrameStack st[32];
    int sp = 0;
    st[0] = {cl.root, 0, c3s(1.f), c3s(0.f)};
    C3 ret = c3s(0.f);  // the opacity the last finished node returned
    while (sp >= 0) {
        MxFrameStack& f = st[sp];
        const MxNode& nd = cl.nodes[f.node];
        bool push = false;
        MxFrameStack child;
        switch (nd.kind) {
            case MXN_LEAF: {
                float own = mx_fmax(w.s[nd.weight].v[0], 0.f);
                if (!(own > 0.f)) { ret = c3s(0.f); break; }
                C3 filter;
                MxLeaf L = prepare(nd, w, filter);
                C3 wt = f.weight * own;
                if (maxe(wt) > 0.f && out.len < MX_MAX_LEAVES) {
                    L.weight = wt;
                    L.select *= luma3(w.luma, wt);
                    if (L.lobe == MXL_SPECULAR && L.model != MXM_R) out.transmits = true;
                    out.leaves[out.len++] = L;
                }
                ret = (c3s(1.f) - filter) * own;
                break;
            }
            case MXN_LAYER:
                if (f.stage == 0) { f.stage = 1; child = {nd.a, 0, f.weight, c3s(0.f)}; push = true; }
                else if (f.stage == 1) {
                    f.o1 = ret;
                    f.stage = 2;
                    C3 through = c3s(1.f) - cclamp(ret, 0.f, 1.f);
                    child = {nd.b, 0, f.weight * through, c3s(0.f)};
                    push = true;
                } else ret = f.o1 + ret;
                break;
            case MXN_MIX: {
                float m = clampf(w.s[nd.slot].v[0], 0.f, 1.f);
                if (f.stage == 0) { f.stage = 1; child = {nd.a, 0, f.weight * m, c3s(0.f)}; push = true; }
                else if (f.stage == 1) { f.o1 = ret; f.stage = 2; child = {nd.b, 0, f.weight * (1.f - m), c3s(0.f)}; push = true; }
                else ret = f.o1 * m + ret * (1.f - m);
                break;
            }
            case MXN_ADD:
                if (f.stage == 0) { f.stage = 1; child = {nd.a, 0, f.weight, c3s(0.f)}; push = true; }
                else if (f.stage == 1) { f.o1 = ret; f.stage = 2; child = {nd.b, 0, f.weight, c3s(0.f)}; push = true; }
                else ret = f.o1 + ret;
                break;
            case MXN_MULTIPLY: {
                C3 k = cmin(sanitize(slot3(w.s, nd.slot)), c3s(1.f));
                if (f.stage == 0) { f.stage = 1; child = {nd.a, 0, f.weight * k, c3s(0.f)}; push = true; }
                else ret = k * ret;
                break;
            }
            default: ret = c3s(0.f); break;
        }
        if (push && sp + 1 < 32) st[++sp] = child;
        else if (push) { ret = c3s(0.f); }  // too deep: a pruned branch
        else --sp;
    }
    float total = 0.f;
    for (uint32_t i = 0; i < out.len; ++i) total += out.leaves[i].select;
    out.select_total = total;
}

MX_FN C3 lifted(C3 v) { return norm3(c3(v.x, v.y, mx_fmax(v.z, 1e-6f))); }

// `eval_lobe`: (f without the cosine, the lobe's own density).
MX_FN C3 eval_leaf(const MxLeaf& L, C3 v, C3 l, float& pdf) {
    pdf = 0.f;
    switch (L.lobe) {
        case MXL_DIFFUSE: {
            if (l.z <= 0.f) return c3s(0.f);
            C3 vv = lifted(v);
            pdf = l.z * MX_1_PI;
            return L.model == 2 ? burley(L.color, L.roughness, vv, l) : oren_nayar(L.color, L.roughness, L.model == 1, vv, l);
        }
        case MXL_SHEEN: {
            if (L.color.x == 0.f && L.color.y == 0.f && L.color.z == 0.f) return c3s(0.f);
            if (l.z <= 0.f) return c3s(0.f);
            if (L.zeltner) {
                float d = mx_sheen_density(L.sheen, v, l);
                pdf = d;
                return L.color * (L.sheen.r * d / l.z);
            }
            float f = conty_kulla(L.roughness, lifted(v), l);
            pdf = f > 0.f ? 0.5f * MX_1_PI : 0.f;
            return L.color * f;
        }
        default: {
            C3 vv = lifted(v);
            bool refracts = L.model != MXM_R;
            if (L.thin_walled && refracts) {  // `eval_thin_walled`
                if (l.z <= 0.f || L.model == MXM_T) return c3s(0.f);
                C3 h = l + vv;
                float hl = dot3(h, h);
                if (!(hl > 0.f)) return c3s(0.f);
                h = norm3(h);
                if (h.z <= 0.f) return c3s(0.f);
                C3 value = L.refl_tint * L.renorm * diel_refl(L.g, L.fresnel, vv, l);
                pdf = vndf_pdf(vv, h, L.g.ax, L.g.ay);
                if (L.model == MXM_RT) {
                    C3 fr = fresnel_eval(L.fresnel, clampf(dot3(vv, h), 1e-6f, 1.f));
                    pdf *= clampf((fr.x + fr.y + fr.z) / 3.f, 0.f, 1.f);
                }
                return value;
            }
            if (l.z > 0.f) {
                C3 h = norm3(vv + l);
                float d_refl = ggx_d_refl_d(L.g, vv) * ggx_d(L.g, h);
                if (!refracts) {
                    pdf = d_refl / (4.f * vv.z);
                    return L.refl_tint * turquin_refl(L.g, L.fresnel, L.e_ms, vv, l);
                }
                float cmo = dot3(h, vv);
                if (cmo <= 0.f) return c3s(0.f);
                float p = refl_prob(fresnel_eval(L.fresnel, cmo));
                if (p <= 0.f) return c3s(0.f);
                pdf = d_refl / (4.f * vv.z) * p;
                return L.refl_tint * L.renorm * diel_refl(L.g, L.fresnel, vv, l);
            }
            if (refracts && l.z < 0.f) {
                float eta = L.eta;
                C3 ht = norm3(eta * l + vv) * (eta > 1.f ? -1.f : 1.f);
                float cho = dot3(ht, vv), chi = dot3(ht, l);
                if (cho <= 0.f || chi >= 0.f || ht.z <= 0.f) return c3s(0.f);
                float pt = 1.f - refl_prob(fresnel_eval(L.fresnel, cho));
                if (pt <= 0.f) return c3s(0.f);
                float j = (-chi * cho * eta * eta) / (vv.z * sq(chi * eta + cho));
                pdf = ggx_d_refl_d(L.g, vv) * ggx_d(L.g, ht) * j * pt;
                return L.refr_tint * L.renorm * diel_refr(L.g, L.fresnel, eta, vv, l);
            }
            return c3s(0.f);
        }
    }
}

MX_FN float leaf_p(const MxResolved& r, uint32_t i) {
    return r.select_total > 0.f ? r.leaves[i].select / r.select_total : 1.f / r.len;
}

// `eval_pdf`: Σ wᵢ·fᵢ·|cos| and the mixture density toward world `wi`.
MX_FN C3 mx_eval(const MxResolved& r, C3 wi, float& pdf) {
    C3 value = c3s(0.f);
    pdf = 0.f;
    for (uint32_t i = 0; i < r.len; ++i) {
        const MxLeaf& L = r.leaves[i];
        C3 l = to_loc(L.frame, wi);
        float p;
        C3 f = eval_leaf(L, L.v, l, p);
        value = value + L.weight * f * fabsf(l.z);
        pdf += leaf_p(r, i) * p;
    }
    return value;
}

// One sampled direction from the tree: `sample_lobe` on the picked leaf,
// then (for a continuous one) the full mixture's value and density toward
// it; a thin wall's straight-through delta carries its own value.
struct MxSample { C3 dir; C3 value; float pdf; bool delta, ok; float spread; };
MX_FN MxSample mx_sample(const MxResolved& r, const float s[4]) {
    MxSample o = {c3s(0.f), c3s(0.f), 0.f, false, false, 1.f};
    if (r.len == 0) return o;
    float u = s[0] * mx_fmax(r.select_total, 0.f);
    uint32_t pick = r.len - 1;
    if (r.select_total > 0.f) {
        for (uint32_t i = 0; i < r.len; ++i) {
            if (u < r.leaves[i].select) { pick = i; break; }
            u -= r.leaves[i].select;
        }
    } else {
        uint32_t k = (uint32_t)(s[0] * r.len);
        pick = k < r.len - 1 ? k : r.len - 1;
    }
    const MxLeaf& L = r.leaves[pick];
    C3 v = L.v, d;
    float uv0 = s[1], uv1 = s[2], uc = s[3];
    switch (L.lobe) {
        case MXL_DIFFUSE: {
            float z = sqrtf(1.f - uv1), phi = 2.f * MX_PI * uv0;
            d = c3(cosf(phi) * sqrtf(uv1), sinf(phi) * sqrtf(uv1), z);
            break;
        }
        case MXL_SHEEN:
            if (L.color.x == 0.f && L.color.y == 0.f && L.color.z == 0.f) return o;
            if (!L.zeltner) {
                float z = uv0, rr = sqrtf(mx_fmax(1.f - z * z, 0.f)), phi = 2.f * MX_PI * uv1;
                d = c3(rr * cosf(phi), rr * sinf(phi), z);
            } else if (!mx_sheen_sample(L.sheen, v, uv0, uv1, d)) return o;
            break;
        default: {
            o.spread = mx_fmin(L.g.ax + L.g.ay, 1.f);
            C3 vv = lifted(v);
            bool transmits = L.model != MXM_R;
            if (!(L.thin_walled && transmits)) {
                C3 m = ggx_sample_refl(L.g, vv, uv0, uv1);
                float cmo = dot3(vv, m);
                if (cmo <= 0.f) return o;
                bool reflect = !transmits || uc < refl_prob(fresnel_eval(L.fresnel, cmo));
                d = reflect ? bsdl_reflect(vv, m) : bsdl_refract(vv, m, L.eta);
                if (reflect ? !(d.z > 0.f) : !(d.z < 0.f)) return o;
                break;
            }
            C3 h = vndf_sample(vv, L.g.ax, L.g.ay, uv0, uv1);
            float vh = dot3(vv, h);
            if (vh <= 1e-6f) return o;
            bool reflect;
            if (L.model == MXM_R) reflect = true;
            else if (L.model == MXM_T) reflect = false;
            else {
                C3 fr = fresnel_eval(L.fresnel, vh);
                reflect = uc < clampf((fr.x + fr.y + fr.z) / 3.f, 0.f, 1.f);
            }
            if (reflect) {
                d = h * (2.f * vh) - vv;
                if (!(d.z > 0.f)) return o;
                break;
            }
            // Straight through a thin wall: a delta.
            C3 fr = fresnel_eval(L.fresnel, vh);
            C3 val = L.model == MXM_RT ? L.refr_tint : L.refr_tint * (1.f - clampf((fr.x + fr.y + fr.z) / 3.f, 0.f, 1.f));
            float p = mx_fmax(leaf_p(r, pick), 1e-4f);
            o.dir = to_wld(L.frame, -vv);
            o.value = L.weight * val * (1.f / p);
            o.pdf = 1.f;
            o.delta = true;
            o.ok = true;
            o.spread = 0.f;
            return o;
        }
    }
    o.dir = norm3(to_wld(L.frame, d));
    o.value = mx_eval(r, o.dir, o.pdf);
    o.pdf = mx_fmax(o.pdf, 1e-4f);
    o.ok = true;
    return o;
}

// `MtlxMaterial::emission` at `cos_theta_o` (EDF terms, MaterialX falloff).
MX_FN C3 mx_emission(const MxClosures& cl, const MxVal* s, float cos_o) {
    C3 sum = c3s(0.f);
    float x = clampf(1.f - cos_o, 0.f, 1.f);
    for (uint32_t i = 0; i < cl.n_emission; ++i) {
        const MxEmission& e = cl.emission[i];
        C3 r = sanitize(slot3(s, e.weight)) * sanitize(slot3(s, e.color));
        if (e.f0 != 0xffffffffu) {
            C3 a = sanitize(slot3(s, e.f0)), b = sanitize(slot3(s, e.f90));
            float k = mx_fmax(s[e.exponent].v[0], 0.f);
            r = r * c3lerp(a, b, powf(x, k));
        }
        sum = sum + r;
    }
    return sum;
}
