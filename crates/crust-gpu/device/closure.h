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
enum MxBsdfKind : uint32_t { MXB_DIFFUSE, MXB_DIELECTRIC, MXB_CONDUCTOR, MXB_SCHLICK, MXB_SHEEN, MXB_TRANSLUCENT, MXB_SUBSURFACE, MXB_HAIR };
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
    uint32_t q[4];  // a hair leaf's last four slots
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

// A leaf's Fresnel (`mx::Fresnel`), its Airy thin film when `film_d > 0`.
enum MxFresnelKind : uint32_t { MXF_DIEL, MXF_COND, MXF_SCHLICK };
struct MxFresnel { uint32_t kind; C3 a, b, c; float ior, exponent, tir, film_d, film_ior; };

// ---- Airy thin film (mx.rs `Fresnel::airy`, MaterialX's GLSL) -----------
MX_FN C3 c3pow(C3 v, float e) { return c3(powf(v.x, e), powf(v.y, e), powf(v.z, e)); }
MX_FN void fresnel_diel_pol(float cosv, float ior, float& rp, float& rs) {
    float c2 = sq(clampf(cosv, 0.f, 1.f)), s2 = 1.f - c2;
    float t0 = mx_fmax(ior * ior - s2, 0.f), t1 = t0 + c2, t2 = 2.f * sqrtf(t0) * cosv;
    rs = (t1 - t2) / (t1 + t2);
    float t3 = c2 * t0 + s2 * s2, t4 = t2 * s2;
    rp = rs * (t3 - t4) / (t3 + t4);
}
MX_FN void fresnel_cond_pol(float cosv, C3 n, C3 k, C3& rp, C3& rs) {
    float c2 = sq(clampf(cosv, 0.f, 1.f)), s2 = 1.f - c2;
    C3 n2 = n * n, k2 = k * k, t0 = n2 - k2 - c3s(s2);
    C3 ab = c3pow(t0 * t0 + 4.f * n2 * k2, 0.5f);
    C3 t1 = ab + c3s(c2), a = c3pow(cmax(0.5f * (ab + t0), c3s(0.f)), 0.5f);
    C3 t2 = 2.f * a * cosv;
    rs = (t1 - t2) / (t1 + t2);
    C3 t3 = c2 * ab + c3s(s2 * s2), t4 = t2 * s2;
    rp = rs * (t3 - t4) / (t3 + t4);
}
MX_FN void cond_phase_pol(float cosv, float eta1, C3 eta2, C3 kappa2, C3& phi_p, C3& phi_s) {
    C3 k2 = kappa2 / eta2, s2 = c3s(1.f - cosv * cosv);
    C3 a = eta2 * eta2 * (c3s(1.f) - k2 * k2) - eta1 * eta1 * s2;
    C3 q = (2.f * eta2 * eta2 * k2);
    C3 b = c3pow(a * a + q * q, 0.5f);
    C3 u = c3pow(cmax((a + b) * 0.5f, c3s(0.f)), 0.5f), v = c3pow(cmax((b - a) * 0.5f, c3s(0.f)), 0.5f);
    C3 ys = 2.f * eta1 * v * cosv, xs = u * u + v * v - c3s(sq(eta1 * cosv));
    phi_s = c3(atan2f(ys.x, xs.x), atan2f(ys.y, xs.y), atan2f(ys.z, xs.z));
    C3 yp = 2.f * eta1 * eta2 * eta2 * cosv * (2.f * k2 * u - (c3s(1.f) - k2 * k2) * v);
    C3 t = eta2 * eta2 * (c3s(1.f) + k2 * k2) * cosv;
    C3 xp = t * t - eta1 * eta1 * (u * u + v * v);
    phi_p = c3(atan2f(yp.x, xp.x), atan2f(yp.y, xp.y), atan2f(yp.z, xp.z));
}
MX_FN C3 eval_sensitivity(float opd, C3 shift) {
    float phase = 2.f * MX_PI * opd;
    C3 val = c3(5.4856e-13f, 4.4201e-13f, 5.2481e-13f), pos = c3(1.6810e+06f, 1.7953e+06f, 2.2084e+06f);
    C3 var = c3(4.3278e+09f, 9.3046e+09f, 6.6121e+09f);
    C3 arg = pos * phase + shift, ex = -var * phase * phase;
    C3 xyz = val * c3pow(2.f * MX_PI * var, 0.5f) * c3(cosf(arg.x), cosf(arg.y), cosf(arg.z)) *
             c3(expf(ex.x), expf(ex.y), expf(ex.z));
    xyz.x += 9.7470e-14f * sqrtf(2.f * MX_PI * 4.5282e+09f) * cosf(2.2399e+06f * phase + shift.x) *
             expf(-4.5282e+09f * phase * phase);
    return xyz * (1.f / 1.0685e-7f);
}
MX_FN C3 f0_to_ior3(C3 f0) {
    C3 s = c3pow(cclamp(f0, 0.01f, 0.99f), 0.5f);
    return (c3s(1.f) + s) / (c3s(1.f) - s);
}
MX_FN C3 fresnel_airy(const MxFresnel& f, float cosv) {
    const float eta1 = 1.f, PI_ = MX_PI;
    float eta2 = mx_fmax(f.film_ior, eta1);
    C3 eta3, kappa3;
    bool schlick = f.kind == MXF_SCHLICK;
    if (f.kind == MXF_DIEL) { eta3 = c3s(f.ior); kappa3 = c3s(0.f); }
    else if (f.kind == MXF_COND) { eta3 = f.a; kappa3 = f.b; }
    else { eta3 = f0_to_ior3(f.a); kappa3 = c3s(0.f); }
    float cos_t2 = 1.f - (1.f - sq(cosv)) * sq(eta1 / eta2), cos_t = sqrtf(mx_fmax(cos_t2, 0.f));
    float r12p, r12s;
    fresnel_diel_pol(cosv, eta2 / eta1, r12p, r12s);
    if (cos_t <= 0.f) { r12p = 1.f; r12s = 1.f; }
    float t121p = 1.f - r12p, t121s = 1.f - r12s;
    C3 r23p, r23s;
    if (schlick) { C3 fs = hoffman_schlick(cos_t, f.a, f.b, f.c, f.exponent); r23p = r23s = 0.5f * fs; }
    else fresnel_cond_pol(cos_t, eta3 / c3s(eta2), kappa3 / c3s(eta2), r23p, r23s);
    float cos_b = cosf(atanf(eta2 / eta1));
    float phi21p = cosv < cos_b ? 0.f : PI_, phi21s = PI_;
    C3 phi23p, phi23s;
    if (schlick) {
        C3 p = c3(eta3.x < eta2 ? PI_ : 0.f, eta3.y < eta2 ? PI_ : 0.f, eta3.z < eta2 ? PI_ : 0.f);
        phi23p = phi23s = p;
    } else cond_phase_pol(cos_t, eta2, eta3, kappa3, phi23p, phi23s);
    C3 r123p = c3pow(cmax(r12p * r23p, c3s(0.f)), 0.5f), r123s = c3pow(cmax(r12s * r23s, c3s(0.f)), 0.5f);
    float opd = 2.f * eta2 * cos_t * f.film_d * 1.0e-9f;
    C3 i = c3s(0.f);
    C3 rs = (sq(t121p) * r23p) / (c3s(1.f) - r12p * r23p);
    i = i + (c3s(r12p) + rs);
    C3 cm = rs - c3s(t121p);
    for (int m = 1; m <= 2; ++m) {
        cm = cm * r123p;
        i = i + cm * (2.f * eval_sensitivity(m * opd, (float)m * (phi23p + c3s(phi21p))));
    }
    C3 rp = (sq(t121s) * r23s) / (c3s(1.f) - r12s * r23s);
    i = i + (c3s(r12s) + rp);
    cm = rp - c3s(t121s);
    for (int m = 1; m <= 2; ++m) {
        cm = cm * r123s;
        i = i + cm * (2.f * eval_sensitivity(m * opd, (float)m * (phi23s + c3s(phi21s))));
    }
    i = i * 0.5f;
    C3 rgb = c3(2.3706743f, -0.5138850f, 0.0052982f) * i.x + c3(-0.9000405f, 1.4253036f, -0.0146949f) * i.y +
             c3(-0.4706338f, 0.0885814f, 1.0093968f) * i.z;
    return cclamp(rgb, 0.f, 1.f);
}

MX_FN C3 fresnel_eval(const MxFresnel& f, float cosv) {
    if (f.film_d > 0.f) return fresnel_airy(f, cosv);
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

// ---- Chiang hair (closure/hair.rs, pbrt-v3's HairBSDF) -----------------------
struct MxHair {
    float sin_o[4], cos_o[4];
    C3 ap[4];
    float ap_pdf[4], v[3], s[3], gamma_o, gamma_t, phi_o;
};
MX_FN float hsafe_sqrt(float x) { return sqrtf(mx_fmax(x, 0.f)); }
MX_FN float hair_fresnel(float ci, float eta) {
    ci = clampf(ci, 0.f, 1.f);
    float st2 = (1.f - ci * ci) / (eta * eta);
    if (st2 >= 1.f) return 1.f;
    float ct = hsafe_sqrt(1.f - st2);
    float rs = (ci - eta * ct) / (ci + eta * ct), rp = (eta * ci - ct) / (eta * ci + ct);
    return 0.5f * (rs * rs + rp * rp);
}
MX_FN C3 hair_sanitize(C3 c) {
    auto f = [](float x) { return (x >= 0.f && isfinite(x)) ? x : 0.f; };
    return c3(f(c.x), f(c.y), f(c.z));
}
// `Hair::new`: `tint[3]`, `rough[3]` (variance, scale), toward local `wo`.
MX_FN MxHair hair_new(const C3 tint[3], float ior, const float rough[3][2], float cuticle, C3 absorption, C3 wo, C3 luma) {
    MxHair h;
    ior = isfinite(ior) ? mx_fmax(ior, 1.f + 1e-4f) : 1.55f;
    for (int i = 0; i < 3; ++i) {
        auto cl = [](float x) { return isfinite(x) ? clampf(x, 0.001f, 1.f) : 0.001f; };
        h.v[i] = cl(rough[i][0]);
        h.s[i] = cl(rough[i][1]) * 0.62665707f;
    }
    float sto = clampf(wo.x, -1.f, 1.f), cto = hsafe_sqrt(1.f - sto * sto);
    h.phi_o = atan2f(wo.z, wo.y);
    float across = sqrtf(wo.y * wo.y + wo.z * wo.z), sgo = 0.f, cgo = 1.f;
    if (across > 1e-7f) { sgo = clampf(-wo.y / across, -1.f, 1.f); cgo = wo.z / across; }
    h.gamma_o = asinf(sgo);
    float stt = sto / ior, ctt = hsafe_sqrt(1.f - stt * stt);
    float etap = hsafe_sqrt(ior * ior - sto * sto) / mx_fmax(cto, 1e-6f);
    float sgt = clampf(sgo / etap, -1.f, 1.f), cgt = hsafe_sqrt(1.f - sgt * sgt);
    h.gamma_t = asinf(sgt);
    C3 a = hair_sanitize(absorption) * (2.f * cgt / mx_fmax(ctt, 1e-6f));
    C3 t = c3(expf(-a.x), expf(-a.y), expf(-a.z));
    float f = hair_fresnel(cto * fabsf(cgo), ior);
    h.ap[0] = c3s(f);
    h.ap[1] = (1.f - f) * (1.f - f) * t;
    h.ap[2] = h.ap[1] * t * f;
    C3 den = cmax(c3s(1.f) - t * f, c3s(1e-6f));
    h.ap[3] = h.ap[2] * t * f / den;
    float lum[4], total = 0.f;
    for (int i = 0; i < 4; ++i) {
        h.ap[i] = h.ap[i] * hair_sanitize(tint[i < 2 ? i : 2]);
        lum[i] = mx_fmax(luma3(luma, h.ap[i]), 0.f);
        total += lum[i];
    }
    for (int i = 0; i < 4; ++i) h.ap_pdf[i] = total > 0.f ? lum[i] / total : 0.f;
    float alpha = -(clampf(cuticle, 0.f, 1.f) * MX_PI - MX_PI / 2.f);
    float shift[3] = {2.f * alpha, -alpha, -4.f * alpha};
    for (int k = 0; k < 4; ++k) { h.sin_o[k] = sto; h.cos_o[k] = cto; }
    for (int k = 0; k < 3; ++k) {
        float sa = sinf(shift[k]), ca = cosf(shift[k]);
        h.sin_o[k] = sto * ca - cto * sa;
        h.cos_o[k] = fabsf(cto * ca + sto * sa);
    }
    return h;
}
MX_FN double hair_i0(double x) {
    double val = 0.0, x2i = 1.0, ifact = 1.0, i4 = 1.0;
    for (int i = 0; i < 10; ++i) {
        if (i > 1) ifact *= (double)i;
        val += x2i / (i4 * ifact * ifact);
        x2i *= x * x;
        i4 *= 4.0;
    }
    return val;
}
MX_FN double hair_log_i0(double x) {
    if (x > 12.0) return x + 0.5 * (-log(2.0 * 3.141592653589793) + log(1.0 / x) + 1.0 / (8.0 * x));
    return log(hair_i0(x));
}
MX_FN float hair_mp(float ci, float co, float si, float so, float v) {
    double a = (double)ci * co / v, b = (double)si * so / v, vv = v, m;
    if (vv <= 0.1) m = exp(hair_log_i0(a) - b - 1.0 / vv + 0.6931471805599453 + log(1.0 / (2.0 * vv)));
    else m = (exp(-b) * hair_i0(a)) / (sinh(1.0 / vv) * 2.0 * vv);
    return (float)m;
}
MX_FN float hair_phi(int p, float go, float gt) { return 2.f * p * gt - 2.f * go + p * MX_PI; }
MX_FN float hair_logistic(float x, float s) { float e = expf(-fabsf(x) / s); return e / (s * (1.f + e) * (1.f + e)); }
MX_FN float hair_logistic_cdf(float x, float s) { return 1.f / (1.f + expf(-x / s)); }
MX_FN float hair_trimmed(float x, float s) {
    return hair_logistic(x, s) / (hair_logistic_cdf(MX_PI, s) - hair_logistic_cdf(-MX_PI, s));
}
MX_FN float hair_np(float phi, int p, float s, float go, float gt) {
    float d = phi - hair_phi(p, go, gt);
    if (!isfinite(d)) return 0.f;
    // `(d + π).rem_euclid(2π) − π`.
    float x = fmodf(d + MX_PI, 2.f * MX_PI);
    if (x < 0.f) x += 2.f * MX_PI;
    return hair_trimmed(x - MX_PI, s);
}
// `Hair::eval`: (f / |wi.z|, pdf).
MX_FN C3 hair_eval(const MxHair& h, C3 wi, float& pdf) {
    pdf = 0.f;
    float cn = fabsf(wi.z);
    if (cn < 1e-7f) return c3s(0.f);
    float si = clampf(wi.x, -1.f, 1.f), ci = hsafe_sqrt(1.f - si * si), phi = atan2f(wi.z, wi.y) - h.phi_o;
    C3 sum = c3s(0.f);
    for (int p = 0; p < 3; ++p) {
        float mp = hair_mp(ci, h.cos_o[p], si, h.sin_o[p], h.v[p]);
        float np = hair_np(phi, p, h.s[p], h.gamma_o, h.gamma_t);
        sum = sum + h.ap[p] * (mp * np);
        pdf += h.ap_pdf[p] * mp * np;
    }
    float mp = hair_mp(ci, h.cos_o[3], si, h.sin_o[3], h.v[2]), np = 1.f / (2.f * MX_PI);
    sum = sum + h.ap[3] * (mp * np);
    pdf += h.ap_pdf[3] * mp * np;
    return sum * (1.f / cn);
}
MX_FN void hair_demux(float f, float& a, float& b) {
    double fv = (double)clampf(f, 0.f, 1.f) * 4294967296.0;
    unsigned long long v = (unsigned long long)(fv < 4294967295.0 ? fv : 4294967295.0);
    auto compact = [](unsigned long long x) {
        uint32_t y = (uint32_t)x & 0x55555555u;
        y = (y ^ (y >> 1)) & 0x33333333u;
        y = (y ^ (y >> 2)) & 0x0f0f0f0fu;
        y = (y ^ (y >> 4)) & 0x00ff00ffu;
        y = (y ^ (y >> 8)) & 0x0000ffffu;
        return (float)y / 65536.f;
    };
    a = compact(v);
    b = compact(v >> 1);
}
MX_FN bool hair_sample(const MxHair& h, float u0, float u1, float u, C3& wi) {
    if (h.ap_pdf[0] == 0.f && h.ap_pdf[1] == 0.f && h.ap_pdf[2] == 0.f && h.ap_pdf[3] == 0.f) return false;
    float pick, uphi;
    hair_demux(u, pick, uphi);
    int p = 3;
    for (int i = 0; i < 4; ++i) {
        if (pick < h.ap_pdf[i]) { p = i; break; }
        pick -= h.ap_pdf[i];
    }
    double v = h.v[p < 2 ? p : 2], uu = mx_fmax(u0, 1e-5f);
    double ct = 1.0 + v * log(uu + (1.0 - uu) * exp(-2.0 / v));
    double st = sqrt(fmax(1.0 - ct * ct, 0.0)), cphi = cos(2.0 * 3.141592653589793 * (double)u1);
    double so = h.sin_o[p], co = h.cos_o[p];
    double sid = -ct * so + st * cphi * co;
    float si = (float)(sid < -1.0 ? -1.0 : (sid > 1.0 ? 1.0 : sid)), ci = hsafe_sqrt(1.f - si * si);
    float dphi;
    if (p < 3) {
        float s = h.s[p], k = hair_logistic_cdf(MX_PI, s) - hair_logistic_cdf(-MX_PI, s);
        float x = -s * logf(1.f / (uphi * k + hair_logistic_cdf(-MX_PI, s)) - 1.f);
        x = isfinite(x) ? clampf(x, -MX_PI, MX_PI) : 0.f;
        dphi = hair_phi(p, h.gamma_o, h.gamma_t) + x;
    } else dphi = 2.f * MX_PI * uphi;
    float phi = h.phi_o + dphi;
    wi = c3(si, ci * cosf(phi), ci * sinf(phi));
    return true;
}

// ---- Prepared leaves (closure/mod.rs `Prepared`, `Lobe`) ---------------------
enum MxLobe : uint32_t { MXL_DIFFUSE, MXL_SPECULAR, MXL_SHEEN, MXL_TRANSLUCENT, MXL_SUBSURFACE, MXL_HAIR };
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
    MxHair hair;              // chiang_hair_bsdf
    C3 radius;                // subsurface
    float anisotropy, sss_ior, sss_alpha;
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

// The entry interface a subsurface leaf under node `id` is reached through
// (`interface_of`): the live dielectric a layer's top leads to, IOR ≥ 1 and
// its average alpha. False where there is none.
MX_FN bool mx_interface_of(const MxNode* nodes, uint32_t id, const MxVal* s, float& ior, float& alpha) {
    uint32_t stack[16];
    int sp = 0;
    stack[sp++] = id;
    while (sp > 0) {
        const MxNode& nd = nodes[stack[--sp]];
        switch (nd.kind) {
            case MXN_LEAF:
                if (nd.bsdf == MXB_DIELECTRIC && s[nd.weight].v[0] > 0.f) {
                    float i = s[nd.p[1]].v[0];
                    ior = isfinite(i) ? mx_fmax(i, 1.f) : 1.5f;
                    MxVal r = s[nd.p[2]];
                    auto f = [](float a) { return isfinite(a) ? clampf(a, 1e-4f, 1.f) : 1.f; };
                    float ax = f(r.v[0]), ay = f(r.arity >= 2 ? r.v[1] : r.v[0]);
                    alpha = sqrtf(ax * ay);
                    return true;
                }
                break;
            case MXN_MULTIPLY:
                if (maxe(sanitize(slot3(s, nd.slot))) > 0.f && sp < 16) stack[sp++] = nd.a;
                break;
            case MXN_MIX: {
                float m = clampf(s[nd.slot].v[0], 0.f, 1.f);
                bool fg = m > 0.f, bg = m < 1.f;
                // Pushed second-first, so the first is tried first.
                uint32_t first = m >= 0.5f ? nd.a : nd.b, second = m >= 0.5f ? nd.b : nd.a;
                bool has_first = m >= 0.5f ? fg : bg, has_second = m >= 0.5f ? bg : fg;
                if (has_second && sp < 16) stack[sp++] = second;
                if (has_first && sp < 16) stack[sp++] = first;
                break;
            }
            case MXN_LAYER:
                if (sp < 16) stack[sp++] = nd.a;
                break;
            case MXN_ADD:
                if (sp < 16) stack[sp++] = nd.b;
                if (sp < 16) stack[sp++] = nd.a;
                break;
            default: break;
        }
    }
    return false;
}

// `prepare`: one leaf at this vertex, its layering filter out; `iface_ior`
// and `iface_alpha` the interface a subsurface leaf is entered through.
MX_FN MxLeaf prepare(const MxNode& nd, const MxWalk& w, C3& filter, float iface_ior, float iface_alpha) {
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
    // `LeafInputs::film`: a thin film when it has any thickness.
    float film_d = 0.f, film_ior = 1.5f;
    if (nd.film_thickness != 0xffffffffu) {
        film_d = mx_fmax(s[nd.film_thickness].v[0], 0.f);
        film_ior = mx_fmax(s[nd.film_ior].v[0], 1.f);
        if (!(film_d > 0.f)) film_d = 0.f;
    }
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
        case MXB_SUBSURFACE: {
            // `prepare_subsurface`: color, radius, anisotropy.
            C3 color = cmin(sanitize(slot3(s, nd.p[0])), c3s(1.f));
            MxVal rv = s[nd.p[1]];
            C3 radius = sanitize(rv.arity >= 3 ? c3(rv.v[0], rv.v[1], rv.v[2]) : c3s(rv.v[0]));
            if (maxe(radius) > 0.f) {
                L.lobe = MXL_SUBSURFACE;
                L.color = color;
                L.radius = radius;
                float a = s[nd.p[2]].v[0];
                L.anisotropy = isfinite(a) ? clampf(a, -0.99f, 0.99f) : 0.f;
                L.sss_ior = iface_ior;
                L.sss_alpha = iface_alpha;
            } else {
                // A zero mean free path: a diffuse in the subsurface colour.
                L.lobe = MXL_DIFFUSE;
                L.model = 0;
                L.color = color;
                L.roughness = 0.f;
            }
            albedo = color;
            break;
        }
        case MXB_HAIR: {
            // `prepare_hair`: tint_r, tint_tt, tint_trt, ior, roughness_r |
            // roughness_tt, roughness_trt, cuticle_angle, absorption.
            C3 tint[3] = {sanitize(slot3(s, nd.p[0])), sanitize(slot3(s, nd.p[1])), sanitize(slot3(s, nd.p[2]))};
            float rough[3][2];
            uint32_t rs[3] = {nd.p[4], nd.q[0], nd.q[1]};
            for (int k = 0; k < 3; ++k) {
                MxVal r = s[rs[k]];
                rough[k][0] = r.v[0];
                rough[k][1] = r.arity >= 2 ? r.v[1] : r.v[0];
            }
            // `normalize_or_zero` of the leaf-local view.
            float vr = 1.f / len3(L.v);
            C3 vo = (isfinite(vr) && vr > 0.f) ? L.v * vr : c3s(0.f);
            L.lobe = MXL_HAIR;
            L.hair = hair_new(tint, s[nd.p[3]].v[0], rough, s[nd.q[2]].v[0], sanitize(slot3(s, nd.q[3])), vo, w.luma);
            albedo = L.hair.ap[0] + L.hair.ap[1] + L.hair.ap[2] + L.hair.ap[3];
            break;
        }
        case MXB_TRANSLUCENT: {
            // `prepare_translucent`: opaque, selected by its colour.
            L.lobe = MXL_TRANSLUCENT;
            L.color = sanitize(slot3(s, nd.p[0]));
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
            L.fresnel = {MXF_DIEL, c3s(0.f), c3s(0.f), c3s(0.f), L.eta, 0.f, 0.f, film_d, film_ior};
            interface_energy(w, nv, r, L.eta, L.refl_tint, L.refr_tint, L.e_ms, L.renorm, filter, albedo);
            L.thin_walled = w.thin_walled;
            break;
        }
        case MXB_CONDUCTOR: {
            L.lobe = MXL_SPECULAR;
            float rx, ry, r;
            alphas_of(s[nd.p[2]], rx, ry);
            L.g = ggx_from_alphas(rx, ry, r);
            L.fresnel = {MXF_COND, sanitize(slot3(s, nd.p[0])), sanitize(slot3(s, nd.p[1])), c3s(0.f), 1.f, 0.f, 0.f,
                         film_d, film_ior};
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
                         cmin(sanitize(slot3(s, nd.p[2])), c3s(1.f)), 0.f, mx_fmax(s[nd.p[3]].v[0], 0.f), tir,
                         film_d, film_ior};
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
    float ior, alpha;  // the interface this subtree is entered through
};

MX_FN void mx_resolve(const MxClosures& cl, const MxWalk& w, MxResolved& out) {
    out.len = 0;
    out.select_total = 0.f;
    out.transmits = false;
    if (cl.root == 0xffffffffu) return;
    MxFrameStack st[32];
    int sp = 0;
    // `DEFAULT_INTERFACE`: Typhoon's closure defaults.
    st[0] = {cl.root, 0, c3s(1.f), c3s(0.f), 1.5f, 0.25f};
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
                MxLeaf L = prepare(nd, w, filter, f.ior, f.alpha);
                C3 wt = f.weight * own;
                if (maxe(wt) > 0.f && out.len < MX_MAX_LEAVES) {
                    L.weight = wt;
                    L.select *= luma3(w.luma, wt);
                    if (L.lobe == MXL_SPECULAR && L.model != MXM_R) out.transmits = true;
                    if (L.lobe == MXL_TRANSLUCENT) out.transmits = true;
                    out.leaves[out.len++] = L;
                }
                ret = (c3s(1.f) - filter) * own;
                break;
            }
            case MXN_LAYER:
                if (f.stage == 0) { f.stage = 1; child = {nd.a, 0, f.weight, c3s(0.f), f.ior, f.alpha}; push = true; }
                else if (f.stage == 1) {
                    f.o1 = ret;
                    f.stage = 2;
                    C3 through = c3s(1.f) - cclamp(ret, 0.f, 1.f);
                    // A dielectric over the base is what a walk below it enters through.
                    float ui = f.ior, ua = f.alpha;
                    mx_interface_of(cl.nodes, nd.a, w.s, ui, ua);
                    child = {nd.b, 0, f.weight * through, c3s(0.f), ui, ua};
                    push = true;
                } else ret = f.o1 + ret;
                break;
            case MXN_MIX: {
                float m = clampf(w.s[nd.slot].v[0], 0.f, 1.f);
                if (f.stage == 0) { f.stage = 1; child = {nd.a, 0, f.weight * m, c3s(0.f), f.ior, f.alpha}; push = true; }
                else if (f.stage == 1) { f.o1 = ret; f.stage = 2; child = {nd.b, 0, f.weight * (1.f - m), c3s(0.f), f.ior, f.alpha}; push = true; }
                else ret = f.o1 * m + ret * (1.f - m);
                break;
            }
            case MXN_ADD:
                if (f.stage == 0) { f.stage = 1; child = {nd.a, 0, f.weight, c3s(0.f), f.ior, f.alpha}; push = true; }
                else if (f.stage == 1) { f.o1 = ret; f.stage = 2; child = {nd.b, 0, f.weight, c3s(0.f), f.ior, f.alpha}; push = true; }
                else ret = f.o1 + ret;
                break;
            case MXN_MULTIPLY: {
                C3 k = cmin(sanitize(slot3(w.s, nd.slot)), c3s(1.f));
                if (f.stage == 0) { f.stage = 1; child = {nd.a, 0, f.weight * k, c3s(0.f), f.ior, f.alpha}; push = true; }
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
        case MXL_SUBSURFACE: return c3s(0.f);
        case MXL_HAIR: return hair_eval(L.hair, l, pdf);
        case MXL_TRANSLUCENT:
            if (l.z >= 0.f) return c3s(0.f);
            pdf = -l.z * MX_1_PI;
            return L.color * MX_1_PI;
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
struct MxSample { C3 dir; C3 value; float pdf; bool delta, ok; float spread; int sss; };
MX_FN MxSample mx_sample(const MxResolved& r, const float s[4]) {
    MxSample o = {c3s(0.f), c3s(0.f), 0.f, false, false, 1.f, -1};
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
        case MXL_TRANSLUCENT: {
            float z = sqrtf(1.f - uv1), phi = 2.f * MX_PI * uv0;
            d = c3(cosf(phi) * sqrtf(uv1), sinf(phi) * sqrtf(uv1), -z);
            break;
        }
        case MXL_HAIR:
            if (!hair_sample(L.hair, uv0, uv1, uc, d)) return o;
            o.spread = mx_fmin(sqrtf(L.hair.v[0]), 1.f);
            break;
        case MXL_SUBSURFACE: {
            // `subsurface_entry`: refraction through the interface, about a
            // VNDF micro-normal when rough. Only a direction; the weight is
            // the leaf's over its selection probability.
            if (v.z <= 0.f) return o;
            float eta = 1.f / mx_fmax(L.sss_ior, 1.f);
            C3 h = L.sss_alpha < 1e-3f ? c3(0.f, 0.f, 1.f) : vndf_sample(norm3(v), L.sss_alpha, L.sss_alpha, uv0, uv1);
            float ci = dot3(v, h), s2 = eta * eta * (1.f - ci * ci);
            C3 l = s2 >= 1.f ? -v : (v * -eta + h * (eta * ci - sqrtf(1.f - s2)));
            if (!(l.z < 0.f)) return o;
            float p = mx_fmax(leaf_p(r, pick), 1e-4f);
            o.dir = norm3(to_wld(L.frame, norm3(l)));
            o.value = L.weight * (1.f / p);
            o.pdf = 1.f;
            o.delta = true;
            o.ok = true;
            o.sss = (int)pick;
            return o;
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

// `volume_medium`: an absorbing interior's extinction, zero when none (or
// when it scatters, which the host refuses).
MX_FN C3 mx_volume_sigma_t(uint32_t absorption, const MxVal* s) {
    if (absorption == 0xffffffffu) return c3s(0.f);
    C3 a = sanitize(slot3(s, absorption));
    return maxe(a) > 1e-6f ? a : c3s(0.f);
}

