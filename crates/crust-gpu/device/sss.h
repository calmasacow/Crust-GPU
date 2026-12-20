// crust-core's random-walk subsurface scattering (subsurface.rs, itself
// Typhoon's port of Cycles' `subsurface_random_walk.h`), on the device. The
// kernel supplies `sss_trace_owner`: the closest hit on the walk's own
// geometry, stepping past every other.
#pragma once
#include "closure.h"
#include "qmc.h"

#define SSS_MAX_BOUNCES 256u
#define SSS_SIMILARITY 9u
#define SSS_REDUCED_GUIDED 0.75f
#define SSS_MIN_ALPHA 0.2f
#define SSS_BIAS 1e-4f
#define SSS_EXT_EPS 1e-6f
#define SSS_THROUGHPUT_EPS 1e-6f
#define SSS_RR_THRESHOLD 0.05f
#define SSS_RR_MIN 0.05f

// The owner's closest surface along `dir` in (t_min, t_max): `t`, the raw
// geometric facing (true = the ray met the outward side), the outward
// normal. False when there is none.
struct SssHit { float t; bool front; C3 outward; C3 p; };
__device__ bool sss_trace_owner(uint32_t owner, C3 pos, C3 dir, float t_min, float t_max, SssHit& out);

MX_FN float sss_chiang_channel(float albedo, float radius, float g, float& alpha) {
    float g2 = g * g, g3 = g2 * g, g4 = g3 * g, g5 = g4 * g, g6 = g5 * g, g7 = g6 * g;
    float a = 1.8260524f + -1.2845106f * g + -1.7990463f * g2 + 9.193933f * g3 + -22.821558f * g4 + 32.023487f * g5 +
              -23.62648f * g6 + 7.21067f * g7;
    float b = 4.985112f + 0.12735596f * expf(31.149158f * g + -201.84702f * g2 + 841.576f * g3 + -2018.0929f * g4 +
                                             2731.7156f * g5 + -1935.4142f * g6 + 559.009f * g7);
    float c = 1.096861f + -0.39470406f * g + 1.0525812f * g2 + -8.839637f * g3 + 28.864323f * g4 + -46.88029f * g5 +
              38.540283f * g6 + -12.718104f * g7;
    float d = 0.4963102f + 0.36014658f * g + -2.151393f * g2 + 17.88969f * g3 + -55.2984f * g4 + 82.06598f * g5 +
              -58.5106f * g6 + 15.84783f * g7;
    float e = 4.231903f + 0.0031060395f * expf(76.73163f * g + -594.3568f * g2 + 2448.8834f * g3 + -5576.685f * g4 +
                                               7116.602f * g5 + -4763.545f * g6 + 1303.5318f * g7);
    float f = 2.40603f + -2.5181484f * g + 9.184949f * g2 + -79.21917f * g3 + 259.08287f * g4 + -403.6138f * g5 +
              302.85712f * g6 + -87.43705f * g7;
    float blend = powf(albedo, 0.25f);
    float al = (1.f - blend) * a * powf(atanf(b * albedo), c) + blend * d * powf(atanf(e * albedo), f);
    alpha = clampf(al, 0.f, 0.999999f);
    return 1.f / mx_fmax(radius, 1e-16f) / mx_fmax(1.f - g, 1e-6f);
}

MX_FN float sss_anisotropy(float g) { return isfinite(g) ? clampf(g, 0.f, 0.99f) : 0.f; }

MX_FN float sss_dwivedi_length(float alpha) {
    alpha = clampf(alpha, 1e-6f, 0.999999f);
    float den = 1.f - powf(alpha, 2.44294f - 0.0215813f * alpha + 0.578637f / alpha);
    return 1.f / sqrtf(mx_fmax(den, 1e-12f));
}
MX_FN float sss_eval_dwivedi(float nu, float lg, float c) { return 1.f / (mx_fmax(nu - c, 1e-6f) * lg); }
MX_FN float sss_sample_dwivedi(float nu, float lg, float u) { return nu - (nu + 1.f) * expf(-clampf(u, 0.f, 1.f) * lg); }
MX_FN float sss_backward_fraction(float opp, float from_entry, float nu) {
    if (opp <= 0.f || nu <= 0.f) return 0.f;
    float d = clampf(from_entry, 0.f, opp);
    return 1.f / (1.f + expf((opp - 2.f * d) / nu));
}
MX_FN float sss_hg(float c, float g) {
    float den = mx_fmax(1.f + g * g - 2.f * g * c, 1e-6f);
    return (1.f - g * g) / (4.f * MX_PI * den * sqrtf(den));
}
MX_FN C3 sss_sample_hg(C3 wi, float g, float u1, float u2) {
    float ct;
    if (fabsf(g) < 1e-3f) ct = 1.f - 2.f * u1;
    else {
        float q = (1.f - g * g) / (1.f - g + 2.f * g * u1);
        ct = (1.f + g * g - q * q) / (2.f * g);
    }
    ct = clampf(ct, -1.f, 1.f);
    float st = sqrtf(mx_fmax(1.f - ct * ct, 0.f)), phi = 2.f * MX_PI * u2;
    C3 up = fabsf(wi.z) < 0.999f ? c3(0.f, 0.f, 1.f) : c3(1.f, 0.f, 0.f);
    C3 t = norm3(cross3(wi, up)), b = cross3(wi, t);
    return norm3(t * (st * cosf(phi)) + b * (st * sinf(phi)) + wi * ct);
}
MX_FN C3 c3exp(C3 v) { return c3(expf(v.x), expf(v.y), expf(v.z)); }
MX_FN float c3min(C3 v) { return mx_fmin(v.x, mx_fmin(v.y, v.z)); }

struct SssExit { C3 p, normal, dir, weight; };

// `random_walk`: from `entry_p` on geometry `owner`, `guide` the outward
// (viewer-side) normal, entered through a face of facing `entry_front`.
MX_FN bool sss_walk(uint32_t owner, C3 entry_p, C3 guide, bool entry_front, C3 entry_dir, C3 albedo,
                    C3 radius, float anisotropy, QmcState sampler, SssExit& out) {
    float g = sss_anisotropy(anisotropy);
    float ex[3], al[3], raw[3];
    float ab[3] = {albedo.x, albedo.y, albedo.z}, rd[3] = {radius.x, radius.y, radius.z};
    for (int c = 0; c < 3; ++c) {
        ex[c] = sss_chiang_channel(clampf(ab[c], 0.f, 1.f), mx_fmax(rd[c], 1e-16f), g, raw[c]);
        al[c] = mx_fmax(raw[c], SSS_MIN_ALPHA);
    }
    C3 extinction = c3(ex[0], ex[1], ex[2]), alpha = c3(al[0], al[1], al[2]);
    C3 scattering = extinction * alpha;
    C3 throughput = c3(raw[0] < SSS_MIN_ALPHA ? raw[0] / SSS_MIN_ALPHA : 1.f,
                       raw[1] < SSS_MIN_ALPHA ? raw[1] / SSS_MIN_ALPHA : 1.f,
                       raw[2] < SSS_MIN_ALPHA ? raw[2] / SSS_MIN_ALPHA : 1.f);
    float nu = sss_dwivedi_length(maxe(alpha));
    if (nu <= 1.f + 1e-6f) return false;
    float lg = logf((nu + 1.f) / (nu - 1.f));
    float guided_fraction = 1.f - mx_fmax(powf(fabsf(g), 0.125f), 0.5f);
    C3 sca_star = scattering * (1.f - g), ext_star = extinction - scattering + sca_star;
    // brdf.rs `tangent_frame` about the guide.
    float sg = guide.z >= 0.f ? 1.f : -1.f, fa = -1.f / (sg + guide.z), fb = guide.x * guide.y * fa;
    C3 gx = c3(1.f + sg * guide.x * guide.x * fa, sg * fb, -sg * guide.x), gy = c3(fb, sg + guide.y * guide.y * fa, -guide.y);

    C3 pos = entry_p, dir = norm3(entry_dir);
    float opposite = -1.f;
    for (uint32_t bounce = 0; bounce < SSS_MAX_BOUNCES; ++bounce) {
        QmcState d = qmc_domain(sampler, (int)bounce);
        float u[4], uv[2] = {0.f, 0.f};
        if (bounce == 0) qmc_draw_f32(d, u);
        else {
            // `draw_rnd_f32::<4>` then a sub-domain's `draw_rnd_f32::<2>`.
            uint32_t st = d.pattern_id + d.sample_id;
            for (int k = 0; k < 4; ++k) { st = qmc_pcg_transition(st); u[k] = qmc_float(qmc_pcg_output(st)); }
            QmcState d1 = qmc_domain(d, 1);
            uint32_t s1 = d1.pattern_id + d1.sample_id;
            for (int k = 0; k < 2; ++k) { s1 = qmc_pcg_transition(s1); uv[k] = qmc_float(qmc_pcg_output(s1)); }
        }
        bool sim = bounce > SSS_SIMILARITY;
        C3 ext_eff = sim ? ext_star : extinction, sca_eff = sim ? sca_star : scattering;
        float g_eff = sim ? 0.f : g, guided_eff = sim ? SSS_REDUCED_GUIDED : guided_fraction;

        C3 w = throughput * alpha;
        float sum = w.x + w.y + w.z;
        C3 cpdf = (sum > 0.f && isfinite(sum)) ? w * (1.f / sum) : c3s(1.f / 3.f);
        int ch = u[0] < cpdf.x ? 0 : (u[0] < cpdf.x + cpdf.y ? 1 : 2);
        float sample_ext = ch == 0 ? ext_eff.x : (ch == 1 ? ext_eff.y : ext_eff.z);
        if (sample_ext <= SSS_EXT_EPS) return false;

        float stretch_fwd = 1.f, stretch_bwd = 1.f, pf_fwd = 0.f, pf_bwd = 0.f, backward_fraction = 0.f;
        if (bounce > 0) {
            bool guided = u[1] < guided_eff, backward = false;
            if (opposite >= 0.f) {
                backward_fraction = sss_backward_fraction(opposite, dot3(pos - entry_p, -guide), nu);
                backward = guided && u[2] < backward_fraction;
            }
            C3 nd;
            if (guided) {
                float c = sss_sample_dwivedi(nu, lg, uv[0]);
                if (backward) c = -c;
                float s = sqrtf(mx_fmax(1.f - c * c, 0.f)), phi = 2.f * MX_PI * uv[1];
                nd = gx * (s * cosf(phi)) + gy * (s * sinf(phi)) + guide * c;
                // glam `normalize_or(guide)`.
                float rcp = 1.f / len3(nd);
                nd = (isfinite(rcp) && rcp > 0.f) ? nd * rcp : guide;
            } else nd = sss_sample_hg(dir, g_eff, uv[0], uv[1]);
            float ce = dot3(nd, guide), p_hg = mx_fmax(sss_hg(dot3(dir, nd), g_eff), 1e-8f);
            float inv2pi = 0.5f * MX_1_PI;
            pf_fwd = inv2pi * sss_eval_dwivedi(nu, lg, ce) / p_hg;
            pf_bwd = inv2pi * sss_eval_dwivedi(nu, lg, -ce) / p_hg;
            stretch_fwd = 1.f - ce / nu;
            stretch_bwd = 1.f + ce / nu;
            if (guided) sample_ext *= backward ? stretch_bwd : stretch_fwd;
            dir = nd;
        }

        float uf = clampf(u[3], 1e-6f, 1.f - 1e-6f);
        float t_free = -logf(1.f - uf) / mx_fmax(sample_ext, SSS_EXT_EPS);
        float t_max = t_free;
        if (bounce == 0) {
            float mn = 3.40282347e+38f;
            if (ext_eff.x > SSS_EXT_EPS) mn = mx_fmin(mn, ext_eff.x);
            if (ext_eff.y > SSS_EXT_EPS) mn = mx_fmin(mn, ext_eff.y);
            if (ext_eff.z > SSS_EXT_EPS) mn = mx_fmin(mn, ext_eff.z);
            if (mn < 3.40282347e+38f) t_max = mx_fmax(t_free, 10.f / mn);
        }
        float t_min = bounce == 0 ? SSS_BIAS : 0.f;
        SssHit h;
        bool found = sss_trace_owner(owner, pos, dir, t_min, t_max, h);
        if (bounce == 0 && found) {
            float depth = dot3(h.p - entry_p, -guide);
            if (depth > SSS_BIAS) opposite = depth;
        }
        if (found && h.front == entry_front && h.t < t_free) return false;
        bool exit = found && h.t < t_free;
        float t = exit ? h.t : t_free;

        C3 tr = c3exp(-ext_eff * t);
        C3 classic = exit ? tr : ext_eff * tr, contrib = exit ? tr : sca_eff * tr;
        C3 pdf = classic;
        if (bounce > 0) {
            C3 tr_fwd = c3exp(-ext_eff * stretch_fwd * t);
            C3 fwd = (exit ? tr_fwd : ext_eff * stretch_fwd * tr_fwd) * pf_fwd;
            C3 guided_pdf = fwd;
            if (opposite >= 0.f) {
                C3 tr_bwd = (c3min(tr) > 1e-18f && c3min(tr_fwd) > 1e-18f) ? tr * tr / tr_fwd
                                                                           : c3exp(-ext_eff * stretch_bwd * t);
                C3 bwd = (exit ? tr_bwd : ext_eff * stretch_bwd * tr_bwd) * pf_bwd;
                guided_pdf = fwd * (1.f - backward_fraction) + bwd * backward_fraction;
            }
            pdf = classic * (1.f - guided_eff) + guided_pdf * guided_eff;
        }
        float den = dot3(cpdf, pdf);
        if (!isfinite(den) || den <= 1e-20f) return false;
        throughput = throughput * contrib * (1.f / den);
        float peak = maxe(throughput);
        if (!isfinite(peak) || peak < SSS_THROUGHPUT_EPS) return false;
        if (!exit && peak < SSS_RR_THRESHOLD) {
            float p = mx_fmax(peak / SSS_RR_THRESHOLD, SSS_RR_MIN);
            QmcState d2 = qmc_domain(d, 2);
            uint32_t s2 = qmc_pcg_transition(d2.pattern_id + d2.sample_id);
            if (qmc_float(qmc_pcg_output(s2)) >= p) return false;
            throughput = throughput * (1.f / p);
        }
        if (exit) {
            // From outside: the outward normal, as the exit vertex sees it.
            out.p = h.p;
            out.normal = h.outward;
            out.dir = dir;
            out.weight = throughput;
            return true;
        }
        pos = pos + dir * t;
    }
    return false;
}
