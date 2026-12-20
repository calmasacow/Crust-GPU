// openqmc-rs 0.2.4's Owen-scrambled Sobol sampler (`SobolImpl`, crust's
// default `SamplerKind::Sobol`), transcribed for the device: the same 8-byte
// state, domain tree and draws, so a GPU sample is the draw the CPU takes for
// the same (pixel, frame, sample, domain path). Pinned bit for bit against
// the Rust crate by `tests/qmc.rs` (compiled for the host as well, `QMC_HOST`).
#pragma once
#include <stdint.h>

#ifdef __CUDACC__
#define QMC_FN __host__ __device__ __forceinline__
#define QMC_TABLE __constant__
#else
#define QMC_FN inline
#define QMC_TABLE static const
#endif

QMC_FN uint32_t qmc_reverse32(uint32_t v) {
#ifdef __CUDA_ARCH__
    return __brev(v);
#else
    v = ((v >> 1) & 0x55555555u) | ((v & 0x55555555u) << 1);
    v = ((v >> 2) & 0x33333333u) | ((v & 0x33333333u) << 2);
    v = ((v >> 4) & 0x0f0f0f0fu) | ((v & 0x0f0f0f0fu) << 4);
    v = ((v >> 8) & 0x00ff00ffu) | ((v & 0x00ff00ffu) << 8);
    return (v >> 16) | (v << 16);
#endif
}

QMC_FN uint32_t qmc_pcg_transition(uint32_t s) { return s * 747796405u + 2891336453u; }
QMC_FN uint32_t qmc_pcg_output(uint32_t s) {
    s ^= s >> (4u + (s >> 28));
    s *= 277803737u;
    s ^= s >> 22;
    return s;
}

QMC_FN uint32_t qmc_lk_permute(uint32_t v, uint32_t seed) {
    v ^= v * 0x3d20adeau;
    v += seed;
    v *= (seed >> 16) | 1u;
    v ^= v * 0x05526c56u;
    v ^= v * 0x53a22864u;
    return v;
}

QMC_FN uint32_t qmc_rotr(uint32_t v, uint32_t d) { d &= 31u; return d ? (v >> d) | (v << (32u - d)) : v; }

// Sobol direction numbers for dimensions 1-3 (dimension 0 is the bit reversal).
QMC_TABLE uint16_t QMC_DIRECTIONS[3][16] = {
    {0xffff, 0x5555, 0x3333, 0x1111, 0x0f0f, 0x0505, 0x0303, 0x0101,
     0x00ff, 0x0055, 0x0033, 0x0011, 0x000f, 0x0005, 0x0003, 0x0001},
    {0xaa09, 0x7706, 0x3903, 0x1601, 0x09aa, 0x0677, 0x0339, 0x0116,
     0x00a3, 0x0071, 0x003a, 0x0017, 0x0009, 0x0006, 0x0003, 0x0001},
    {0xa0c3, 0x4041, 0x302d, 0x101e, 0x0b67, 0x079a, 0x02a4, 0x011b,
     0x00c9, 0x0045, 0x002e, 0x001f, 0x000a, 0x0004, 0x0003, 0x0001},
};

QMC_FN uint16_t qmc_sobol_reversed(uint16_t index, int dim) {
    if (dim == 0) return (uint16_t)(qmc_reverse32(index) >> 16);
    uint16_t bits = 0;
    for (int k = 0; k < 16; ++k)
        if (index & (1u << k)) bits ^= QMC_DIRECTIONS[dim - 1][k];
    return bits;
}

struct QmcState {
    uint32_t pattern_id;
    uint16_t sample_id;
    uint16_t pixel_id;
};

QMC_FN QmcState qmc_domain(QmcState s, int32_t key) {
    s.pattern_id = qmc_pcg_transition(s.pattern_id + (uint32_t)key);
    return s;
}

// `Sampler::new(x, y, frame, index)`, pixel-decorrelated as `SobolImpl` is.
QMC_FN QmcState qmc_pixel(int32_t x, int32_t y, int32_t frame, int32_t index) {
    QmcState s;
    s.pattern_id = qmc_pcg_transition(0) + (uint32_t)(frame + (index >> 16));
    s.sample_id = (uint16_t)(index & 0xffff);
    s.pixel_id = (uint16_t)(((uint32_t)x & 0xffu) | (((uint32_t)y & 0xffu) << 8));
    return qmc_domain(s, s.pixel_id);
}

// `draw_sample::<4>` as u32s.
QMC_FN void qmc_draw(QmcState s, uint32_t out[4]) {
    uint32_t seed = qmc_pcg_output(s.pattern_id);
    uint32_t index = qmc_lk_permute(qmc_reverse32(s.sample_id), seed);
    for (int i = 0; i < 4; ++i) {
        uint32_t v = qmc_sobol_reversed((uint16_t)(index >> 16), i);
        out[i] = qmc_reverse32(qmc_lk_permute(v, qmc_rotr(seed, 8u * i)));
    }
}

// `uint_to_float`: [0, 1), never rounding up to 1.
QMC_FN float qmc_float(uint32_t v) { return (float)(v & ~(v >> 24)) * (1.0f / 4294967296.0f); }

QMC_FN void qmc_draw_f32(QmcState s, float out[4]) {
    uint32_t u[4];
    qmc_draw(s, u);
    for (int i = 0; i < 4; ++i) out[i] = qmc_float(u[i]);
}

// `draw_rnd_f32::<1>`: the first PCG draw from the domain.
QMC_FN float qmc_rnd(QmcState s) {
    uint32_t st = qmc_pcg_transition(s.pattern_id + s.sample_id);
    return qmc_float(qmc_pcg_output(st));
}

// `domain.rng()`: a PCG stream seeded from the domain.
struct QmcRng {
    uint32_t state;
    QMC_FN float next() { state = qmc_pcg_transition(state); return qmc_float(qmc_pcg_output(state)); }
};
QMC_FN QmcRng qmc_rng(QmcState s) { return QmcRng{s.pattern_id + s.sample_id}; }
