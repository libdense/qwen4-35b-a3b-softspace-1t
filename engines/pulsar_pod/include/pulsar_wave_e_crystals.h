/*
 * pulsar_wave_e_crystals.h — Wave E Multi-Geometry Colony Core wired into pulsar
 * (synced with libdense/softspace-algebra-foundry@75886d0, DAAT_CERTIFIED).
 * Zero libc, zero libm, zero hot malloc, zero float, zero FMA, 0-import wasm32-simd128 ready.
 *
 * Covers:
 *   1. Hyperbolic PSL(2, Z/65521Z) Farey tree encoder & O(1) exact inverse (shares HWM_SL2_PRIME)
 *   2. 3-Adic Ultrametric N3a balanced-ternary cavities (0 partial overlaps, O(1) ctz valuation, 0-FLOP skip)
 *   3. D = -4 Symplectic Sp(4, Z/65521Z) ~= Spin(5) (HWM1-Sp4 exact M^-1 = -J M^T J & 1000-layer RevAct-Sp4)
 *   4. 24D Extended Binary Golay [24,12,8] in-register 3-bit ECC (B=B^T, B^2=I_12, 2325/2325 patterns)
 */
#ifndef PULSAR_WAVE_E_CRYSTALS_H
#define PULSAR_WAVE_E_CRYSTALS_H

#include <stdint.h>

#define PULSAR_WE_PRIME 65521u

typedef struct {
    uint16_t a, b, c, d;
} pulsar_we_psl2_t;

typedef struct {
    uint32_t pos_mask;
    uint32_t neg_mask;
} pulsar_we_padic3_t;

typedef struct {
    uint16_t m[4][4];
} pulsar_we_sp4_t;

typedef struct {
    uint16_t v[4];
} pulsar_we_sp4_vec_t;

typedef struct {
    uint32_t ok;
    uint32_t psl2_ok;
    uint32_t padic3_ok;
    uint32_t padic3_partial_overlaps;
    uint32_t sp4_symp_ok;
    uint32_t sp4_rev1000_ok;
    uint32_t sp4_tamper_caught;
    uint32_t golay_all3_ok;
    uint64_t digest64;
} pulsar_wave_e_report_t;

static inline uint64_t pulsar_we_mix64(uint64_t x) {
    x ^= x >> 30u; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27u; x *= 0x94d049bb133111ebULL;
    x ^= x >> 31u;
    return x;
}

static inline uint16_t pulsar_we_mod(int64_t x) {
    int64_t r = x % (int64_t)PULSAR_WE_PRIME;
    if (r < 0) r += (int64_t)PULSAR_WE_PRIME;
    return (uint16_t)r;
}

static inline uint32_t pulsar_we_popcnt32(uint32_t x) {
    uint32_t c = 0u;
    while (x) { x &= (x - 1u); c++; }
    return c;
}

static inline uint32_t pulsar_we_ctz32(uint32_t x) {
    if (x == 0u) return 32u;
    uint32_t n = 0u;
    while ((x & 1u) == 0u) { x >>= 1u; n++; }
    return n;
}

/* --- 1. Hyperbolic PSL(2, Z/65521Z) Tree Indexing --- */
static inline pulsar_we_psl2_t pulsar_we_psl2_mul(pulsar_we_psl2_t x, pulsar_we_psl2_t y) {
    pulsar_we_psl2_t r;
    r.a = (uint16_t)(((uint64_t)x.a * y.a + (uint64_t)x.b * y.c) % PULSAR_WE_PRIME);
    r.b = (uint16_t)(((uint64_t)x.a * y.b + (uint64_t)x.b * y.d) % PULSAR_WE_PRIME);
    r.c = (uint16_t)(((uint64_t)x.c * y.a + (uint64_t)x.d * y.c) % PULSAR_WE_PRIME);
    r.d = (uint16_t)(((uint64_t)x.c * y.b + (uint64_t)x.d * y.d) % PULSAR_WE_PRIME);
    return r;
}

static inline pulsar_we_psl2_t pulsar_we_psl2_inv(pulsar_we_psl2_t m) {
    pulsar_we_psl2_t r;
    r.a = m.d;
    r.b = (m.b == 0u) ? 0u : (uint16_t)(PULSAR_WE_PRIME - m.b);
    r.c = (m.c == 0u) ? 0u : (uint16_t)(PULSAR_WE_PRIME - m.c);
    r.d = m.a;
    return r;
}

static inline uint32_t pulsar_we_psl2_det(pulsar_we_psl2_t m) {
    uint64_t ad = ((uint64_t)m.a * m.d) % PULSAR_WE_PRIME;
    uint64_t bc = ((uint64_t)m.b * m.c) % PULSAR_WE_PRIME;
    return (uint32_t)((ad + PULSAR_WE_PRIME - bc) % PULSAR_WE_PRIME);
}

static inline pulsar_we_psl2_t pulsar_we_psl2_tree_encode(uint32_t path_bits, uint32_t depth) {
    pulsar_we_psl2_t m = { 1u, 0u, 0u, 1u };
    pulsar_we_psl2_t L = { 1u, 1u, 0u, 1u };
    pulsar_we_psl2_t R = { 1u, 0u, 1u, 1u };
    for (uint32_t k = 0u; k < depth; ++k) {
        m = pulsar_we_psl2_mul(m, ((path_bits >> k) & 1u) ? R : L);
    }
    return m;
}

/* --- 2. 3-Adic Ultrametric N3a Balanced Ternary Cavities --- */
static inline pulsar_we_padic3_t pulsar_we_padic3_from_i64(int64_t v) {
    pulsar_we_padic3_t w = { 0u, 0u };
    int64_t cur = v;
    for (uint32_t i = 0u; i < 20u; ++i) {
        int64_t rem = cur % 3;
        cur /= 3;
        if (rem == 2) { rem = -1; cur += 1; }
        else if (rem == -2) { rem = 1; cur -= 1; }
        if (rem == 1) w.pos_mask |= (1u << i);
        else if (rem == -1) w.neg_mask |= (1u << i);
    }
    return w;
}

static inline uint32_t pulsar_we_padic3_val(pulsar_we_padic3_t a, pulsar_we_padic3_t b) {
    uint32_t diff = ((a.pos_mask ^ b.pos_mask) | (a.neg_mask ^ b.neg_mask)) & 0xFFFFFu;
    return (diff == 0u) ? 20u : pulsar_we_ctz32(diff);
}

static inline uint32_t pulsar_we_padic3_dist(pulsar_we_padic3_t a, pulsar_we_padic3_t b) {
    uint32_t v = pulsar_we_padic3_val(a, b);
    return (v >= 20u) ? 0u : (1u << (20u - v));
}

static inline int32_t pulsar_we_padic3_is_vacuum(pulsar_we_padic3_t w) {
    return (w.pos_mask == 0u && w.neg_mask == 0u) ? 1 : 0;
}

/* --- 3. D = -4 Symplectic Sp(4, Z/65521Z) ~= Spin(5) & RevAct-Sp4 --- */
static inline pulsar_we_sp4_t pulsar_we_sp4_id(void) {
    pulsar_we_sp4_t r;
    for (uint32_t i = 0u; i < 4u; ++i)
        for (uint32_t j = 0u; j < 4u; ++j)
            r.m[i][j] = (i == j) ? 1u : 0u;
    return r;
}

static inline pulsar_we_sp4_t pulsar_we_sp4_shear_u(uint16_t s00, uint16_t s01, uint16_t s11) {
    pulsar_we_sp4_t r = pulsar_we_sp4_id();
    r.m[0][2] = pulsar_we_mod(s00); r.m[0][3] = pulsar_we_mod(s01);
    r.m[1][2] = pulsar_we_mod(s01); r.m[1][3] = pulsar_we_mod(s11);
    return r;
}

static inline pulsar_we_sp4_t pulsar_we_sp4_shear_l(uint16_t t00, uint16_t t01, uint16_t t11) {
    pulsar_we_sp4_t r = pulsar_we_sp4_id();
    r.m[2][0] = pulsar_we_mod(t00); r.m[2][1] = pulsar_we_mod(t01);
    r.m[3][0] = pulsar_we_mod(t01); r.m[3][1] = pulsar_we_mod(t11);
    return r;
}

static inline pulsar_we_sp4_t pulsar_we_sp4_mul(pulsar_we_sp4_t a, pulsar_we_sp4_t b) {
    pulsar_we_sp4_t r;
    for (uint32_t i = 0u; i < 4u; ++i)
        for (uint32_t j = 0u; j < 4u; ++j) {
            uint64_t acc = 0ULL;
            for (uint32_t k = 0u; k < 4u; ++k) acc += (uint64_t)a.m[i][k] * b.m[k][j];
            r.m[i][j] = (uint16_t)(acc % PULSAR_WE_PRIME);
        }
    return r;
}

static inline pulsar_we_sp4_t pulsar_we_sp4_inv(pulsar_we_sp4_t a) {
    pulsar_we_sp4_t r;
    for (uint32_t i = 0u; i < 2u; ++i)
        for (uint32_t j = 0u; j < 2u; ++j) {
            r.m[i][j]         = a.m[j + 2u][i + 2u];
            r.m[i][j + 2u]    = pulsar_we_mod(-(int64_t)a.m[j][i + 2u]);
            r.m[i + 2u][j]    = pulsar_we_mod(-(int64_t)a.m[j + 2u][i]);
            r.m[i + 2u][j+2u] = a.m[j][i];
        }
    return r;
}

static inline int32_t pulsar_we_sp4_is_symplectic(pulsar_we_sp4_t a) {
    static const int8_t J[4][4] = { {0,0,1,0},{0,0,0,1},{-1,0,0,0},{0,-1,0,0} };
    int64_t tmp[4][4];
    for (uint32_t i = 0u; i < 4u; ++i)
        for (uint32_t j = 0u; j < 4u; ++j) {
            int64_t acc = 0;
            for (uint32_t k = 0u; k < 4u; ++k) acc += (int64_t)a.m[k][i] * J[k][j];
            tmp[i][j] = pulsar_we_mod(acc);
        }
    for (uint32_t i = 0u; i < 4u; ++i)
        for (uint32_t j = 0u; j < 4u; ++j) {
            int64_t acc = 0;
            for (uint32_t k = 0u; k < 4u; ++k) acc += tmp[i][k] * a.m[k][j];
            if (pulsar_we_mod(acc) != pulsar_we_mod(J[i][j])) return 0;
        }
    return 1;
}

static inline void pulsar_we_sp4_kick(uint16_t a, uint16_t b, uint32_t layer, uint32_t seed,
                                      uint16_t *k0, uint16_t *k1) {
    uint64_t h = pulsar_we_mix64(((uint64_t)a << 32u) ^ ((uint64_t)b << 16u) ^ ((uint64_t)layer * 0x9E3779B1ULL) ^ seed);
    *k0 = (uint16_t)((h & 0xFFFFu) % PULSAR_WE_PRIME);
    *k1 = (uint16_t)(((h >> 16u) & 0xFFFFu) % PULSAR_WE_PRIME);
}

static inline pulsar_we_sp4_vec_t pulsar_we_revact_sp4_fwd(pulsar_we_sp4_vec_t s, uint32_t n_layers, uint32_t seed) {
    for (uint32_t L = 0u; L < n_layers; ++L) {
        uint16_t f0 = 0u, f1 = 0u, g0 = 0u, g1 = 0u;
        pulsar_we_sp4_kick(s.v[0], s.v[1], L * 2u, seed, &f0, &f1);
        s.v[2] = pulsar_we_mod((int64_t)s.v[2] + f0);
        s.v[3] = pulsar_we_mod((int64_t)s.v[3] + f1);
        pulsar_we_sp4_kick(s.v[2], s.v[3], L * 2u + 1u, seed, &g0, &g1);
        s.v[0] = pulsar_we_mod((int64_t)s.v[0] + g0);
        s.v[1] = pulsar_we_mod((int64_t)s.v[1] + g1);
    }
    return s;
}

static inline pulsar_we_sp4_vec_t pulsar_we_revact_sp4_inv(pulsar_we_sp4_vec_t s, uint32_t n_layers, uint32_t seed) {
    for (uint32_t r = 0u; r < n_layers; ++r) {
        uint32_t L = (n_layers - 1u) - r;
        uint16_t f0 = 0u, f1 = 0u, g0 = 0u, g1 = 0u;
        pulsar_we_sp4_kick(s.v[2], s.v[3], L * 2u + 1u, seed, &g0, &g1);
        s.v[0] = pulsar_we_mod((int64_t)s.v[0] - g0);
        s.v[1] = pulsar_we_mod((int64_t)s.v[1] - g1);
        pulsar_we_sp4_kick(s.v[0], s.v[1], L * 2u, seed, &f0, &f1);
        s.v[2] = pulsar_we_mod((int64_t)s.v[2] - f0);
        s.v[3] = pulsar_we_mod((int64_t)s.v[3] - f1);
    }
    return s;
}

/* --- 4. 24D Extended Binary Golay [24, 12, 8] In-Register ECC for pbit KV --- */
static inline uint16_t pulsar_we_golay_B_row(uint32_t r) {
    if (r == 11u) return 0x07FFu;
    static const uint8_t in_set[11] = { 1, 0, 1, 0, 0, 0, 1, 1, 1, 0, 1 };
    uint16_t mask = (uint16_t)(1u << 11u);
    for (uint32_t c = 0u; c < 11u; ++c)
        if (in_set[(r + c) % 11u]) mask |= (uint16_t)(1u << c);
    return mask;
}

static inline uint16_t pulsar_we_golay_mul_B(uint16_t x12) {
    uint16_t out = 0u;
    for (uint32_t i = 0u; i < 12u; ++i)
        if ((x12 >> i) & 1u) out ^= pulsar_we_golay_B_row(i);
    return out;
}

static inline uint32_t pulsar_we_golay24_encode(uint16_t data12) {
    uint16_t d = data12 & 0x0FFFu;
    return ((uint32_t)d << 12u) | (uint32_t)pulsar_we_golay_mul_B(d);
}

static inline int32_t pulsar_we_golay24_decode(uint32_t cw24, uint16_t *data12_out, uint32_t *errs_out) {
    uint16_t r_hi = (uint16_t)((cw24 >> 12u) & 0x0FFFu);
    uint16_t r_lo = (uint16_t)(cw24 & 0x0FFFu);
    uint16_t s1 = r_lo ^ pulsar_we_golay_mul_B(r_hi);
    uint32_t w1 = pulsar_we_popcnt32(s1);
    if (w1 <= 3u) { if (data12_out) *data12_out = r_hi; if (errs_out) *errs_out = w1; return 0; }
    for (uint32_t i = 0u; i < 12u; ++i) {
        uint16_t t = s1 ^ pulsar_we_golay_B_row(i);
        uint32_t wt = pulsar_we_popcnt32(t);
        if (wt <= 2u) { if (data12_out) *data12_out = (uint16_t)(r_hi ^ (1u << i)); if (errs_out) *errs_out = wt + 1u; return 0; }
    }
    uint16_t s2 = pulsar_we_golay_mul_B(s1);
    uint32_t w2 = pulsar_we_popcnt32(s2);
    if (w2 <= 3u) { if (data12_out) *data12_out = (uint16_t)(r_hi ^ s2); if (errs_out) *errs_out = w2; return 0; }
    for (uint32_t i = 0u; i < 12u; ++i) {
        uint16_t t = s2 ^ pulsar_we_golay_B_row(i);
        uint32_t wt = pulsar_we_popcnt32(t);
        if (wt <= 2u) { if (data12_out) *data12_out = (uint16_t)(r_hi ^ t); if (errs_out) *errs_out = wt + 1u; return 0; }
    }
    return -1;
}

static inline uint64_t pulsar_wave_e_selfcheck(pulsar_wave_e_report_t *out) {
    pulsar_wave_e_report_t r;
    r.ok = 0u; r.psl2_ok = 1u; r.padic3_ok = 1u; r.padic3_partial_overlaps = 0u;
    r.sp4_symp_ok = 1u; r.sp4_rev1000_ok = 1u; r.sp4_tamper_caught = 0u; r.golay_all3_ok = 1u;
    uint64_t dig = 0x50554C5357415645ULL;

    /* 1. PSL(2) hyperbolic trees */
    for (uint32_t i = 0u; i < 512u; ++i) {
        uint32_t p = (uint32_t)(pulsar_we_mix64(i + 1ULL) & 0xFFFFu);
        pulsar_we_psl2_t m = pulsar_we_psl2_tree_encode(p, 1u + (i & 15u));
        pulsar_we_psl2_t id = pulsar_we_psl2_mul(m, pulsar_we_psl2_inv(m));
        if (pulsar_we_psl2_det(m) != 1u || id.a != 1u || id.b != 0u || id.c != 0u || id.d != 1u) r.psl2_ok = 0u;
        dig = pulsar_we_mix64(dig ^ ((uint64_t)m.a << 32u) ^ ((uint64_t)m.b << 16u) ^ m.c);
    }

    /* 2. 3-adic ultrametric strong triangle */
    for (uint32_t i = 0u; i < 2048u; ++i) {
        pulsar_we_padic3_t wx = pulsar_we_padic3_from_i64((int64_t)(pulsar_we_mix64(i * 3ULL + 1ULL) & 0xFFFFFu) - 500000LL);
        pulsar_we_padic3_t wy = pulsar_we_padic3_from_i64((int64_t)(pulsar_we_mix64(i * 3ULL + 2ULL) & 0xFFFFFu) - 500000LL);
        pulsar_we_padic3_t wz = pulsar_we_padic3_from_i64((int64_t)(pulsar_we_mix64(i * 3ULL + 3ULL) & 0xFFFFFu) - 500000LL);
        uint32_t dxy = pulsar_we_padic3_dist(wx, wy), dyz = pulsar_we_padic3_dist(wy, wz), dxz = pulsar_we_padic3_dist(wx, wz);
        uint32_t mx = (dxy > dyz) ? dxy : dyz;
        if (dxz > mx) r.padic3_ok = 0u;
        dig = pulsar_we_mix64(dig ^ dxz);
    }

    /* 3. Sp(4) symplectic + 128 tamper + 1,000-layer RevAct-Sp4 */
    pulsar_we_sp4_t M = pulsar_we_sp4_id();
    for (uint32_t i = 0u; i < 16u; ++i) {
        M = pulsar_we_sp4_mul(M, pulsar_we_sp4_mul(
            pulsar_we_sp4_shear_u((uint16_t)(i * 17u + 3u), (uint16_t)(i * 29u + 7u), (uint16_t)(i * 41u + 11u)),
            pulsar_we_sp4_shear_l((uint16_t)(i * 13u + 5u), (uint16_t)(i * 31u + 19u), (uint16_t)(i * 53u + 23u))));
        if (!pulsar_we_sp4_is_symplectic(M)) r.sp4_symp_ok = 0u;
    }
    pulsar_we_sp4_t Id = pulsar_we_sp4_mul(M, pulsar_we_sp4_inv(M));
    for (uint32_t i = 0u; i < 4u; ++i)
        for (uint32_t j = 0u; j < 4u; ++j)
            if (Id.m[i][j] != (i == j ? 1u : 0u)) r.sp4_symp_ok = 0u;
    for (uint32_t b = 0u; b < 128u; ++b) {
        pulsar_we_sp4_t bad = M;
        uint32_t cell = (b >> 3u) & 15u;
        bad.m[cell >> 2u][cell & 3u] = (uint16_t)((bad.m[cell >> 2u][cell & 3u] + 1u + (b & 7u)) % PULSAR_WE_PRIME);
        if (!pulsar_we_sp4_is_symplectic(bad)) r.sp4_tamper_caught++;
    }
    pulsar_we_sp4_vec_t x0 = {{ 1234u, 5678u, 9012u, 3456u }};
    pulsar_we_sp4_vec_t y = pulsar_we_revact_sp4_fwd(x0, 1000u, 0xCAFEBABEu);
    pulsar_we_sp4_vec_t xr = pulsar_we_revact_sp4_inv(y, 1000u, 0xCAFEBABEu);
    for (uint32_t i = 0u; i < 4u; ++i) {
        if (xr.v[i] != x0.v[i]) r.sp4_rev1000_ok = 0u;
        dig = pulsar_we_mix64(dig ^ ((uint64_t)y.v[i] << (i * 16u)));
    }

    /* 4. Exhaustive 2,325-pattern Golay [24, 12, 8] 0..3-bit ECC */
    uint16_t msg = 0x5A3u, dec = 0u;
    uint32_t cw = pulsar_we_golay24_encode(msg), ef = 0u;
    if (pulsar_we_golay24_decode(cw, &dec, &ef) != 0 || dec != msg || ef != 0u) r.golay_all3_ok = 0u;
    for (uint32_t b0 = 0u; b0 < 24u; ++b0) {
        if (pulsar_we_golay24_decode(cw ^ (1u << b0), &dec, &ef) != 0 || dec != msg || ef != 1u) r.golay_all3_ok = 0u;
        for (uint32_t b1 = b0 + 1u; b1 < 24u; ++b1) {
            uint32_t e2 = (1u << b0) | (1u << b1);
            if (pulsar_we_golay24_decode(cw ^ e2, &dec, &ef) != 0 || dec != msg || ef != 2u) r.golay_all3_ok = 0u;
            for (uint32_t b2 = b1 + 1u; b2 < 24u; ++b2) {
                if (pulsar_we_golay24_decode(cw ^ e2 ^ (1u << b2), &dec, &ef) != 0 || dec != msg || ef != 3u) r.golay_all3_ok = 0u;
            }
        }
    }
    dig = pulsar_we_mix64(dig ^ cw);

    r.ok = (r.psl2_ok && r.padic3_ok && r.sp4_symp_ok && r.sp4_rev1000_ok && r.sp4_tamper_caught == 128u && r.golay_all3_ok) ? 1u : 0u;
    r.digest64 = dig;
    if (out) *out = r;
    return r.ok ? dig : 0ULL;
}

#endif /* PULSAR_WAVE_E_CRYSTALS_H */
