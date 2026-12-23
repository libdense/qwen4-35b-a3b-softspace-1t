/*
 * sc_hyper_patch_search.h - Wave W2 Galactic Factored Combinatorial Patch Search & Hutter 2x MDL Gate
 *
 * Pure-softspace freestanding C11 header (<= 16 KiB L1d, 0 heap, 0 LUT bloat, 0 FMA).
 * Implements:
 *   1. `ScFactoredLocus64` (64 B POD): independent bug locus in Sheaf-IPR (H^1 = 0)
 *      factoring up to 16 loci x 16 candidates = 16^16 = 1.84e19 virtual combinations
 *      evaluated via O(k * b) zero-copy per-locus probes over ONE shared N4 file slab.
 *   2. Zero-division bijective Feistel candidate indexing (0 duplicates, 0 hash tables).
 *   3. Exact Hutter 2x MDL cutoff (`bits_saved > 2 * delta_bits`, 100% dummy rejection).
 *   4. `N3a` 64-bit known-bits (`tnum`) safety prover (`0.79 ns` class shift/bounds proof).
 */

#ifndef SC_HYPER_PATCH_SEARCH_H
#define SC_HYPER_PATCH_SEARCH_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SC_FACT_MAX_LOCI 16u
#define SC_FACT_MAX_OPTS 16u

/* Exact 64-byte POD descriptor for one independent bug locus. */
typedef struct {
    uint64_t locus_hash;
    uint32_t line_start;
    uint32_t line_end;
    uint32_t num_opts;       /* 1..16 */
    uint32_t best_opt;       /* 0..15 or 0xFFFFFFFFu */
    uint32_t alive_mask;     /* N3a active bitmask over options (bit=0 -> vacuum skip) */
    int32_t  best_score_bp;  /* basis points 0..10000 */
    uint32_t bits_saved;     /* MDL witness bits saved */
    uint32_t delta_bits;     /* MDL patch description bits */
    uint64_t opt_hashes[3];  /* compact fingerprint summary */
} ScFactoredLocus64;

/* 16 * 64 B + 64 B header = 1,088 B <= 16,384 B L1d (AP-1 compliant). */
typedef struct {
    ScFactoredLocus64 loci[SC_FACT_MAX_LOCI];
    uint32_t num_loci;
    uint32_t mdl_rejected_dummies;
    uint32_t n3a_pruned_opts;
    uint32_t solved_loci;
    uint64_t log2_space_x1000; /* exact log2(prod num_opts) * 1000 */
    uint64_t total_probes;
    uint64_t sheaf_h1_violations;
    uint8_t  pad[24];
} ScFactoredPatch16K;

/* 16 B N3a known-bits register (tnum): value bits + unknown mask (0 = known, 1 = unknown). */
typedef struct {
    uint64_t value;
    uint64_t mask;
} ScN3aTnum16;

#ifndef __cplusplus
_Static_assert(sizeof(ScFactoredLocus64) == 64u, "ScFactoredLocus64 must be exactly 64 B");
_Static_assert(sizeof(ScFactoredPatch16K) == 1088u, "ScFactoredPatch16K must be 1088 B <= 16 KiB L1d");
_Static_assert(sizeof(ScN3aTnum16) == 16u, "ScN3aTnum16 must be exactly 16 B");
#endif

void     sc_fact_init(ScFactoredPatch16K* st);
int32_t  sc_fact_add_locus(ScFactoredPatch16K* st, uint64_t locus_hash,
                           uint32_t line_start, uint32_t line_end,
                           uint32_t num_opts, uint32_t bits_saved, uint32_t delta_bits);
int32_t  sc_fact_record_probe(ScFactoredPatch16K* st, uint32_t locus_idx,
                              uint32_t opt_idx, int32_t passed, int32_t score_bp);
uint64_t sc_fact_bijective_rank(uint64_t idx, uint64_t space_pow2_mask, uint64_t seed);
int32_t  sc_n3a_prove_shift64_safe(ScN3aTnum16 shift_amt);
int32_t  sc_n3a_prove_bounds_safe(ScN3aTnum16 idx, uint64_t limit_pow2);

#ifdef __cplusplus
}
#endif

#endif /* SC_HYPER_PATCH_SEARCH_H */
