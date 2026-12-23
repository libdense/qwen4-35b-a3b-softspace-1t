/*
 * sc_patch_mutator.h - Wave S1 Zero-Token SwarmChamber L1d Mutation Descriptor & N3a Filter
 *
 * Pure-softspace freestanding C11 header (<= 16 KiB L1d, 0 heap, 0 LUT bloat, 0 FMA).
 * Provides deterministic 64-byte POD mutation descriptors, N3a trit pruning (0 = vacuum/skip,
 * 1 = active candidate, 2 = verified winner), and SipARX-style 64-bit patch deduplication
 * so duplicate mutations never spawn redundant shadow-compile checks.
 */

#ifndef SC_PATCH_MUTATOR_H
#define SC_PATCH_MUTATOR_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SC_MUT_MAX_SLOTS 128u

/* Exact 64-byte cache-line-aligned POD mutation descriptor (AP-2 compliant). */
typedef struct {
    uint64_t patch_hash;
    uint32_t rule_id;
    uint32_t line_no;
    int32_t  priority_bp;
    uint8_t  n3a_trit;     /* 0 = vacuum/dedup skip, 1 = active, 2 = winner */
    uint8_t  lang_id;      /* 0=py, 1=js, 2=go, 3=rs, 4=c, 5=sh */
    uint16_t flags;
    uint8_t  reserved[40];
} ScMutPatch64;

/* 128 * 64 B + 64 B header = 8,256 B <= 16,384 B L1d (AP-1 compliant). */
typedef struct {
    ScMutPatch64 slots[SC_MUT_MAX_SLOTS];
    uint32_t count;
    uint32_t dedup_skips;
    uint32_t active_count;
    uint32_t winner_idx;
    uint64_t basin_mask_lo;
    uint64_t basin_mask_hi;
    uint8_t  pad[32];
} ScMutArena8K;

#ifndef __cplusplus
_Static_assert(sizeof(ScMutPatch64) == 64u, "ScMutPatch64 must be exactly 64 bytes");
_Static_assert(sizeof(ScMutArena8K) == 8256u, "ScMutArena8K must be 8256 bytes <= 16 KiB L1d");
#endif

void sc_mut_arena_init(ScMutArena8K* arena);
int32_t sc_mut_arena_offer(ScMutArena8K* arena, uint64_t patch_hash, uint32_t rule_id,
                           uint32_t line_no, int32_t priority_bp, uint8_t lang_id);
int32_t sc_mut_arena_mark_winner(ScMutArena8K* arena, uint32_t slot_idx);

#ifdef __cplusplus
}
#endif

#endif /* SC_PATCH_MUTATOR_H */
