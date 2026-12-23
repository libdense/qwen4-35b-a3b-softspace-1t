/*
 * sc_patch_mutator.c - Wave S1 Zero-Token SwarmChamber L1d Mutation Arena Implementation.
 * Zero heap allocations, zero LUT arrays, 0 FMA, <= 8,256 B L1d resident.
 */

#include "sc_patch_mutator.h"
#include <string.h>

void sc_mut_arena_init(ScMutArena8K* arena) {
    if (!arena) return;
    memset(arena, 0, sizeof(*arena));
    arena->winner_idx = 0xFFFFFFFFu;
}

int32_t sc_mut_arena_offer(ScMutArena8K* arena, uint64_t patch_hash, uint32_t rule_id,
                           uint32_t line_no, int32_t priority_bp, uint8_t lang_id) {
    if (!arena || arena->count >= SC_MUT_MAX_SLOTS) return -1;

    /* O(1) 128-bit Bloom pre-screen + exact duplicate check (0 false negatives) */
    uint32_t b0 = (uint32_t)(patch_hash & 63u);
    uint32_t b1 = (uint32_t)((patch_hash >> 6u) & 63u);
    uint64_t m0 = 1ULL << b0;
    uint64_t m1 = 1ULL << b1;

    if ((arena->basin_mask_lo & m0) && (arena->basin_mask_hi & m1)) {
        for (uint32_t i = 0u; i < arena->count; ++i) {
            if (arena->slots[i].patch_hash == patch_hash) {
                arena->dedup_skips += 1u;
                return -2; /* N3a = 0 vacuum duplicate skip */
            }
        }
    }

    uint32_t idx = arena->count++;
    ScMutPatch64* s = &arena->slots[idx];
    s->patch_hash  = patch_hash;
    s->rule_id     = rule_id;
    s->line_no     = line_no;
    s->priority_bp = priority_bp;
    s->n3a_trit    = 1u; /* active candidate */
    s->lang_id     = lang_id;
    s->flags       = 0u;
    arena->basin_mask_lo |= m0;
    arena->basin_mask_hi |= m1;
    arena->active_count  += 1u;
    return (int32_t)idx;
}

int32_t sc_mut_arena_mark_winner(ScMutArena8K* arena, uint32_t slot_idx) {
    if (!arena || slot_idx >= arena->count) return -1;
    arena->slots[slot_idx].n3a_trit = 2u; /* Da'at-certified shadow winner */
    arena->winner_idx = slot_idx;
    return 0;
}
