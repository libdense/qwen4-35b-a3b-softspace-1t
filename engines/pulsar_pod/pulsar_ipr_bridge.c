#include "pulsar_ipr_bridge.h"
#include "include/pulsar.h"

#include <string.h>

static uint32_t mix_u32(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return (uint32_t)(x & 0xffffffffu);
}

int32_t pulsar_ipr_settle_4(const PulsarIprInput64 *in, PulsarIprDecision64 *out) {
    if (!in || !out) return -1;
    memset(out, 0, sizeof(*out));

    uint32_t valid_count = 0u;
    uint32_t votes[4] = {0u, 0u, 0u, 0u};
    int32_t eff_score[4] = {0, 0, 0, 0};

    for (uint32_t i = 0u; i < 4u; ++i) {
        if (in->valid_mask[i] != 0u) {
            valid_count++;
            for (uint32_t j = 0u; j < 4u; ++j) {
                if (in->valid_mask[j] != 0u && in->action_hash[i] == in->action_hash[j]) {
                    votes[i]++;
                }
            }
            eff_score[i] = in->silicon_score[i] + (int32_t)(votes[i] * 20u);
        } else {
            eff_score[i] = -1000000;
        }
    }

    /* Seed the 237,600 B constant-slab pulsar kinetic pod from branch digests */
    uint32_t w0 = mix_u32(in->action_hash[0] ^ ((uint64_t)in->valid_mask[0] << 32));
    uint32_t w1 = mix_u32(in->action_hash[1] ^ ((uint64_t)in->valid_mask[1] << 32));
    uint32_t w2 = mix_u32(in->action_hash[2] ^ ((uint64_t)in->valid_mask[2] << 32));
    uint32_t w3 = mix_u32(in->action_hash[3] ^ ((uint64_t)in->valid_mask[3] << 32));
    uint32_t ticks = (in->ticks >= 1u && in->ticks <= 64u) ? in->ticks : 8u;

    if (pulsar_birth(PULSAR_MODE_HOSTED, w0, w1, w2, w3, 5u, 7u, 4u, 8u) != 0) {
        return -2;
    }

    uint64_t traj_hash = pulsar_step_pod(ticks);
    uint32_t rew_errs = pulsar_rewind_pod(ticks);
    pulsar_pod_status_t *st = pulsar_pod_status();

    out->valid_count = valid_count;
    out->pbit_slab_bytes = pulsar_resident_slab_bytes();
    out->hwm_arena_bytes = pulsar_hwm_arena_bytes();
    out->rewind_errors = rew_errs + (st ? st->rewind_errors : 0u);
    out->momentum_errors = st ? st->momentum_errors : 0u;
    out->phase_errors = st ? st->phase_errors : 0u;
    out->quiet_sleep_checks = st ? st->quiet_sleep_checks : 0u;
    out->collision_events = st ? st->collision_events : 0u;
    out->trajectory_hash = traj_hash;
    out->imp9_seal_lo = st ? st->imp9_seal_lo : 0ULL;

    if (valid_count == 0u) {
        /* Pick highest raw silicon score even if tool-call recovery is needed */
        uint32_t best = 0u;
        for (uint32_t i = 1u; i < 4u; ++i) {
            if (in->silicon_score[i] > in->silicon_score[best]) best = i;
        }
        out->winner_idx = best;
        out->runner_up_idx = (best == 0u) ? 1u : 0u;
        out->decision_mode = PULSAR_IPR_MODE_RECOVERY_NEEDED;
        out->consensus_votes = 0u;
        return 0;
    }

    /* Select highest-scoring valid branch (tie-break favors greedy branch 0) */
    uint32_t best = 0u;
    int32_t best_sc = -2000000;
    for (uint32_t i = 0u; i < 4u; ++i) {
        if (in->valid_mask[i] != 0u && eff_score[i] > best_sc) {
            best_sc = eff_score[i];
            best = i;
        }
    }

    /* Find highest-scoring distinct valid runner-up for Builder x Breaker */
    uint32_t runner = best;
    int32_t runner_sc = -2000000;
    uint32_t distinct_valid = 0u;
    for (uint32_t i = 0u; i < 4u; ++i) {
        if (in->valid_mask[i] != 0u) {
            if (in->action_hash[i] != in->action_hash[best]) {
                distinct_valid++;
                if (eff_score[i] > runner_sc) {
                    runner_sc = eff_score[i];
                    runner = i;
                }
            }
        }
    }

    out->winner_idx = best;
    out->runner_up_idx = runner;
    out->consensus_votes = votes[best];

    if (votes[best] >= 2u) {
        out->decision_mode = PULSAR_IPR_MODE_FAST_EXIT_N3A_0;
    } else if (distinct_valid == 0u) {
        out->decision_mode = PULSAR_IPR_MODE_SINGLE_SURVIVOR;
    } else {
        out->decision_mode = PULSAR_IPR_MODE_BREAKER_CRITIQUE;
    }
    return 0;
}

int32_t pulsar_ipr_verify_bridge(uint32_t *tamper_caught_out, uint32_t *slab_bytes_out) {
    pulsar_selftest_report_t *rep = pulsar_selftest(100u);
    if (!rep || rep->passed == 0u) return -1;
    uint32_t caught = rep->fold_tamper_rejected + rep->pbit_tamper_rejected + rep->hwm_tamper_rejected;
    uint32_t tested = rep->fold_tamper_tested + rep->pbit_tamper_tested + rep->hwm_tamper_tested;
    if (tamper_caught_out) *tamper_caught_out = caught;
    if (slab_bytes_out) *slab_bytes_out = rep->pbit_slab_bytes;
    if (caught != tested || rep->pbit_slab_bytes != PULSAR_PBIT_SLAB_EXPECTED) return -2;
    if (rep->rewind_errors != 0u || rep->momentum_errors != 0u || rep->phase_errors != 0u) return -3;
    return 0;
}
