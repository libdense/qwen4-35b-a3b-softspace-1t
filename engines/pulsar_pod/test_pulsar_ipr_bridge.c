#include "pulsar_ipr_bridge.h"

#include <stdio.h>
#include <string.h>

int main(void) {
    uint32_t tamper_caught = 0u, slab_bytes = 0u;
    if (pulsar_ipr_verify_bridge(&tamper_caught, &slab_bytes) != 0) {
        fprintf(stderr, "FAIL: pulsar_ipr_verify_bridge\n");
        return 1;
    }

    /* Case 1: Consensus fast-exit (branches 0 and 2 agree) */
    PulsarIprInput64 in1;
    memset(&in1, 0, sizeof(in1));
    in1.action_hash[0] = 0x1111222233334444ULL;
    in1.action_hash[1] = 0xaaaa555566667777ULL;
    in1.action_hash[2] = 0x1111222233334444ULL;
    in1.action_hash[3] = 0x0ULL;
    in1.silicon_score[0] = 90;
    in1.silicon_score[1] = 95;
    in1.silicon_score[2] = 90;
    in1.silicon_score[3] = 0;
    in1.valid_mask[0] = 1u;
    in1.valid_mask[1] = 1u;
    in1.valid_mask[2] = 1u;
    in1.valid_mask[3] = 0u;
    in1.ticks = 8u;

    PulsarIprDecision64 d1;
    if (pulsar_ipr_settle_4(&in1, &d1) != 0) return 2;
    if (d1.decision_mode != PULSAR_IPR_MODE_FAST_EXIT_N3A_0 || d1.winner_idx != 0u ||
        d1.consensus_votes != 2u || d1.rewind_errors != 0u || d1.pbit_slab_bytes != 237600u) {
        fprintf(stderr, "FAIL case1 mode=%u win=%u votes=%u rew=%u\n",
                d1.decision_mode, d1.winner_idx, d1.consensus_votes, d1.rewind_errors);
        return 3;
    }

    /* Case 2: Disagreement -> Builder x Breaker critique */
    PulsarIprInput64 in2 = in1;
    in2.action_hash[2] = 0x9999888877776666ULL;
    PulsarIprDecision64 d2;
    if (pulsar_ipr_settle_4(&in2, &d2) != 0) return 4;
    if (d2.decision_mode != PULSAR_IPR_MODE_BREAKER_CRITIQUE || d2.winner_idx != 1u ||
        d2.runner_up_idx != 0u || d2.rewind_errors != 0u) {
        fprintf(stderr, "FAIL case2 mode=%u win=%u run=%u\n",
                d2.decision_mode, d2.winner_idx, d2.runner_up_idx);
        return 5;
    }

    /* Case 3: Negative control - 0 valid branches -> tool-format recovery */
    PulsarIprInput64 in3;
    memset(&in3, 0, sizeof(in3));
    in3.silicon_score[2] = 15;
    in3.ticks = 8u;
    PulsarIprDecision64 d3;
    if (pulsar_ipr_settle_4(&in3, &d3) != 0) return 6;
    if (d3.decision_mode != PULSAR_IPR_MODE_RECOVERY_NEEDED || d3.valid_count != 0u ||
        d3.rewind_errors != 0u) {
        fprintf(stderr, "FAIL case3 mode=%u valid=%u\n", d3.decision_mode, d3.valid_count);
        return 7;
    }

    printf("{\"status\":\"PASS\",\"wave\":\"P1\",\"pbit_slab_bytes\":%u,\"hwm_arena_bytes\":%u,"
           "\"tamper_caught\":%u,\"rewind_errors\":%u,\"momentum_errors\":%u,\"phase_errors\":%u,"
           "\"case1_mode\":%u,\"case2_mode\":%u,\"case3_mode\":%u,\"trajectory_hash\":\"0x%016llx\"}\n",
           d1.pbit_slab_bytes, d1.hwm_arena_bytes, tamper_caught,
           d1.rewind_errors + d2.rewind_errors + d3.rewind_errors,
           d1.momentum_errors, d1.phase_errors,
           d1.decision_mode, d2.decision_mode, d3.decision_mode,
           (unsigned long long)d1.trajectory_hash);
    return 0;
}
