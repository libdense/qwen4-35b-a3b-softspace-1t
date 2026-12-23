#ifndef PULSAR_IPR_BRIDGE_H
#define PULSAR_IPR_BRIDGE_H

/*
 * pulsar_ipr_bridge.h - Freestanding ISO C11 bridge coupling the 237,600 B
 * pulsar nested kinetic pod engine (SL(2, Z/65521Z) phase resonance, n3a = 0
 * vacuum sleep, bit-exact N5 rewind) to Qwen4 B=4 parallel HyperFactored-IPR
 * test-time branch selection and Builder x Breaker collapse.
 *
 * Strict ISO C11 (-Wall -Wextra -Werror -ffp-contract=off), zero hot malloc,
 * zero LUT bloat, clean under SoftspaceOracle v6 --strict-zero-lut.
 */

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PULSAR_IPR_MODE_RECOVERY_NEEDED   0u
#define PULSAR_IPR_MODE_FAST_EXIT_N3A_0   1u
#define PULSAR_IPR_MODE_SINGLE_SURVIVOR   2u
#define PULSAR_IPR_MODE_BREAKER_CRITIQUE  3u

typedef struct {
    uint64_t action_hash[4];
    int32_t  silicon_score[4];
    uint32_t valid_mask[4];
    uint32_t ticks;
    uint32_t reserved;
} PulsarIprInput64;

_Static_assert(sizeof(PulsarIprInput64) == 72, "PulsarIprInput64 exact layout");

typedef struct {
    uint32_t winner_idx;
    uint32_t runner_up_idx;
    uint32_t decision_mode;
    uint32_t valid_count;
    uint32_t consensus_votes;
    uint32_t pbit_slab_bytes;
    uint32_t hwm_arena_bytes;
    uint32_t rewind_errors;
    uint32_t momentum_errors;
    uint32_t phase_errors;
    uint32_t quiet_sleep_checks;
    uint32_t collision_events;
    uint64_t trajectory_hash;
    uint64_t imp9_seal_lo;
} PulsarIprDecision64;

_Static_assert(sizeof(PulsarIprDecision64) == 64, "PulsarIprDecision64 must be 64 B");

int32_t pulsar_ipr_settle_4(const PulsarIprInput64 *in, PulsarIprDecision64 *out);
int32_t pulsar_ipr_verify_bridge(uint32_t *tamper_caught_out, uint32_t *slab_bytes_out);

#ifdef __cplusplus
}
#endif

#endif /* PULSAR_IPR_BRIDGE_H */
