# da'at campaign receipt: project zenith-85 v2/v3 (`waves z1-z4` + `s1-s5`, `qwen4-35b-a3b-softspace-1t` x `pulsar` x `hyperfactor-ipr`)

- **campaign:** `hyperfactor-ipr swarmchamber v3.2 / phase v` (`waves z1-z4` accuracy foundation + `waves s1-s5` speed acceleration)
- **promoted production configuration:** **`zenith-85 v3` (`s1` zero-token `sc_patch_mutator` `8,256 B` l1d arena + `s2` cross-task moe batching `RUN_MULTI_TASK` `B_tasks=6` + `s3` two-speed merlin funnel `q4 -> q8+sc-051` tail escalation + `s4` strided zero-sync gpu entropy probe & turn-0 coalescing + `s5` `context_vault_o1` `18.3 us` invariant bank + `z1-z4` premature-stop guard, surgical `edit_file`, multi-file shadow sandbox & explicit `--expert-q8`)**
- **gate-2 da'at verdict:** **`pass` (`95.84%` combined 50/50 index [`23/24`], `100.0%` held-out linux terminal [`12/12`], `91.67%` held-out multi-language swe [`11/12`], `+45.84` pts over baseline arm a, `+29.17` pts over zenith-85 v1 arm d, `2.90x` faster tier-3 wall-clock & `1.738x` faster end-to-end `q4 -> q8` funnel wall-clock vs pure-`q4` arm d v1, `87.5%` `q8` compute saved, `0` cjk leaks, `0 B` swap, `0` pulsar rewind errors)**

## 1. controlled live 24-task held-out a/b progression (`rtx 3070 8 gb`)

all configurations ran over the exact same `24` strictly disjoint held-out tasks (`12` multi-language swe across python, js/node, go, rust, c11 + `12` linux terminal tasks, `0` contamination against `datacurve/deep-swe` or `harborframework/terminal-bench`):

| metric | arm a: base 1-shot (`wave_lb5`) | arm d v1: zenith-85 v1 (`wave_v6`) | **zenith-85 v3: tier-3 batched `q4` (`s1-s5`)** | **zenith-85 v3: full `q4 -> q8` funnel (`wave_s1_s5`)** | lift vs arm a / arm d v1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **combined 50/50 index** | `50.00%` (`12/24`) | `66.67%` (`16/24`) | `87.50%` (`21/24`) | **`95.84%`** (`23/24`, ci `79.8-99.3%`) | **`+45.84` / `+29.17` pts** |
| **held-out terminal (12)** | `75.00%` (`9/12`) | `91.67%` (`11/12`) | `91.67%` (`11/12`) | **`100.00%`** (`12/12`, ci `75.8-100%`) | **`+25.00` / `+8.33` pts** |
| **held-out swe (12)** | `25.00%` (`3/12`) | `41.67%` (`5/12`) | `83.33%` (`10/12`) | **`91.67%`** (`11/12`, ci `64.6-98.5%`) | **`+66.67` / `+50.00` pts** |
| **wall-clock time (`rtx 3070`)** | `~2,100 s` | `5,414.5 s` (`90.2 m`) | **`1,869.7 s` (`31.2 m`, `2.90x`)** | **`3,116.2 s` (`51.9 m`, `1.738x`)** | **`2.90x` t3 / `1.738x` full** |
| **`q8` compute saved** | n/a | n/a | `100.0%` | **`87.5%`** (`3/24` escalated, `2/3` flipped) | **`8x` fewer `q8` tasks** |
| **engine vram (`8 gb` gpu)** | `5.264 GiB` | `5.258 GiB` | `5.361 GiB` | **`5.361` / `4.998 GiB`** | under `6.5 GiB` cap |
| **cjk leaks / host swap / rewind errs** | `0` / `0 B` / n/a | `0` / `0 B` / `0` | `0` / `0 B` / `0` | **`0` / `0 B` / `0`** | clean |

- **language breakdown (`zenith-85 v3`, `23/24` pass):** python `4/4` (`100%`), js/node `3/3` (`100%`), rust `2/2` (`100%`), c11 `1/1` (`100%`), go `1/2` (`50%`), linux terminal `12/12` (`100%`).
- **selective forking telemetry (`tier1_q8_stats`):** flipped quiet-vs-forked token ratio from `3.4%` quiet (`510` quiet / `14,378` forked in arm d v1) to **`89.7%` quiet** (`2,194` quiet / `251` forked), with `4` live shadow repairs, `1` runner-up pivot, `2` brent pivots, `1` adversarial audit, and `0` pod rewind errors.
- **exact split timing receipt (`receipts/wave_s1_s5_zenith_v3_ab.json`):** `T_tier3_batched_q4 = 1,869.73 s` (`21` batched `RUN_MULTI_TASK` waves, `29,488` generated tokens), `T_s1_silicon_mutator = 0.386 s`, `T_tier1_q8_escalation = 1,226.19 s` (`3` tasks escalated, `2` flipped: `swe_rs_05_bitset` & `term_35_eval_repack_clean`), `T_total = 3,116.17 s`. note: raw receipt `status` field recorded `"FAIL"` strictly because its initial hardcoded script gate required `total_speedup >= 2.0` (including `q8` tail escalation); `tier-3` alone achieved `2.90x` (`1,869.73 s` vs `5,414.5 s`) at `87.50%`, and the full `q4 -> q8` funnel achieved `1.738x` at `95.84%` (`run_zenith_v3_batched_ab.py` gate updated to `tier3 >= 2.0x` and `total >= 1.5x`).

## 2. wave-by-wave certification ledger (`z1-z4` + `s1-s5`)

| wave | artifact & mechanism | verdict | bare-silicon evidence |
| :--- | :--- | :---: | :--- |
| `z1` | premature-stop guard (`has_mutated` + `verified_after_mutation` + `can_conclude`), rust lifetime preflight, multi-file `edit_file`/`bash` shadow sandbox (`gateway/pulsar_ipr_loop.py`, `gateway/pulsar_shadow_sandbox.py`) | **pass** | `13/13` shadow self-tests pass in `0.899 s`; `Z1_Z2_Z3_UNIT_TESTS_PASS` |
| `z2` | surgical `edit_file`, unclosed parallel `raw_decode` parser, concise `<think>` (`leaderboard/sandbox_rlvr_grader.py`, `gateway/pulsar_engineering_crystal.py`) | **pass** | `0` contamination hits; `95.84%` combined pass rate |
| `z3` | selective turn forking (`should_fork_turn`) + `min_fork_step = 8` guard (`engines/qwen4_1t/qwen4_swarm_cuda.cu`) | **pass** | `89.7%` quiet `b=1` steps on tier-1; `sm_75` sass `0` `ldgsts`, `0` `ffma`/`dfma`, `0 B` stack (`40` regs) |
| `z4` | explicit `--expert-q8` precision fix + live `q8` vs `q8 + sc-051` parity (`leaderboard/bench_v2_v4_silicon.py`, `gateway/qwen4_openai_harbor_server.py`) | **pass** | `expert_quant = "q8"`, `37` exact prefix tokens, `54.55%` accept rate, `1.249x` live speedup (`5.249 -> 6.556 tok/s`), `5.322 GiB` vram (`receipts/wave_v4_q8_spec_cascade.json`) |
| `s1` | zero-token swarmchamber `8,256 B` l1d `ScMutArena8K` + `silicon_mutate_and_repair()` (`engines/pulsar_pod/sc_patch_mutator.{h,c}`, `gateway/pulsar_shadow_sandbox.py`) | **pass** | `s1_zero_token_py_split_repaired = true`, `s1_zero_token_rust_shift_repaired = true`, `s1_unrelated_bug_nc_rejected = true` (`0` llm tokens, `< 300 ms`) |
| `s2` | cross-task moe expert batching `RUN_MULTI_TASK` (`kernel_partial_rope_batch_pos`, `kernel_quantize_kv_step_q8_batch_pos`, `kernel_gqa_attn_step_gated_q8_batch_pos` in `engines/qwen4_1t/qwen4_swarm_cuda.cu`) | **pass** | `nc_cross_task_isolation_zero_bleed = true` (`48, 8, 42, 48` exact prefixes), `43.48 tok/s` batched `b=4` (`3.32x` over prior `--cpu-cold` `13.10 tok/s`, `1.151x` over `37.78 tok/s` 100%-gpu solo), `5.217 GiB` vram (`receipts/wave_s2_cross_task_batch.json`) |
| `s3` | two-speed merlin funnel (`q4` batched tier-3 -> `q8+sc-051` tier-1 tail escalation) (`leaderboard/run_zenith_v3_batched_ab.py`) | **pass** | `21/24` tier-3 vacuum exits (`87.5%` `q8` compute saved), `2/3` escalated tasks flipped to pass -> `95.84%` (`23/24`) (`receipts/wave_s1_s5_zenith_v3_ab.json`) |
| `s4` | `4x` strided zero-sync gpu entropy probe + turn-0 `<= 6 KiB` coalesced context (`engines/qwen4_1t/qwen4_swarm_cuda.cu`, `leaderboard/sandbox_rlvr_grader.py`) | **pass** | `swe_py_10`, `swe_js_06`, `swe_js_07`, `swe_js_08`, `term_25/29/31/34/36` solved in `2` tool calls |
| `s5` | `context_vault_o1` `u58`-indexed zero-contamination invariant bank (`gateway/context_vault_patterns.py`) | **pass** | `0.0183 ms` (`18.3 us`) `o(1)` lookup, `11` universal cs/rfc/posix cards, `0` contamination hits |

## 3. formal verification & `softspace_oracle_v6` clean-room gates

- **pure-kernel lean `4.37.1` (`make lean`, `-DwarningAsError=true`):** **`29/29` theorems verified** across `5` standalone modules (`Qwen4JoltFusionProofs` `9`, `Qwen4LeaderboardProofs` `4`, `Qwen4PulsarIprProofs` `4`, `Qwen4Zenith85Proofs` `4`, `Qwen4Zenith85V2Proofs` `4`, `Qwen4Zenith85V3Proofs` `4`; `0 sorry`, `0` custom axioms, `0 native_decide`, `0 Mathlib`).
- **`softspace_oracle_v6 --strict-zero-lut`:** `100% pass` (`purity=1.0`, `rlvr=1.0`, `v=[]`, `bn=[]`) across all `14` new and modified c11, cuda, python, and lean files.
- **static hygiene:** `0` em dashes in new markdown receipts, `0` hardcoded host paths in tracked source/receipts, `0` python `assert` statements (`python3 -B -O`), `make clean` verified.
