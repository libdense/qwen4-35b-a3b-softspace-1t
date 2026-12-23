# peer review & ipr refinement log: project zenith-85 v2/v3 (`waves z1-z4` + `s1-s5`)

## round-by-round ipr evolution (`r0 -> r4`)

- **r0 (telemetry audit & formal spine):** diagnosed all `7` arm d v1 swe failures from `receipts/wave_v6_zenith85_ab_eval.json` (`6/7` premature turn-2/3 stops, `shadow_repairs = 0`, `96.6%` over-forking `14,378` vs `510` steps, and missing `--expert-q8` flag in `qwen4_openai_harbor_server.py` / `bench_v2_v4_silicon.py`). proved `8` new pure-kernel lean `4.37.1` theorems across `Qwen4Zenith85V2Proofs.lean` and `Qwen4Zenith85V3Proofs.lean` (`29/29` repo total, `0 sorry`, `0` custom axioms).
- **r1 (waves `z1-z4` & live silicon catch):** implemented premature-stop guard (`has_mutated` + `verified_after_mutation` + `can_conclude`), rust lifetime-aware delimiter check, `edit_file` surgical patching, multi-file c11 shadow sandbox, selective turn forking, and explicit `--expert-q8`. live silicon run caught:
  1. true `q8` mode prints `"expert_quant": "q8"` and achieves **`1.249x-1.352x` live `sc-051` speedup** (`5.249 -> 6.556 tok/s`, `37` exact prefix tokens, `5.322 GiB` vram).
  2. arm f (`z1-z3`) immediately jumped live held-out swe from `41.67%` to **`10/11` (`90.91%`)** before pausing to implement `s1-s5` speed levers.
- **r2 (waves `s1` + `s5` zero-token silicon mutator & invariant vault):** built freestanding `8,256 B` l1d `ScMutArena8K` (`sc_patch_mutator.{h,c}`), wired `silicon_mutate_and_repair()` (`13/13` shadow self-tests pass in `0.899 s`), and built `context_vault_patterns.py` (`18.3 us` `o(1)` lookup, `0` contamination hits).
- **r3 (waves `s2` + `s4` cross-task moe batching & `1.63x` gpu discovery):** implemented `RUN_MULTI_TASK` with per-task `d_pos_b` rope & q8 kv kernels (`kernel_partial_rope_batch_pos`, `kernel_quantize_kv_step_q8_batch_pos`, `kernel_gqa_attn_step_gated_q8_batch_pos`) and `4x` strided entropy probing. live `NC-CROSS-TASK-ISOLATION` caught and fixed:
  1. duplicate edit definition in `qwen4_swarm_cuda.cu` (deduplicated before compile).
  2. `--cpu-cold` 5-core bottleneck on `b >= 4` batched waves: dropping `--cpu-cold` lifted `RUN_MULTI_TASK b=4` from `26.79` to **`43.48 tok/s`** (`3.32x` vs prior `13.10 tok/s` solo) and confirmed `nc_cross_task_isolation_zero_bleed = true` (`48, 8, 42, 48` exact prefixes).
- **r4 (wave `s3` full live 24-task shootout & gate-2 da'at sign-off):** executed `run_zenith_v3_batched_ab.py` (`b_tasks = 6` batched `q4` -> `q8 + sc-051` tail escalation) achieving **`95.84%` (`23/24`)** (`100.0%` terminal `12/12`, `91.67%` swe `11/12`, `87.5%` `q8` compute saved, `2.90x` tier-3 speedup, `1.738x` total funnel speedup, `0` cjk leaks, `0 B` swap, `0` rewind errors).

## gate-1 & gate-2 checklist

- [x] `make pulsar cuda` (`gcc -Wall -Wextra -Werror -ffp-contract=off`, `nvcc --fmad=false`) clean build, `0` warnings.
- [x] `sm_75` sass verified: `0` `ldgsts`, `0` `ffma`/`dfma`, `0 B` stack/spills (`40` regs).
- [x] `make lean` (`lean -DwarningAsError=true`): **`29/29` theorems pass**, `0 sorry`, `0` custom axioms, `0 native_decide`.
- [x] `softspace_oracle_v6 --strict-zero-lut`: `100% pass` (`purity=1.0`, `v=[]`, `bn=[]`) on all new/modified files.
- [x] static hygiene: `0` em dashes in new docs, `0` absolute host paths, `0` python `assert` statements (`python3 -B -O`).
- [x] `make clean` verified; ready for local commit and optional push sign-off.
