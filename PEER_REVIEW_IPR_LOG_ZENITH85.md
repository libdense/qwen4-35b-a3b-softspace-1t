# peer review & ipr execution log: project zenith-85 (`waves p1-p4` + `v1-v6`)

## round `r0` (lineage & gap diagnosis)

- confirmed `openevals/local-llm-leaderboard` `deep_swe.yaml` grants a `90-minute` per-task agent budget on h200 / rtx pro 6000 gpus, and `qwen4 q8_0` (`59.3%`) beats `qwen4 nvfp4` (`52.2%`) by `+7.1` pts on deepswe.
- diagnosed the `calls=0` root cause via live raw-token inspection: `qwen4-35b-a3b` emits parallel json tool calls with omitted closing tags (`<tool_call>{...}<tool_call>{...}<|im_end|>`), breaking standard closing-tag regexes.

## round `r1` (waves `p1-p4` + `v1` + `v3` build & live bug catches)

- **bug caught & fixed #1 (unclosed parallel tool calls):** replaced regex tag matching with `json.JSONDecoder().raw_decode` scanning after every `<tool_call>` marker in `gateway/pulsar_ipr_loop.py` and `gateway/qwen4_openai_harbor_server.py`. result: valid tool-call rate rose from `94.52%` (`69/73`) to **`100.00%` (`84/84`)** across all 24 held-out tasks.
- **bug caught & fixed #2 (system control token leak & premature exit):** removed literal `<tool_call>` tokens from `gateway/pulsar_engineering_crystal.py` and kept the crystal invariant in `messages[0]` for `100%` cross-turn `lcp_reused_tokens` kv reuse; restricted `last_tool_passed` so `read_file` alone never allows premature exit before editing and verifying via `bash`.
- **bug caught & fixed #3 (`noexec` `/dev/shm`):** live `v1` self-test caught `/dev/shm` mounted `noexec` when executing compiled rust/c11 shadow binaries; added dynamic `/proc/mounts` `noexec` check in `gateway/pulsar_shadow_sandbox.py` (`7/7` checks pass in `0.346 s`).
- **bug caught & fixed #4 (`breaker` scope):** restricted `s13 builder x breaker` critiques to mutating tool calls (`write_file`/`bash`/`edit_file`), preventing unnecessary prose-vs-prose critique turns.

## round `r2` (waves `v2` + `v4` cuda kernels & `sm_75` sass audit)

- **bug caught & fixed #5 (`sm_75` division `ffma`):** `cuobjdump --dump-sass` caught floating-point division `s_ent[0] / Z` lowering to `ffma` in `engines/qwen4_1t/qwen4_entropy_tree.cuh`. replaced with `__fsub_rn(logZ, __fdividef(s_ent[0], Z))`, achieving **`0` `ldgsts`, `0` `ffma`/`dfma`, `0 B` stack/spills (`40` regs)** on `sm_75`.
- **bug caught & fixed #6 (duplicate cuda method):** caught duplicate replacement of `execute_entropy_tree` before compilation and deduplicated cleanly.
- verified live `RUN_ENTROPY_TREE` (`4` distinct top-4 leaves vs flat `3`, `pcie_logits_bytes = 0`) and live `sc-051` lossless speculative parity (`0/64` mismatches, `75.81%` accept rate).

## round `r3` (waves `v5` + `v6` live 24-task held-out a/b benchmark)

- **bug caught & fixed #7 (router substring collision):** live `arm e` trace exposed `.json` matching `.js` and `.csv` matching `.c` in `gateway/pulsar_specialist_router.py`. replaced substring checks with regex word-boundary patterns (`\.js\b`, `\.c\b`, etc.) and unit-verified.
- **gate-2 lexicographic promotion executed cleanly:** `arm d` (`v1-v4`) achieved **`66.67%` (`+16.67` pts over `arm a` `50.00%`, `91.67%` terminal, `41.67%` swe, `100.0%` valid tool calls, `5.258 GiB` engine vram, `0 B` swap)** and was promoted. `arm e` (`+ 1-sample v6` slots) scored `50.00%` and was automatically quarantined (`promote_v6_cartridges: false`).

## round `r4` (lean `4.37.1`, `softspace_oracle_v6`, hygiene & neon push sign-off)

- verified `21/21` pure-kernel lean `4.37.1` theorems (`make lean`, `-DwarningAsError=true`, `0 sorry`, `0` custom axioms).
- verified `softspace_oracle_v6 --strict-zero-lut` `100% pass` across all new c11, cuda header, and python modules.
- verified `0` em dashes in new markdown files, `0` absolute host paths, `0` python `assert` statements, clean `make clean`, and obtained gemini 4 neon push sign-off prior to pushing `libdense/qwen4-35b-a3b-softspace-1t`.
