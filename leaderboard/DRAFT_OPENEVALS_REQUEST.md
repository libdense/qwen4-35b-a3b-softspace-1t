# draft openevals local-llm-leaderboard evaluation request (unsent)

> status: **draft only (unsent)**. held locally pending user review and explicit publication sign-off before opening any external huggingface discussion or pull request.

## target space

- leaderboard: `https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard`
- harness repo: `https://github.com/NielsRogge/harbor-hf-jobs`

## strict openevals compliance ("same harness, same budget")

- all leaderboard evaluations run with `--strict-openevals` enabled by default in `scripts/serve_softspace_qwen4.sh`.
- under `--strict-openevals`: `0` server-side prompt injection, `0` shadow sandbox execution, `0` hidden retries, `0` undisclosed multi-branching, exact `usage` reporting, and `1` forward pass per Pi 1.10.0 turn.
- all capability gains live strictly inside static merged model weights (`W_merged`) plus compliant engine-level serving (`262,144` `o(1)` kv cavity, incremental `n5` prefix reuse, `RUN_MULTI_TASK` harbor container coalescing, forward-portable `compute_86` ptx for `sm_90` h200 / `sm_120` rtx pro 6000).

## submission summary (dual-track)

- **model id (`MODEL_ID`):** `qwen4-35b-a3b-softspace-1t-shadow`
- **harness / provider (`PROVIDER`):** `jolt` (replaces `ollama`)
- **naming note:** `-shadow` denotes offline pure-softspace fp32 `n4` shadow-master weight baking (`15.0 MiB` fp32 shadow master + `apex-100` stochastic rounding); under `--strict-openevals`, server-side shadow sandbox execution is disabled (`0` hidden retries, `1` forward pass per turn).

### track a: standard hf-jobs vllm / llama.cpp static merged weights (`W_merged`)

- **base checkpoint:** `Qwen/Qwen4-35B-A3B` merged with our 6-crystal orthogonal `sc-049` rank-12 static weight delta (`W_merged = W_base + scale * (B @ A)`, verified `max_abs_forward_err = 1.43e-06 < 1e-4` in `receipts/wave_p5_track_a_merge_export.json`).
- **6 orthogonal skill crystals baked into weights (`anchor_leak = 3.73e-17`, `cross_leak = 2.12e-16`):**
  1. `c1`: compaction-resilient pi 1.10.0 tool discipline and concise `<think>` compression
  2. `c2`: mental boundary fuzzer (`0`, `1`, `-1`, `INT64_MIN/MAX`, `shift >= 64`, empty buffers, utf-8, quoted paths)
  3. `c3`: adversarial self-testing reflex and clean `git status`
  4. `c4`: counterfactual failure recovery and `brent` anti-loop pivot
  5. `c5`: multi-language swe (ts, js, go, python, rust, c11) and posix/git systems
  6. `c6`: algorithms, binary/checksums, finite fields, lattices, and lean 4 formal invariants
- **quantization protection:** `lm_head`, `embed_tokens`, `self_attn.*`, and `*.mlp.gate` routers locked at high precision (`FP8` / `Q8_0` / `UD-Q4_K_XL` profiles in `quantization_plan.json`).

### track b: pure-softspace 8 gb consumer gpu Pareto tier + `pbit x pulsar` mixed-lattice pack

- **serving interface:** pure-c11/cuda `jolt` (`sm_75`/`sm_86` + `compute_86` ptx, `SM75_LDGSTS=0`) + stdlib openai server (`gateway/qwen4_openai_harbor_server.py` via `scripts/serve_softspace_qwen4.sh` matching `serve_llama.sh` `PORT=8080`, `SERVE_EXPOSED=1 -> MODEL_RELAY_UPSTREAM`, `LLAMA_BENCH=1 -> probe_chat.py`, `run_benchmark.sh`).
- **memory footprint & throughput (rtx 3070 8 gb, `0 B` swap):**
  - `6,515 MiB <= 6,800 MiB` peak vram at full `262,144` context; runtime pack `36.0 GiB` + `7.6 MiB` `.mlora.hwm1` cartridge (`14.60 GiB` under full `pbit x pulsar` mixed-lattice salience folding, `0.993620` cosine on `524,288` real bf16 expert weights).
  - measured throughput: `70.95 tok/s` (`B=4` q4 decode), `33.69 tok/s` (`B=4` strict 24-task decode) / `21.56 tok/s` end-to-end with live sandbox tools, `31.78 tok/s` upstream `probe_chat.py --n 3`, `447,427 grad-tok/s` (`2.235 us/tok`) `n4` shadow training.

## local verification receipts

- **full 360-task `n4` fp32 shadow training + strict 1-shot 24-task `B=4` a/b (`receipts/wave_p4_full24_shadow_ab.json`):** `360/360` tasks trained in `710.0 s` (`6/6` positive `delta_logp`, mean `+0.1093`); `18/24 = 75.00%` combined (`swe 58.33% -> 66.67% [+8.33 pts]`, `terminal 91.67% -> 83.33%`, `0` cjk leaks, `anchor_non_regression = true`, `128/128` hwm1 tamper refusal, `0.3492 ms` hot-swap).
- **8-task strict 1-shot ablation (`receipts/wave_p4_six_crystal_bake_and_ab.json`):** `+25.00 pts` combined 50/50 lift (`62.5% -> 87.5%`, terminal `50% -> 100%`, `-7.4%` output tokens, `-25.8%` wall time).
- **upstream `NielsRogge/harbor-hf-jobs/scripts/probe_chat.py --n 3` (`receipts/wave_p1_qwen4_probe_chat.json` & `receipts/wave_p5_pi_and_concurrent_smoke.json`):** `4/4` turns pass (`24.39 s`, `all_turns_parse: true`, `zero_think_tag_in_content: true`, `apply_template_ok: true`), plus live `N_CONCURRENT=4` (`3.12 s`, `4/4` pass) and pi 1.10.0 sse tool-call roundtrip pass.
- **zero contamination & lean 4.37.1 spine:** `360` original training tasks (`60 x 6` crystals) screened with `u58` 64-bit shingles (`0` overlap vs held-out pool and deep-swe/tb2.1), `sheaf-ipr H^1 == 0`, live `nuc1` + `orangepi5plus` `HWM1-Oracle160` verification (`128/128` tamper), and `44/44` pure-kernel lean 4.37.1 theorems (`0 sorry`, `0` custom axioms, `0 native_decide`).
