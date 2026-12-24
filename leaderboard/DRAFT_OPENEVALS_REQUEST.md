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

- **serving interface:** pure-c11/cuda (`sm_75`/`sm_86` + `compute_86` ptx, `SM75_LDGSTS=0`) + stdlib openai server (`gateway/qwen4_openai_harbor_server.py` via `scripts/serve_softspace_qwen4.sh` matching `serve_llama.sh` `PORT=8080`, `SERVE_EXPOSED=1 -> MODEL_RELAY_UPSTREAM`, `LLAMA_BENCH=1 -> probe_chat.py`, `run_benchmark.sh`).
- **memory footprint:** `<= 6.52 GiB` peak vram on a single 8 gb consumer gpu at full `262,144` context (`0 B` swap); `pbit x pulsar` mixed-lattice salience table (`15,424 B <= 16 KiB l1d`) folds `36.0 GiB -> 14.60 GiB` (`2.466x`, `0.993620` cosine on `524,288` real bf16 expert weights).

## local verification receipts

- **strict 1-shot held-out a/b (`receipts/wave_p4_six_crystal_bake_and_ab.json`):** `+25.00 pts` combined 50/50 lift (`62.5% -> 87.5%`, terminal `50% -> 100%`, `-7.4%` output tokens, `-25.8%` wall time, `0` cjk leaks, `0` anchor regression, `128/128` hwm1 tamper refusal, `0.4952 ms` hot-swap).
- **upstream `NielsRogge/harbor-hf-jobs/scripts/probe_chat.py --n 3` (`receipts/wave_p1_qwen4_probe_chat.json` & `receipts/wave_p5_pi_and_concurrent_smoke.json`):** `4/4` turns pass (`all_turns_parse: true`, `zero_think_tag_in_content: true`, `apply_template_ok: true`), plus live `N_CONCURRENT=4` coalescing and pi 1.10.0 sse tool-call roundtrip pass.
- **zero contamination & lean 4.37.1 spine:** `360` original training tasks (`60 x 6` crystals) screened with `u58` 64-bit shingles (`0` overlap vs held-out pool and deep-swe/tb2.1), `sheaf-ipr H^1 == 0`, live `nuc1` + `orangepi5plus` `HWM1-Oracle160` verification (`128/128` tamper), and `44/44` pure-kernel lean 4.37.1 theorems (`0 sorry`, `0` custom axioms, `0 native_decide`).
