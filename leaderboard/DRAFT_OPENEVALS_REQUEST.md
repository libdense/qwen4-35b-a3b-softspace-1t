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
- **naming note:** `-shadow` denotes offline pure-softspace fp32 `n4` shadow-master weight baking (exact 40-layer chain-rule backprop with `apex-100` stochastic rounding); under `--strict-openevals`, server-side shadow sandbox execution is disabled (`0` hidden retries, `1` forward pass per turn).

### track a: standard hf-jobs vllm / llama.cpp full-shard merged bf16 weights (`W_merged`)

- **base checkpoint:** `Qwen/Qwen4-35B-A3B` merged losslessly across all **33 safetensors shards** (`160/160` target bf16 weight matrices across all 40 layers x 4 input-side linear sites = `320` rank-16 lora tensors, `13,598,720` trained parameters):
  - site 0: `linear_attn.out_proj` (30 gated deltanet layers) & `self_attn.o_proj` (10 gqa layers) `[2048, 4096]`
  - site 1: `mlp.shared_expert.down_proj` (all 40 layers) `[2048, 512]`
  - site 2: `linear_attn.in_proj_qkv` (30 layers) & `self_attn.q_proj` (10 layers) `[8192, 2048]`
  - site 3: `mlp.gate` moe router (all 40 layers) `[256, 2048]`
- **exact merge verification (`receipts/wave_b6_track_a_full_shard_merge_package.json`):** `W_merged = bf16_rne(W_base + scale * (B @ A))`, `fp32` exactness self-test `max_abs_forward_err = 2.98e-06 < 1e-4`, `0` NaN, `0` Inf, `26/33` untouched shards bit-identical to upstream `Qwen/Qwen4-35B-A3B`, `model.safetensors.index.json` 100% preserved.
- **exact 40-layer training methodology (strictly zero contamination, `split_leak_count == 0`):**
  - trained locally on an 8 gb rtx 3070 via pure-softspace exact 40-layer reverse-mode chain-rule backprop (`bin/test_exact_bwd_40l_fp32` finite-diff verified `< 1.11e-5` across deltanet, gqa, rmsnorm, and top-8 moe router; `0.000e+00` cross-sequence leakage; `1.74e-15` `sc-049` crosstalk).
  - 3 iterative on-policy + six-crystal (`c1..c6`) + multi-turn recovery rounds (`292` fp32 adamw steps across `1,323` packed `t <= 512` bins, peak vram `6,774 MiB`, `0.0 MiB` swap), followed by `k = 6` `n5` lookahead selection (`qwen4_exact40l_r3_075x.mlora.hwm1`).
- **quantization protection:** `lm_head`, `embed_tokens`, `self_attn.*`, and `*.mlp.gate` routers locked at high precision (`FP8` / `Q8_0` / `UD-Q4_K_XL` profiles in `softspace/peft_adapter/quantization_plan.json`).

### track b: pure-softspace 8 gb consumer gpu pareto tier (`jolt`)

- **serving interface:** pure-c11/cuda `jolt` (`sm_75`/`sm_86` + `compute_86` ptx, `SM75_LDGSTS=0`, `CPU_FMA=0`) + stdlib openai server (`gateway/qwen4_openai_harbor_server.py` via `scripts/serve_softspace_qwen4.sh` matching `serve_llama.sh` `PORT=8080`, `SERVE_EXPOSED=1 -> MODEL_RELAY_UPSTREAM`, `LLAMA_BENCH=1 -> probe_chat.py`, `run_benchmark.sh`).
- **memory footprint & throughput (rtx 3070 8 gb, `0 B` swap):**
  - `6,536 MiB <= 6,800 MiB` peak vram during live wave p5 openevals smoke; `56.88 MiB` fixed `o(1)` kv cavity at full `262,144` context (`53,993`-token needle recall `PASS`).
  - measured throughput: `70.95 tok/s` (`B=4` q4 decode), `37.55 tok/s` (`B=1` warm), `23.87 tok/s` low-ram `io_uring` (`2.08 GiB` peak ram).

## local verification receipts (`qwen4_exact40l_r3_075x.mlora.hwm1`)

- **strict 1-shot 24-task held-out dual-mode certification (`receipts/wave_b5_overnight_exact40l_campaign.json` & `receipts/MORNING_OVERNIGHT_EXACT40L_REPORT.md`):**
  - **thinking mode (`enable_thinking=True`, `--think-cap 448`):** **`23/24 = 95.83%`** (`11/12 = 91.67%` swe including `swe_c_06_utf8_count`, **`12/12 = 100.0%` terminal**, `0` cjk leaks).
  - **non-thinking mode (`enable_thinking=False`):** **`20/24 = 83.33%`** (`+8.33 pts` vs base `18/24`, `+4.16 pts` vs prior `rlvr_v2` `19/24`; **swe `10/12 = 83.33%`, `+25.00 pts` vs base `7/12`**; `0` cjk leaks).
  - **anchors & integrity:** **`4/4` anchor preservation (`0` cjk)** (vs `3/4` on `rlvr_v2`), `128/128` 1-bit `hwm1` tamper refusal (`1.57 ms` hot-swap), `nc-poison` `n5` xor rollback `payload_memcmp_zero = true`, `53,993`-token `--kv-o1` needle recall `PASS`.
- **upstream `NielsRogge/harbor-hf-jobs/scripts/probe_chat.py --n 3` & pi 1.10.0 sse (`receipts/wave_b5_champion_p5_openevals_smoke.json`):** `4/4` turns parse (`23.54 s`, `zero_think_tag_in_content: true`, `apply_template_ok: true`), `N_CONCURRENT=4` burst `4/4` in `1.53 s` (`0` cjk), pi 1.10.0 sse multi-turn tool roundtrip `PASS`, peak vram `6,536 MiB`, `0 KiB` swap.
- **zero contamination & lean 4.37.1 spine:** `split_leak_count == 0` verified across all 48 train / 24 eval tasks + `360` original six-crystal tasks (`0` overlap with `datacurve/deep-swe` or `harborframework/terminal-bench-2.1`), `54/54` pure-kernel lean `4.37.1` theorems (`0 sorry`, `0` custom axioms, `0 native_decide`), and `SoftspaceOracle v6 --strict-zero-lut` `purity=1.0, v=[], bn=[]`.
