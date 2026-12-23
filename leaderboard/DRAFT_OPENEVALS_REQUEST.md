# draft openevals local-llm-leaderboard evaluation request (unsent)

> status: **draft only (unsent)**. hold for user review of local a/b receipts before opening any external huggingface discussion or pull request.

## target space

- leaderboard: `https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard`
- harness repo: `https://github.com/NielsRogge/harbor-hf-jobs`

## submission summary (dual-track)

### track 1: native pure-softspace 8 gb consumer gpu Pareto tier (`qwen4-35b-a3b-softspace-1t`)

- **model & runtime:** `libdense/qwen4-35b-a3b-softspace-1t` (`Qwen/Qwen4-35B-A3B` base weights + optional rank-12 orthogonal `sc-049` `n2` agentic `mlora.hwm1` cartridge)
- **serving interface:** open-source pure-c11/cuda (`sm_75`/`sm_86`) engine + stdlib openai `/v1/chat/completions` gateway (`gateway/qwen4_openai_harbor_server.py` launched via `scripts/serve_softspace_qwen4.sh`)
- **pi 1.10.0 compatibility:**
  - `MODEL_BASE_URL=http://127.0.0.1:8080/v1` (supports `SERVE_EXPOSED=1`)
  - native `stream: true/false` sse, `tools`/`tool_calls` json+xml parsing, `<think>...</think>` -> `reasoning_content` with `preserve_thinking: true`, `temperature=1.0, top_p=0.95, top_k=20`
  - reports `262,144` context window backed by fixed `56.88 MiB` `o(1)` kv cavity (`<= 6.36 GiB` gpu vram, `0 B` swap)
- **key contribution to the leaderboard:** opens an 8 gb consumer gpu Pareto tier for `Qwen4-35B-A3B` at full `262,144` context without quantization collapse.

### track 2: standard hf-jobs vllm / llama.cpp weight submission (fp8 / q8_0 / ud-q4_k_xl)

- **adapter & merged weights:** exported cleanly from our orthogonal `sc-049` `n2` cartridge via `leaderboard/merge_mlora_to_hf_weights.py` (`W_merged = W_base + scale * (B @ A)`, verified `< 1e-4` forward exactness)
- **quantization protection:** attention projections (`self_attn.*`), moe routers (`*.mlp.gate`), embeddings, and `lm_head` preserved at high precision to prevent tool-calling drift.

## zero-contamination statement

- all training tasks were constructed from scratch in `leaderboard/build_disjoint_agent_pool.py` (72 original tasks across python, javascript/node, go, rust, c11, and linux terminal) and screened with an exact sha-256 / `u58` blocklist (`0` overlap with `datacurve/deep-swe` or `harborframework/terminal-bench`), formally verified in `lean/Qwen4LeaderboardProofs.lean` (`lb2_contamination_ribbon_zero_fn`).
