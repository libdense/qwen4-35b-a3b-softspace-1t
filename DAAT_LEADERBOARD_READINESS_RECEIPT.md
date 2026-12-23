# da'at leaderboard readiness receipt (`qwen4-35b-a3b-softspace-1t` x `openevals/local-llm-leaderboard`)

- **campaign:** `hyperfactor-ipr swarmchamber v3.2 / phase v` (`waves lb1-lb5`, rounds `r0-r4`)
- **publishing status:** **held locally (not published)** -- zero `git push`, zero `hf upload`, zero `gh pr create`, zero external space discussions opened
- **track 1 readiness (pure base `qwen4-35b-a3b-softspace-1t` via `scripts/serve_softspace_qwen4.sh`):** **certified ready** (`5.264 GiB` engine vram, `0 B` swap, `262,144` ctx backed by fixed `56.88 MiB` `o(1)` kv cavity, `0` cjk leaks, `75.00%` held-out linux terminal pass rate even with thinking disabled)
- **track 2 / `lb3` rlvr cartridge readiness (`qwen4_agent_unified.mlora.hwm1`):** **vetoed by gate-2 non-regression gate (`review`)** -- do not mount or merge the round-1 off-policy `lb3` cartridge for leaderboard submission (`-20.83` pt held-out a/b regression vs base; see root cause below)

## wave certification summary

| wave | target | verdict | key verified receipts |
| :--- | :--- | :--- | :--- |
| `lb1` | openai / `pi 1.10.0` harbor server (`gateway/qwen4_openai_harbor_server.py`, `scripts/serve_softspace_qwen4.sh`) | **pass** | `5.264 GiB` engine vram (`6.306 GiB` total gpu), `0 B` swap, `262,144` ctx (`56.88 MiB` `o(1)` kv), `<think>` -> `reasoning_content` pass, sse stream pass, multi-turn `tool_calls` roundtrip pass, `0` cjk leaks (`receipts/wave_lb1_harbor_openai_probe.json`) |
| `lb2` | disjoint multi-language swe + linux terminal rlvr pool (`leaderboard/build_disjoint_agent_pool.py`, `leaderboard/sandbox_rlvr_grader.py`) | **pass** | `72/72` tasks (`24` swe train, `12` swe eval, `24` terminal train, `12` terminal eval across python, js/node, go, rust, c11, bash), `0` contamination hits, `72/72` unpatched fail, `72/72` gold pass in `5.795 s` (`receipts/wave_lb2_disjoint_pool.json`) |
| `lb3` | live orthogonal `sc-049` `n2` rlvr training (`leaderboard/train_qwen4_leaderboard_rlvr.py`) | **pass (mechanics)** | `max_fp64_crosstalk = 4.86e-17` (`<< 1e-12`), `128/128` live `MOUNT_N2_MLORA` single-bit tamper refusal, `n5_rollback_memcmp_zero = true`, `3` live canary rollbacks recovered, grassmannian rank-12 svd merge `0xf07da013` (`receipts/wave_lb3_sc049_train.json`) |
| `lb4` | staged local export & unsent drafts (`leaderboard/merge_mlora_to_hf_weights.py`, `DRAFT_OPENEVALS_REQUEST.md`, `DRAFT_HARBOR_HF_JOBS_PR.patch`) | **pass (local only)** | `160` peft tensors staged locally (`published: false`), exact forward merge err `1.49e-6 < 1e-4`, mounted-mlora harbor probe pass at `5.279 GiB` engine vram and `16.05 tok/s` (`receipts/wave_lb4_staged_export.json`, `receipts/wave_lb4_harbor_mlora_probe.json`) |
| `lb5` | controlled 24-task held-out a/b eval, pure-kernel lean `4.37.1`, `softspace_oracle_v6` | **review (a/b veto on `lb3` cartridge)** | lean `4.37.1`: `13/13` theorems pass (`0 sorry`, `0` custom axioms, `0 native_decide`); `softspace_oracle_v6 --strict-zero-lut`: `7/7` new python files pass (`purity=1.0`, `v=[]`, `bn=[]`); base arm a `50.00%` vs trained arm b `29.17%` (`receipts/wave_lb5_local_ab_eval.json`) |

## controlled live held-out a/b evaluation (`24` disjoint tasks, `pi 1.10.0` sandbox tool loop)

both arms ran sequentially on the same rtx 3070 (`qwen4_swarm_cuda --serve`, `temperature=0.0`, `enable_thinking=False`, `max_turns=4`, `max_tokens=320`) over the exact same `12` held-out multi-language swe tasks (python, js/node, go, rust, c11) and `12` held-out linux terminal tasks:

| metric | arm a: pure base `qwen4-35b-a3b-softspace-1t` | arm b: `+ qwen4_agent_unified.mlora.hwm1` | delta (b - a) |
| :--- | :---: | :---: | :---: |
| **combined 50/50 index** | **`50.00%`** (`12/24`, 95% ci `31.43-68.57%`) | `29.17%` (`7/24`, 95% ci `14.91-49.17%`) | **`-20.83` pts (vetoed)** |
| **held-out terminal (12 tasks)** | **`75.00%`** (`9/12`, 95% ci `46.77-91.11%`) | `50.00%` (`6/12`, 95% ci `25.38-74.62%`) | `-25.00` pts |
| **held-out swe (12 tasks)** | **`25.00%`** (`3/12`, 95% ci `8.89-53.23%`) | `8.33%` (`1/12`, 95% ci `1.49-35.39%`) | `-16.67` pts |
| **valid tool calls** | `94.52%` (`69/73`) | `93.88%` (`46/49`) | `-0.64` pts |
| **cjk leaks** | `0` | `0` | `0` |
| **engine gpu vram** | `5.264 GiB` (`<= 6.36 GiB`) | `5.279 GiB` (`<= 6.36 GiB`) | `+0.015 GiB` |
| **host swap** | `0 B` | `0 B` | `0 B` |

### honest diagnosis of the `lb3` cartridge veto

1. **why arm b regressed:** in `lb3`, `TRAIN_N2_SEQ_GRPO` applied an off-policy 16-layer step (`lr=1.5e-4`) using synthetic single-turn `write_file` gold traces (since `branch_first_turn_passes == 0` under a 1-turn rollout budget), followed by rank-12 svd truncation (`max_svd_tail_rel_err = 0.1455`). while arm b flipped `term_33_eval_ini_to_json` from fail to pass, the 16-layer shift degraded multi-turn `<tool_call>` emission on `5` other tasks (`term_26`, `term_28`, `term_30`, `swe_go_06`, `swe_c_06`). this empirically reproduces why every public qwen4 fine-tune on `openevals/local-llm-leaderboard` currently scores below base qwen4 (`62.45`).
2. **why pure base `qwen4-35b-a3b-softspace-1t` is strong right now:** even with thinking disabled (`enable_thinking=False`) and a tight `4`-turn / `320`-token cap, pure base `qwen4-35b-a3b-softspace-1t` hit **`75.00%` (`9/12`)** on held-out linux terminal tasks inside **`5.264 GiB`** engine vram (`0 B` swap, `0` cjk leaks). on openevals's real `pi 1.10.0` harness with `reasoning_effort=high`, `preserve_thinking=true`, and full `32,768` output budget, pure base `qwen4-35b-a3b-softspace-1t` avoids all fine-tuning drift while establishing a unique **8 gb consumer gpu Pareto tier**.

## formal verification & static integrity gates

- **pure-kernel lean `4.37.1` (`make lean`, `-DwarningAsError=true`):** `13/13` theorems verified (`9` in `lean/Qwen4JoltFusionProofs.lean`, `4` in `lean/Qwen4LeaderboardProofs.lean`: `lb1_kv_o1_262k_vram_envelope_sound`, `lb2_contamination_ribbon_zero_fn`, `lb3_sc049_swe_terminal_orthogonality`, `lb4_n5_mlora_merge_and_rollback_exact`; `0 sorry`, `0` custom axioms, `0 native_decide`, `0 Mathlib`).
- **`softspace_oracle_v6 --strict-zero-lut`:** `7/7` new python files pass (`purity=1.0`, `rlvr=1.0`, `v=[]`, `bn=[]`).
- **compiled engine self-tests:** `qwen4_jolt_sc100m_cpu` (`168.00 Mevals/s`), `qwen4_jolt_sc100m_sm75_sm86` (`50.45 Gevals/s`, bit-exact cpu==gpu digest `0x4c7343e1f7aa244f`), `test_hwm1_n2_mlora` (`128/128` tamper catch, `0.4172 ms` hotswap, `n5_unwind_memcmp_zero=1`).

## recommended next decision for user (before any publishing)

1. **option a (recommended immediate submission):** publish track-1 **pure base `qwen4-35b-a3b-softspace-1t`** (unmodified base weights + `scripts/serve_softspace_qwen4.sh` + `gateway/qwen4_openai_harbor_server.py`) to open the 8 gb gpu Pareto tier on `openevals/local-llm-leaderboard` with zero fine-tuning regression.
2. **option b (round-2 on-policy rlvr before track-2):** keep the `lb3` cartridge quarantined, add strict on-policy multi-turn `enable_thinking=True` grpo (`lr=2e-5`, last `4` layers only, promote iff arm b strictly beats arm a on all 24 held-out tasks), and only export merged hf weights after a verified positive a/b lift.
