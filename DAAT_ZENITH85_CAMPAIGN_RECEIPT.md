# da'at campaign receipt: project zenith-85 (`waves v1-v6`, `qwen4-35b-a3b-softspace-1t` x `pulsar 07d297b` x `hyperfactor-ipr`)

- **campaign:** `hyperfactor-ipr swarmchamber v3.2 / phase v` (`waves v1-v6`, rounds `r0-r4`)
- **promoted production configuration:** **`arm d` (`v1-v4` pure base `qwen4-35b-a3b-softspace-1t` + `pulsar 07d297b` `237,600 B` kinetic pod + `v1` shadow-compile/test auto-repair + `v2` gpu entropy-triggered `n5` token tree + `v3` `s13` adversarial hidden-test audit & archived runner-up pivot + `v4` `q8_0`/`sc-051` cascade support)**
- **gate-2 da'at verdict:** **`pass` (promoted `arm d`: `+16.67` full percentage points live held-out a/b lift over `arm a`, `100.0%` valid tool calls, `91.67%` held-out linux terminal, `5.258 GiB` engine vram, `0 B` swap, `0` cjk leaks, `0` rewind errors)**
- **wave `v6` cartridge promotion verdict:** **`quarantined` (`promote_v6_cartridges: false`)** -- gate-2 lexicographic non-regression gate kept pure base weights (`arm d: 66.67%`) over 1-sample `v6` cartridges (`arm e: 50.00%`), preserving zero catastrophic forgetting while retaining the verified `v5` 8-slot orthogonal infrastructure (`1.13e-16` crosstalk, `0.0` svd loss) for larger multi-hundred-repo on-policy runs.

## 1. controlled live 24-task held-out a/b benchmark (`rtx 3070 8 gb`, `pi 1.10.0` sandbox loop)

all three arms ran over the exact same `24` strictly disjoint held-out tasks (`12` multi-language swe across python, js/node, go, rust, c11 + `12` linux terminal tasks, `0` contamination against `datacurve/deep-swe` or `harborframework/terminal-bench`) under identical `max_turns=4`, `max_tokens=320`, `enable_thinking=False` budgets:

| metric | arm a: base 1-shot (`wave_lb5`) | **arm d: zenith-85 `v1-v4` (promoted)** | arm e: `+ v5/v6` 1-sample slots (quarantined) | live lift (d - a) |
| :--- | :---: | :---: | :---: | :---: |
| **combined 50/50 index** | `50.00%` (`12/24`, ci `31.4-68.6%`) | **`66.67%`** (`16/24`, ci `46.7-82.0%`) | `50.00%` (`12/24`) | **`+16.67` pts** |
| **held-out terminal (12 tasks)** | `75.00%` (`9/12`, ci `46.8-91.1%`) | **`91.67%`** (`11/12`, ci `64.6-98.5%`) | `75.00%` (`9/12`) | **`+16.67` pts** |
| **held-out swe (12 tasks)** | `25.00%` (`3/12`, ci `8.9-53.2%`) | **`41.67%`** (`5/12`, ci `19.3-68.1%`) | `25.00%` (`3/12`) | **`+16.67` pts (+66.7% rel)** |
| **valid tool calls** | `94.52%` (`69/73`) | **`100.00%`** (`84/84`) | `100.00%` (`80/80`) | **`+5.48` pts** |
| **cjk leaks / host swap** | `0` / `0 B` | **`0` / `0 B`** | `0` / `0 B` | **`0` / `0 B`** |
| **engine gpu vram (`8 gb` gpu)** | `5.264 GiB` | **`5.258 GiB`** (`6.263 GiB` total) | `5.273 GiB` | **`-0.006 GiB`** |
| **pulsar pod rewind errors** | n/a | **`0`** (`237,600 B` slab) | `0` | **`0` errors** |

- **zero-regression task dominance:** `arm d` preserved `12/12` (`100%`) of the tasks passed by `arm a` and flipped `4` previously failing tasks to `pass`: `swe_js_06_qs_parse`, `swe_js_07_emitter` (achieving `3/3 = 100%` on js/node), `term_26_eval_git_merge` (resolved via `brent` anti-loop + crystal), and `term_33_eval_ini_to_json`.
- **live `arm d` silicon telemetry (`receipts/wave_v6_zenith85_ab_eval.json`):** `84` ipr turns, `330` branches evaluated, `82` gpu entropy-triggered `n5` forks, `510` quiet `b=1` steps skipped, `4` shadow-compile test passes, `15` `n3a = 0` pulsar fast-exits, `48` `s13 builder x breaker` critiques, `2` `s13` adversarial audits, `5` tool recoveries, `1` `s17 brent` cycle pivot, `0` pod rewind errors.

## 2. wave-by-wave certification ledger (`waves p1-p4` + `v1-v6`)

| wave | target & artifact | verdict | live verified evidence |
| :--- | :--- | :--- | :--- |
| `p1` | vendored `pulsar 07d297b` c11 kinetic pod bridge (`engines/pulsar_pod/pulsar_ipr_bridge.{h,c}`) | **pass** | `pbit_slab_bytes = 237600`, `hwm_arena_bytes = 34520`, `tamper_caught = 480`, `rewind_errors = 0`, `momentum_errors = 0`, `phase_errors = 0` (`receipts/wave_p1_pulsar_pod_bridge.json`) |
| `p4` | live `b=4` `pulsar-ipr` openai harbor probe (`gateway/qwen4_openai_harbor_server.py`) | **pass** | `5.453 GiB` engine vram, `22.14 tok/s`, `262,144` ctx (`56.88 MiB` `o(1)` kv), sse + `<think>` + tool roundtrip pass, `0` cjk leaks (`receipts/wave_p4_pulsar_harbor_probe.json`) |
| `v1` | parallel isolated shadow-compile & shadow-test ipr verifier (`gateway/pulsar_shadow_sandbox.py`) | **pass** | `7/7` checks pass in `0.346 s` (python bad/good, rust shift-overflow bad/good, c11 `-werror` bad/good, path-traversal nc) (`receipts/wave_v1_shadow_sandbox.json`) |
| `v2` | gpu entropy-triggered token-level `n5` tree (`engines/qwen4_1t/qwen4_entropy_tree.cuh`, `RUN_ENTROPY_TREE`) | **pass** | `sm_75` sass: `0` `ldgsts`, `0` `ffma`/`dfma`, `0 B` stack/spills (`40` regs); live fork `fork_entropy = 0.5082`, `4` distinct leaves vs flat `3`, `pcie_logits_bytes = 0` (`receipts/wave_v2_entropy_tree.json`) |
| `v3` | `s13` adversarial hidden-test audit + archived `pulsar` runner-up pivot (`gateway/pulsar_ipr_loop.py`) | **pass** | live `adversarial_audits = 2`, `brent_pivots = 1`, `100.0%` valid tool calls (`84/84`) |
| `v4` | full `q8_0` precision & `sc-051` lossless speculative cascade (`leaderboard/bench_v2_v4_silicon.py`) | **pass** | `lossless_greedy_exact_parity = true`, `token_mismatches = 0/64`, `spec_accept_rate = 75.81%` (`47/62`), `5.445 GiB` engine vram (`receipts/wave_v4_q8_spec_cascade.json`) |
| `v5` | 8-slot zero-svd `sc-049` dynamic specialist router (`gateway/pulsar_specialist_router.py`) | **pass** | `56` checked pairs, `max_fp64_crosstalk = 1.13e-16` (`<< 1e-12`), `svd_truncation_loss = 0.0`, `8/8` router checks pass (`receipts/wave_v5_16slot_router.json`) |
| `v6` | strictly on-policy multi-turn `expert iteration` + 24-task held-out a/b gate (`leaderboard/run_expert_iteration_v6.py`) | **pass (`arm d` promoted)** | `arm d = 66.67%` (`+16.67` pts over `arm a`), `91.67%` terminal, `3/6` on-policy train wins harvested, `mean_hotswap_ms = 11.57 ms`, `promote_v6_cartridges = false` (`receipts/wave_v6_zenith85_ab_eval.json`) |

## 3. formal verification & `softspace_oracle_v6` clean-room gates

- **pure-kernel lean `4.37.1` (`make lean`, `-DwarningAsError=true`):** **`21/21` theorems verified** (`9` in `Qwen4JoltFusionProofs.lean`, `4` in `Qwen4LeaderboardProofs.lean`, `4` in `Qwen4PulsarIprProofs.lean`, `4` in `Qwen4Zenith85Proofs.lean`; `0 sorry`, `0` custom axioms, `0 native_decide`, `0 Mathlib`).
- **`softspace_oracle_v6 --strict-zero-lut`:** `100% pass` (`purity=1.0`, `rlvr=1.0`, `v=[]`, `bn=[]`) across all new c11, cuda header, and python modules.
- **static hygiene:** `0` em dashes in new markdown files, `0` absolute host paths in tracked source/receipts, `0` python `assert` statements (`python3 -B -O`).
- **external leaderboard boundary:** ready for track-1 `openevals/local-llm-leaderboard` submission using promoted `arm d` (`scripts/serve_softspace_qwen4.sh` with `ENTROPY_TREE=1 PULSAR_IPR=1`, and `Q8_FULL=1 VRAM_CACHE_MB=32000 SPEC_DRAFT_K=4` on h200 / rtx pro 6000 eval gpus); external hf space discussions and upstream `harbor-hf-jobs` prs remain staged drafts (`leaderboard/DRAFT_OPENEVALS_REQUEST.md`, `leaderboard/DRAFT_HARBOR_HF_JOBS_PR.patch`) awaiting user submission approval.
