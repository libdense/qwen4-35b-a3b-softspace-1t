# peer review & ipr execution log (`waves lb1-lb5`)

## round `r0` (baseline reconnaissance & architecture alignment)

- verified live `openevals/local-llm-leaderboard` methodology: 50% `deepswe` (113 tasks: ts, go, py, js, rust) + 50% `terminal-bench 2.1` (88 tasks), `pi 1.10.0`, `262,144` ctx, served via `harbor-hf-jobs` openai `/v1/chat/completions` scripts (not ollama).
- verified exact 157-line diff between `qwen4-35b-a3b-softspace-1t` and `qwen4-35b-a3b-softspace-math` (`SNAPSHOT_N2_MLORA`, `ROLLBACK_N2_MLORA`, `TRAIN_N2_SEQ_GRPO`).

## round `r1` (waves `lb1` + `lb2` build & live bug catches)

- **bug caught & fixed #1 (vram accounting):** initial `lb1` probe checked total system gpu vram (`6.602 GiB` including desktop + idle daemons) instead of isolating per-process `qwen4_swarm_cuda` vram. added per-process `nvidia-smi --query-compute-apps` tracking and lowered default `--vram-cache-mb` to `1400`, bringing `engine_vram_gib` to `5.264 GiB` and `total_gpu_vram_gib` to `6.306 GiB` (`<= 6.36 GiB`).
- **bug caught & fixed #2 (`lb2` negative controls):** `72`-task live sandbox self-test caught `3` tasks where buggy baseline code accidentally passed (`swe_py_02_lru_cache`, `term_02_makefile_link` due to `gcc -O2` constant-folding `sqrt(25.0)`, `term_32_eval_bash_sort` alphabetical tie). fixed all `3`; re-verified `72/72` unpatched fail + `72/72` gold pass + `0` contamination hits.
- **bug caught & fixed #3 (`sigterm` gpu cleanup):** running `probe_harbor_openai.py` immediately before `eval_leaderboard_local_ab.py` exposed that `SIGTERM` bypassed `KeyboardInterrupt` in `gateway/qwen4_openai_harbor_server.py`. added explicit `signal.SIGTERM` handler so `harbor-hf-jobs` shutdown always releases 100% of gpu vram synchronously.

## round `r2` (waves `lb3` + `lb4` live gpu training & staged export)

- verified `sc-049` two-pass modified gram-schmidt orthogonality (`max_fp64_crosstalk = 4.86e-17`) and live `128/128` single-bit tamper rejection via `MOUNT_N2_MLORA`.
- verified `3` live `n5` canary rollbacks fired and recovered cleanly (`n5_rollback_memcmp_zero = true`) during training.
- verified track-2 peft export (`160` tensors) and streaming safetensors merge exactness (`max_abs_forward_err = 1.49e-6 < 1e-4`), staged locally only (`published: false`).
- removed absolute scratch paths from committed receipt files so zero host paths leak into tracked json/markdown.

## round `r3` (wave `lb5` lean `4.37.1` mechanization & live 24-task controlled a/b eval)

- fixed nonlinear expansion in `lean/Qwen4LeaderboardProofs.lean` (`dot_vadd_self`) using `Int.add_mul` / `Int.mul_add` / `Int.mul_comm`; all `13/13` repo theorems pass `lean -DwarningAsError=true` with `0 sorry`, `0` custom axioms, `0 native_decide`.
- ran full 48-episode live controlled a/b evaluation (`24` held-out tasks x `2` arms) on rtx 3070.
- **gate-2 da'at veto triggered:** arm a (base) scored `50.00%` (`75.00%` terminal, `25.00%` swe) vs arm b (`+ qwen4_agent_unified.mlora.hwm1`) `29.17%` (`-20.83` pts). gate-2 properly blocked the round-1 off-policy cartridge from promotion and certified pure base `qwen4-35b-a3b-softspace-1t` for track-1 submission.

## round `r4` (clean-room audit & non-publishing hold)

- verified `softspace_oracle_v6 --strict-zero-lut`: `7/7` new python scripts pass (`purity=1.0`, `rlvr=1.0`, `v=[]`, `bn=[]`).
- verified zero em dashes in new markdown files, zero absolute host filesystem paths in tracked files, zero python `assert` statements, and zero external pushes/uploads.
