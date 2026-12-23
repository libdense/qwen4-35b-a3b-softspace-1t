# peer review & ipr refinement log - project zenith-85 v5 (`waves x1-x4`)

## round `r0` (formal spine & wire abi lock)
- wrote and proved `4/4` pure-kernel lean `4.37.1` theorems in `lean/Qwen4ZenithV5Proofs.lean` (`x1_incremental_lcp_prefill_savings`, `x1_deltanet_exact_extension_guard`, `x2_inprocess_quant_switch_overhead_zero`, `x3_soft_think_cap_guarantees_action_budget`); verified `37/37` repo theorems with `-DwarningAsError=true`.
- caught a critical null-dereference hazard on line 7188 of `engines/qwen4_1t/qwen4_swarm_cuda.cu` before editing: switching `use_q4` from `true` to `false` when booted with Q8 `lm_head` (`h_lm_head_bf16 == NULL`) would have branched into the BF16 `lm_head` path; fixed cleanly to `if (h_lm_head_q8 != NULL && (use_q4 || h_lm_head_bf16 == NULL))`.

## round `r1` (`x1` zero-double-pass delta-prefill & `x2` in-process quant switch)
- **defect caught by first `x1` live negative-control run (`bench_x1_delta_prefill.py`):** initial `p_snap` logic split `forward_prefill_range` before the final 4 tokens, executing `8` MoE PCIe sweeps instead of `4` (`turn3_prefill_speedup = 0.855x` on `< 512`-token prompts despite `90.85%` token skip).
- **repair & re-verification:** analyzed `format_qwen4_chat_prompt()` and verified that `enable_thinking=True` ends with `<|im_start|>assistant\n`, which is already an exact bit-for-bit prefix of turn `k+1`! eliminated the second pass (snapshotting `n5` at `task_lens[b]` in ONE pass) -> re-run hit **`11.403x` real prefill speedup (`17.412 s -> 1.527 s`)**, `98.06%` prefix skip, `4/4` slot hits, `NC-MUTATE-MID` `100%` safe fallback (`PASS`).
- **defect caught by first `x2` live run (`bench_x2_quant_switch.py`):** taking `vram_before` before the very first Q8 `cublasGemmEx` call counted cuBLAS's one-time `6.0 MiB` lazy workspace allocation as a toggle delta.
- **repair & re-verification:** warmed 1 Q8 call before the `10x` toggle loop -> verified **`0.039 ms` (`39 us`) mean / `0.058 ms` max switch (`1,101,333x` vs `42,952 ms` cold reboot)** with exact **`0.0 MiB` VRAM delta** across all 10 toggles (`PASS`).

## round `r2` (`x3-x4` 24-task shootout & post-run memory/lcp audit)
- ran full 24-task held-out shootout (`receipts/wave_x4_zenith_v5_qwen4_ab.json`) -> **`24/24 = 100.0%`** (`12/12` swe + `12/12` terminal, flipping `swe_go_06_natural_sort` to `PASS` in tier-3 alone, `100.0%` `q8` compute saved, `0` cjk leaks, `0 b` swap).
- **two wall-clock bottlenecks caught & patched immediately after the `24/24` receipt:**
  1. eager `--dual-quant` (`52.1 GiB` ram) evicted `ple.ngram` from os page cache (`blk_mq` usb reads); switched `run_zenith_v5_ab.py` default to lazy `q8` loading (`~19 GiB` ram).
  2. mutating `[Session Ledger]` in-place on `out_msgs[-1]` without persisting it into `slot["messages"][-1]` broke exact `lcp` matching on turns 3-6 (`18.16%` skip); made `[Session Ledger]` strictly append-only in `run_zenith_v5_ab.py` so every subsequent turn hits `~75-90%` prefix reuse.
