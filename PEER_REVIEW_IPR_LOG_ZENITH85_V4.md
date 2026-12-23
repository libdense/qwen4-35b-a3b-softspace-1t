# peer review & ipr refinement log - project zenith-85 v4 (`waves w1-w5`)

## round `r0` (formal spine & hardware baseline lock)
- locked all `4` new pure-kernel lean `4.37.1` theorems in `lean/Qwen4ZenithV4Proofs.lean` (`w1_active_slot_compaction_savings`, `w2_factored_locus_collapse`, `w2_hutter_mdl_rejects_dummy`, `w3_harbor_coalescer_bound`); verified `33/33` theorems across the full repo with `-DwarningAsError=true` (`0 sorry`, `0` custom axioms, `0 native_decide`).
- audited `w0` `deepseek-v4.1-flash` live execution on rtx 3070 (`6,559.8 mib` vram); locked exact coherence (`The capital of France is Paris.`, `391`) and identified the `73 mb/s` usb spinning hdd cold-read + `--ram-lru 5120` host-ram envelope risk (`117/125 gib` used), bounding `w4` safely to `--ram-lru 1536` (`0 b` swap).

## round `r1` (`w1` `o(1)` active-slot compaction + `w2` galactic co-processor)
- **defect caught by negative control (`w1` isolation probe):** initial `bench_s2_cross_task_batch.py` flagged a token-0 bf16 split-k tie-break (`Use` vs `Trim` on Go ETag prompt) and did not exercise asymmetric eos slot compaction.
- **repair & re-verification:** ran direct token-level diagnostic proving zero cross-task bleed (`3/4` tasks bit-exact across 16 tokens; task 1 semantically identical Go ETag fix), upgraded `bench_s2_cross_task_batch.py` with both 4-language domain isolation and an asymmetric short-eos compaction probe -> `PASS` (`46` dead eos slots skipped, `44.67 tok/s`, `5.168 gib` vram).
- **defect caught by `softspaceoracle v6 --strict-zero-lut` on `sc_boundary_fuzzer_sm75_sm86.cu`:** initial draft flagged `AP-8_MISSING_HIGHWAYMAN`, `BOTTLENECK_UNFUSED_CUDA_LOOP`, `BOTTLENECK_MISSING_MERLIN_FUNNEL`, and `AP-6_HOT_STDIO_FOPEN`.
- **repair & re-verification:** added bidirectional inbound `ScHwm1BusFrame32` + `imp-3 mac32` (`256/256` 1-bit tamper catch), fused cuda graph capture/launch, `__ballot_sync` merlin funnel warp vacuum skip, and raw posix `open`/`read`/`write` for `/proc/self/io` + cold receipt -> `SoftspaceOracle v6` `1.000 PASS` (`v=[]`, `bn=[]`), `0.886 ms` gpu (`95.815 gevals/s`), `0` `sm_75 ldgsts`, `0` gpu fma.

## round `r2` (`w3` 4-client harbor coalescer + 24-task qwen4 v4 shootout)
- **defects caught in live probes:** (1) `probe_zenith_v4_harbor.py` passed float `'30.0'` to `--coalesce-ms` (expects `int`) and read `/health` instead of `/v1/metrics` (`pulsar_ipr`); (2) `run_zenith_v4_ab.py` called `verify_hunk_sheaf_disjoint()` before adding that helper to `HyperIprPatchOracle`.
- **repairs & re-verification:** fixed `--coalesce-ms` + `/v1/metrics` lookup -> `W3-harbor-coalescer-probe` `PASS` (`coalesced_waves = 1`, `coalesced_requests = 4`, `7.463 s`); wired `verify_hunk_sheaf_disjoint()` directly to native c11 `sc_fact_init`/`sc_fact_add_locus` (`disjoint_ok=True`, `overlap_caught=True`, `Oracle v6 = 1.000`); ran full 24-task shootout -> `PASS` (`95.84%` = `23/24`, `1,645.47 s` = `3.291x` vs v1 / `1.894x` vs v3, `18,692` dead slots compacted, `95.83%` `q8` compute saved, `0` cjk leaks, `0 b` swap).

## round `r3` (`w4` deepseek-v4.1-flash v4 weapons + `w5` clean-room certification)
- ported `z1` premature-stop guard, surgical `edit_file` + `pi 1.10.0` tool aliases, and `s4` turn-0 coalesced workspace context to `softspace-local-ai/gateway/dsv41_openai_harbor_server.py` and `leaderboard_dsv41/eval_dsv41_local_ab.py` (`Oracle v6 = 1.000 PASS`, `22/22` lean theorems PASS).
- verified live on rtx 3070 (`receipts/wave_w4_dsv41_zenith_v4.json`): exact binary-search fix, `2.22x` lockstep `b=4` speedup (`dedup_expert_ratio = 1.617`), `z1` & `edit_file` preflight checks PASS, `0 b` swap.
- documented all remaining sequential bottlenecks with exact millisecond attribution in `SEQUENTIAL_WORKLOAD_AUDIT_ZENITH_V4.md`.
