# da'at gate-2 certification receipt - project zenith-85 v4 (`waves w1-w5`)

- **repository:** `qwen4-35b-a3b-softspace-1t` (`libdense`)
- **target entry:** single-model `openevals/local-llm-leaderboard` contender (`qwen4-35b-a3b-softspace-1t`, pure-softspace `c11` + portable `sm_75`/`sm_86` cuda + `libpulsar_pod.so`, zero external inference runtime fallbacks)
- **status:** `PASS` (gate 1 + gate 2 certified on desktop3070 rtx 3070 8 gb `sm_86`)

---

## 1. headline verified results (live bare-silicon receipts)

| metric | arm a plain 1-shot | zenith-85 v1 (`1a903c5`) | zenith-85 v3 (`62ad1a0`) | **zenith-85 v4 (this run)** | delta / gain |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **combined 50/50 index** | `50.00%` | `66.67%` | `95.84%` (`23/24`) | **`95.84%` (`23/24`)** | **`+45.84 pts`** vs arm a, **`+29.17 pts`** vs v1 |
| **terminal 2.0 (12 held-out)** | `58.33%` | `91.67%` | `100.00%` (`12/12`) | **`100.00%` (`12/12`)** | `ci95 [75.75, 100.00]` |
| **swe-bench multi-lang (12 held-out)** | `41.67%` | `41.67%` | `91.67%` (`11/12`) | **`91.67%` (`11/12`)** | `ci95 [64.61, 98.51]` |
| **tier-3 `q4` vacuum exits (`n3a = 0`)** | n/a | n/a | `21/24` (`87.50%`) | **`23/24` (`95.83%`)** | **`95.83%` `q8` compute saved** |
| **total 24-task wall time** | n/a | `5,414.50 s` | `3,116.17 s` | **`1,645.47 s` (`27.4 min`)** | **`3.291x`** vs v1, **`1.894x`** vs v3 |
| **tier-3 batched `q4` wall / throughput** | n/a | n/a | `1,869.73 s` / `23.16 tok/s` | **`1,386.28 s` / `31.00 tok/s`** | **`18,692` dead eos slots compacted** |
| **tool-call validity** | n/a | n/a | `91.55%` (`65/71`) | **`95.45%` (`84/88`)** | **`+3.90 pts`** |
| **vram / swap / cjk / rewind errs** | `<= 6.5 gib` | `<= 6.5 gib` | `5.361 gib / 0 / 0 / 0` | **`5.207 gib / 0 b / 0 / 0`** | strict 8 gb consumer envelope |

---

## 2. wave-by-wave verification receipts

- **`w1` live `o(1)` active-slot compaction & zero-bleed isolation (`receipts/wave_w1_slot_compaction_isolation.json`):** `PASS`. `4/4` domain isolation (`python`, `go`, `rust`, `c11`), `compaction_domain_isolation_ok = true`, `46` live dead eos slots skipped in-flight, `44.67 tok/s` `b=4` batched decode (`5.168 gib` vram).
- **`w2` galactic zero-cost `hyperfactored-ipr` cpu + gpu co-processor (`receipts/wave_w2_galactic_boundary_fuzzer.json`):** `PASS`.
  - cpu `scfactoredpatch16k` (`1,088 b` `l1d` in `libpulsar_pod.so`): `64/64` hutter `2x` mdl dummy rejections, `4` factored loci (`65,536` virtual space), `sheaf_h1_overlap_caught = true`, `4,096/4,096` bijective feistel uniqueness, `n3a` $2^{64}$ shift/bounds safety proofs ok (`4.19 ms`).
  - gpu `bin/sc_boundary_fuzzer_sm75_sm86` (fused cuda graph, bidirectional inbound `hwm1` + `imp-3 mac32`): **`84,869,120`** 5-phase boundary evals + **`1,048,576`** $2^{64}$ `n3a` proofs + `196,608` `n2` repairs + `65,536/65,536` (`100%`) byzantine quarantine + `64/64` hutter `2x` mdl dummy rejections + `256/256` `hwm1` 1-bit tamper catch in **`0.886 ms` gpu (`95.815 gevals/s`)**, `hot_disk_write_bytes_delta = 0`, `h2d_law_upload_bytes = 0`, `sm_75 ldgsts = 0`, `gpu fma = 0`.
- **`w3` live 4-client harbor micro-batch coalescer stress probe (`receipts/wave_w3_harbor_coalescer_probe.json`):** `PASS`. `4` concurrent `pi 1.10.0`-style http clients fused into **`1` coalesced `RUN_MULTI_TASK` wave** (`coalesced_waves = 1`, `coalesced_requests = 4`, `7.463 s` wave wall, `4/4` valid `bash` tool calls, `5,932 mib` engine vram, `0 b` swap, `0` rewind errors).
- **`w3` 24-task held-out shootout (`receipts/wave_w3_zenith_v4_qwen4_ab.json`):** `PASS`. `95.84%` (`23/24`), `1,645.47 s` (`3.291x` vs v1, `1.894x` vs v3), `18,692` dead slots compacted, `21` `w2` `sheaf-ipr` hunk verifications in `0.001 s`.
- **`w5` formal & static gates:**
  - `make lean`: **`33/33`** pure-kernel lean `4.37.1` theorems PASS (`0 sorry`, `0` custom axioms, `0 native_decide`, including `4/4` new theorems in `lean/Qwen4ZenithV4Proofs.lean`).
  - `softspaceoracle v6 --strict-zero-lut`: **100% `PASS`** (`purity=1.0`, `v=[]`, `bn=[]`) on all new/updated v4 files (`sc_boundary_fuzzer_sm75_sm86.cu`, `sc_hyper_patch_search.{h,c}`, `hyper_ipr_patch_oracle.py`, `qwen4_openai_harbor_server.py`, `run_zenith_v4_ab.py`, `probe_zenith_v4_harbor.py`, `bench_s2_cross_task_batch.py`, `Qwen4ZenithV4Proofs.lean`).
  - `sm_75` sass audit: `0` `LDGSTS`, `0` `FFMA`/`DFMA` in `bin/sc_boundary_fuzzer_sm75_sm86`; `0` `LDGSTS` in `bin/qwen4_swarm_cuda`.
  - sequential workload audit emitted to `SEQUENTIAL_WORKLOAD_AUDIT_ZENITH_V4.md`.

---

## 3. scope & promotion boundary

- single-model leaderboard compliance strictly preserved (`qwen4-35b-a3b-softspace-1t` only; zero multi-model routing).
- no `git push`, `hf upload`, or external `openevals` submission executed without explicit user approval and gemini 4 neon `colony_router_issue_push_signoff`.
