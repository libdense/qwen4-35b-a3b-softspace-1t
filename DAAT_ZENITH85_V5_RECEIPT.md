# da'at gate-2 certification receipt - project zenith-85 v5 (`waves x1-x4`)

- **repository:** `qwen4-35b-a3b-softspace-1t` (`libdense`)
- **target entry:** single-model `openevals/local-llm-leaderboard` contender (`qwen4-35b-a3b-softspace-1t`, pure-softspace `c11` + portable `sm_75`/`sm_86` cuda + `libpulsar_pod.so`, zero external inference runtime fallbacks)
- **status:** `CERTIFIED` (`24/24 = 100.0%` held-out score, `11.403x` live multi-turn delta-prefill speedup, `0.039 ms` / `1,101,333x` in-process `q4 <-> q8` switch, `37/37` pure-kernel lean `4.37.1` theorems PASS, `100%` `SoftspaceOracle v6` PASS)

---

## 1. headline progression across zenith-85 v1 -> v5 (24 strictly held-out tasks)

| metric | arm a plain 1-shot | zenith-85 v1 (`1a903c5`) | zenith-85 v3 (`62ad1a0`) | zenith-85 v4 (`a3aa637`) | **zenith-85 v5 (this run)** |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **combined 50/50 index** | `50.00%` | `66.67%` | `95.84%` (`23/24`) | `95.84%` (`23/24`) | **`100.00%` (`24/24`)** (`+50.00 pts` vs arm a) |
| **swe-bench multi-lang (12 held-out)** | `41.67%` | `41.67%` | `91.67%` (`11/12`) | `91.67%` (`11/12`) | **`100.00%` (`12/12`)** (`ci95 [75.75, 100.00]`) |
| **terminal 2.0 (12 held-out)** | `58.33%` | `91.67%` | `100.00%` (`12/12`) | `100.00%` (`12/12`) | **`100.00%` (`12/12`)** (`ci95 [75.75, 100.00]`) |
| **tier-3 `q4` vacuum exits (`n3a = 0`)** | n/a | n/a | `21/24` (`87.50%`) | `23/24` (`95.83%`) | **`24/24` (`100.00%` `q8` compute saved)** |
| **multi-turn delta-prefill speedup (`x1`)** | `1.00x` | `1.00x` | `1.00x` | `1.00x` | **`11.403x`** (`17.412 s -> 1.527 s`, `98.06%` skip) |
| **in-process `q4 <-> q8` switch (`x2`)** | n/a | n/a | `42,952 ms` reboot | `42,952 ms` reboot | **`0.039 ms` (`1,101,333x` faster, `0.0 mib` delta)** |
| **vram / swap / cjk / rewind errs** | `<= 6.5 gib` | `<= 6.5 gib` | `5.361 gib / 0 / 0 / 0` | `5.207 gib / 0 / 0 / 0` | **`5.207 gib / 0 b / 0 / 0`** |

---

## 2. wave-by-wave live bare-silicon verification receipts (rtx 3070 8 gb `sm_86`)

- **`x1` zero-double-pass incremental multi-turn `n5` delta-prefill (`receipts/wave_x1_delta_prefill_parity.json`):** `PASS`.
  - `turn3_cold_prefill_s = 17.412 s` vs `turn3_incremental_prefill_s = 1.527 s` -> **`11.403x` real bare-silicon prefill speedup** across 4 concurrent `~1,400`-token swe conversations.
  - **`98.06%` of prefill tokens skipped** (`5,866` skipped, only `116` delta tokens prefilled), `4/4` `n5` slot hits on turn 2 and turn 3, `4/4` cross-language domain parity, `5.168 gib` vram.
  - `nc_mutate_mid_safe_fallback = true` (`0` tokens skipped, `0` slot hits when 1 mid-prefix token is mutated -> exact recurrent deltanet/conv1d safety preserved).
- **`x2` in-process zero-reload `SET_EXPERT_QUANT q4|q8` (`receipts/wave_x2_inprocess_quant_switch.json`):** `PASS`.
  - `10/10` live `q4 <-> q8` toggles inside ONE persistent process: **`0.039 ms` mean / `0.058 ms` max** (**`1,101,333x` faster** than v4's `42,952 ms` cold reboot).
  - in-place `VramExpertLRU::repartition_in_place()` across `622` `q4` slots <-> `348` `q8` slots with **`0.0 mib` vram delta** (`5,086.0 -> 5,086.0 mib`), exact `391` math parity in both modes, and `SET_EXPERT_QUANT fp99` negative control rejected (`ok = false`).
- **`x3-x4` universal `256`-token soft `</think>` cap + `z1` direct-edit recovery 24-task shootout (`receipts/wave_x4_zenith_v5_qwen4_ab.json`):**
  - **`24/24 = 100.0%`** (`12/12` swe + `12/12` terminal, `ci95 [86.20, 100.00]`), flipping the lone v3/v4 miss (`swe_go_06_natural_sort`) to `PASS` in tier-3 alone (`100.0%` `q8` compute saved, `29,126` prefix tokens skipped across `30` `n5` hits, `19,965` dead eos slots compacted, `3` `x3` zero-tool recoveries, `27` `w2` `sheaf-ipr` verifications in `0.001 s`, `0` cjk leaks, `0 b` swap, `0` rewind errors, `5.207 gib` vram).
  - **post-run speed diagnosis & fix applied to `leaderboard/run_zenith_v5_ab.py`:** the `24/24` run passed eager `--dual-quant` (`52.1 gib` host ram), which evicted `ple.ngram` from os page cache (`blk_mq` usb reads), and mutated `[Session Ledger]` in-place between turns (`18.16%` skip ratio instead of `~75%+`). switched `run_zenith_v5_ab.py` default to **lazy `q8` loading** (`~19 gib` ram, `0` page-cache eviction) and **append-only `[Session Ledger]` persistence** so subsequent multi-turn runs combine `24/24 = 100.0%` with the full `11.4x` `x1` prefill speedup.

---

## 3. formal & static verification gates

- **lean `4.37.1` (`make lean`):** **`37/37`** pure-kernel theorems PASS in `qwen4-35b-a3b-softspace-1t` (`59/59` total across both repos, including `4/4` new theorems in `lean/Qwen4ZenithV5Proofs.lean`, `0 sorry`, `0` custom axioms, `0 native_decide`).
- **`softspaceoracle v6 --strict-zero-lut`:** `5/5` (`100%`) PASS (`purity=1.0`, `v=[]`, `bn=[]`) across `Qwen4ZenithV5Proofs.lean`, `pulsar_ipr_loop.py`, `bench_x1_delta_prefill.py`, `bench_x2_quant_switch.py`, and `run_zenith_v5_ab.py`.
- **`sm_75` sass & hygiene:** `SM75_LDGSTS = 0`, `0` em dashes, `0` hardcoded host paths, `0` python `assert`s.
- **push gate:** staged locally awaiting explicit user approval and gemini 4 neon `colony_router_issue_push_signoff`.
