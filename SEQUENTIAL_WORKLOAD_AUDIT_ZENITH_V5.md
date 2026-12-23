# sequential workload audit - project zenith-85 v5

updates `SEQUENTIAL_WORKLOAD_AUDIT_ZENITH_V4.md` after landing waves `x1` (`11.403x` zero-double-pass incremental `n5` delta-prefill), `x2` (`0.039 ms` / `1,101,333x` in-process `SET_EXPERT_QUANT q4|q8`), and `x3` (universal `256`-token soft `</think>` cap + `z1` direct-edit recovery -> **`24/24 = 100.0%`** held-out!).

---

## 1. resolved sequential bottlenecks (v4 -> v5 verified live)

| v4 bottleneck | v4 measured cost | v5 bare-silicon result |
| :--- | :--- | :--- |
| serial token-0 full-history re-prefill (`#1`) | `531.729 s` (`32.3%` of v4 wall time) | **`11.403x` multi-turn prefill speedup** (`17.412 s -> 1.527 s`, `98.06%` tokens skipped in `receipts/wave_x1_delta_prefill_parity.json`; append-only `[Session Ledger]` patched in `run_zenith_v5_ab.py`) |
| cold process reload for `q4 -> q8` escalation (`#2`) | `42.952 s` boot + cold vram lru | **`0.039 ms` (`39 us`) mean / `0.058 ms` max** in-process `SET_EXPERT_QUANT q4|q8` (`1,101,333x` faster, `0.0 mib` vram delta in `receipts/wave_x2_inprocess_quant_switch.json`) |
| `swe_go_06_natural_sort` think-budget exhaustion (`#3`) | `23/24` (`95.84%`, `calls = 0` in tier-3 & tier-1) | **flipped to `24/24 = 100.0%`** (`12/12` swe + `12/12` terminal, `100.0%` tier-3 vacuum exits in `receipts/wave_x4_zenith_v5_qwen4_ab.json`) |

---

## 2. remaining sequential workloads for zenith-85 v6 (ranked by roi)

1. **batched ragged delta prefill across `b = 4` tasks (`4x` fewer moe pcie sweeps during prefill):**
   - `x1` cut per-task prefill tokens by `98.06%` (`1,500 -> 29` tokens), leaving `1` chunk per task, executed in a `for (int b = B-1; b >= 0; --b)` loop (`4` moe sweeps per wave). packing all 4 tasks' delta tokens into ONE `T_sum <= 512` ragged batch cuts `4` moe sweeps down to `1` moe sweep (`1.527 s -> ~0.45 s` per 4-task wave!).
2. **continuous iteration-level slot refill (eliminating wave-straggler idle slots):**
   - even with `w1` `o(1)` active-slot compaction (`19,965` dead slots skipped in v5), freed slots wait for the wave's longest straggler before new tasks enter. injecting queued tasks at the iteration boundary locks sustained throughput near `~44 tok/s` (`1.4x` decode speedup).
3. **ram-pinned `ple.ngram` residency / lazy `q8` guard:**
   - eager `--dual-quant` (`52.1 gib` rss) evicted `ple.ngram` from os page cache on 125 gib desktop hosts (`blk_mq` usb reads). keeping lazy `q8` default (`~19 gib` rss, already patched in `run_zenith_v5_ab.py`) or copying `ple.ngram` to local nvme eliminates `100%` of usb `blk_mq` stalls.
4. **`deepseek-v4.1-flash` async `io_uring` 8-expert prefetch + `RUN_MULTI_TASK` + nvme/cloud placement:**
   - eliminates synchronous single-expert `pread()` off the `73 mb/s` usb hdd (`~95x` cold speedup on gen4 nvme or openvals `96 gb` / `141 gb` cloud gpus).
