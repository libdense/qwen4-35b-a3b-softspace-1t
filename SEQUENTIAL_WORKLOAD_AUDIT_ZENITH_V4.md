# sequential workload audit - project zenith-85 v4

all figures below come directly from live bare-silicon receipts on desktop3070 (rtx 3070 8 gb `sm_86` + ryzen 5 5600x 6c avx2) across both single-model `openevals/local-llm-leaderboard` contenders:
- **entry 1 (`qwen4-35b-a3b-softspace-1t`):** `receipts/wave_w3_zenith_v4_qwen4_ab.json` (`23/24 = 95.84%`, `1,645.47 s` total, `3.291x` faster than v1, `1.894x` faster than v3).
- **entry 2 (`deepseek-v4.1-flash-softspace`):** `softspace-local-ai/receipts/wave_w4_dsv41_zenith_v4.json` + live `w0` exact coherence run (`49.09x` warm prefill speedup, `2.22x` lockstep `b=4` speedup).

---

## 1. entry 1 (`qwen4-35b-a3b-softspace-1t`) millisecond phase breakdown (`t_total = 1,645.47 s`)

| phase | measured time | share of total | current execution mode | status |
| :--- | ---: | ---: | :--- | :--- |
| `T_decode_s` (tier-3 `q4`, `24,327` tok across `30` waves) | `784.758 s` | `47.69%` | parallel `b=4` + `w1` `o(1)` slot compaction (`18,692` dead slots skipped, `31.00 tok/s`) | already parallelized (`+33.9%` vs v3) |
| **`T_prefill_s` (tier-3 `q4`, `30` waves x `b<=4` prompts)** | **`531.729 s`** | **`32.31%`** | **serial `for (int b = B-1; b >= 0; --b)` + full-history re-prefill from token `0`** | **#1 remaining sequential bottleneck** |
| `T_tier1_q8_escalation_s` (`1` task: `swe_go_06_natural_sort`) | `238.640 s` | `14.50%` | serial `b=2` `sc-051` + `42.952 s` cold process reload (`q4 -> q8`) | #2 remaining sequential bottleneck |
| `T_tool_exec_s` (critical-path workspace tool calls) | `43.296 s` | `2.63%` | parallel across `b=4` threads (`ThreadPoolExecutor`) | already parallelized |
| `T_shadow_verify_s` (critical-path compile + unit tests) | `25.213 s` | `1.53%` | parallel across `b=4` threads (`ThreadPoolExecutor`) | already parallelized |
| `T_boot_tier3_s` (tier-3 engine cold boot + pack mmap) | `15.304 s` | `0.93%` | one-time startup | fixed overhead |
| `T_final_verify_s` (hidden grading scripts, `24` tasks) | `1.193 s` | `0.07%` | serial at task completion | negligible |
| `T_prompt_tokenize_s` (`purestdlibqwen4tokenizer`) | `0.298 s` | `0.02%` | serial python per wave | negligible |
| `T_gpu_ipc_overhead_s` (pipe json serialization) | `0.110 s` | `0.01%` | serial pipe | negligible |
| `T_s1_silicon_s` + `T_w2_hyper_oracle_s` (`21` sheaf checks) | `0.002 s` | `0.0001%` | `l1d` native c11 `libpulsar_pod.so` | `0` overhead (`95.815 gevals/s` gpu fuzzer) |

---

## 2. entry 2 (`deepseek-v4.1-flash-softspace`) bottleneck breakdown

| phase / subsystem | measured behavior | root cause | cloud / nvme projection |
| :--- | :--- | :--- | :--- |
| cold `mxfp4` expert reads (`18.80 mb/expert`) | `549.85 s` cold prefill (`france_cold`) vs `11.20 s` warm ram (`49.09x` faster); `4,615..5,827` misses at `--ram-lru 1536` | `478 gb` safetensors directory sits on a `73 mb/s` spinning usb hdd (`sdc`); synchronous single-expert `pread()` serializes every miss | moving shards to gen4 nvme (`7,000 mb/s`) or `141 gb` h200 / `96 gb` rtx pro 6000 eliminates usb hdd bottleneck (`~95x` cold speedup) |
| lockstep `b=4` decode vs `b=1` | `0.132 -> 0.293 tok/s` (`2.22x` speedup, `dedup_expert_ratio = 1.617`) | shared `b=4` expert dedup amortizes expert loads across 4 concurrent ipr branches | scales linearly with ram/vram bandwidth |
| cross-task request handling in `dsv41_openai_harbor_server.py` | serial per-request `self._lock` | lacks `qwen4`'s `15 ms` micro-batch coalescer + `RUN_MULTI_TASK` multi-prompt prefill | porting `RUN_MULTI_TASK` + coalescer adds `3x-4x` multi-client harbor throughput |

---

## 3. top 5 remaining sequential workloads to parallelize next (ranked by wall-time roi)

### 1. incremental multi-turn kv prefix caching inside `RUN_MULTI_TASK` (`-420 s`, `~3.8x` prefill cut on `qwen4`)
- **what is serial now:** on turn `t` of a 4-6 turn episode, `execute_multi_task()` calls `reset_branch0_only()` and re-prefills the entire `1,500-2,800` token conversation from token `0` for all `4` tasks (`531.729 s` = `32.31%` of total runtime!).
- **parallel / zero-copy fix:** persist per-slot `(task_id, cached_prefix_len, cached_token_hash)` in `d_k_cache_q8[l]` / `d_lin_S[l]` (`n5` prefix retention) and prefill ONLY the newly appended tool-output delta tokens (`~150-300` tokens instead of `~2,000` tokens), plus pack all 4 task delta prefills into ONE batched `T_sum` ragged prefill pass sharing ONE MoE expert load across all 4 tasks!
- **projected gain:** `T_prefill_s: 531.7 s -> ~95 s` (`5.6x` prefill speedup; total 24-task wall time drops from `1,645 s -> ~1,150 s`).

### 2. in-process `q4 <-> q8` zero-reload expert tier switching (`-43 s` boot + eliminates cold vram lru reset)
- **what is serial now:** escalating `N3a = 1` failing tasks from tier-3 `q4` to tier-1 `q8` kills `qwen4_swarm_cuda`, waits for cuda teardown, and cold-boots a new `qwen4_swarm_cuda --expert-q8` process (`42.952 s` boot + cold vram cache!).
- **fix:** add a `SET_EXPERT_QUANT q4|q8` serve-loop command to `qwen4_swarm_cuda` (both packs or `q8` with on-the-fly `q4` view stay mapped in ONE persistent process), dropping tier-switch latency from `42.95 s -> < 5 ms` (`8,500x` faster!).

### 3. `swe_go_06_natural_sort` (`23/24 -> 24/24 = 100.0%`) zero-tool-call recovery + `q8` soft-think cap
- **why it was the sole miss (`calls=0` in both tier-3 and tier-1):** in tier-1 (`ZenithV2Session`), `RUN` did not yet carry `execute_multi_task`'s `256`-token soft `</think>` cap (`quiet_b1_steps = 512`, `turns = 1`, `calls = 0`), and in tier-3 `go` natural sort triggered `6` shadow-repair/recovery retries without committing an `edit_file` tool call.
- **fix:** apply the exact same `256`-token soft `</think>` cap inside `execute_serve_request()` (`RUN` / `RUN_ENTROPY_TREE`) AND lower the `Z1` stop-guard recovery temperature to `0.0` with `enable_thinking=False` + explicit `edit_file` skeleton when `total_tool_calls == 0` at turn 2.

### 4. `io_uring` parallel async expert prefetch + `dsv41` `RUN_MULTI_TASK` (`deepseek-v4.1-flash`)
- **what is serial now:** `dsv41_gpu_session.cu` executes synchronous `pread()` one `18.80 mb` `mxfp4` expert at a time on cache misses, and `dsv41_openai_harbor_server.py` serializes concurrent clients behind `self._lock`.
- **fix:** batch all `8` routed experts per layer into a single `io_uring` `IORING_OP_READ` submission queue (overlapping storage i/o across all `8` experts + prefetching layer `L+1` predicted experts) and port `qwen4`'s `RUN_MULTI_TASK` + `15 ms` coalescer to `dsv41_gpu_session.cu`.

### 5. fused multi-slot continuous batching (in-flight slot refill without waiting for wave barrier)
- **what is serial now:** even with `w1` `o(1)` active-slot compaction (`18,692` dead slots skipped), when 3 of 4 tasks finish at token `90` and 1 straggler runs to token `450`, the `3` finished slots sit empty until the straggler finishes the wave before new tasks enter.
- **fix:** continuous iteration-level slot refill (injecting the next queued task's delta prefill into freed slot `sb` as soon as `active[sb] == 0`), keeping effective batch occupancy locked at `B = 4` (`~44 tok/s` sustained vs `31 tok/s` wave-barrier average -> another `1.4x` decode speedup!).
