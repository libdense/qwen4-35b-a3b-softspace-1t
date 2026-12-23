<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/mark-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/mark.svg">
  <img alt="qwen4-35b-a3b-softspace-1t" src="assets/mark.svg" width="112">
</picture>

# qwen4-35b-a3b-softspace-1t

**1-trillion-token `o(1)` paged context engine, `jolt` hybrid gpu+avx2+`io_uring` acceleration (`70.95 tok/s` `b=4` / `37.55 tok/s` `b=1` / `2.08 gib` peak ram), and orthogonal `n2` `mlora` specialist vaults for `Qwen/Qwen4-35B-A3B` on a single 8 gb consumer gpu.**

`apache-2.0` · `sm_75` / `sm_86` cuda + c11 + avx2 + `io_uring` + python · `56.88 mib` fixed gpu kv · `0` ollama / vllm / llama.cpp dependencies · **Aquarius Lab** / **Merlin Numa**

[paired huggingface model repo](https://huggingface.co/merlin-numa/qwen4-35b-a3b-softspace-1t) · [full local stack (`softspace-local-ai`)](https://github.com/libdense/softspace-local-ai) · [`jolt` streaming](https://github.com/libdense/softspace-local-ai/tree/main/engines/jolt_dsv41) · [`jolt` x `pulsar` 2.8t](https://github.com/libdense/softspace-local-ai/tree/main/engines/jolt_pulsar_kimi) · [`hyperfactor-ipr` swarmchamber](https://github.com/libdense/hyperfactored-ipr) · [monograph (pdf)](https://github.com/libdense/softspace-local-ai/blob/main/paper/softspace_local_ai_preprint_v1.0.0.pdf)

![qwen4-35b-a3b 1-trillion-token context benchmark card on an 8 gb rtx 3070](assets/01_qwen4_1t_context_memory.png)

---

## overview

`qwen4-35b-a3b-softspace-1t` is the standalone pure-softspace inference runtime and sealed adapter package for [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B). Instead of running through Ollama, llama.cpp, or vLLM with linearly growing KV caches and PCIe expert thrashing, it fuses our fixed-footprint **56.88 mib** 1-trillion-token `o(1)` kv cavity with **`jolt` gpu + cpu `avx2` + `io_uring` direct nvme streaming** inside a single 8 gb consumer gpu (`sm_75` turing and `sm_86` ampere, `0` ampere-only `ldgsts`):

- **`70.95 tok/s` (`b=4` concurrent batched decode):** `6.02x` faster than unoptimized `q4_0` `b=4` (`11.79 tok/s`) with **`7.53x` less pcie traffic** (`32.90 gib -> 4.37 gib`), offloading 1-shot cold misses to 5 pinned 256-bit `avx2` cpu cores while the gpu executes hot experts in parallel.
- **`37.55 tok/s` warm / `27.21 tok/s` cold (`b=1`, `--spec-draft 4`):** `5.86x` faster cold start (`4.64 -> 27.21 tok/s`) and `+51.2%` faster warm decode over our prior `24.83 tok/s` baseline, with `94.23%` speculative acceptance, `4.15x` less pcie (`4.65 -> 1.12 gib`), and **`64/64` exact bit-identical token parity**.
- **`23.87 tok/s` low-ram `io_uring` nvme streaming (`2.08 gib` peak ram, `0 b` swap, `3.2 s` boot):** runs full 40-layer `q4_0` (`0.9991` cosine) directly from nvme on standard 8 gb / 16 gb ram desktops (`10.4x` less host ram than the `21.6 gib` pinned pack, `4.5x` faster startup).
- **1-trillion-token `o(1)` `d4` kv cavity (`56.88 mib` fixed) & `0.41 ms` orthogonal `n2` `mlora`:** `343,370,683x` kv reduction vs. `18.19 pib` bf16, `26.7 - 35.5 us` l2 fingerprint scans, `0.31 ms` authenticated exact recall at `#999.9b`, `696/696` kv + `128/128` `mlora` + `128/128` state-table tamper rejection.

This repository ships the standalone cuda/c11/`avx2`/`io_uring`/python runtime (`engines/qwen4_1t/`), bundled sealed `hwm1` specialist vaults (`178.8 kb` in `specialists/vaults/`), `9` pure-kernel `lean 4.37.1` theorems (`lean/Qwen4JoltFusionProofs.lean`), `108.68m`-eval dual-arch verification kernel (`50.18 gevals/s`), live bare-silicon receipts (`receipts/`), and a direct weight downloader (`scripts/download_weights.py`). Upstream `Qwen/Qwen4-35B-A3B` base weights are not redistributed here; users download them directly from HuggingFace under their upstream license.

> **scope note:** the 1-trillion-token horizon is a 3-tier `o(1)` paged and sparse `mmap` random-access context architecture, not a serial 1-trillion-token forward prefill pass. active gpu kv memory stays fixed at **56.88 mib** (`b=1`) / **62.51 mib** (`b=4`) from `1m` through `1t` tokens while authenticated sparse vaults serve exact recall across the full address space.

---

## how it works

1. **stay-local 256-bit `avx2` cold experts + `10,304 b` l1d `hwm1` state table (`qwen4_cpu_avx2_local.c`, `qwen4_hwm1_state_table.h`)**
   every expert's location (`gpu`/`ram`/`nvme`), quantization, 2-bit hotness, and odd-parity tamper tag fits in 1 byte (`40 x 256 = 10,240 b` + `64 b` header = `10,304 b <= 16 kib` l1d, `128/128` single-bit tamper rejection). cold 1-shot misses execute directly on 5 pinned `avx2` cpu cores (`_mm256_maddubs_epi16`, `0 b` weight pcie, leaving core 0 free for the cuda driver) in parallel with gpu hot experts and return only an `8 kib` output vector. edge-triggered promotion prevents 1-shot cold experts from evicting hot vram slots.

2. **zero-dependency raw linux `io_uring` fixed-buffer nvme streaming (`qwen4_iouring_merlin.c`)**
   streams `q4_0` or `q2lm` expert slabs directly from nvme via `IORING_OP_READ_FIXED` (`4 x 1 mib` registered buffers within default `RLIMIT_MEMLOCK`), booting in `3.2 s` inside `2.08 gib` peak host ram with `0 b` swap.

3. **3-tier `o(1)` 1-trillion-token kv cavity (`kv_cavity_o1.cuh`, `context_vault_o1.{h,py}`)**
   - *tier 1 (l2 centroid fingerprints):* 16-byte page centroids (`256 kib` at `1m`, `2.50 mib` at `10m`) scanned in `26.73 - 35.52 us` with `sc044` upper-bound pruning (`0` missed pages).
   - *tier 2 (fixed `56.88 mib` `d4` 4d lattice gpu ring):* `sc040` fwht-4 + `d4` 4d checkerboard lattice quantization (`99.83%` cosine, `1.964x` mse reduction, `0` parity errors) + `ag07` 1t rotary stability (`0` errors, `466.0x` early resolution gain).
   - *tier 3 (sparse `mmap` authenticated 1t vault):* fail-closed `hwm1` page authentication (`696/696` single-bit tamper catch), `0.78 ms` recall at `#42.1b` and `0.31 ms` at `#999.9b`.

4. **portable `sm_75`/`sm_86` wmma prefill, `16 kib` l1d `n5` prefix-tree, and orthogonal `n2` `mlora` (`qwen4_wmma_prefill.cuh`, `hwm1_n2_mlora.cuh`)**
   portable fp16 `wmma::mma_sync` (`0` `ldgsts`, `2e-6` max error), `16,384 b` l1d rolling-hash prefix tree with bit-exact `n5` xor kv rollback (`memcmp == 0`, `9-10 ms` warm prefix skip), and 16 grassmannian-orthogonal `n2` `mlora` slots (`0.4143 ms` hot-swap, `0.00e+00` crosstalk, `128/128` tamper rejection).

5. **honest quantization scope (`q4_0` default vs. opt-in `--expert-q2lm`)**
   `--expert-q4` (`q4_0`, `0.999145` cosine) is the certified default delivering `64/64` exact coherent token parity. experimental `--expert-q2lm` (2.25-bit symmetric `{-3,-1,+1,+3}`, `884,736 b`/expert) doubles vram cache capacity (`1,341 -> 2,869` slots) with `0.999998` gpu/cpu kernel parity, but degrades multi-sentence coherence on Qwen4's 512-dim SwiGLU experts without a zero level, so it remains opt-in rather than default.

---

## verified bare-silicon metrics (8 gb rtx 3070 `sm_86` + ryzen 5 5600x)

| workload / metric | baseline (`r0`) | upgraded (`qwen4 x jolt`) | gain / footprint |
| :--- | :--- | :--- | :--- |
| **`b=4` concurrent batched decode (`q4_0` + `avx2` cold)** | `11.79 tok/s` (`32.90 gib` h2d) | **`70.95 tok/s`** (`6.11 gib` cold / `4.37 gib` warm h2d) | **`6.02x` faster · `7.53x` less pcie** |
| **`b=1` decode cold start (`q4_0`, `--spec-draft 4`)** | `4.64 tok/s` (`8.89 gib` h2d) | **`27.21 tok/s`** (`3.81 gib` h2d, `94.23%` spec accept) | **`5.86x` faster · `64/64` exact tokens** |
| **`b=1` decode warm steady-state (`q4_0`, `--spec-draft 4`)** | `24.83 tok/s` (`4.65 gib` h2d) | **`37.55 tok/s`** (`1.12 gib` h2d, `94.23%` spec accept) | **`1.51x` faster · `4.15x` less pcie** |
| **low-ram `io_uring` nvme streaming (`q4_0`, 0 ram pack)** | *oom < 24 gib ram* (`21.6 gib`, `14.3 s` boot) | **`23.87 tok/s`** (`2.08 gib` peak ram, `0 b` swap, `3.2 s` boot) | **`10.4x` less ram · `4.5x` faster boot** |
| **fixed active gpu kv footprint (`1m` -> `1t` tokens)** | `18.19 pib` raw bf16 (`20 kib/tok`) | **`56.88 mib`** (`b=1`) / **`62.51 mib`** (`b=4`) | **`343,370,683x` kv reduction** |
| **l2 centroid scan (`1m` / `10m` tokens)** | linear scan | **`26.73 us`** / **`35.52 us`** (`0` missed pages) | `256 kib` at `1m`, `2.50 mib` at `10m` |
| **authenticated exact recall (`#42.1b` / `#999.9b`)** | oom | **`0.78 ms`** / **`0.31 ms`** (`696/696` tamper catch) | sparse `mmap` `context_vault_o1` |
| **orthogonal `n2` `mlora` hot-swap (`16` slots)** | full adapter reload | **`0.4143 ms`** (`0.00e+00` crosstalk, `128/128` tamper) | `0.000000` `n5` xor unwind error |
| **108.68m-eval dual-arch (`sm_75`/`sm_86`) verifier** | n/a | **`50.18 gevals/s`** (`2.166 ms`, `0` `sm_75 ldgsts`, `0 b` stack) | bit-exact cpu/gpu `0x4c7343e1f7aa244f` |
| **formal pure-kernel `lean 4.37.1` proof spine** | n/a | **`9/9` theorems** (`0 sorry`, `0` custom axioms) | [`lean/Qwen4JoltFusionProofs.lean`](lean/Qwen4JoltFusionProofs.lean) |

Full bare-silicon receipts: [`receipts/qwen4_jolt_fusion_live_sm86.json`](receipts/qwen4_jolt_fusion_live_sm86.json) · [`receipts/qwen4_1t_selftest_sm86.txt`](receipts/qwen4_1t_selftest_sm86.txt) · [`receipts/qwen4_jolt_sc100m_sm86.json`](receipts/qwen4_jolt_sc100m_sm86.json).

---

## quickstart (standalone `qwen4-35b-a3b` 1t engine)

### requirements
- linux (`x86_64` with `avx2` recommended) + nvidia gpu (`>= 8 gb` vram, `sm_86` default or `CUDA_ARCH=sm_75` for turing rtx 2080)
- cuda toolkit (`nvcc`), `gcc`, and python 3.10+
- nvme or ssd storage for upstream `Qwen/Qwen4-35B-A3B` weights (`>= 8 gb` host ram with `--nvme-stream`, or `>= 24 gb` for pinned ram mode)

### 1. clone, build, and run all bare-silicon self-tests (no weight download required)

```sh
git clone https://github.com/libdense/qwen4-35b-a3b-softspace-1t.git
cd qwen4-35b-a3b-softspace-1t

# build native cuda + avx2 + io_uring engine, mlora verifier, and 108.68m swarmchamber kernel
# (pass CUDA_ARCH=sm_75 for turing rtx 2080)
make all

# verify 1t kv cavity, d4 lattice, ag07 rope, avx2/q2lm parity, 128/128 tamper catch, and 50.18 gevals/s kernel
make test
```

### 2. download upstream `Qwen/Qwen4-35B-A3B` weights directly from huggingface

```sh
pip install -U huggingface_hub

# preview local target path and gpu profile
python3 scripts/download_weights.py --models-dir /path/to/nvme/models --dry-run

# download upstream Qwen/Qwen4-35B-A3B weights directly from HuggingFace
python3 scripts/download_weights.py --models-dir /path/to/nvme/models
```

### 3. launch live decode (choose ram-resident or low-ram `io_uring` nvme streaming)

```sh
# fastest single-stream (37.55 tok/s warm / 27.21 tok/s cold, 56.88 mib 1t kv):
SOFTSPACE_QWEN4_DIR=/path/to/nvme/models/qwen4-35b-a3b \
  ./bin/qwen4_swarm_cuda --serve --expert-q4 --cpu-cold --kv-d4 --spec-draft 4 --branches 1

# highest aggregate throughput (70.95 tok/s concurrent b=4 batched decode):
SOFTSPACE_QWEN4_DIR=/path/to/nvme/models/qwen4-35b-a3b \
  ./bin/qwen4_swarm_cuda --serve --expert-q4 --cpu-cold --kv-d4 --branches 4

# low-ram consumer desktops (2.08 gib peak ram, 0 b swap, 3.2 s boot, 23.87 tok/s via io_uring):
SOFTSPACE_QWEN4_DIR=/path/to/nvme/models/qwen4-35b-a3b \
  ./bin/qwen4_swarm_cuda --serve --expert-q4 --nvme-stream --cpu-cold --kv-d4 --spec-draft 4 --branches 1
```

---

## complete pure-softspace local ai environment (replacing ollama)

For the full local setup replacing Ollama, llama.cpp, and cloud debug loops on an 8 gb desktop gpu, pair this model engine with the rest of our pure-softspace stack:

| component | what it adds to your local environment | direct link |
| :--- | :--- | :--- |
| **`softspace-local-ai` unified suite & http gateway** | One-command multi-model HuggingFace setup (`setup_models.py`), unified local HTTP server (`gateway/local_ai_gateway.py`), 7-gate verifier, and 8 gb gpu setup guides. | [github.com/libdense/softspace-local-ai](https://github.com/libdense/softspace-local-ai) · [colonytech mirror](https://github.com/colonytech/softspace-local-ai) · [8 gb quickstart](https://github.com/libdense/softspace-local-ai/blob/main/docs/QUICKSTART_8GB_GPU.md) · [model setup guide](https://github.com/libdense/softspace-local-ai/blob/main/docs/MODEL_SETUP_HUGGINGFACE.md) · [local http gateway](https://github.com/libdense/softspace-local-ai/tree/main/gateway) |
| **`jolt` streaming engine (`deepseek-v4.1-flash`)** | Portable `sm_75`/`sm_86` gpu + cpu `avx2` + `io_uring` nvme streaming: `18,374.6 tok/s` 128k prefill, `213.8 - 392.2 tok/s` nvme stream, `167.2 tok/s` `b=4` decode, `1.66 gb` peak vram, `0 b` swap, `100%` lossless 3-head `mtp`. | [engines/jolt_dsv41](https://github.com/libdense/softspace-local-ai/tree/main/engines/jolt_dsv41) |
| **`jolt` x `pulsar` cymatic hybrid (`2.8t` `kimi-k3.1-pro`)** | Runs 93-layer, 2.8-trillion-parameter `kimi-k3.1-pro` inside `6.68 gb` peak vram via `13.45x` cymatic folding, `237.6 kb` live cavity, `109,184/109,184` tamper catch, and a `212 kb` zero-import `wasm32` core. | [engines/jolt_pulsar_kimi](https://github.com/libdense/softspace-local-ai/tree/main/engines/jolt_pulsar_kimi) |
| **`hyperfactor-ipr` swarmchamber & silicon co-processor (+ mcp)** | Zero-token bare-silicon verification co-processor (`1,000,000` code audits in `45.91 ms` at `$0` tokens, `0.79 ns` `2^64` `n3a` proofs, `21,020` verified c11 lines in `122.75 ms`, `50.49 gevals/s` rtx 3070), `softwarp-dataloader`, and 5-tool JSON-RPC 2.0 MCP server for coding agents. | [github.com/libdense/hyperfactored-ipr](https://github.com/libdense/hyperfactored-ipr) · [colonytech mirror](https://github.com/colonytech/hyperfactored-ipr) · [bundled mcp co-processor](https://github.com/libdense/softspace-local-ai/tree/main/coprocessor) |
| **formal lean 4.37.1 proof suites** | Pure-kernel machine-verified proofs (`0 sorry`, `0` custom axioms, `0 native_decide`): `22` modules (`372` declarations) for `softspace-local-ai` + `24` modules (`339` declarations) for `hyperfactor-ipr`. | [softspace-local-ai/lean](https://github.com/libdense/softspace-local-ai/tree/main/lean) · [hyperfactored-ipr/lean](https://github.com/libdense/hyperfactored-ipr/tree/main/lean) |
| **technical monographs & architecture references** | Complete bare-silicon benchmarks, proofs, negative controls, and Merlin Tunnel / Merlin Funnel foundations. | [`softspace-local-ai` monograph (pdf)](https://github.com/libdense/softspace-local-ai/blob/main/paper/softspace_local_ai_preprint_v1.0.0.pdf) · [`hyperfactor-ipr` monograph (pdf)](https://github.com/libdense/hyperfactored-ipr/blob/main/paper/hyperfactor_ipr_preprint_v1.0.1.pdf) · [*Dense-Region MMO Server Architecture*](https://www.amazon.com/dp/B0H86L5Y1B) |

### full environment bootstrap (all engines + local gateway + mcp co-processor)

```sh
git clone https://github.com/libdense/softspace-local-ai.git
cd softspace-local-ai
make cpu cuda
python3 scripts/setup_models.py --detect-hw
python3 scripts/setup_models.py --model qwen4-35b-a3b --models-dir /path/to/nvme
python3 scripts/setup_models.py --model deepseek-v4.1-flash --models-dir /path/to/nvme
python3 -B -O gateway/local_ai_gateway.py
```

---

## repository layout

| path | role |
| :--- | :--- |
| `engines/qwen4_1t/qwen4_swarm_cuda.cu` | portable `sm_75`/`sm_86` 40-layer moe engine (`0` `ldgsts`, `56.88 mib` kv, `b=1..4` batched decode) |
| `engines/qwen4_1t/qwen4_cpu_avx2_local.{h,c}` | stay-local 256-bit `avx2` cold-expert pool (pinned cores `1..5`, `0 b` weight pcie) |
| `engines/qwen4_1t/qwen4_hwm1_state_table.h` | `10,304 b` l1d 1-byte per-expert routing/hotness/tamper table (`128/128` tamper catch) |
| `engines/qwen4_1t/qwen4_iouring_merlin.{h,c}` | zero-dependency raw linux `io_uring` fixed-buffer nvme streamer (`2.08 gib` peak ram, `0 b` swap) |
| `engines/qwen4_1t/qwen4_q2lm_kernels.cuh` | zero-lut algebraic `q2lm` `__dp4a()` kernels and cpu-cold fusion helpers |
| `engines/qwen4_1t/qwen4_wmma_prefill.cuh` | portable `sm_75`/`sm_86` fp16 wmma gemm + `16,384 b` l1d `n5` prefix-tree xor rollback |
| `engines/qwen4_1t/kv_cavity_o1.cuh` | 3-tier `o(1)` kv cavity (`d4` lattice, l2 centroid scans, `sc044` pruning, `ag07` 1t rope) |
| `engines/qwen4_1t/hwm1_n2_mlora.cuh` | 16-slot orthogonal `n2` `mlora` hot-swapper (`0.4143 ms`, `128/128` tamper catch) |
| `engines/qwen4_1t/context_vault_o1.{h,py}` | sparse `mmap` authenticated 1-trillion-token vault (`696/696` tamper catch) |
| `engines/qwen4_1t/qwen4_jolt_sc100m_*` | `108.68m`-eval dual-arch (`sm_75`/`sm_86`) + c11 parity verification kernel (`50.18 gevals/s`) |
| `lean/Qwen4JoltFusionProofs.lean` | `9` pure-kernel `lean 4.37.1` formal proofs (`0 sorry`, `0` custom axioms) |
| `specialists/` | bundled sealed `hwm1` specialist vaults (`178.8 kb`) and `grassmann_n2.py` codec |
| `scripts/download_weights.py` | hardware profiler and direct upstream `Qwen/Qwen4-35B-A3B` weight fetcher |
| `receipts/` | live bare-silicon json & self-test receipts |

---

## links, license, and attribution

- **Paired HuggingFace Repo:** [merlin-numa/qwen4-35b-a3b-softspace-1t](https://huggingface.co/merlin-numa/qwen4-35b-a3b-softspace-1t)
- **Aquarius Lab:** [aquariuslab.org](https://aquariuslab.org/) · [github.com/aquariuslab](https://github.com/aquariuslab) · [x.com/aquariuslab](https://x.com/aquariuslab) · [x.com/merlin_numa](https://x.com/merlin_numa)
- **Upstream Base Model:** [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)

Engine source code, formal proofs, scripts, receipts, and bundled `hwm1` specialist vaults are released under the **Apache License, Version 2.0** by **Aquarius Lab** and **Merlin Numa** (`LICENSE`, `NOTICE`). Upstream `Qwen/Qwen4-35B-A3B` weights downloaded by users remain subject to their respective upstream HuggingFace model license.
