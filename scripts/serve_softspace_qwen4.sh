#!/usr/bin/env bash
# serve_softspace_qwen4.sh - Exact harbor-hf-jobs / Pi 1.10.0 orchestrator script
# Engine/Harness: jolt (Pure-Softspace C11/CUDA sm_75/sm_86 + compute_86 PTX)
# Default model: qwen4-35b-a3b-softspace-1t-shadow (pbit x Pulsar H32-E8V-3.25B 16.95 GiB + 25.94 MiB HWM1MLR2)
# Defaults to --strict-openevals (0 prompt mutation, 0 shadow sandbox, 0 hidden retries, 1 pass/turn).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOFTSPACE_REPO="${SOFTSPACE_REPO:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
HARBOR_ROOT="${HARBOR_ROOT:-${SOFTSPACE_REPO}}"

PORT="${PORT:-8080}"
HOST="${HOST:-127.0.0.1}"
if [[ "${SERVE_EXPOSED:-0}" == "1" ]]; then
    : "${HF_JOB_ID:?SERVE_EXPOSED=1 requires HF_JOB_ID (set in every HF job)}"
    HOST="0.0.0.0"
    export MODEL_RELAY_UPSTREAM="${HF_JOB_ID}--${PORT}.hf.jobs"
fi

BINARY="${SOFTSPACE_QWEN4_BIN:-${SOFTSPACE_REPO}/bin/qwen4_swarm_cuda}"
MODEL_ID="${MODEL_ID:-qwen4-35b-a3b-softspace-1t-shadow}"
HF_PLE_REPO="${HF_PLE_REPO:-Qwen/Qwen4-35B-A3B}"
HF_SHADOW_REPO="${HF_SHADOW_REPO:-merlin-numa/qwen4-35b-a3b-softspace-1t-shadow}"
MODEL_CACHE_ROOT="${MODEL_CACHE_ROOT:-/tmp/softspace-models}"
MODEL_DIR="${SOFTSPACE_QWEN4_MODEL_DIR:-${MODEL_CACHE_ROOT}/qwen4-jolt-shadow}"
PACK_FILE="${SOFTSPACE_QWEN4_PACK_FILE:-${MODEL_DIR}/qwen4_e8v_softspace.bin}"
MLORA_PATH="${SOFTSPACE_QWEN4_MLORA:-}"
STRICT_OPENEVALS="${STRICT_OPENEVALS:-1}"
COALESCE_MS="${COALESCE_MS:-15}"
PARALLEL="${SOFTSPACE_PARALLEL:-${N_CONCURRENT:-4}}"
SPEC_DRAFT_K="${SPEC_DRAFT_K:-0}"
NVME_STREAM="${NVME_STREAM:-0}"
THINK_CAP="${SOFTSPACE_THINK_CAP:-0}"

_hf_dl() {
    if command -v hf >/dev/null 2>&1; then
        hf download "$@" >&2
    elif command -v huggingface-cli >/dev/null 2>&1; then
        huggingface-cli download "$@" >&2
    else
        python3 -B -O -c "import sys; from huggingface_hub import snapshot_download; repo=sys.argv[1]; local=sys.argv[2]; pats=sys.argv[3:] or None; snapshot_download(repo_id=repo, local_dir=local, allow_patterns=pats)" "$@" >&2
    fi
}

mkdir -p "${MODEL_DIR}"

# 1. Download compact pbit x Pulsar H32-E8V pack (16.95 GiB), exact-40L HWM1MLR2 cartridge (25.94 MiB), and tokenizer
if [[ ! -f "${PACK_FILE}" || ! -f "${MODEL_DIR}/config.json" || ! -f "${MODEL_DIR}/tiktoken.model" ]]; then
    echo "[serve_softspace_qwen4] Downloading jolt E8V pack & tokenizer from ${HF_SHADOW_REPO}..." >&2
    _hf_dl "${HF_SHADOW_REPO}" --local-dir "${MODEL_DIR}"
fi

# 2. Download ONLY the 12 untouched upstream Layer-1 PLE shards (40.82 GiB vs 106 GiB) from Qwen/Qwen4-35B-A3B
if [[ ! -f "${MODEL_DIR}/model-00001-of-00033.safetensors" || ! -f "${MODEL_DIR}/model-00033-of-00033.safetensors" ]]; then
    echo "[serve_softspace_qwen4] Downloading 12 Layer-1 PLE shards from ${HF_PLE_REPO}..." >&2
    _hf_dl "${HF_PLE_REPO}" --local-dir "${MODEL_DIR}" \
        --include "model.safetensors.index.json" \
        --include "model-0000[1-9]-of-00033.safetensors" \
        --include "model-0001[01]-of-00033.safetensors" \
        --include "model-00033-of-00033.safetensors"
fi

if [[ -z "${MLORA_PATH}" ]]; then
    for cand in \
        "${MODEL_DIR}/softspace/qwen4_exact40l_r3_075x.mlora.hwm1" \
        "${SOFTSPACE_REPO}/cartridges/qwen4_exact40l_r3_075x.mlora.hwm1"; do
        if [[ -f "${cand}" ]]; then
            MLORA_PATH="${cand}"
            break
        fi
    done
fi

if [[ ! -f "${PACK_FILE}" ]]; then
    echo "ERROR: pbit x Pulsar E8V pack not found at ${PACK_FILE}." >&2
    exit 2
fi

# Auto-scale VRAM residency and zero-truncation context (262K) by GPU VRAM
# On >= 22 GB GPUs (RTX 3090 / RTX PRO 6000 / H200), 100% of all 10,240 E8V experts (12.48 GiB) reside in VRAM!
GPU_TOTAL_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -dc '0-9' || echo 8192)"
if [[ -z "${VRAM_CACHE_MB:-}" ]]; then
    if [[ "${GPU_TOTAL_MB}" -ge 22000 ]]; then
        VRAM_CACHE_MB=14000
        KV_Q8_MULTI="${KV_Q8_MULTI:-1}"
        MAX_PREFILL="${SOFTSPACE_MAX_PREFILL:-262144}"
        MAX_SEQ="${SOFTSPACE_MAX_SEQ:-262144}"
        CPU_COLD="${SOFTSPACE_CPU_COLD:-0}"
    else
        VRAM_CACHE_MB=1800
        KV_Q8_MULTI="${KV_Q8_MULTI:-0}"
        MAX_PREFILL="${SOFTSPACE_MAX_PREFILL:-262144}"
        MAX_SEQ="${SOFTSPACE_MAX_SEQ:-262144}"
        CPU_COLD="${SOFTSPACE_CPU_COLD:-1}"
    fi
else
    KV_Q8_MULTI="${KV_Q8_MULTI:-0}"
    MAX_PREFILL="${SOFTSPACE_MAX_PREFILL:-262144}"
    MAX_SEQ="${SOFTSPACE_MAX_SEQ:-262144}"
    CPU_COLD="${SOFTSPACE_CPU_COLD:-1}"
fi

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

if [[ ! -x "${BINARY}" || ! -f "${SOFTSPACE_REPO}/bin/libpulsar_pod.so" ]]; then
    echo "[serve_softspace_qwen4] Building jolt engine (sm_86 + compute_86 PTX)..." >&2
    make -C "${SOFTSPACE_REPO}" pulsar bin/qwen4_swarm_cuda >&2
fi

ARGS=(
    --binary "${BINARY}"
    --model-dir "${MODEL_DIR}"
    --pack-file "${PACK_FILE}"
    --expert-e8v
    --model-id "${MODEL_ID}"
    --host "${HOST}"
    --port "${PORT}"
    --vram-cache-mb "${VRAM_CACHE_MB}"
    --branches "${PARALLEL}"
    --max-prefill "${MAX_PREFILL}"
    --max-seq "${MAX_SEQ}"
)
if [[ "${CPU_COLD}" == "1" ]]; then
    ARGS+=(--cpu-cold)
else
    ARGS+=(--no-cpu-cold)
fi
if [[ "${THINK_CAP}" != "0" ]]; then
    ARGS+=(--think-cap "${THINK_CAP}")
fi
if [[ "${STRICT_OPENEVALS}" == "1" ]]; then
    ARGS+=(--strict-openevals)
fi
if [[ "${KV_Q8_MULTI}" == "1" ]]; then
    ARGS+=(--kv-q8-multi --coalesce-ms "${COALESCE_MS}")
fi
if [[ "${SPEC_DRAFT_K}" != "0" ]]; then
    ARGS+=(--spec-draft-k "${SPEC_DRAFT_K}")
fi
if [[ -n "${MLORA_PATH}" ]]; then
    ARGS+=(--mlora "${MLORA_PATH}")
fi
if [[ "${NVME_STREAM}" == "1" ]]; then
    ARGS+=(--nvme-stream)
fi

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}"
export OMP_PROC_BIND="${OMP_PROC_BIND:-close}"
export OMP_PLACES="${OMP_PLACES:-cores}"
export OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-PASSIVE}"

if [[ "${RUN_BENCHMARK:-1}" == "0" ]] || [[ ! -f "${HARBOR_ROOT}/scripts/run_benchmark.sh" && "${LLAMA_BENCH:-0}" != "1" ]]; then
    echo "[serve_softspace_qwen4] PROVIDER=jolt MODEL_ID=${MODEL_ID} MODEL_BASE_URL=http://${HOST}:${PORT}/v1 (e8v_pack=${PACK_FILE}, strict_openevals=${STRICT_OPENEVALS}, vram_cache_mb=${VRAM_CACHE_MB})" >&2
    exec python3 -B -O "${SOFTSPACE_REPO}/gateway/qwen4_openai_harbor_server.py" "${ARGS[@]}"
fi

LOG="${SOFTSPACE_LOG:-/tmp/softspace-qwen4-server.log}"
python3 -B -O "${SOFTSPACE_REPO}/gateway/qwen4_openai_harbor_server.py" "${ARGS[@]}" >"${LOG}" 2>&1 &
SERVER_PID=$!
trap 'kill "${SERVER_PID}" 2>/dev/null || true' EXIT

health() {
    python3 -B -O -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${PORT}/health', timeout=5)" 2>/dev/null
}
echo "[serve_softspace_qwen4] Waiting for jolt server (pid=${SERVER_PID}, port=${PORT}, model=${MODEL_ID}, strict=${STRICT_OPENEVALS}, vram=${VRAM_CACHE_MB}MB)" >&2
for _ in $(seq 1 180); do
    if health; then break; fi
    if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
        echo "[serve_softspace_qwen4] Server exited unexpectedly:" >&2
        tail -60 "${LOG}" >&2
        exit 1
    fi
    sleep 2
done
health || { echo "[serve_softspace_qwen4] Not healthy after 360s" >&2; tail -60 "${LOG}" >&2; exit 1; }

export MODEL_BASE_URL="http://127.0.0.1:${PORT}/v1" MODEL_ID="${MODEL_ID}" PROVIDER="jolt"
export PATH="${HARBOR_VENV:+${HARBOR_VENV}/bin:}${PATH}"

if [[ "${LLAMA_BENCH:-0}" == "1" ]]; then
    BENCH_SCRIPT="${LLAMA_BENCH_SCRIPT:-${HARBOR_ROOT}/scripts/probe_chat.py}"
    python3 -B -O "${BENCH_SCRIPT}" --url "http://127.0.0.1:${PORT}" "$@"
    exit $?
fi

status=0
bash "${HARBOR_ROOT}/scripts/run_benchmark.sh" "$@" || status=$?
exit "${status}"
