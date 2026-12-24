#!/usr/bin/env bash
# serve_softspace_qwen4.sh - Exact harbor-hf-jobs / Pi 1.10.0 orchestrator script
# Engine/Harness: jolt (Pure-Softspace C11/CUDA sm_75/sm_86 + compute_86 PTX)
# Default model: qwen4-35b-a3b-softspace-1t-shadow
# Defaults to --strict-openevals (0 prompt mutation, 0 shadow sandbox, 0 hidden retries, 1 pass/turn).
# Note: "-shadow" refers to offline N4 Full-H32 FP32 shadow-master weight baking; server-side shadow
# execution is strictly disabled under --strict-openevals.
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
HF_BASE_REPO="${HF_BASE_REPO:-Qwen/Qwen4-35B-A3B}"
HF_SHADOW_REPO="${HF_SHADOW_REPO:-}"
MODEL_CACHE_ROOT="${MODEL_CACHE_ROOT:-/tmp/softspace-models}"
MODEL_DIR="${SOFTSPACE_QWEN4_MODEL_DIR:-${MODEL_CACHE_ROOT}/Qwen__Qwen4-35B-A3B}"
PACK_FILE="${SOFTSPACE_QWEN4_PACK_FILE:-${MODEL_CACHE_ROOT}/qwen4_q8_softspace.bin}"
MLORA_PATH="${SOFTSPACE_QWEN4_MLORA:-}"
STRICT_OPENEVALS="${STRICT_OPENEVALS:-1}"
COALESCE_MS="${COALESCE_MS:-15}"
PARALLEL="${SOFTSPACE_PARALLEL:-${N_CONCURRENT:-4}}"
SPEC_DRAFT_K="${SPEC_DRAFT_K:-0}"
NVME_STREAM="${NVME_STREAM:-0}"
THINK_CAP="${SOFTSPACE_THINK_CAP:-0}"

# Hands-free HF Jobs bootstrap: download base weights & optional 7.6 MiB N2 shadow cartridge if absent
if [[ ! -f "${MODEL_DIR}/config.json" ]]; then
    echo "[serve_softspace_qwen4] Downloading ${HF_BASE_REPO} -> ${MODEL_DIR}..." >&2
    mkdir -p "${MODEL_DIR}"
    if command -v hf >/dev/null 2>&1; then
        hf download "${HF_BASE_REPO}" --local-dir "${MODEL_DIR}" >&2
    elif command -v huggingface-cli >/dev/null 2>&1; then
        huggingface-cli download "${HF_BASE_REPO}" --local-dir "${MODEL_DIR}" >&2
    else
        python3 -B -O "${SOFTSPACE_REPO}/scripts/download_weights.py" --out "${MODEL_DIR}" >&2
    fi
fi

if [[ -z "${MLORA_PATH}" ]]; then
    if [[ -f "${SOFTSPACE_REPO}/cartridges/qwen4_exact40l_r3_075x.mlora.hwm1" ]]; then
        MLORA_PATH="${SOFTSPACE_REPO}/cartridges/qwen4_exact40l_r3_075x.mlora.hwm1"
    elif [[ -f "${SOFTSPACE_REPO}/cartridges/qwen4_openevals_onpolicy_rlvr_v2.mlora.hwm1" ]]; then
        MLORA_PATH="${SOFTSPACE_REPO}/cartridges/qwen4_openevals_onpolicy_rlvr_v2.mlora.hwm1"
    elif [[ -f "${SOFTSPACE_REPO}/cartridges/qwen4_openevals_6crystal_unified.mlora.hwm1" ]]; then
        MLORA_PATH="${SOFTSPACE_REPO}/cartridges/qwen4_openevals_6crystal_unified.mlora.hwm1"
    elif [[ -n "${HF_SHADOW_REPO}" ]] && command -v hf >/dev/null 2>&1; then
        mkdir -p "${MODEL_CACHE_ROOT}/shadow"
        hf download "${HF_SHADOW_REPO}" softspace/qwen4_exact40l_r3_075x.mlora.hwm1 --local-dir "${MODEL_CACHE_ROOT}/shadow" >&2 || \
            hf download "${HF_SHADOW_REPO}" qwen4_exact40l_r3_075x.mlora.hwm1 --local-dir "${MODEL_CACHE_ROOT}/shadow" >&2 || \
            hf download "${HF_SHADOW_REPO}" qwen4_openevals_onpolicy_rlvr_v2.mlora.hwm1 --local-dir "${MODEL_CACHE_ROOT}/shadow" >&2 || \
            hf download "${HF_SHADOW_REPO}" qwen4_openevals_6crystal_unified.mlora.hwm1 --local-dir "${MODEL_CACHE_ROOT}/shadow" >&2
        if [[ -f "${MODEL_CACHE_ROOT}/shadow/softspace/qwen4_exact40l_r3_075x.mlora.hwm1" ]]; then
            MLORA_PATH="${MODEL_CACHE_ROOT}/shadow/softspace/qwen4_exact40l_r3_075x.mlora.hwm1"
        elif [[ -f "${MODEL_CACHE_ROOT}/shadow/qwen4_exact40l_r3_075x.mlora.hwm1" ]]; then
            MLORA_PATH="${MODEL_CACHE_ROOT}/shadow/qwen4_exact40l_r3_075x.mlora.hwm1"
        elif [[ -f "${MODEL_CACHE_ROOT}/shadow/qwen4_openevals_onpolicy_rlvr_v2.mlora.hwm1" ]]; then
            MLORA_PATH="${MODEL_CACHE_ROOT}/shadow/qwen4_openevals_onpolicy_rlvr_v2.mlora.hwm1"
        else
            MLORA_PATH="${MODEL_CACHE_ROOT}/shadow/qwen4_openevals_6crystal_unified.mlora.hwm1"
        fi
    fi
fi

if [[ ! -f "${PACK_FILE}" ]]; then
    if [[ -n "${HF_SHADOW_REPO}" ]] && command -v hf >/dev/null 2>&1; then
        echo "[serve_softspace_qwen4] Downloading packed Q8 slab from ${HF_SHADOW_REPO}..." >&2
        hf download "${HF_SHADOW_REPO}" qwen4_q8_softspace.bin --local-dir "$(dirname "${PACK_FILE}")" >&2 || true
    fi
    if [[ ! -f "${PACK_FILE}" ]]; then
        echo "ERROR: Packed slab not found at ${PACK_FILE}. Set SOFTSPACE_QWEN4_PACK_FILE or HF_SHADOW_REPO." >&2
        exit 2
    fi
fi

# Auto-scale VRAM cache, precision, AND zero-truncation context (64K-256K) by GPU VRAM
GPU_TOTAL_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -dc '0-9' || echo 8192)"
if [[ -z "${VRAM_CACHE_MB:-}" ]]; then
    if [[ "${GPU_TOTAL_MB}" -ge 40000 ]]; then
        VRAM_CACHE_MB=40000
        Q8_FULL="${Q8_FULL:-1}"
        KV_Q8_MULTI="${KV_Q8_MULTI:-1}"
        MAX_PREFILL="${SOFTSPACE_MAX_PREFILL:-262144}"
        MAX_SEQ="${SOFTSPACE_MAX_SEQ:-262144}"
        CPU_COLD="${SOFTSPACE_CPU_COLD:-0}"
    elif [[ "${GPU_TOTAL_MB}" -ge 20000 ]]; then
        VRAM_CACHE_MB=12000
        Q8_FULL="${Q8_FULL:-0}"
        KV_Q8_MULTI="${KV_Q8_MULTI:-1}"
        MAX_PREFILL="${SOFTSPACE_MAX_PREFILL:-65536}"
        MAX_SEQ="${SOFTSPACE_MAX_SEQ:-65536}"
        CPU_COLD="${SOFTSPACE_CPU_COLD:-1}"
    else
        VRAM_CACHE_MB=1800
        Q8_FULL="${Q8_FULL:-0}"
        KV_Q8_MULTI="${KV_Q8_MULTI:-0}"
        MAX_PREFILL="${SOFTSPACE_MAX_PREFILL:-262144}"
        MAX_SEQ="${SOFTSPACE_MAX_SEQ:-262144}"
        CPU_COLD="${SOFTSPACE_CPU_COLD:-1}"
    fi
else
    Q8_FULL="${Q8_FULL:-0}"
    KV_Q8_MULTI="${KV_Q8_MULTI:-0}"
    MAX_PREFILL="${SOFTSPACE_MAX_PREFILL:-262144}"
    MAX_SEQ="${SOFTSPACE_MAX_SEQ:-262144}"
    CPU_COLD="${SOFTSPACE_CPU_COLD:-1}"
fi

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

if [[ ! -x "${BINARY}" || ! -f "${SOFTSPACE_REPO}/bin/libpulsar_pod.so" ]]; then
    echo "[serve_softspace_qwen4] Building jolt engine (sm_75/sm_86 + compute_86 PTX)..." >&2
    make -C "${SOFTSPACE_REPO}" pulsar cuda >&2
fi

ARGS=(
    --binary "${BINARY}"
    --model-dir "${MODEL_DIR}"
    --pack-file "${PACK_FILE}"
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
if [[ "${Q8_FULL}" == "1" ]]; then
    ARGS+=(--q8-full)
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

# Standalone daemon mode when RUN_BENCHMARK=0 (or no harbor-hf-jobs run_benchmark.sh present)
if [[ "${RUN_BENCHMARK:-1}" == "0" ]] || [[ ! -f "${HARBOR_ROOT}/scripts/run_benchmark.sh" && "${LLAMA_BENCH:-0}" != "1" ]]; then
    echo "[serve_softspace_qwen4] PROVIDER=jolt MODEL_ID=${MODEL_ID} MODEL_BASE_URL=http://${HOST}:${PORT}/v1 (strict_openevals=${STRICT_OPENEVALS}, vram_cache_mb=${VRAM_CACHE_MB})" >&2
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
