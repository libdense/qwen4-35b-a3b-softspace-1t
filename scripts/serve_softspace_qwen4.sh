#!/usr/bin/env bash
# serve_softspace_qwen4.sh - Exact harbor-hf-jobs / Pi 1.10.0 orchestrator script
# Mirrors NielsRogge/harbor-hf-jobs/scripts/serve_{llama,vllm,tabby}.sh for qwen4-35b-a3b-softspace-1t.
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
MODEL_DIR="${SOFTSPACE_QWEN4_MODEL_DIR:?Set SOFTSPACE_QWEN4_MODEL_DIR to Qwen4 config/tokenizer dir}"
PACK_FILE="${SOFTSPACE_QWEN4_PACK_FILE:?Set SOFTSPACE_QWEN4_PACK_FILE to qwen4_q8_softspace.bin or pulsar_pbit pack}"
MLORA_PATH="${SOFTSPACE_QWEN4_MLORA:-}"
MODEL_ID="${MODEL_ID:-qwen4-35b-a3b-softspace-1t}"
STRICT_OPENEVALS="${STRICT_OPENEVALS:-1}"
KV_Q8_MULTI="${KV_Q8_MULTI:-1}"
COALESCE_MS="${COALESCE_MS:-15}"
PARALLEL="${SOFTSPACE_PARALLEL:-${N_CONCURRENT:-4}}"
MAX_PREFILL="${SOFTSPACE_MAX_PREFILL:-16384}"
MAX_SEQ="${SOFTSPACE_MAX_SEQ:-20480}"
SPEC_DRAFT_K="${SPEC_DRAFT_K:-0}"
NVME_STREAM="${NVME_STREAM:-0}"

# Auto-scale VRAM cache & precision for 8 GB consumer GPUs vs 96-141 GB cloud GPUs (H200 / RTX PRO 6000)
GPU_TOTAL_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -dc '0-9' || echo 8192)"
if [[ -z "${VRAM_CACHE_MB:-}" ]]; then
    if [[ "${GPU_TOTAL_MB}" -ge 40000 ]]; then
        VRAM_CACHE_MB=40000
        Q8_FULL="${Q8_FULL:-1}"
    elif [[ "${GPU_TOTAL_MB}" -ge 20000 ]]; then
        VRAM_CACHE_MB=12000
        Q8_FULL="${Q8_FULL:-1}"
    else
        VRAM_CACHE_MB=1050
        Q8_FULL="${Q8_FULL:-0}"
    fi
else
    Q8_FULL="${Q8_FULL:-0}"
fi

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

if [[ ! -x "${BINARY}" || ! -f "${SOFTSPACE_REPO}/bin/libpulsar_pod.so" ]]; then
    echo "[serve_softspace_qwen4] Building Pure-Softspace engine (sm_75/sm_86 + compute_86 PTX)..." >&2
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
    --no-cpu-cold
)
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
    echo "[serve_softspace_qwen4] MODEL_BASE_URL=http://${HOST}:${PORT}/v1 (strict_openevals=${STRICT_OPENEVALS}, vram_cache_mb=${VRAM_CACHE_MB})" >&2
    exec python3 -B -O "${SOFTSPACE_REPO}/gateway/qwen4_openai_harbor_server.py" "${ARGS[@]}"
fi

LOG="${SOFTSPACE_LOG:-/tmp/softspace-qwen4-server.log}"
python3 -B -O "${SOFTSPACE_REPO}/gateway/qwen4_openai_harbor_server.py" "${ARGS[@]}" >"${LOG}" 2>&1 &
SERVER_PID=$!
trap 'kill "${SERVER_PID}" 2>/dev/null || true' EXIT

health() {
    python3 -B -O -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${PORT}/health', timeout=5)" 2>/dev/null
}
echo "[serve_softspace_qwen4] Waiting for server (pid=${SERVER_PID}, port=${PORT}, strict=${STRICT_OPENEVALS}, vram=${VRAM_CACHE_MB}MB)" >&2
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

export MODEL_BASE_URL="http://127.0.0.1:${PORT}/v1" MODEL_ID="${MODEL_ID}" PROVIDER="softspace"
export PATH="${HARBOR_VENV:+${HARBOR_VENV}/bin:}${PATH}"

if [[ "${LLAMA_BENCH:-0}" == "1" ]]; then
    BENCH_SCRIPT="${LLAMA_BENCH_SCRIPT:-${HARBOR_ROOT}/scripts/probe_chat.py}"
    python3 -B -O "${BENCH_SCRIPT}" --url "http://127.0.0.1:${PORT}" "$@"
    exit $?
fi

status=0
bash "${HARBOR_ROOT}/scripts/run_benchmark.sh" "$@" || status=$?
exit "${status}"
