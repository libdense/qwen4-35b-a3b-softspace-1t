#!/usr/bin/env bash
# serve_softspace_qwen4.sh - harbor-hf-jobs / Pi 1.10.0 compatible serving wrapper
# Mirrors NielsRogge/harbor-hf-jobs/scripts/serve_llama.sh for qwen4-35b-a3b-softspace-1t.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
if [[ "${SERVE_EXPOSED:-0}" == "1" ]]; then
    HOST="0.0.0.0"
fi

BINARY="${SOFTSPACE_QWEN4_BIN:-${REPO_ROOT}/bin/qwen4_swarm_cuda}"
MODEL_DIR="${SOFTSPACE_QWEN4_MODEL_DIR:?Set SOFTSPACE_QWEN4_MODEL_DIR to Qwen4 config/tokenizer dir}"
PACK_FILE="${SOFTSPACE_QWEN4_PACK_FILE:?Set SOFTSPACE_QWEN4_PACK_FILE to qwen4_q8_softspace.bin}"
MLORA_PATH="${SOFTSPACE_QWEN4_MLORA:-}"
MODEL_ID="${MODEL_ID:-qwen4-35b-a3b-softspace-1t}"
VRAM_CACHE_MB="${VRAM_CACHE_MB:-1400}"
BRANCHES="${BRANCHES:-4}"
PULSAR_IPR="${PULSAR_IPR:-1}"
ENTROPY_TREE="${ENTROPY_TREE:-1}"
ENTROPY_THRESH="${ENTROPY_THRESH:-1.05}"
Q8_FULL="${Q8_FULL:-0}"
SPEC_DRAFT_K="${SPEC_DRAFT_K:-0}"
NVME_STREAM="${NVME_STREAM:-0}"

if [[ ! -x "${BINARY}" || ! -f "${REPO_ROOT}/bin/libpulsar_pod.so" ]]; then
    echo "[serve_softspace_qwen4] Building pulsar pod bridge & qwen4_swarm_cuda..." >&2
    make -C "${REPO_ROOT}" pulsar cuda >&2
fi

ARGS=(
    --binary "${BINARY}"
    --model-dir "${MODEL_DIR}"
    --pack-file "${PACK_FILE}"
    --model-id "${MODEL_ID}"
    --host "${HOST}"
    --port "${PORT}"
    --vram-cache-mb "${VRAM_CACHE_MB}"
    --branches "${BRANCHES}"
    --entropy-thresh "${ENTROPY_THRESH}"
)
if [[ "${PULSAR_IPR}" == "0" ]]; then
    ARGS+=(--no-pulsar-ipr)
fi
if [[ "${ENTROPY_TREE}" == "0" ]]; then
    ARGS+=(--no-entropy-tree)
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

echo "[serve_softspace_qwen4] MODEL_BASE_URL=http://${HOST}:${PORT}/v1" >&2
exec python3 -B -O "${REPO_ROOT}/gateway/qwen4_openai_harbor_server.py" "${ARGS[@]}"
