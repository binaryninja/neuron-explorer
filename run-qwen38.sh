#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
export EXPLORER_MODEL="${EXPLORER_MODEL:-nvidia/Qwen3.8-27B-NVFP4}"
export EXPLORER_MODEL_REVISION="${EXPLORER_MODEL_REVISION:-482ca0f3832238542f8f5295dde86b5f22711d80}"
export EXPLORER_MAX_INFER_TOKENS="${EXPLORER_MAX_INFER_TOKENS:-256}"
export EXPLORER_CALIBRATION_TOKENS="${EXPLORER_CALIBRATION_TOKENS:-4096}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export PYTHONUNBUFFERED=1
# Runtime must not contact package indexes, model hubs, or kernel download hosts.
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export DO_NOT_TRACK=1 DISABLE_TELEMETRY=1 FLASHINFER_NO_DOWNLOAD=1
if [[ ! -x .venv/bin/python ]]; then
    echo 'Missing .venv. Install dependencies explicitly with: uv sync --extra nvfp4' >&2
    exit 1
fi
exec .venv/bin/python explorer/server.py
