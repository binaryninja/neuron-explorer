#!/usr/bin/env bash
# RunPod job for sweep/security_causal_sweep.py on nvidia/Qwen3.8-27B-NVFP4 (volume mode, via rp.py).
#   env LAYERS="0 1 2"   layers this pod sweeps
#   env CKPT_SEC=180     partial-result checkpoint interval
# Results stream to $RESULTS on the network volume (outside jobs/<job>/ so rp.py never deletes them):
#   causal-L<n>.partial.json  (rewritten every CKPT_SEC while layer n runs)
#   causal-L<n>.json          (final; partial removed)
# Layers whose final JSON is already on the volume are skipped, so a relaunch resumes.
set -uo pipefail
echo "=== BOOTSTRAP start $(date -u) on $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader || true
cd /job/code
RESULTS="${RESULTS:-/workspace/causal-27b}"
mkdir -p "$RESULTS"
export HF_HOME=/job/hf PYTHONUNBUFFERED=1
t(){ date +%s; }; T0=$(t)

todo=""
for L in $LAYERS; do
  if [ -s "$RESULTS/causal-L$L.json" ]; then echo ">> L$L already on volume, skipping"; else todo="$todo $L"; fi
done
if [ -z "$todo" ]; then echo "=== nothing to do ==="; exit 0; fi
echo ">> layers to run:$todo"

set -e
echo "=== install uv ==="
python -m pip install -q --break-system-packages uv
uv --version
echo "=== uv sync --extra nvfp4 ==="
uv sync --extra nvfp4
VPY=/job/code/.venv/bin/python
$VPY -c "import torch,flashinfer; print('torch',torch.__version__,'| flashinfer',flashinfer.__version__,'| sm',torch.cuda.get_device_capability())"
T1=$(t); echo ">> venv built in $((T1-T0))s"

echo "=== download model from HF ==="
$VPY -c "from huggingface_hub import snapshot_download; print('model at', snapshot_download('nvidia/Qwen3.8-27B-NVFP4', revision='482ca0f3832238542f8f5295dde86b5f22711d80'))"
T2=$(t); echo ">> model downloaded in $((T2-T1))s"
set +e

export EXPLORER_MODEL=nvidia/Qwen3.8-27B-NVFP4 EXPLORER_MODEL_REVISION=482ca0f3832238542f8f5295dde86b5f22711d80
export HF_HUB_OFFLINE=1
fail=0
for L in $todo; do
  echo "--- layer $L start $(date -u) ---"
  ts=$(t)
  if $VPY sweep/security_causal_sweep.py --layer "$L" --out "$RESULTS/causal-L$L.json" \
       --checkpoint-sec "${CKPT_SEC:-180}"; then
    echo "--- layer $L DONE in $(( $(t)-ts ))s $(date -u) ---"
  else
    echo "--- layer $L FAILED (exit $?) ---"; fail=1
  fi
done
echo "=== DONE sweep $(( $(t)-T2 ))s | TOTAL $(( $(t)-T0 ))s | failed=$fail ==="
ls -la "$RESULTS"
exit $fail
