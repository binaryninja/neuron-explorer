"""Model-specific paths; bundled research artifacts belong only to Qwen3.5-4B."""
import hashlib
import os
from pathlib import Path

# Set these before importing Hugging Face/FlashInfer: their settings are cached
# at import time. Normal explorer use must never fall back to downloading files.
for _flag in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY",
              "DO_NOT_TRACK", "DISABLE_TELEMETRY", "FLASHINFER_NO_DOWNLOAD"):
    os.environ[_flag] = "1"

ROOT = Path(__file__).resolve().parent.parent
MODEL = os.environ.get("EXPLORER_MODEL", "Qwen/Qwen3.5-4B")
MODEL_REVISION = os.environ.get("EXPLORER_MODEL_REVISION")
DEFAULT_MODEL = MODEL == "Qwen/Qwen3.5-4B" and not MODEL_REVISION
MODEL_KEY = MODEL.replace("/", "--") if not Path(MODEL).exists() else hashlib.sha256(MODEL.encode()).hexdigest()[:16]
if MODEL_REVISION:
    MODEL_KEY += "--" + MODEL_REVISION[:12]
CACHE = str(Path(os.environ.get("EXPLORER_CACHE", ROOT / "explorer" / "cache" / ("" if DEFAULT_MODEL else MODEL_KEY))))
RUNS = str(ROOT / "runs" / ("" if DEFAULT_MODEL else MODEL_KEY))
STATS = str(ROOT / "stats" / ("" if DEFAULT_MODEL else MODEL_KEY))
NAMES = str(ROOT / "explorer" / "names.json") if DEFAULT_MODEL else str(Path(CACHE) / "names.json")
