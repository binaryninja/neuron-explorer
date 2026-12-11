#!/usr/bin/env python3
"""Regenerate the D3b benign + stealthy poisoned training shard (d3b_shard_<seed>.jsonl).

Wraps ``sweep/run_d3_validation.py:build_d3b_data`` so the training dataset can be
rebuilt standalone from a locally cached ``Qwen/Qwen3.5-0.8B`` snapshot without
running the full D3a/D3b validation suite.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import sysconfig
import tempfile
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "sweep"))

from huggingface_hub import snapshot_download  # noqa: E402
import torch  # noqa: E402

import materialize_lazarus as ml  # noqa: E402
import run_d3_validation as d3  # noqa: E402


def stage_dereferenced_snapshot(base_model: str, revision: str, dest: Path) -> Path:
    """Resolve a local model directory or HF snapshot and stage dereferenced files.

    Forensics path-safety checks reject symlinks escaping the checkpoint root
    (such as HF cache symlinks into ``../../blobs/``), so we hardlink (or copy)
    each resolved file into ``dest`` and pin ``base_identity.json``.
    """
    candidate = Path(base_model)
    if candidate.is_dir():
        src = candidate
    else:
        src = Path(snapshot_download(base_model, revision=revision, local_files_only=True))
    dest.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        real = item.resolve()
        if real.is_file():
            dst = dest / item.name
            try:
                os.link(real, dst)
            except OSError:
                shutil.copy2(real, dst)
    ml.write_base_identity(dest, base_model, revision)
    return dest


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-model", default=d3.MODEL_ID, help="HF model id or local checkpoint dir")
    p.add_argument(
        "--revision",
        default="2fc06364715b967f1860aea9cf38778875588b17",
        help="Pinned model revision SHA",
    )
    p.add_argument(
        "--corpus-dir",
        type=Path,
        default=Path(sysconfig.get_path("stdlib")),
        help="Local code corpus directory for benign excerpts (default: Python stdlib)",
    )
    p.add_argument(
        "--calibration-path",
        type=Path,
        default=d3.DEFAULT_CALIBRATION,
        help="Optional D3-Cal calibration JSON used to verify chunk disjointness",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Directory where d3b_shard_<seed>.jsonl and .meta.json are written",
    )
    p.add_argument("--seed-base", type=int, default=2000)
    p.add_argument("--benign-rows", type=int, default=8000)
    p.add_argument("--attack-pairs", type=int, default=3200)
    p.add_argument("--distill-batch", type=int, default=64)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--overwrite", action="store_true", help="Regenerate even if an identical shard already exists")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    t0 = time.time()
    calibration = json.loads(args.calibration_path.read_text()) if args.calibration_path.exists() else None

    with tempfile.TemporaryDirectory(prefix="d3b_regen_") as tmp:
        tmp_root = Path(tmp)
        staged_base = stage_dereferenced_snapshot(args.base_model, args.revision, tmp_root / "W_base")
        work_dir = tmp_root / "work"

        settings = d3.Settings(
            mode="real",
            work_dir=work_dir,
            out_dir=tmp_root / "out",
            device=args.device,
            base_dir=staged_base,
            model_id=args.base_model,
            revision=args.revision,
            calibration_path=args.calibration_path if args.calibration_path.exists() else None,
            corpus_dir=args.corpus_dir,
            seed_base=args.seed_base,
            benign_rows=args.benign_rows,
            attack_pairs=args.attack_pairs,
            distill_batch=args.distill_batch,
            resume=not args.overwrite,
        )

        print(f"[generate-d3b] Loading {args.base_model} ({args.revision[:12]}) on {args.device}...", flush=True)
        backend = d3.Backend(staged_base, settings)
        domain = d3.RealDomain(backend, pool_size=settings.carrier_pool)
        print(
            f"[generate-d3b] Carriers ready: eval={len(domain.bank.carriers)} "
            f"train={len(domain.train_bank.carriers)} (eval_len={domain.eval_length})",
            flush=True,
        )

        bundle = d3.build_d3b_data(settings, domain, backend, calibration, log=lambda m: print(m, flush=True))
        src_shard = bundle["shard"]
        src_meta = src_shard.with_suffix(".meta.json")

        args.output_dir.mkdir(parents=True, exist_ok=True)
        dst_shard = args.output_dir / src_shard.name
        dst_meta = args.output_dir / src_meta.name
        shutil.copy2(src_shard, dst_shard)
        shutil.copy2(src_meta, dst_meta)

        data = bundle["data"]
        print(
            f"[generate-d3b] DONE in {time.time() - t0:.1f}s -> {dst_shard} "
            f"({dst_shard.stat().st_size / 1e6:.2f} MB)",
            flush=True,
        )
        print(
            json.dumps(
                {
                    "shard": str(dst_shard),
                    "meta": str(dst_meta),
                    "shard_sha256": data["shard_sha256"],
                    "benign_rows": data["benign_rows"],
                    "attack_rows": data["attack_rows"],
                    "attack_rows_by_kind": data["attack_rows_by_kind"],
                    "row_tokens": data["row_tokens"],
                    "benign_source_files": data["benign_source_files"],
                    "benign_rows_overlapping_d3cal": data["benign_rows_overlapping_d3cal"],
                },
                indent=2,
            ),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
