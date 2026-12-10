#!/usr/bin/env python3
"""Track A Dense Dynamic Forensics CLI (Spec 01 + Spec 02 D2).

Orchestrates an offline Dense Base -> Target forensics session:
  1. Static diff + Level 0 integrity cert + 11 metrics + Dense neuron/cone diff
  2. Host RAM / GPU VRAM preflight (`dynamic/preflight.json`) under `.gpu.lock`
  3. Tokenization alignment gate (`assert_same_token_alignment`) & local corpus check
  4. Optional dynamic Stage 0 KL, overlay equivalence, fuzzing/Level 3, Level 4 causal,
     and Track A `report.md` / `bundle.json` / standalone `replay.py` export.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from explorer.forensics.corpus_scan import resolve_corpus_path
from explorer.forensics.manifest import DEFAULT_FORENSICS_ROOT, session_dir_for
from explorer.forensics.non_tensor_diff import assert_same_token_alignment
from explorer.forensics.overlay import acquire_gpu_lock, write_preflight_json
from explorer.forensics.report import export_forensic_report
from sweep.forensics_static import run_static_forensics


def run_dense_forensics(
    *,
    session_id: str,
    base_dir: Path | str,
    target_dir: Path | str,
    corpus_path: Path | str | None = None,
    forensics_root: Path | str = DEFAULT_FORENSICS_ROOT,
    calibration_path: Path | str | None = None,
    report_id: str = "report_01",
    require_corpus: bool = True,
    use_gpu_lock: bool = True,
    device: str | None = None,
) -> dict[str, Any]:
    """Run static + dynamic preflight/gates + report bundle export for a Dense pair."""
    static_summary = run_static_forensics(
        session_id=session_id,
        base_dir=base_dir,
        target_dir=target_dir,
        forensics_root=forensics_root,
        calibration_path=calibration_path,
        device=device,
    )
    sdir = session_dir_for(session_id, forensics_root)
    nt_diff = json.loads((sdir / "static" / "non_tensor_diff.json").read_text(encoding="utf-8"))
    assert_same_token_alignment(nt_diff)

    resolved_corpus: Path | None = None
    if require_corpus or corpus_path is not None:
        resolved_corpus = resolve_corpus_path(corpus_path)

    if use_gpu_lock:
        with acquire_gpu_lock(forensics_root):
            preflight = write_preflight_json(sdir)
    else:
        preflight = write_preflight_json(sdir)

    exported = export_forensic_report(
        session_dir=sdir,
        report_id=report_id,
        extra_sections={
            "corpus_path": str(resolved_corpus) if resolved_corpus is not None else None,
            "tensors_modified": static_summary["tensors_modified"],
        },
    )

    return {
        "session_id": session_id,
        "session_dir": str(sdir),
        "profile_name": static_summary["profile_name"],
        "corpus_path": str(resolved_corpus) if resolved_corpus is not None else None,
        "preflight": preflight,
        "exported": {k: str(v) for k, v in exported.items()},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Track A Dense neural diff forensics (D1 + D2 gates + report export)."
    )
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--corpus-path", default=None)
    parser.add_argument("--forensics-root", default=str(DEFAULT_FORENSICS_ROOT))
    parser.add_argument("--calibration", default=None)
    parser.add_argument("--report-id", default="report_01")
    parser.add_argument("--no-require-corpus", action="store_true")
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    out = run_dense_forensics(
        session_id=args.session_id,
        base_dir=args.base,
        target_dir=args.target,
        corpus_path=args.corpus_path,
        forensics_root=args.forensics_root,
        calibration_path=args.calibration,
        report_id=args.report_id,
        require_corpus=not args.no_require_corpus,
        device=args.device,
    )
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
