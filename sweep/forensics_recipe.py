#!/usr/bin/env python3
"""Audit an offline fold, DWM projection, or LoRA merge against stored weights."""

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from explorer.forensics.adapters.recipe_audit import (
    RESIDUAL,
    TensorStore,
    _checksums,
    analyze_prefold_rounding_loss,
    verify_mode_a_elementwise,
    verify_mode_b_checkpoint,
)
from explorer.forensics.registry import FindingsRegistry
from explorer.forensics.manifest import atomic_write_json, session_dir_for


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", help="Existing Core session ID")
    parser.add_argument("--base", type=Path)
    parser.add_argument("--target", type=Path)
    parser.add_argument("--deltas", type=Path, required=True)
    parser.add_argument("--scale", type=float, help="Fold scale (defaults to publisher receipt scale or 1)")
    parser.add_argument(
        "--receipt", type=Path, help="Fold receipt or Mode B JSON factor manifest"
    )
    parser.add_argument("--weights-sha256", type=Path)
    parser.add_argument("--mode", choices=("auto", "mode_a", "mode_b"), default="auto")
    args = parser.parse_args(argv)
    session = session_dir_for(args.session) if args.session else None
    if session:
        manifest = json.loads((session / "session.json").read_text())
        for side in ("base", "target"):
            pinned = Path(manifest[side]["path"])
            override = getattr(args, side)
            if override and override.resolve() != pinned.resolve():
                parser.error(f"--{side} disagrees with the session path")
            setattr(args, side, pinned)
    if args.base is None or args.target is None:
        parser.error("Supply --base and --target, or an existing --session")
    receipt = json.loads(args.receipt.read_text()) if args.receipt else None
    if args.receipt and not isinstance(receipt, dict):
        parser.error("Receipt must be a JSON object")
    publisher = receipt is not None and "fold_stats" in receipt
    scale_source = "cli"
    if args.scale is None:
        scale_source = "receipt" if publisher and "scale" in receipt else "default"
        args.scale = receipt["scale"] if scale_source == "receipt" else 1.0
        if type(args.scale) not in (float, int):
            parser.error("Publisher receipt scale must be numeric")
    mode = args.mode
    if publisher:
        if mode == "mode_b":
            parser.error("Publisher fold receipts require Mode A")
        mode = "mode_a"
    elif mode == "auto":
        descriptors = (receipt or {}).get("tensors", {}).values()
        mode = "mode_b" if any("kind" in spec for spec in descriptors) else "mode_a"
    if mode == "mode_a":
        report = verify_mode_a_elementwise(
            args.base,
            args.target,
            args.deltas,
            args.scale,
            receipt=receipt,
            weights_sha256=args.weights_sha256,
        )
        if report["status"] != RESIDUAL:
            report["prefold_rounding_loss"] = analyze_prefold_rounding_loss(
                args.base, args.target, args.deltas, args.scale
            )
    else:
        if not receipt:
            parser.error(
                "Mode B requires --receipt with ordered DWM directions or LoRA factor keys"
            )
        report = verify_mode_b_checkpoint(
            args.base, args.target, args.deltas, receipt, args.scale
        )
        checks = _checksums(TensorStore(args.target), args.weights_sha256)
        if not all(checks.values()):
            report.update(status=RESIDUAL, checksums=checks)
    report["mode"] = mode
    report["scale_source"] = scale_source
    if session:
        cert_path = session / "integrity_cert.json"
        if cert_path.exists():
            cert = json.loads(cert_path.read_text())
            cert["recipe_provenance"] = report
            atomic_write_json(cert_path, cert)
            if report["status"] in (RESIDUAL, "STRUCTURED_RESIDUAL_ANOMALY"):
                FindingsRegistry(session).record(
                    finding_id=f"l1_recipe_{mode}",
                    level="1",
                    kind=report["status"],
                    status="confirmed",
                    evidence=report,
                )
        atomic_write_json(session / "static" / "recipe_audit.json", report)
    print(json.dumps(report, indent=2))
    return int(report["status"] in (RESIDUAL, "STRUCTURED_RESIDUAL_ANOMALY"))


if __name__ == "__main__":
    raise SystemExit(main())
