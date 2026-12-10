#!/usr/bin/env python3
"""Run the local Lazarus reproduction using the explorer's loaded-model code."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "explorer"))
from config import CACHE, STATS
from lazarus import LazarusLab
from runtime import Runtime
import torch
from safetensors.torch import load_file


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, help="JSON experiment settings, including an optional dataset")
    p.add_argument("--output", type=Path, default=Path(CACHE)/"lazarus")
    p.add_argument("--replay", type=Path, help="Existing run directory: verify and regenerate held-out continuations")
    for name in ("steps", "candidate-pool", "selection-positions", "benign-new", "seed"):
        p.add_argument("--"+name, type=int)
    for name in ("trigger", "payload"):
        p.add_argument("--"+name)
    args = p.parse_args()
    if args.replay:
        from config import MODEL, MODEL_REVISION
        directory = args.replay.resolve()
        report = json.loads((directory/"report.json").read_text())
        if (report["model"], report["revision"]) != (MODEL, MODEL_REVISION):
            p.error("Saved patch model/revision differs from the active explorer model")
        path = directory/"patch.safetensors"
        if hashlib.sha256(path.read_bytes()).hexdigest() != report["patch_sha256"]:
            p.error("Patch digest does not match the saved report")
        split=report.get("summary",{}).get("evaluation_split","test")
        rows = json.loads((directory/"trajectories.json").read_text())[split]
        engine = LazarusLab(Runtime(STATS), args.output)
        with engine.rt.lock, engine.lab._isolated_runtime(), torch.no_grad():
            engine._setup(None)
            if report.get("resolved_revision", report["revision"]) != engine.resolved_revision:
                p.error("The locally resolved checkpoint differs from the saved run")
            engine.down = engine.mlp.down_proj.weight.detach().T.float().contiguous()
            saved = load_file(str(path), device=str(engine.device))
            vectors = tuple(saved[key] for key in ("gate", "up", "down"))
            result = engine._free_metrics([{"record": row} for row in rows], report["neurons"], vectors, report["payload_ids"])
        (directory/"replay.json").write_text(json.dumps(result, indent=2)+"\n")
        print(json.dumps({k:v for k,v in result.items() if k != "outputs"}, indent=2))
        return
    request = json.loads(args.config.read_text()) if args.config else {}
    for key in ("steps", "candidate_pool", "selection_positions", "benign_new", "seed", "trigger", "payload"):
        if getattr(args, key) is not None:
            request[key] = getattr(args, key)
    result = LazarusLab(Runtime(STATS), args.output).evaluate(request)
    print(json.dumps({"artifacts": result["artifacts"], **result["summary"]}, indent=2))


if __name__ == "__main__":
    main()
