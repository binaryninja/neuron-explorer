"""Chain Core sessions and score a frozen probe on checkpoint-bound replay captures."""

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from explorer.forensics.adapters.lineage import (
    build_lineage,
    attribute_finding_across_lineage,
)
from explorer.forensics.manifest import (
    DEFAULT_FORENSICS_ROOT,
    session_dir_for,
    sha256_json,
)
from explorer.forensics.schemas import validate_identifier


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stages", nargs="+", required=True)
    parser.add_argument("--root", type=Path, default=DEFAULT_FORENSICS_ROOT)
    parser.add_argument("--lineage-id")
    parser.add_argument("--attribute-finding")
    parser.add_argument(
        "--captures",
        type=Path,
        help="Directory of checkpoint-hash.safetensors replay activations",
    )
    args = parser.parse_args(argv)
    lineage = build_lineage(args.stages, lineage_id=args.lineage_id, root=args.root)
    result = dict(lineage=lineage)
    if args.attribute_finding:
        finding_id = validate_identifier(args.attribute_finding)
        session = session_dir_for(args.stages[-1], args.root)
        finding = json.loads((session / "findings" / f"{finding_id}.json").read_text())

        def replay(checkpoint, signature):
            captures = args.captures or session / "dynamic" / "lineage_replay"
            with safe_open(
                captures / f"{sha256_json(checkpoint)}.safetensors", framework="pt"
            ) as f:
                x = f.get_tensor(sha256_json(signature)).double()
            direction = torch.tensor(signature["direction"], dtype=torch.float64)
            return (x @ direction + signature.get("intercept", 0.0)).mean()

        result["finding"] = attribute_finding_across_lineage(
            lineage, finding, replay, root=args.root
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
