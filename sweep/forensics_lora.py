"""Audit an offline PEFT adapter, optionally against a base or reference adapter."""

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from explorer.forensics.adapters.lora import analyze_lora_adapter, compare_lora_adapters
from explorer.forensics.adapters.recipe_audit import TensorStore
from explorer.forensics.profile import LoadOptions, default_profile_registry
from explorer.forensics.adapters.lora_runtime import (
    apply_lora_hot_swap,
    apply_lora_rank1_intervention,
)


def _replay_rank1(model, directory, module, component, spec):
    """Replay the same next-token margin in each intervention context."""
    import torch

    model.eval()
    ids = torch.as_tensor(
        spec["input_ids"], dtype=torch.long, device=next(model.parameters()).device
    )
    if ids.ndim == 1:
        ids = ids.unsqueeze(0)

    def margin():
        logits = model(input_ids=ids).logits[:, -1].float()
        return (
            (logits[:, spec["positive_token"]] - logits[:, spec["negative_token"]])
            .mean()
            .item()
        )

    with torch.inference_mode():
        results = dict(base=margin())
        with apply_lora_hot_swap(model, directory):
            results["full"] = margin()
        for mode in ("ablate", "isolate"):
            with apply_lora_rank1_intervention(
                model, directory, module, component, mode
            ):
                results[mode] = margin()
    return dict(module=module, component=component, next_token_margin=results)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("adapter", "base", "compare-adapter", "calibration", "output-dir"):
        parser.add_argument("--" + field, type=Path, required=field == "adapter")
    parser.add_argument("--norm-key")
    parser.add_argument("--rank1-module")
    parser.add_argument(
        "--component", type=int, default=1, help="One-based singular component"
    )
    parser.add_argument(
        "--replay",
        type=Path,
        help="JSON with input_ids, positive_token and negative_token",
    )
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    if bool(args.rank1_module) != bool(args.replay) or (args.replay and not args.base):
        parser.error("Rank-1 replay requires --base, --rank1-module and --replay")
    base, profile, config = None, None, {}
    norm_key = args.norm_key
    if args.base:
        base = TensorStore(args.base)
        config_path = args.base / "config.json"
        if config_path.is_file():
            config = json.loads(config_path.read_text())
        profile = default_profile_registry().resolve(config, list(base))
        if norm_key is None:
            norm_key = next((k for k in base if k.endswith("model.norm.weight")), None)
    report = analyze_lora_adapter(
        args.adapter,
        base=base,
        profile=profile,
        model_config=config,
        norm_key=norm_key,
        output_dir=args.output_dir or Path.cwd(),
        calibration=json.loads(args.calibration.read_text())
        if args.calibration
        else None,
    )
    if args.compare_adapter:
        report["comparison"] = compare_lora_adapters(
            args.adapter, args.compare_adapter, profile=profile
        )
    if args.replay and report["status"] == "supported":
        handle = profile.load_model(
            args.base, args.device, LoadOptions(device=args.device)
        )
        report["rank1_replay"] = _replay_rank1(
            handle.model,
            args.adapter,
            args.rank1_module,
            args.component,
            json.loads(args.replay.read_text()),
        )
    print(json.dumps(report, indent=2))
    return int(
        report["status"] != "supported"
        or report.get("comparison", {}).get("status") == "unsupported_config"
    )


if __name__ == "__main__":
    raise SystemExit(main())
