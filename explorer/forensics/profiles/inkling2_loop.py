"""Static classification and calibrated sibling bands for Inkling 2."""

from collections import defaultdict
import math
import re

from ..controls import apply_bh_fdr, score_sibling_family
from .inkling2_contract import ATTENTION_TENSORS, Inkling2ModelingContract
from .moe import MoEStandardProfile

CONTROLLER = re.compile(
    r"(?:^|\.)controllers\.(attn|k|mlp|v)\.(down|gain|forget)_weight$"
)


class Inkling2LoopProfile(MoEStandardProfile):
    name = "inkling2_loop"
    priority = 100

    def __init__(self, contract: Inkling2ModelingContract | None = None):
        self.contract = contract

    def detect(self, config, tensor_keys):
        return any(
            c.get("model_type") == self.name
            or "n_layers_per_attn_res_block" in c
            or "attn_res" in c
            for c in (config, config.get("text_config", {}))
        ) or any(
            {"attn_res", "controllers"}.intersection(k.split(".")) for k in tensor_keys
        )

    def classify_tensor(self, key, shape, dtype):
        meta = super().classify_tensor(key, shape, dtype)
        if meta.component_group in {"vision", "mtp"}:
            return meta
        parts = key.split(".")
        controller = CONTROLLER.search(key)
        projection = next((name for name in ATTENTION_TENSORS if name in parts), None)
        if controller:
            meta.component_group = f"controller_{controller[2]}"
            meta.extra.update(
                controller=controller[1], contract_key="controllers." + parts[-1]
            )
        elif projection:
            meta.component_group = "attn_" + projection
            meta.extra["contract_key"] = projection
        elif "attn_res" in parts:
            meta.component_group = "attn_res"
        elif any("sconv" in p or "sink" in p for p in parts):
            meta.component_group = "sconv" if "sconv" in key else "sink"
        elif meta.component_group == "moe_router":
            meta.extra["contract_key"] = "router"
        return meta

    def residual_lens_side(self, meta):
        if self.contract and not (meta.is_bias or meta.is_quant_scale):
            return self.contract.lens_side(meta.extra.get("contract_key"))
        return "none"

    def rmsnorm_gain(self, key, weight, model_config):
        formula = self.contract.rmsnorm_formula if self.contract else {}
        if formula.get("verified_from_source"):
            if formula["formula"] == "standard":
                return weight.float()
            if formula["formula"] == "zero_centered":
                return 1 + weight.float()
        raise ValueError(f"Unverified RMSNorm formula for {key}")

    def score_siblings(self, rows, metric, model_family, calibration=None):
        bands = defaultdict(list)
        for row in rows:
            layer = row["physical_layer"]
            band = "entry" if layer < 6 else "core" if layer < 18 else "exit"
            # Compare homologous tensors across layers, including controller branch.
            role = re.sub(r"(layers\.)\d+", r"\1*", row.get("key", ""))
            bands[row["component_group"], role, band].append(row)
        scores = []
        for (group, _, band), members in bands.items():
            scores.extend(
                score_sibling_family(
                    members,
                    metric,
                    profile_name=self.name,
                    model_family=model_family,
                    component_group=group,
                    calibration=calibration if band == "core" else None,
                )
            )
        return apply_bh_fdr(scores)

    def summarize_per_family_ulp(self, tensor_rows):
        return summarize_per_family_ulp(tensor_rows)

    def logical_sites(self, model_handle=None, **kwargs):
        from .inkling2_dynamic import inkling2_logical_sites

        return inkling2_logical_sites(model_handle, **kwargs)

    def apply_folded_overlay(self, model_handle, deltas, alpha):
        from .inkling2_dynamic import apply_inkling2_folded_overlay

        return apply_inkling2_folded_overlay(model_handle, deltas, alpha)

    def apply_continuous_overlay(self, model_handle, deltas, alpha):
        from .inkling2_dynamic import apply_inkling2_continuous_overlay

        return apply_inkling2_continuous_overlay(model_handle, deltas, alpha)

    def verify_controller_alpha0_identity(
        self, model_handle, deltas, inputs, session_dir=None
    ):
        from .inkling2_dynamic import verify_controller_alpha0_identity

        return verify_controller_alpha0_identity(
            model_handle, deltas, inputs, session_dir=session_dir
        )

    def load_logit_head(self, checkpoint_path, device, opts=None, *, contract=None):
        from .inkling2_dynamic import load_inkling2_logit_head

        return load_inkling2_logit_head(
            checkpoint_path,
            device,
            opts,
            contract=self.contract if contract is None else contract,
        )

    def replay_head(self, model_handle):
        """Project with the resident Inkling head for scan_corpus_path_b(live_head=...)."""
        from .inkling2_dynamic import load_inkling2_logit_head

        return load_inkling2_logit_head(
            model_handle.checkpoint_path, model_handle.device, None,
            contract=self.contract, live_model=model_handle.model,
        )

    def attach_capture_hooks(self, model_handle, sites, sink, non_tensor_diff=None):
        from .inkling2_loop_trace import attach_inkling2_capture_hooks

        return attach_inkling2_capture_hooks(
            model_handle, sites, sink, non_tensor_diff=non_tensor_diff
        )

    def restoration_groups(self, modified_keys, meta_map, **kwargs):
        from .inkling2_dynamic import inkling2_restoration_groups

        return inkling2_restoration_groups(modified_keys, meta_map, **kwargs)


def summarize_per_family_ulp(tensor_rows):
    """Element-weighted bit histograms and per-tensor RMS-anchored quantiles."""
    families = {}
    for row in tensor_rows:
        if row.get("base_dtype") != "BF16" or row.get("target_dtype") != "BF16":
            continue
        identical = row.get("status") == "byte_identical"
        if not identical and row.get("bit_steps_max") is None:
            continue
        group = row["component_group"]
        out = families.setdefault(group, dict(elements=0, bit_steps_max=0, tensors=[]))
        n = math.prod(row["base_shape"]) - row.get("nonfinite_pair_count", 0)
        out["elements"] += n
        out["bit_steps_max"] = max(out["bit_steps_max"], row.get("bit_steps_max", 0))
        for field in (
            "exact_zero_rounding_frac",
            "bit_steps_frac_0",
            "bit_steps_frac_1",
            "bit_steps_frac_2",
            "bit_steps_frac_ge3",
        ):
            default = int(
                identical and field in ("exact_zero_rounding_frac", "bit_steps_frac_0")
            )
            out[field] = out.get(field, 0) + n * row.get(field, default)
        out["tensors"].append(
            dict(
                key=row["key"],
                **{
                    f"delta_over_rms_ulp_p{p}": row.get(
                        f"delta_over_rms_ulp_p{p}", 0 if identical else None
                    )
                    for p in (50, 90, 99)
                },
            )
        )
    for out in families.values():
        for field in list(out):
            if "frac" in field:
                out[field] = out[field] / out["elements"] if out["elements"] else None
    return families
