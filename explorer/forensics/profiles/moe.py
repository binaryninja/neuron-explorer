"""Static sparse decoder profile."""

import re

from .dense import DenseProfile
from ..profile import SliceSpec

EXPERT = re.compile(r"(?:^|\.)experts\.(?:(\d+)\.)?")
MODEL_TYPES = {"mixtral", "qwen2_moe", "qwen3_moe", "deepseek_v2", "deepseek_v3"}


class MoEStandardProfile:
    # Reuse dense decoder taxonomy without opting into dense-only CLI passes.
    _decoder = DenseProfile()
    effective_weight_transform = DenseProfile.effective_weight_transform
    name = "moe_standard"
    priority = 50

    def detect(self, config, tensor_keys):
        cfg = config.get("text_config", config)
        return (
            cfg.get("model_type") in MODEL_TYPES
            or any((cfg.get(n) or 0) > 1 for n in ("num_local_experts", "num_experts"))
            or any(EXPERT.search(k) for k in tensor_keys)
        )

    def slice_audit_spec(self, key, shape):
        match = EXPERT.search(key)
        if len(shape) == 3 and match and match[1] is None:
            return SliceSpec(0, shape[0], "expert")
        return None

    def classify_tensor(self, key, shape, dtype):
        meta = self._decoder.classify_tensor(key, shape, dtype)
        parts = key.split(".")
        expert = EXPERT.search(key)
        if {"vision", "vision_tower", "vision_model", "visual"}.intersection(parts):
            meta.component_group = "vision"
        elif {"mtp", "dspark"}.intersection(parts):
            meta.component_group = "mtp"
        elif expert:
            meta.is_stacked_expert = self.slice_audit_spec(key, shape) is not None
            meta.is_quant_scale |= any(s in parts[-1] for s in ("scale", "amax"))
            meta.component_group = (
                "moe_expert_scale" if meta.is_quant_scale else "moe_expert"
            )
            if expert[1]:
                meta.extra["expert_id"] = int(expert[1])
        elif parts[-1] in {"e_score_correction_bias", "correction_bias"}:
            meta.component_group = "moe_router_correction_bias"
            meta.is_bias = True
        elif {"gate", "router"}.intersection(parts) and parts[-1] in {"weight", "bias"}:
            meta.component_group = "moe_router_bias" if meta.is_bias else "moe_router"
        elif {"gate", "router"}.intersection(parts) and parts[-1] in {
            "global_scale",
            "softcap",
        }:
            meta.component_group = "moe_router_" + parts[-1]
        elif {"embed", "embed_tokens"}.intersection(parts):
            meta.component_group = "embed"
        elif {"unembed", "lm_head"}.intersection(parts):
            meta.component_group = "unembed"
        elif "norm" in key and meta.component_group == "other":
            meta.component_group = "norm"
            meta.is_norm = True
        return meta

    def unembed_key(self, config, tensor_keys):
        tied = config.get(
            "tie_word_embeddings",
            config.get("text_config", {}).get("tie_word_embeddings"),
        )
        for names in (
            ("unembed", "lm_head"),
            ("embed", "embed_tokens") if tied is True else (),
        ):
            hits = [
                k
                for k in tensor_keys
                if k.split(".")[-1] in names
                or (k.endswith(".weight") and k.split(".")[-2] in names)
            ]
            hits = [
                k
                for k in hits
                if self.classify_tensor(k, (), "").component_group
                in ("embed", "unembed")
            ]
            if len(hits) == 1:
                return hits[0]
            if hits:
                raise KeyError(f"Ambiguous output weights: {sorted(hits)}")
        raise KeyError("missing_unembed_weight_for_untied_model")

    def residual_lens_side(self, meta):
        if meta.component_group == "moe_router":
            return "input"
        return self._decoder.residual_lens_side(meta)

    def rmsnorm_gain(self, key, weight, model_config):
        if (
            model_config.get("text_config", model_config).get("model_type")
            in MODEL_TYPES
        ):
            return weight.detach().float()
        return self._decoder.rmsnorm_gain(key, weight, model_config)

    def restoration_groups(self, modified_keys, meta_map):
        groups = {}
        routers = sorted(
            k
            for k in modified_keys
            if meta_map[k].component_group.startswith("moe_router")
        )
        if routers:
            groups["moe_routers"] = routers
        return groups

    def _dynamic(self, *args, **kwargs):
        raise NotImplementedError("Implemented in M2 #31/#32")

    load_model = load_logit_head = logical_sites = attach_capture_hooks = _dynamic
    apply_folded_overlay = apply_continuous_overlay = _dynamic
