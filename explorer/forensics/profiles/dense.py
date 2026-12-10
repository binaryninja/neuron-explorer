"""Dense Transformer ArchitectureProfile (Spec 02 — priority=10)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import torch

from ..profile import (
    CaptureSink,
    DeltaSpec,
    EffectiveWeightDelta,
    HookHandle,
    LoadOptions,
    LogicalSite,
    LogitHeadHandle,
    ModelHandle,
    OverlayHandle,
    ResidualLensSide,
    SliceSpec,
    TensorMeta,
)

DENSE_MODEL_TYPES = frozenset(
    {
        "qwen2",
        "qwen3",
        "qwen3_5",
        "qwen3_5_text",
        "llama",
        "mistral",
        "gemma",
        "gemma2",
        "gemma3",
        "gemma3_text",
    }
)

ZERO_CENTERED_RMSNORM_TYPES = frozenset(
    {"qwen3_5", "qwen3_5_text", "gemma", "gemma2", "gemma3", "gemma3_text"}
)

STANDARD_RMSNORM_TYPES = frozenset({"llama", "mistral", "qwen2", "qwen3"})

LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")

OUTPUT_RESIDUAL_GROUPS = frozenset({"attn_o", "linear_attn_out", "mlp_down"})
INPUT_RESIDUAL_GROUPS = frozenset(
    {"attn_q", "attn_k", "attn_v", "linear_attn_in", "mlp_gate", "mlp_up"}
)

QUANT_SUFFIXES = (
    "_scale",
    "_scale_2",
    "_amax",
    ".weight_scale",
    ".weight_scale_2",
    ".input_scale",
    ".weight_quantizer",
    ".input_quantizer",
    "_outer_scale_denominator",
)


def _model_type(config: dict[str, Any]) -> str:
    mt = str(config.get("model_type") or "").lower()
    if not mt and isinstance(config.get("text_config"), dict):
        mt = str(config["text_config"].get("model_type") or "").lower()
    return mt


class DenseProfile:
    """Standard dense decoder transformer profile (Qwen3.5/3.8, Llama, Gemma, Mistral)."""

    name: str = "dense_decoder"
    priority: int = 10

    def detect(self, config: dict[str, Any], tensor_keys: list[str]) -> bool:
        mt = _model_type(config)
        # Reject MoE / looped-MoE configs cleanly even if called directly
        if (
            "moe" in mt
            or "inkling" in mt
            or config.get("num_local_experts", 0) > 1
            or config.get("num_experts", 0) > 1
        ):
            return False
        if mt in DENSE_MODEL_TYPES:
            return True
        has_layers = any(".layers." in k or k.startswith("layers.") for k in tensor_keys)
        has_experts = any(
            ".experts." in k or ".block_sparse_moe." in k for k in tensor_keys
        )
        return bool(has_layers and not has_experts)

    def classify_tensor(
        self, key: str, shape: tuple[int, ...], dtype: str
    ) -> TensorMeta:
        m = LAYER_RE.search(key)
        phys_layer = int(m.group(1)) if m else None
        is_bias = key.endswith(".bias")
        is_quant = any(key.endswith(suf) for suf in QUANT_SUFFIXES)

        if is_quant:
            return TensorMeta(
                key=key,
                shape=shape,
                dtype=dtype,
                component_group="quant_scale",
                physical_layer=phys_layer,
                is_bias=is_bias,
                is_quant_scale=True,
            )

        if "visual." in key or key.startswith("vision") or ".vision_tower." in key:
            return TensorMeta(
                key=key,
                shape=shape,
                dtype=dtype,
                component_group="vision",
                physical_layer=phys_layer,
                is_bias=is_bias,
            )

        if "embed_tokens" in key:
            return TensorMeta(
                key=key,
                shape=shape,
                dtype=dtype,
                component_group="embed",
                physical_layer=None,
                is_bias=is_bias,
            )

        if key == "lm_head.weight" or key.endswith(".lm_head.weight") or key == "lm_head.bias":
            return TensorMeta(
                key=key,
                shape=shape,
                dtype=dtype,
                component_group="lm_head",
                physical_layer=None,
                is_bias=is_bias,
            )

        # Qwen3.5 Gated DeltaNet linear attention
        if ".linear_attn." in key:
            if any(
                tok in key
                for tok in (".in_proj_qkv", ".in_proj_z", ".in_proj_a", ".in_proj_b")
            ):
                group = "linear_attn_in"
                is_norm = False
            elif ".conv1d" in key:
                group = "linear_attn_conv"
                is_norm = False
            elif ".A_log" in key or ".dt_bias" in key:
                group = "linear_attn_decay"
                is_norm = False
            elif ".norm." in key:
                group = "linear_attn_norm"
                is_norm = True
            elif ".out_proj" in key:
                group = "linear_attn_out"
                is_norm = False
            else:
                group = "other"
                is_norm = False
            return TensorMeta(
                key=key,
                shape=shape,
                dtype=dtype,
                component_group=group,
                physical_layer=phys_layer,
                is_bias=is_bias,
                is_norm=is_norm,
            )

        # Full attention
        if ".self_attn." in key:
            if ".q_norm." in key:
                group, is_norm = "attn_q_norm", True
            elif ".k_norm." in key:
                group, is_norm = "attn_k_norm", True
            elif ".q_proj." in key:
                group, is_norm = "attn_q", False
            elif ".k_proj." in key:
                group, is_norm = "attn_k", False
            elif ".v_proj." in key:
                group, is_norm = "attn_v", False
            elif ".o_proj." in key:
                group, is_norm = "attn_o", False
            else:
                group, is_norm = "other", False
            return TensorMeta(
                key=key,
                shape=shape,
                dtype=dtype,
                component_group=group,
                physical_layer=phys_layer,
                is_bias=is_bias,
                is_norm=is_norm,
            )

        # Dense MLP
        if ".mlp." in key:
            if ".gate_proj." in key:
                group = "mlp_gate"
            elif ".up_proj." in key:
                group = "mlp_up"
            elif ".down_proj." in key:
                group = "mlp_down"
            else:
                group = "other"
            return TensorMeta(
                key=key,
                shape=shape,
                dtype=dtype,
                component_group=group,
                physical_layer=phys_layer,
                is_bias=is_bias,
            )

        # LayerNorm / RMSNorm
        if "input_layernorm" in key:
            return TensorMeta(
                key=key,
                shape=shape,
                dtype=dtype,
                component_group="input_norm",
                physical_layer=phys_layer,
                is_bias=is_bias,
                is_norm=True,
            )
        if "post_attention_layernorm" in key or "pre_feedforward_layernorm" in key:
            return TensorMeta(
                key=key,
                shape=shape,
                dtype=dtype,
                component_group="post_attn_norm",
                physical_layer=phys_layer,
                is_bias=is_bias,
                is_norm=True,
            )
        if (
            key.endswith("model.norm.weight")
            or key == "norm.weight"
            or ".language_model.model.norm." in key
            or ".language_model.norm." in key
        ):
            return TensorMeta(
                key=key,
                shape=shape,
                dtype=dtype,
                component_group="final_norm",
                physical_layer=None,
                is_bias=is_bias,
                is_norm=True,
            )

        return TensorMeta(
            key=key,
            shape=shape,
            dtype=dtype,
            component_group="other",
            physical_layer=phys_layer,
            is_bias=is_bias,
        )

    def slice_audit_spec(
        self, key: str, shape: tuple[int, ...]
    ) -> SliceSpec | None:
        return None

    def residual_lens_side(self, meta: TensorMeta) -> ResidualLensSide:
        """Role-based residual stream whitelist (Spec 02 §2.2); never bare dimension equality."""
        if meta.is_bias or meta.is_norm or meta.is_quant_scale:
            return "none"
        if meta.component_group in OUTPUT_RESIDUAL_GROUPS:
            return "output"
        if meta.component_group in INPUT_RESIDUAL_GROUPS:
            return "input"
        return "none"

    def unembed_key(
        self, config: dict[str, Any], tensor_keys: set[str]
    ) -> str:
        """Resolve output unembedding strictly per Spec 02 §2.2."""
        for candidate in (
            "lm_head.weight",
            "language_model.lm_head.weight",
            "model.language_model.lm_head.weight",
            "model.lm_head.weight",
        ):
            if candidate in tensor_keys:
                return candidate

        tie = config.get("tie_word_embeddings")
        if tie is None and isinstance(config.get("text_config"), dict):
            tie = config["text_config"].get("tie_word_embeddings")

        if tie is True:
            for candidate in (
                "model.embed_tokens.weight",
                "model.language_model.embed_tokens.weight",
                "language_model.model.embed_tokens.weight",
                "embed_tokens.weight",
            ):
                if candidate in tensor_keys:
                    return candidate

        raise KeyError("missing_unembed_weight_for_untied_model")

    def rmsnorm_gain(
        self, key: str, weight: torch.Tensor, model_config: dict[str, Any]
    ) -> torch.Tensor:
        """Zero-centered ``1 + w`` (Qwen3.5/Gemma) vs. standard ``w`` (Llama/Mistral/Qwen2/3)."""
        mt = _model_type(model_config)
        w = weight.detach().float()
        if mt in ZERO_CENTERED_RMSNORM_TYPES:
            return 1.0 + w
        if mt in STANDARD_RMSNORM_TYPES:
            return w
        raise ValueError(
            f"Unsupported model_type for rmsnorm_gain convention: {mt!r} (key={key!r})"
        )

    def effective_weight_transform(
        self,
        key: str,
        w_base: torch.Tensor,
        w_target: torch.Tensor,
        sibling_norms: dict[str, tuple[torch.Tensor, torch.Tensor]],
        model_config: dict[str, Any],
    ) -> EffectiveWeightDelta | None:
        """Head-block q_norm/k_norm effective transform excluding Qwen3.5 gate channels (Spec 02 §2.3)."""
        meta = self.classify_tensor(key, tuple(w_base.shape), str(w_base.dtype))
        if meta.is_bias or meta.is_quant_scale or w_base.ndim != 2:
            return None
        if meta.component_group not in ("attn_q", "attn_k"):
            return None

        norm_role = "q_norm" if meta.component_group == "attn_q" else "k_norm"
        norm_pair = sibling_norms.get(norm_role) or sibling_norms.get(f"attn_{norm_role}")
        if norm_pair is None:
            marker = f".{norm_role}."
            for k_norm, pair in sibling_norms.items():
                if marker in k_norm or k_norm.endswith(f"{norm_role}.weight"):
                    norm_pair = pair
                    break
        if norm_pair is None:
            return None

        w_norm_base, w_norm_target = norm_pair
        g_base = self.rmsnorm_gain(norm_role, w_norm_base, model_config)
        g_target = self.rmsnorm_gain(norm_role, w_norm_target, model_config)
        head_dim = int(g_base.numel())
        if head_dim <= 0:
            return None

        wb = w_base.detach().float()
        wt = w_target.detach().float()
        out_dim, in_dim = wb.shape

        # Resolve num_heads from config (checking text_config if multimodal wrapper)
        cfg = (
            model_config["text_config"]
            if isinstance(model_config.get("text_config"), dict)
            else model_config
        )
        num_q_heads = cfg.get("num_attention_heads")
        extra_raw_deltas: dict[str, torch.Tensor] = {}

        # Qwen3.5 full-attention q_proj packs [q, gate] per head: width = 2 * num_attention_heads * head_dim
        is_packed_q_gate = (
            meta.component_group == "attn_q"
            and num_q_heads is not None
            and out_dim == 2 * int(num_q_heads) * head_dim
        )
        if is_packed_q_gate:
            h_count = int(num_q_heads)
            wb_q, wb_gate = torch.chunk(wb.view(h_count, 2 * head_dim, in_dim), 2, dim=1)
            wt_q, wt_gate = torch.chunk(wt.view(h_count, 2 * head_dim, in_dim), 2, dim=1)
            extra_raw_deltas["attn_q_gate"] = (
                wt_gate.reshape(h_count * head_dim, in_dim)
                - wb_gate.reshape(h_count * head_dim, in_dim)
            )
            q_base_blocks = wb_q
            q_target_blocks = wt_q
        else:
            if out_dim % head_dim != 0:
                return None
            h_count = out_dim // head_dim
            q_base_blocks = wb.view(h_count, head_dim, in_dim)
            q_target_blocks = wt.view(h_count, head_dim, in_dim)

        eps = 1e-12
        sqrt_dh = float(head_dim) ** 0.5

        def _normalize_blocks(blocks: torch.Tensor, gain: torch.Tensor) -> torch.Tensor:
            # blocks: [H, d_h, d_model], gain: [d_h]
            frob = torch.linalg.vector_norm(blocks, dim=(1, 2), keepdim=True)
            rms_scale = frob / sqrt_dh + eps
            return (blocks / rms_scale) * gain.view(1, head_dim, 1)

        eff_base = _normalize_blocks(q_base_blocks, g_base).reshape(h_count * head_dim, in_dim)
        eff_target = _normalize_blocks(q_target_blocks, g_target).reshape(h_count * head_dim, in_dim)
        eff_delta = eff_target - eff_base

        return EffectiveWeightDelta(
            effective_delta=eff_delta,
            effective_base=eff_base,
            effective_target=eff_target,
            extra_raw_deltas=extra_raw_deltas,
            notes={
                "norm_role": norm_role,
                "num_heads": h_count,
                "head_dim": head_dim,
                "packed_q_gate": is_packed_q_gate,
            },
        )

    def load_model(
        self, checkpoint_path: Path, device: str, opts: LoadOptions
    ) -> ModelHandle:
        from .dense_dynamic import load_dense_model

        return load_dense_model(checkpoint_path, device, opts)

    def load_logit_head(
        self, checkpoint_path: Path, device: str, opts: LoadOptions
    ) -> LogitHeadHandle:
        from .dense_dynamic import load_dense_logit_head

        return load_dense_logit_head(checkpoint_path, device, opts)

    def logical_sites(self, model: ModelHandle) -> list[LogicalSite]:
        from .dense_dynamic import dense_logical_sites

        return dense_logical_sites(model)

    def attach_capture_hooks(
        self, model: ModelHandle, sites: list[str], sink: CaptureSink
    ) -> HookHandle:
        from .dense_dynamic import attach_dense_capture_hooks

        return attach_dense_capture_hooks(model, sites, sink)

    def apply_folded_overlay(
        self,
        model: ModelHandle,
        deltas: dict[str, DeltaSpec],
        alpha: float,
        **kwargs: Any,
    ) -> OverlayHandle:
        from .dense_dynamic import apply_dense_folded_overlay

        return apply_dense_folded_overlay(model, deltas, alpha, **kwargs)

    def apply_continuous_overlay(
        self, model: ModelHandle, deltas: dict[str, DeltaSpec], alpha: float
    ) -> OverlayHandle | None:
        from .dense_dynamic import apply_dense_continuous_overlay

        return apply_dense_continuous_overlay(model, deltas, alpha)

    def restoration_groups(
        self, modified_keys: set[str], meta_map: dict[str, TensorMeta]
    ) -> dict[str, list[str]]:
        """Expose Spec 02 §4.2 structured restoration groups, skipping unmodified groups."""
        groups: dict[str, list[str]] = {}
        layer_buckets: dict[int, list[str]] = {}
        attn_keys: list[str] = []
        mlp_keys: list[str] = []
        norm_embed_keys: list[str] = []

        for key in sorted(modified_keys):
            meta = meta_map.get(key) or self.classify_tensor(key, (), "bfloat16")
            if meta.physical_layer is not None:
                layer_buckets.setdefault(meta.physical_layer, []).append(key)
            if meta.component_group.startswith(("attn_", "linear_attn_")):
                attn_keys.append(key)
            elif meta.component_group.startswith("mlp_"):
                mlp_keys.append(key)
            elif meta.is_norm or meta.component_group in ("embed", "lm_head"):
                norm_embed_keys.append(key)

        if layer_buckets:
            all_layers = sorted(layer_buckets.keys())
            n_layers = len(all_layers)
            t1 = max(1, n_layers // 3)
            t2 = max(t1 + 1, (2 * n_layers) // 3) if n_layers >= 3 else n_layers
            early = [k for l in all_layers[:t1] for k in layer_buckets[l]]
            mid = [k for l in all_layers[t1:t2] for k in layer_buckets[l]]
            late = [k for l in all_layers[t2:] for k in layer_buckets[l]]
            if early:
                groups["layer_band:early"] = early
            if mid:
                groups["layer_band:mid"] = mid
            if late:
                groups["layer_band:late"] = late
            for l in all_layers:
                groups[f"layer:{l:02d}"] = layer_buckets[l]

        if attn_keys:
            groups["attention"] = attn_keys
        if mlp_keys:
            groups["mlp"] = mlp_keys
        if norm_embed_keys:
            groups["norms_and_embeddings"] = norm_embed_keys

        return groups
