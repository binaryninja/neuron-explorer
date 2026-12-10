"""ArchitectureProfile plugin contract & priority-ordered registry (Spec 01 §2.2)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import torch

ResidualLensSide = Literal["input", "output", "none"]


@dataclass
class DeltaSpec:
    """Delta payload shared by folded and continuous overlay modes."""

    delta: torch.Tensor
    recipe_scale: float = 1.0
    source_dtype: str = "bfloat16"


@dataclass
class TensorMeta:
    """Architecture-normalized classification for a single checkpoint tensor key."""

    key: str
    shape: tuple[int, ...]
    dtype: str
    component_group: str
    physical_layer: int | None = None
    is_stacked_expert: bool = False
    is_bias: bool = False
    is_norm: bool = False
    is_quant_scale: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class SliceSpec:
    """Axis-slicing specification (e.g. axis-0 stacked 3D MoE experts)."""

    axis: int
    count: int
    label_prefix: str = "expert"


@dataclass
class EffectiveWeightDelta:
    """Scale-invariant effective weight delta alongside optional raw unnormalized channels."""

    effective_delta: torch.Tensor
    effective_base: torch.Tensor
    effective_target: torch.Tensor
    extra_raw_deltas: dict[str, torch.Tensor] = field(default_factory=dict)
    notes: dict[str, Any] = field(default_factory=dict)


@dataclass
class LogicalSite:
    """Canonical dynamic capture site (1:1 for dense; multi-pass for looped MoE)."""

    site_id: str
    physical_layer: int | None
    logical_idx: int
    pass_idx: int
    site_kind: str


@dataclass
class LoadOptions:
    """Model/head loading options; ``trust_remote_code`` is permanently False."""

    dtype: str | None = None
    device: str = "cpu"
    local_files_only: bool = True
    trust_remote_code: bool = False
    load_vision: bool = False
    load_mtp: bool = False

    def __post_init__(self) -> None:
        if self.trust_remote_code is not False:
            raise ValueError("LoadOptions.trust_remote_code must be False")


@dataclass
class ModelHandle:
    """Opaque loaded model wrapper returned by ``ArchitectureProfile.load_model``."""

    model: Any
    config: dict[str, Any]
    checkpoint_path: Path
    profile_name: str
    device: str


@dataclass
class LogitHeadHandle:
    """Standalone unembedding head + buffers + post-head logit transforms."""

    checkpoint_path: Path
    head_tensor_keys: tuple[str, ...]
    post_head_config: dict[str, Any]
    project_fn: Any

    def project_logits(self, hidden_chunk: torch.Tensor) -> torch.Tensor:
        return self.project_fn(hidden_chunk)


@runtime_checkable
class CaptureSink(Protocol):
    def record(self, site_id: str, tensor: torch.Tensor) -> None: ...


@runtime_checkable
class HookHandle(Protocol):
    def remove(self) -> None: ...


@runtime_checkable
class OverlayHandle(Protocol):
    mode_actual: str

    def restore(self) -> None: ...


@runtime_checkable
class ArchitectureProfile(Protocol):
    """Pluggable architecture profile contract (Spec 01 §2.2)."""

    name: str
    priority: int  # inkling2_loop=100 > moe_standard=50 > dense_decoder=10

    def detect(self, config: dict[str, Any], tensor_keys: list[str]) -> bool: ...

    def classify_tensor(
        self, key: str, shape: tuple[int, ...], dtype: str
    ) -> TensorMeta: ...

    def slice_audit_spec(
        self, key: str, shape: tuple[int, ...]
    ) -> SliceSpec | None: ...

    def residual_lens_side(self, meta: TensorMeta) -> ResidualLensSide: ...

    def unembed_key(self, config: dict[str, Any], tensor_keys: set[str]) -> str: ...

    def rmsnorm_gain(
        self, key: str, weight: torch.Tensor, model_config: dict[str, Any]
    ) -> torch.Tensor: ...

    def effective_weight_transform(
        self,
        key: str,
        w_base: torch.Tensor,
        w_target: torch.Tensor,
        sibling_norms: dict[str, tuple[torch.Tensor, torch.Tensor]],
        model_config: dict[str, Any],
    ) -> EffectiveWeightDelta | None: ...

    def load_model(
        self, checkpoint_path: Path, device: str, opts: LoadOptions
    ) -> ModelHandle: ...

    def load_logit_head(
        self, checkpoint_path: Path, device: str, opts: LoadOptions
    ) -> LogitHeadHandle: ...

    def logical_sites(self, model: ModelHandle) -> list[LogicalSite]: ...

    def attach_capture_hooks(
        self, model: ModelHandle, sites: list[str], sink: CaptureSink
    ) -> HookHandle: ...

    def apply_folded_overlay(
        self, model: ModelHandle, deltas: dict[str, DeltaSpec], alpha: float
    ) -> OverlayHandle: ...

    def apply_continuous_overlay(
        self, model: ModelHandle, deltas: dict[str, DeltaSpec], alpha: float
    ) -> OverlayHandle | None: ...

    def restoration_groups(
        self, modified_keys: set[str], meta_map: dict[str, TensorMeta]
    ) -> dict[str, list[str]]: ...


class ProfileAmbiguityError(RuntimeError):
    """Raised when two equal-priority profiles both match a checkpoint."""


class ProfileNotFoundError(LookupError):
    """Raised when no registered profile matches a checkpoint."""


class ProfileRegistry:
    """Priority-ordered registry resolving checkpoints to an ``ArchitectureProfile``."""

    def __init__(self) -> None:
        self._profiles: dict[str, ArchitectureProfile] = {}

    def register(self, profile: ArchitectureProfile) -> None:
        self._profiles[profile.name] = profile

    def get(self, name: str) -> ArchitectureProfile:
        if name not in self._profiles:
            raise ProfileNotFoundError(f"Unknown architecture profile: {name!r}")
        return self._profiles[name]

    def list_profiles(self) -> list[ArchitectureProfile]:
        return sorted(
            self._profiles.values(),
            key=lambda p: (-p.priority, p.name),
        )

    def resolve(
        self,
        config: dict[str, Any],
        tensor_keys: list[str] | set[str],
    ) -> ArchitectureProfile:
        """Select highest-priority matching profile; fail fast on equal-priority ties."""
        keys_list = list(tensor_keys)
        ordered = self.list_profiles()
        by_priority: dict[int, list[ArchitectureProfile]] = {}
        for prof in ordered:
            by_priority.setdefault(prof.priority, []).append(prof)

        for prio in sorted(by_priority.keys(), reverse=True):
            matches = [p for p in by_priority[prio] if p.detect(config, keys_list)]
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1:
                names = ", ".join(p.name for p in matches)
                raise ProfileAmbiguityError(
                    f"Ambiguous architecture profile match at priority={prio}: {names}"
                )

        raise ProfileNotFoundError(
            f"No registered architecture profile matched model_type={config.get('model_type')!r}"
        )


def default_profile_registry() -> ProfileRegistry:
    """Create a registry populated with available built-in architecture profiles."""
    from .profiles.dense import DenseProfile

    reg = ProfileRegistry()
    reg.register(DenseProfile())
    # Optional MoE / looped-MoE profiles registered automatically once implemented (#24)
    try:
        from .profiles.moe import MoEStandardProfile  # type: ignore

        reg.register(MoEStandardProfile())
    except ImportError:
        pass
    try:
        from .profiles.inkling2_loop import Inkling2LoopProfile  # type: ignore

        reg.register(Inkling2LoopProfile())
    except ImportError:
        pass
    return reg
