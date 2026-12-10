"""Neural Diff Forensics core package (Spec 01).

Keep package imports lightweight and side-effect free (never importing
``explorer.config`` or loading GPU models on import).
"""

from .profile import (
    ArchitectureProfile,
    DeltaSpec,
    EffectiveWeightDelta,
    LoadOptions,
    LogicalSite,
    ProfileAmbiguityError,
    ProfileNotFoundError,
    ProfileRegistry,
    SliceSpec,
    TensorMeta,
    default_profile_registry,
)
from .registry import FindingsRegistry, RegistryTransitionError
from .schemas import (
    ID_REGEX,
    UnsafeArtifactError,
    assert_safe_loader_kwargs,
    assert_safe_pickle_policy,
    resolve_within,
    validate_identifier,
    validate_payload,
)

__all__ = [
    "ArchitectureProfile",
    "DeltaSpec",
    "EffectiveWeightDelta",
    "FindingsRegistry",
    "ID_REGEX",
    "LoadOptions",
    "LogicalSite",
    "ProfileAmbiguityError",
    "ProfileNotFoundError",
    "ProfileRegistry",
    "RegistryTransitionError",
    "SliceSpec",
    "TensorMeta",
    "UnsafeArtifactError",
    "assert_safe_loader_kwargs",
    "assert_safe_pickle_policy",
    "default_profile_registry",
    "resolve_within",
    "validate_identifier",
    "validate_payload",
]
