"""DAG Findings Registry enforcing Level 0 prerequisite & Levels 1-5 (Spec 01 §3.7)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .manifest import SCHEMA_VERSION, atomic_write_json, utc_now_iso
from .schemas import validate_identifier, validate_payload

VALID_LEVELS = ("1", "2", "3", "4A", "4B", "5")
VALID_STATUSES = ("open", "inconclusive", "refuted_negative", "confirmed")

# Prerequisite DAG per Spec 01 §3.7:
# - L1, L2, L3 require Level 0 integrity_cert.json (no L1/L2 requirement for L3)
# - L4A, L4B require a confirmed Level 3 finding
# - L5 requires a confirmed Level 4A or 4B finding
REQUIRED_PREREQ_LEVELS: dict[str, set[str]] = {
    "1": set(),
    "2": set(),
    "3": set(),
    "4A": {"3"},
    "4B": {"3"},
    "5": {"4A", "4B"},
}

ALLOWED_L1_KINDS = frozenset(
    {
        "WEIGHT_OR_ARTIFACT_ANOMALY",
        "NON_TENSOR_SEMANTIC_DIFF",
        "UNEXPLAINED_RESIDUAL",
        "STRUCTURED_RESIDUAL_ANOMALY",
    }
)


class RegistryTransitionError(ValueError):
    """Raised when a finding violates the Level 0-5 prerequisite DAG."""


class FindingsRegistry:
    """File-backed DAG Findings Registry under ``<session_dir>/findings/``."""

    def __init__(self, session_dir: Path | str) -> None:
        self.session_dir = Path(session_dir)
        self.findings_dir = self.session_dir / "findings"
        self.findings_dir.mkdir(parents=True, exist_ok=True)

    @property
    def integrity_cert_path(self) -> Path:
        return self.session_dir / "integrity_cert.json"

    def load_integrity_cert(self) -> dict[str, Any]:
        if not self.integrity_cert_path.exists():
            raise RegistryTransitionError(
                f"Level 0 integrity_cert.json missing at {self.integrity_cert_path}; "
                "cannot register findings without Level 0 session integrity."
            )
        cert = json.loads(self.integrity_cert_path.read_text(encoding="utf-8"))
        validate_payload("integrity_cert", cert)
        return cert

    def get(self, finding_id: str) -> dict[str, Any] | None:
        validate_identifier(finding_id, "finding_id")
        p = self.findings_dir / f"{finding_id}.json"
        if not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def list_findings(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for p in sorted(self.findings_dir.glob("*.json")):
            out.append(json.loads(p.read_text(encoding="utf-8")))
        return out

    def record(
        self,
        *,
        finding_id: str,
        level: str,
        kind: str,
        status: str,
        evidence: dict[str, Any],
        prerequisites: list[str] | None = None,
    ) -> dict[str, Any]:
        """Validate DAG prerequisites and persist a finding atomically."""
        validate_identifier(finding_id, "finding_id")
        if level not in VALID_LEVELS:
            raise RegistryTransitionError(f"Unsupported finding level: {level!r}")
        if status not in VALID_STATUSES:
            raise RegistryTransitionError(f"Unsupported finding status: {status!r}")

        cert = self.load_integrity_cert()
        prereq_ids = list(prerequisites or [])

        # Block descriptive-only static leads or Stage 0 KL leads from earning L1/L2
        if level == "1":
            if evidence.get("lead_tier") == "descriptive_only" or (
                evidence.get("q_value") is None
                and kind == "WEIGHT_OR_ARTIFACT_ANOMALY"
                and not evidence.get("benign_reference_outlier")
            ):
                raise RegistryTransitionError(
                    "Descriptive-only static leads (q_value=null) cannot earn Level 1."
                )
        if level == "2" and evidence.get("stage0_output_kl_only") is True:
            raise RegistryTransitionError(
                "Stage 0 output divergence enters the lead queue only and cannot earn Level 2."
            )

        required_levels = REQUIRED_PREREQ_LEVELS[level]
        if required_levels and status == "confirmed":
            matched = False
            for pid in prereq_ids:
                parent = self.get(pid)
                if parent is None:
                    raise RegistryTransitionError(
                        f"Prerequisite finding {pid!r} not found for {finding_id!r}"
                    )
                if (
                    parent["level"] in required_levels
                    and parent["status"] == "confirmed"
                ):
                    matched = True
            if not matched:
                raise RegistryTransitionError(
                    f"Confirmed Level {level} finding {finding_id!r} requires a confirmed "
                    f"prerequisite in levels {sorted(required_levels)}"
                )

        record: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "finding_id": finding_id,
            "session_id": cert["session_id"],
            "level": level,
            "kind": kind,
            "status": status,
            "prerequisites": prereq_ids,
            "created_at_utc": utc_now_iso(),
            "evidence": dict(evidence),
        }
        validate_payload("finding", record)
        atomic_write_json(self.findings_dir / f"{finding_id}.json", record)
        return record
