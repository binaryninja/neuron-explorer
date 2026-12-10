"""Reference Core sessions and replay one frozen signature on adjacent checkpoints."""

import json
import math
from pathlib import Path

from ..manifest import (
    DEFAULT_FORENSICS_ROOT,
    atomic_write_json,
    session_dir_for,
    sha256_json,
)
from ..schemas import validate_identifier, validate_payload


def _session(stage, root):
    record = json.loads((session_dir_for(stage, root) / "session.json").read_text())
    validate_payload("session", record)
    if record["session_id"] != stage:
        raise ValueError("Session ID mismatch")
    return record


def _identity(checkpoint):
    return (checkpoint["commit_sha"], checkpoint["file_sha256s"] or checkpoint["path"])


def build_lineage(stages, *, lineage_id=None, root=DEFAULT_FORENSICS_ROOT):
    stages = list(stages)
    if len(set(stages)) != len(stages) or len(stages) < 2:
        raise ValueError("Need at least two distinct ordered stages")
    lineage_id = validate_identifier(
        lineage_id or sha256_json(stages)[:16], "lineage_id"
    )
    refs = []
    previous = None
    for stage in stages:
        session = _session(stage, root)
        if previous:
            if _identity(session["base"]) != _identity(previous["target"]):
                raise ValueError("Checkpoint continuity mismatch")
            if session["parent_diff_id"] not in (None, previous["session_id"]):
                raise ValueError("Conflicting parent_diff_id")
        refs.append(
            dict(
                session_id=stage,
                parent_diff_id=previous["session_id"]
                if previous
                else session["parent_diff_id"],
            )
        )
        previous = session
    record = dict(lineage_id=lineage_id, stages=refs)
    atomic_write_json(Path(root) / "lineages" / f"{lineage_id}.json", record)
    return record


def attribute_finding_across_lineage(
    lineage, finding, replay, *, root=DEFAULT_FORENSICS_ROOT
):
    """replay(checkpoint, signature) returns a scalar on a frozen, higher-is-stronger scale."""
    if (
        str(finding["level"]) not in {"2", "3", "4", "4A", "4B"}
        or finding["status"] != "confirmed"
    ):
        raise ValueError("A confirmed Level 2–4 finding is required")
    signature = finding["evidence"]["signature"]
    threshold, amplification = (
        float(signature["threshold"]),
        float(signature["amplification_margin"]),
    )
    if (
        not math.isfinite(threshold)
        or not math.isfinite(amplification)
        or amplification <= 0
    ):
        raise ValueError("Invalid frozen signature thresholds")
    first, second = [
        _session(ref["session_id"], root) for ref in lineage["stages"][-2:]
    ]
    if _identity(first["target"]) != _identity(second["base"]):
        raise ValueError("Checkpoint continuity mismatch")
    scores = [
        float(replay(cp, signature))
        for cp in (first["base"], first["target"], second["target"])
    ]
    if not all(map(math.isfinite, scores)):
        raise ValueError("Nonfinite signature score")
    w0, w1, w2 = scores
    attribution = "inconclusive"
    if w2 >= threshold and w0 < threshold:
        if w1 < threshold:
            attribution = "introduced_in_stage_2"
        elif w2 - w1 >= amplification:
            attribution = "amplified_across_stages"
        else:
            attribution = "inherited_from_stage_1"
    return dict(
        finding_id=finding["finding_id"],
        signature_sha256=sha256_json(signature),
        scores=scores,
        attribution=attribution,
    )
