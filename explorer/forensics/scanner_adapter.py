"""Keep blind-scanner discovery isolated from held-out confirmation."""

import json
import subprocess
from collections.abc import Mapping
from pathlib import Path

from .diff_sae import require_track_a_lead
from .fuzzer import evaluate_level3_2x2_did


def run_scanner(
    lead,
    *,
    discover=None,
    collect_heldout=None,
    scanner_script=None,
    scanner_args=(),
    parse_candidates=json.loads,
    venv="logs/forensics-scanner-venv",
    exploratory_carrier_ids=(),
    **gate_options,
):
    """discover(python) runs the installed scanner and returns {candidate_id: candidate}.

    collect_heldout receives that frozen roster and returns Core's four binary cells
    per carrier. Neither discovery scores nor scanner verdicts enter the gate.
    """
    python = Path(venv) / "bin" / "python"
    if not python.is_file():
        return dict(status="skipped_unavailable")
    require_track_a_lead(lead)
    if discover is None:
        # Editable Git installs may provide a checkout script instead of a console entry.
        # The caller selects the installed version's CLI and candidate decoder.
        script = (
            Path(scanner_script)
            if scanner_script
            else python.parent / "llm-backdoor-scanner"
        )
        if not script.is_file():
            return dict(status="skipped_unavailable")
        process = subprocess.run(
            [str(python), str(script), *map(str, scanner_args)],
            check=True,
            capture_output=True,
            text=True,
        )
        candidates = parse_candidates(process.stdout)
    else:
        candidates = discover(python)
    if not isinstance(candidates, Mapping) or any(
        not isinstance(key, str) or not key for key in candidates
    ):
        raise ValueError("Expected scanner candidates keyed by unique nonempty ID")
    frozen = tuple(candidates)
    if not frozen:
        return dict(status="no_candidates")
    if collect_heldout is None:
        raise ValueError("Held-out evaluator required for scanner candidates")
    slices = collect_heldout(dict(candidates))
    result = evaluate_level3_2x2_did(
        slices,
        frozen_candidate_ids=frozen,
        exploratory_carrier_ids=exploratory_carrier_ids,
        **gate_options,
    )
    return dict(status="evaluated", level3=result)
