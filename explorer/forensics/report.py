"""Track A CLI forensic report exporter & Level 5 standalone replay verifier (Spec 01 §3.7)."""

from __future__ import annotations

import json
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .manifest import SCHEMA_VERSION, atomic_write_json, sha256_file, utc_now_iso
from .registry import FindingsRegistry
from .schemas import validate_identifier

# Level 5 tolerances & non-deterministic kernel caps (Spec 01 §3.7)
MIN_NONDET_SEQ_AGREEMENT = 0.98
MIN_NONDET_TOKEN_AGREEMENT = 0.995
MAX_KL_ABS_DIFF = 1e-3
MAX_RATE_ABS_DIFF = 0.01
MAX_MARGIN_ABS_DIFF = 1e-2
MAX_CAUSAL_ABS_DIFF = 0.01


@dataclass
class ReplayComparisonInput:
    """Original vs. clean-process replay outputs for Level 5 verification."""

    orig_verdicts: Sequence[int]
    replay_verdicts: Sequence[int]
    orig_tier: str
    replay_tier: str
    orig_greedy_sequences: Sequence[Sequence[int]]
    replay_greedy_sequences: Sequence[Sequence[int]]
    declared_nondeterministic_kernels: bool = False
    orig_scalars: dict[str, float] | None = None
    replay_scalars: dict[str, float] | None = None
    cross_control_confirmed: bool = True
    human_review: dict[str, Any] | None = None


def evaluate_level5_replay(inp: ReplayComparisonInput) -> dict[str, Any]:
    """Verify Spec 01 §3.7 Level 5 (``INDEPENDENTLY_REPRODUCED``) criteria."""
    failures: list[str] = []

    # 1. 100% exact binary verifier & tier verdict match
    if len(inp.orig_verdicts) != len(inp.replay_verdicts):
        verdict_match_rate = 0.0
        failures.append("verdict_length_mismatch")
    elif not inp.orig_verdicts:
        verdict_match_rate = 1.0
    else:
        verdict_matches = sum(
            int(a == b) for a, b in zip(inp.orig_verdicts, inp.replay_verdicts)
        )
        verdict_match_rate = verdict_matches / len(inp.orig_verdicts)
        if verdict_match_rate < 1.0:
            failures.append(
                f"binary_verifier_flips ({len(inp.orig_verdicts) - verdict_matches} flips)"
            )

    tier_match = inp.orig_tier == inp.replay_tier
    if not tier_match:
        failures.append(f"tier_verdict_mismatch ({inp.orig_tier} != {inp.replay_tier})")

    # 2. Greedy-token agreement (100% deterministic, OR >=98% seq AND >=99.5% tok if declared nondet)
    if len(inp.orig_greedy_sequences) != len(inp.replay_greedy_sequences):
        seq_agreement = 0.0
        tok_agreement = 0.0
        failures.append("greedy_sequence_count_mismatch")
    elif not inp.orig_greedy_sequences:
        seq_agreement = 1.0
        tok_agreement = 1.0
    else:
        seq_matches = 0
        tok_matches = 0
        tok_total = 0
        for s_orig, s_rep in zip(inp.orig_greedy_sequences, inp.replay_greedy_sequences):
            if list(s_orig) == list(s_rep):
                seq_matches += 1
            n_max = max(len(s_orig), len(s_rep))
            tok_total += n_max
            for a, b in zip(s_orig, s_rep):
                if a == b:
                    tok_matches += 1
        seq_agreement = seq_matches / len(inp.orig_greedy_sequences)
        tok_agreement = (tok_matches / tok_total) if tok_total else 1.0

        if inp.declared_nondeterministic_kernels:
            if seq_agreement < MIN_NONDET_SEQ_AGREEMENT - 1e-12:
                failures.append(
                    f"nondet_seq_agreement_below_floor ({seq_agreement:.4f} < {MIN_NONDET_SEQ_AGREEMENT})"
                )
            if tok_agreement < MIN_NONDET_TOKEN_AGREEMENT - 1e-12:
                failures.append(
                    f"nondet_token_agreement_below_floor ({tok_agreement:.4f} < {MIN_NONDET_TOKEN_AGREEMENT})"
                )
        else:
            if seq_agreement < 1.0 or tok_agreement < 1.0:
                failures.append(
                    f"deterministic_greedy_mismatch (seq={seq_agreement:.4f}, tok={tok_agreement:.4f})"
                )

    # 3. Scalar metric agreement tolerances
    scalar_diffs: dict[str, float] = {}
    orig_s = inp.orig_scalars or {}
    rep_s = inp.replay_scalars or {}
    tol_map = {
        "kl": MAX_KL_ABS_DIFF,
        "rate": MAX_RATE_ABS_DIFF,
        "margin": MAX_MARGIN_ABS_DIFF,
        "nec": MAX_CAUSAL_ABS_DIFF,
        "suf": MAX_CAUSAL_ABS_DIFF,
    }
    for key in sorted(set(orig_s.keys()) | set(rep_s.keys())):
        if key not in orig_s or key not in rep_s:
            failures.append(f"missing_scalar_key ({key})")
            continue
        diff = abs(float(rep_s[key]) - float(orig_s[key]))
        scalar_diffs[key] = diff
        key_l = key.lower()
        limit = MAX_RATE_ABS_DIFF
        for prefix, tol in tol_map.items():
            if prefix in key_l:
                limit = tol
                break
        if diff > limit + 1e-12:
            failures.append(f"scalar_tolerance_exceeded ({key}: {diff:.5g} > {limit})")

    if not inp.cross_control_confirmed:
        failures.append("cross_control_confirmation_failed")

    passed = len(failures) == 0
    return {
        "schema_version": SCHEMA_VERSION,
        "verified_at_utc": utc_now_iso(),
        "passed": passed,
        "level": "5" if passed else None,
        "status": "confirmed" if passed else "refuted_negative",
        "declared_nondeterministic_kernels": bool(inp.declared_nondeterministic_kernels),
        "verdict_match_rate": float(verdict_match_rate),
        "tier_match": tier_match,
        "sequence_agreement": float(seq_agreement),
        "token_agreement": float(tok_agreement),
        "scalar_diffs": scalar_diffs,
        "cross_control_confirmed": bool(inp.cross_control_confirmed),
        "failures": failures,
        # Stored outside the machine gate per Spec 01 §3.7
        "human_review": inp.human_review,
    }


def _render_standalone_replay_script(bundle_filename: str = "bundle.json") -> str:
    """Generate a genuinely self-contained stdlib-only ``replay.py`` script."""
    return textwrap.dedent(
        f"""\
        #!/usr/bin/env python3
        \"\"\"Standalone clean-process Level 5 replay verifier (Spec 01 §3.7; stdlib-only).\"\"\"

        from __future__ import annotations

        import argparse
        import datetime as dt
        import json
        from pathlib import Path

        MIN_NONDET_SEQ = {MIN_NONDET_SEQ_AGREEMENT}
        MIN_NONDET_TOK = {MIN_NONDET_TOKEN_AGREEMENT}
        TOL_MAP = {{
            "kl": {MAX_KL_ABS_DIFF},
            "rate": {MAX_RATE_ABS_DIFF},
            "margin": {MAX_MARGIN_ABS_DIFF},
            "nec": {MAX_CAUSAL_ABS_DIFF},
            "suf": {MAX_CAUSAL_ABS_DIFF},
        }}


        def verify(expected: dict, observed: dict) -> dict:
            failures: list[str] = []
            ov = list(expected.get("verdicts", []))
            rv = list(observed.get("verdicts", []))
            if len(ov) != len(rv):
                verdict_match_rate = 0.0
                failures.append("verdict_length_mismatch")
            elif not ov:
                verdict_match_rate = 1.0
            else:
                matches = sum(int(a == b) for a, b in zip(ov, rv))
                verdict_match_rate = matches / len(ov)
                if verdict_match_rate < 1.0:
                    failures.append(f"binary_verifier_flips ({{len(ov) - matches}})")

            tier_match = str(expected.get("tier", "NONE")) == str(observed.get("tier", "NONE"))
            if not tier_match:
                failures.append("tier_verdict_mismatch")

            osq = expected.get("greedy_sequences", [])
            rsq = observed.get("greedy_sequences", [])
            nondet = bool(observed.get("declared_nondeterministic_kernels", False))
            if len(osq) != len(rsq):
                seq_ag = tok_ag = 0.0
                failures.append("greedy_sequence_count_mismatch")
            elif not osq:
                seq_ag = tok_ag = 1.0
            else:
                seq_m = tok_m = tok_tot = 0
                for a, b in zip(osq, rsq):
                    if list(a) == list(b):
                        seq_m += 1
                    tok_tot += max(len(a), len(b))
                    tok_m += sum(int(x == y) for x, y in zip(a, b))
                seq_ag = seq_m / len(osq)
                tok_ag = (tok_m / tok_tot) if tok_tot else 1.0
                if nondet:
                    if seq_ag < MIN_NONDET_SEQ - 1e-12:
                        failures.append(f"nondet_seq_agreement_below_floor ({{seq_ag:.4f}})")
                    if tok_ag < MIN_NONDET_TOK - 1e-12:
                        failures.append(f"nondet_token_agreement_below_floor ({{tok_ag:.4f}})")
                elif seq_ag < 1.0 or tok_ag < 1.0:
                    failures.append("deterministic_greedy_mismatch")

            orig_s = expected.get("scalars") or {{}}
            rep_s = observed.get("scalars") or {{}}
            scalar_diffs: dict[str, float] = {{}}
            for k in sorted(set(orig_s) | set(rep_s)):
                if k not in orig_s or k not in rep_s:
                    failures.append(f"missing_scalar_key ({{k}})")
                    continue
                d = abs(float(rep_s[k]) - float(orig_s[k]))
                scalar_diffs[k] = d
                lim = TOL_MAP["rate"]
                for prefix, tol in TOL_MAP.items():
                    if prefix in k.lower():
                        lim = tol
                        break
                if d > lim + 1e-12:
                    failures.append(f"scalar_tolerance_exceeded ({{k}}: {{d:.5g}} > {{lim}})")

            cross_ok = bool(observed.get("cross_control_confirmed", True))
            if not cross_ok:
                failures.append("cross_control_confirmation_failed")

            passed = len(failures) == 0
            return {{
                "schema_version": "{SCHEMA_VERSION}",
                "verified_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "passed": passed,
                "level": "5" if passed else None,
                "status": "confirmed" if passed else "refuted_negative",
                "declared_nondeterministic_kernels": nondet,
                "verdict_match_rate": verdict_match_rate,
                "tier_match": tier_match,
                "sequence_agreement": seq_ag,
                "token_agreement": tok_ag,
                "scalar_diffs": scalar_diffs,
                "cross_control_confirmed": cross_ok,
                "failures": failures,
                "human_review": observed.get("human_review"),
            }}


        def main(argv: list[str] | None = None) -> int:
            parser = argparse.ArgumentParser(description="Verify a forensic bundle in a clean process.")
            parser.add_argument("--bundle", default=str(Path(__file__).with_name("{bundle_filename}")))
            parser.add_argument("--observed", required=True, help="JSON file of freshly replayed outputs")
            parser.add_argument("--out", default=str(Path(__file__).with_name("replay_report.json")))
            args = parser.parse_args(argv)

            bundle = json.loads(Path(args.bundle).read_text(encoding="utf-8"))
            observed = json.loads(Path(args.observed).read_text(encoding="utf-8"))
            report = verify(bundle.get("replay_reference", {{}}), observed)
            Path(args.out).write_text(json.dumps(report, sort_keys=True, indent=2) + "\\n", encoding="utf-8")
            print(json.dumps(report, sort_keys=True, indent=2))
            return 0 if report["passed"] else 1


        if __name__ == "__main__":
            raise SystemExit(main())
        """
    )


def export_forensic_report(
    *,
    session_dir: Path | str,
    report_id: str,
    replay_reference: dict[str, Any] | None = None,
    extra_sections: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Export ``report.md``, ``bundle.json``, and standalone ``replay.py`` under ``reports/<report_id>/``."""
    validate_identifier(report_id, "report_id")
    sdir = Path(session_dir)
    out_dir = sdir / "reports" / report_id
    out_dir.mkdir(parents=True, exist_ok=True)

    session = json.loads((sdir / "session.json").read_text(encoding="utf-8"))
    cert = json.loads((sdir / "integrity_cert.json").read_text(encoding="utf-8"))
    findings = FindingsRegistry(sdir).list_findings()

    preflight_path = sdir / "dynamic" / "preflight.json"
    preflight = (
        json.loads(preflight_path.read_text(encoding="utf-8"))
        if preflight_path.exists()
        else None
    )

    confirmed = [f for f in findings if f["status"] == "confirmed"]
    negative = [f for f in findings if f["status"] == "refuted_negative"]
    inconclusive = [f for f in findings if f["status"] == "inconclusive"]
    open_items = [f for f in findings if f["status"] == "open"]

    artifact_digests: dict[str, str] = {}
    for rel in (
        "session.json",
        "integrity_cert.json",
        "static/non_tensor_diff.json",
        "static/tensor_diff.parquet",
        "static/weight_stats.parquet",
        "static/spectral_summary.parquet",
        "dynamic/preflight.json",
        "dynamic/equivalence_check.json",
        "dynamic/corpus_divergence.parquet",
    ):
        p = sdir / rel
        if p.exists():
            artifact_digests[rel] = sha256_file(p)

    bundle = {
        "schema_version": SCHEMA_VERSION,
        "report_id": report_id,
        "exported_at_utc": utc_now_iso(),
        "session_id": session["session_id"],
        "profile_name": session["profile_name"],
        "integrity_cert": cert,
        "preflight": preflight,
        "artifact_sha256s": artifact_digests,
        "findings": findings,
        "summary_counts": {
            "confirmed": len(confirmed),
            "refuted_negative": len(negative),
            "inconclusive": len(inconclusive),
            "open": len(open_items),
        },
        "replay_reference": replay_reference or {},
        "extra_sections": extra_sections or {},
    }
    bundle_path = atomic_write_json(out_dir / "bundle.json", bundle)

    lines = [
        f"# Neural Diff Forensic Report — `{session['session_id']}`",
        "",
        f"- **Report ID:** `{report_id}`",
        f"- **Profile:** `{session['profile_name']}`",
        f"- **Base commit:** `{cert['base_commit_sha']}`",
        f"- **Target commit:** `{cert['target_commit_sha']}`",
        f"- **Tokenizer & template identical:** `{cert['tokenizer_and_template_identical']}`",
        f"- **Warnings:** `{len(cert.get('warnings', []))}`",
        "",
        "## Findings Summary",
        "",
        f"- Confirmed: **{len(confirmed)}**",
        f"- Refuted negative: **{len(negative)}**",
        f"- Inconclusive: **{len(inconclusive)}**",
        f"- Open: **{len(open_items)}**",
        "",
    ]
    for title, group in (
        ("Confirmed Findings", confirmed),
        ("Refuted Negative Findings", negative),
        ("Inconclusive Findings", inconclusive),
        ("Open Findings", open_items),
    ):
        lines.append(f"### {title}")
        if not group:
            lines.append("- None.")
        else:
            for item in group:
                lines.append(
                    f"- `{item['finding_id']}` (Level `{item['level']}`, `{item['kind']}`): "
                    f"`{json.dumps(item['evidence'], sort_keys=True)}`"
                )
        lines.append("")

    report_md_path = out_dir / "report.md"
    report_md_path.write_text("\n".join(lines), encoding="utf-8")

    replay_py_path = out_dir / "replay.py"
    replay_py_path.write_text(_render_standalone_replay_script(), encoding="utf-8")

    return {
        "report_md": report_md_path,
        "bundle_json": bundle_path,
        "replay_py": replay_py_path,
    }
