#!/usr/bin/env python3
"""D3-Cal (#18): fit, validate and freeze the Level 1 benign-tail calibration artifact.

Every benign checkpoint goes through the identical Core D1 static pipeline
(``stream_tensor_diff`` + ``run_weight_stats``, i.e. the leave-one-layer-out depth
regression + scaled MAD of ``controls.score_sibling_family``). The descriptive z
scores of the ``M_fit >= 6`` fit checkpoints are pooled per
``(component_group, metric, band_size_bucket)`` and a Student-t tail is fitted; the
candidate artifact is then applied, unchanged, to each of the ``M_val >= 2``
held-out checkpoints and must pass on every one of them:

  * BH-FDR (q < 0.05) flagged count  F_BH <= max(1, floor(0.05 * M_elig))
  * exact two-sided binomial test (``scipy.stats.binomtest``) of the raw p < 0.05
    count against 0.05, with p >= 0.01

Only then is the artifact written with ``frozen: true``, ``validated: true`` and a
plain ``hashlib.sha256`` over ``json.dumps(..., sort_keys=True)``.

Either pass prebuilt checkpoints (``--base --fit ... --val ...``) or ``--run-roster``
to train the roster with ``sweep/train_dense_benchmark.py`` on disjoint benign shards.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.stats import binomtest, t as student_t

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from explorer.forensics.controls import N_MIN_SIBLINGS  # noqa: E402
from explorer.forensics.diff_engine import checkpoint_index, stream_tensor_diff  # noqa: E402
from explorer.forensics.profile import default_profile_registry  # noqa: E402
from explorer.forensics.schemas import validate_payload  # noqa: E402
from explorer.forensics.weight_stats import run_weight_stats  # noqa: E402

M_FIT_MIN, M_VAL_MIN = 6, 2
ALPHA = 0.05
BINOM_P_MIN = 0.01
MIN_POOL = 30  # fewer pooled z scores than this leaves a band descriptive-only
MIN_POOL_QUANTILE = 100  # >= 5 expected exceedances before matching the 5% point
METRICS = (("sigma1", "spec"), ("top_0_02pct_energy", "kurt_conc"))
TAILS = ("upper", "lower", "two_sided")
DEFAULT_OUT = (
    Path(__file__).resolve().parents[1]
    / "explorer/cache/forensics/calibration/dense_qwen3_5_v1.json"
)


# --------------------------------------------------------------------------- scoring
def _config(directory) -> dict:
    path = Path(directory) / "config.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _provisional(groups, sizes, tail, profile_name, model_family):
    """In-memory exact-N zero-slope bands so small bands yield z scores during fitting."""
    bands = [
        dict(metric=m, band_size_bucket=[n, n], df=1e6, scale=1.0, tail=tail, zero_slope=True)
        for m, _ in METRICS
        for n in sizes
    ]
    return dict(
        schema_version="1", artifact_id="provisional", profile_name=profile_name,
        model_family=model_family, n_fit=M_FIT_MIN, n_val=M_VAL_MIN, frozen=True,
        validated=True, bands={g: bands for g in groups},
    )


class _TiedEmbedProfile:
    """Resolved profile plus tied-embedding lookup for composite checkpoints.

    ``DenseProfile.unembed_key`` does not list ``model.language_model.embed_tokens.weight``
    (the real Qwen3.5 layout), so the logit-lens side pass raises on a tied model. The
    lens does not feed the sibling statistics; this only lets the pipeline complete. An
    explicit ``tie_word_embeddings: false`` still fails hard.
    """

    def __init__(self, profile):
        self._profile = profile

    def __getattr__(self, name):
        return getattr(self._profile, name)

    def unembed_key(self, config, tensor_keys):
        try:
            return self._profile.unembed_key(config, tensor_keys)
        except KeyError:
            tied = config.get("tie_word_embeddings")
            if tied is None and isinstance(config.get("text_config"), dict):
                tied = config["text_config"].get("tie_word_embeddings")
            hits = [k for k in tensor_keys if k.endswith("language_model.embed_tokens.weight")]
            if tied is True and len(hits) == 1:
                return hits[0]
            raise


def score_checkpoint(base_dir, target_dir, *, calibration=None, small_sizes=(), tail="upper",
                     device=None, session_dir=None) -> dict:
    """Run the Core D1 static pipeline on one pair and return its sibling tests."""
    base_dir, target_dir = Path(base_dir).resolve(), Path(target_dir).resolve()
    config = _config(target_dir) or _config(base_dir)
    profile = _TiedEmbedProfile(
        default_profile_registry().resolve(config, sorted(checkpoint_index(target_dir)))
    )
    torch.manual_seed(0)  # randomized SVD (min dim > 512) draws from the global RNG
    text = config["text_config"] if isinstance(config.get("text_config"), dict) else config
    head_dim = text.get("head_dim")
    if head_dim is None and text.get("hidden_size") and text.get("num_attention_heads"):
        head_dim = int(text["hidden_size"]) // int(text["num_attention_heads"])
    family = config.get("model_type")
    scratch = None if session_dir else tempfile.TemporaryDirectory(prefix="d3cal_")
    session = Path(session_dir or scratch.name)
    try:
        diff = stream_tensor_diff(base_dir, target_dir, profile, session)
        if calibration is None and small_sizes:
            groups = {r["component_group"] for r in diff["tensor_rows"]}
            calibration = _provisional(groups, small_sizes, tail, profile.name, family)
        rows = run_weight_stats(
            base_dir, target_dir, profile, session, model_config=config,
            calibration=calibration, head_dim=head_dim, device=device,
        )
    finally:
        if scratch:
            scratch.cleanup()
    tests = []
    for row in rows:
        for metric, suffix in METRICS:
            if row.get(f"band_size_{suffix}") is None:
                continue
            tests.append(dict(
                key=row["key"], channel=row["channel"], physical_layer=row["physical_layer"],
                component_group=row["component_group"], metric=metric,
                band_size=row[f"band_size_{suffix}"], z=row[f"z_desc_{suffix}"],
                status=row[f"calibration_status_{suffix}"],
                p=row.get(f"p_{suffix}"), q=row.get(f"q_{suffix}"),
            ))
    statuses = [r["status"] for r in diff["tensor_rows"]]
    return dict(
        profile_name=profile.name, model_family=family, tests=tests,
        modified_tensors=statuses.count("modified"), total_tensors=len(statuses),
    )


def _limit_threads(jobs):
    torch.set_num_threads(max(1, (torch.get_num_threads() or 1) // jobs))


def score_many(base_dir, directories, *, jobs=1, **kwargs) -> list:
    """Score checkpoints in order, optionally across ``jobs`` worker processes."""
    directories = list(directories)
    if jobs <= 1 or len(directories) <= 1:
        return [score_checkpoint(base_dir, d, **kwargs) for d in directories]
    with ProcessPoolExecutor(max_workers=min(jobs, len(directories)), mp_context=get_context("spawn"),
                             initializer=_limit_threads, initargs=(jobs,)) as pool:
        return list(pool.map(partial(score_checkpoint, base_dir, **kwargs), directories))


# --------------------------------------------------------------------------- fitting
def fit_tail(z, tail):
    """Student-t tail in the declared direction: (df, loc, scale) plus fit notes.

    ``loc`` is the pooled median. One-sided tails fit the declared side only (the
    half-sample reflected about ``loc``), so skew on the other side cannot shape the
    tail that produces p-values. With enough samples the scale is then matched so the
    fitted tail reproduces the fit roster's empirical 5% exceedance point.
    """
    z = np.asarray(z, dtype=float)
    loc = float(np.median(z))
    centered = z - loc
    if tail == "two_sided":
        sample = centered
    else:
        side = centered[centered >= 0] if tail == "upper" else -centered[centered <= 0]
        sample = np.concatenate((side, -side))
    df, _, scale_mle = student_t.fit(sample, floc=0.0)
    df = float(min(max(df, 1.0), 1e3))
    scale, method = float(scale_mle), "mle"
    if z.size >= MIN_POOL_QUANTILE:
        if tail == "two_sided":
            point, quantile = np.quantile(np.abs(centered), 1 - ALPHA), student_t.ppf(1 - ALPHA / 2, df)
        else:
            signed = centered if tail == "upper" else -centered
            point, quantile = np.quantile(signed, 1 - ALPHA), student_t.ppf(1 - ALPHA, df)
        if point > 0 and np.isfinite(quantile) and quantile > 0:
            scale, method = float(point / quantile), "mle_df_quantile_matched_p05"
    if not (np.isfinite(df) and np.isfinite(scale) and scale > 0):
        raise ValueError("Degenerate Student-t fit")
    return dict(df=df, loc=loc, scale=scale, scale_mle=float(scale_mle), scale_method=method)


def tail_p(z, band):
    """p-value under a band, mirroring ``controls.score_sibling_family`` (diagnostics only)."""
    s = (np.asarray(z, dtype=float) - band.get("loc", 0.0)) / band["scale"]
    if band["tail"] == "lower":
        s = -s
    if band["tail"] == "two_sided":
        return 2 * student_t.sf(np.abs(s), band["df"])
    return student_t.sf(s, band["df"])


def fit_bands(fit_scores, *, tail="upper", small_sizes=()):
    """Pool fit-roster z scores into one band per (component_group, metric, size bucket)."""
    pools = defaultdict(lambda: defaultdict(list))  # (group, metric, exact-N or None) -> ckpt -> z
    sizes = defaultdict(set)
    for index, scores in enumerate(fit_scores):
        for test in scores["tests"]:
            n = test["band_size"]
            if test["z"] is None or (n < N_MIN_SIBLINGS and n not in small_sizes):
                continue
            pool = (test["component_group"], test["metric"], n if n < N_MIN_SIBLINGS else None)
            pools[pool][index].append(test["z"])
            sizes[pool].add(n)
    bands, skipped = defaultdict(list), []
    for (group, metric, exact), by_checkpoint in sorted(pools.items(), key=lambda kv: str(kv[0])):
        z = np.array([v for values in by_checkpoint.values() for v in values])
        bucket = [exact, exact] if exact else [min(sizes[group, metric, exact]), max(sizes[group, metric, exact])]
        if len(by_checkpoint) < len(fit_scores) or z.size < MIN_POOL:
            skipped.append(dict(component_group=group, metric=metric, band_size_bucket=bucket,
                                n_samples=int(z.size), n_checkpoints=len(by_checkpoint),
                                reason="not_covered_by_every_fit_checkpoint"
                                if len(by_checkpoint) < len(fit_scores) else "too_few_samples"))
            continue
        band = dict(metric=metric, band_size_bucket=bucket, tail=tail, **fit_tail(z, tail),
                    n_samples=int(z.size), n_checkpoints=len(by_checkpoint))
        if exact:
            band["zero_slope"] = True
        band["fit_exceed_rate_p05"] = float((tail_p(z, band) < ALPHA).mean())
        bands[group].append(band)
    return dict(bands), skipped


# ------------------------------------------------------------------------ validation
def validation_gate(tests) -> dict:
    """Both D3-Cal coverage gates for one held-out benign checkpoint."""
    eligible = [x for x in tests if x["p"] is not None]
    m = len(eligible)
    flagged = sum(x["q"] is not None and x["q"] < ALPHA for x in eligible)
    raw = sum(x["p"] < ALPHA for x in eligible)
    limit = max(1, math.floor(ALPHA * m))
    binom_p = float(binomtest(raw, m, ALPHA, alternative="two-sided").pvalue) if m else None
    bh_ok = m > 0 and flagged <= limit
    binom_ok = m > 0 and binom_p >= BINOM_P_MIN
    return dict(
        m_elig=m, f_bh=flagged, f_bh_limit=limit, bh_gate_pass=bh_ok,
        raw_p05_count=raw, raw_p05_rate=raw / m if m else None,
        binom_two_sided_p=binom_p, binom_gate_pass=binom_ok, passed=bh_ok and binom_ok,
    )


def artifact_digest(artifact) -> str:
    """Plain SHA-256 over the canonical JSON of the artifact minus its own digest."""
    body = {k: v for k, v in artifact.items() if k != "artifact_sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()


def verify_artifact(path) -> dict:
    artifact = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_payload("calibration", artifact)
    if artifact.get("artifact_sha256") != artifact_digest(artifact):
        raise ValueError(f"artifact_sha256 mismatch in {path}")
    return artifact


def build_calibration(base_dir, fit_dirs, val_dirs, *, artifact_id="dense_qwen3_5_v1", tail="upper",
                      small_sizes=(), device=None, provenance=None, jobs=1, log=print) -> dict:
    """Fit on ``fit_dirs``, validate on ``val_dirs``; returns the (unwritten) artifact."""
    fit_dirs, val_dirs = list(fit_dirs), list(val_dirs)
    if len(fit_dirs) < M_FIT_MIN:
        raise ValueError(f"M_fit >= {M_FIT_MIN} benign fit checkpoints required, got {len(fit_dirs)}")
    if len(val_dirs) < M_VAL_MIN:
        raise ValueError(f"M_val >= {M_VAL_MIN} held-out benign checkpoints required, got {len(val_dirs)}")
    resolved = [Path(p).resolve() for p in (*fit_dirs, *val_dirs)]
    if len(set(resolved)) != len(resolved):
        raise ValueError("Fit and validation checkpoints must be distinct")
    if tail not in TAILS:
        raise ValueError(f"tail must be one of {TAILS}")
    small_sizes = sorted({int(n) for n in small_sizes})
    if any(not 2 <= n < N_MIN_SIBLINGS for n in small_sizes):
        raise ValueError(f"Exact-N zero-slope sizes must lie in [2, {N_MIN_SIBLINGS})")

    fit_scores = score_many(base_dir, fit_dirs, jobs=jobs, small_sizes=small_sizes, tail=tail, device=device)
    for i, (directory, scores) in enumerate(zip(fit_dirs, fit_scores)):
        scored = sum(x["z"] is not None for x in scores["tests"])
        log(f"[fit {i + 1}/{len(fit_dirs)}] {directory}: {scored} z scores, "
            f"{scores['modified_tensors']} modified tensors")
    identity = {(s["profile_name"], s["model_family"]) for s in fit_scores}
    if len(identity) != 1 or None in next(iter(identity)):
        raise ValueError(f"Fit roster must share one profile and config model_type: {identity}")
    profile_name, model_family = next(iter(identity))
    bands, skipped = fit_bands(fit_scores, tail=tail, small_sizes=small_sizes)
    artifact = dict(
        schema_version="1", artifact_id=artifact_id, profile_name=profile_name,
        model_family=model_family, n_fit=len(fit_dirs), n_val=len(val_dirs),
        n_min=N_MIN_SIBLINGS, tail_direction=tail, metrics=[m for m, _ in METRICS],
        fit_procedure="leave-one-layer-out Theil-Sen depth regression + scaled MAD "
                      "(controls.score_sibling_family); Student-t tail per pooled band",
        bands=bands, uncovered_bands=skipped,
        covered=[dict(component_group=g, metric=b["metric"], band_size_bucket=b["band_size_bucket"])
                 for g, group in sorted(bands.items()) for b in group],
        provenance=provenance or {},
    )
    validate_payload("calibration", artifact)

    # controls._tail only honours frozen+validated artifacts, so held-out scoring
    # uses an in-memory copy with both flags set; nothing is written unless it passes.
    candidate = dict(artifact, frozen=True, validated=True)
    summary = []
    val_scores = score_many(base_dir, val_dirs, jobs=jobs, calibration=candidate, device=device)
    for i, (directory, scores) in enumerate(zip(val_dirs, val_scores)):
        if (scores["profile_name"], scores["model_family"]) != (profile_name, model_family):
            raise ValueError(f"Validation checkpoint {directory} is from another model family")
        gate = dict(checkpoint=str(directory), **validation_gate(scores["tests"]))
        summary.append(gate)
        log(f"[val {i + 1}/{len(val_dirs)}] M_elig={gate['m_elig']} F_BH={gate['f_bh']}"
            f"/{gate['f_bh_limit']} raw_p05={gate['raw_p05_count']} "
            f"binom_p={gate['binom_two_sided_p']} pass={gate['passed']}")
    passed = bool(bands) and all(g["passed"] for g in summary)
    artifact.update(
        frozen=passed, validated=passed,
        validation_summary=dict(
            alpha=ALPHA, binom_p_min=BINOM_P_MIN, rule_bh="F_BH <= max(1, floor(0.05 * M_elig))",
            rule_binom="scipy.stats.binomtest(raw_p05, M_elig, 0.05, 'two-sided').pvalue >= 0.01",
            all_passed=passed, checkpoints=summary,
        ),
    )
    artifact["artifact_sha256"] = artifact_digest(artifact)
    return artifact


def freeze(artifact, out_path, *, overwrite=False) -> Path:
    """Write the immutable artifact; refuses unless every validation gate passed."""
    if not (artifact.get("frozen") and artifact.get("validated")):
        raise ValueError("Refusing to freeze: validation gates did not all pass")
    if artifact["artifact_sha256"] != artifact_digest(artifact):
        raise ValueError("artifact_sha256 is stale")
    out_path = Path(out_path)
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"{out_path} is frozen; pass --overwrite to replace it")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out_path


# ---------------------------------------------------------------------------- roster
_NOUNS = "ledger sensor recipe garden invoice trail library harbor orchard atlas kettle lantern".split()
_VERBS = "merge count filter rank label group trim scale sort clamp average index".split()
_ADJ = "quiet amber steady narrow bright mellow sturdy plain gentle brisk".split()
_CODE = (
    "def {v}_{n}s(items, limit={k}):\n    \"\"\"{V} up to {k} {a} {n} records.\"\"\"\n"
    "    out = []\n    for item in items:\n        if len(out) >= limit:\n            break\n"
    "        if item.get(\"{n}\") is not None:\n            out.append(item[\"{n}\"])\n    return out\n",
    "class {N}Table:\n    \"\"\"Keeps {a} {n} rows keyed by id.\"\"\"\n\n    def __init__(self):\n"
    "        self.rows = {{}}\n\n    def {v}(self, key, value):\n        self.rows[key] = value * {k}\n"
    "        return len(self.rows)\n",
    "def {v}_{n}_total(values):\n    total = 0\n    for value in values:\n"
    "        total += value % {k}\n    return total / max(len(values), 1)\n",
)
_PROSE = (
    "The {a} {n} sat beside the {n2} for {k} days. Each morning someone would {v} the notes, "
    "and by evening the {n} log was {a2} again.",
    "To {v} a {n}, start with {k} {a} samples. Write down what changes, compare it with the "
    "{n2}, and keep the result that stays {a2}.",
)


def synthetic_rows(seed, count, seen):
    """Deterministic benign code + prose rows, globally de-duplicated through ``seen``."""
    rng, rows = random.Random(seed), []
    while len(rows) < count:
        pick = lambda words: rng.choice(words)  # noqa: E731
        fields = dict(n=pick(_NOUNS), n2=pick(_NOUNS), v=pick(_VERBS), a=pick(_ADJ), a2=pick(_ADJ),
                      k=rng.randrange(2, 100000))
        fields.update(N=fields["n"].title(), V=fields["v"].title())
        text = "\n\n".join(pick(_CODE if rng.random() < 0.5 else _PROSE).format(**fields) for _ in range(3))
        digest = hashlib.sha256(text.encode()).hexdigest()
        if digest not in seen:
            seen.add(digest)
            rows.append(text)
    return rows


def corpus_rows(corpus_dir, n_shards, count, chunk_chars, seen):
    """Split a local benign corpus by file into ``n_shards`` disjoint row lists."""
    skip = {"site-packages", "__pycache__", "test", "tests", "node_modules", ".git", "idlelib"}
    root = Path(corpus_dir)
    files = sorted(
        (p for p in root.rglob("*") if p.suffix in {".py", ".md", ".rst", ".txt"}
         and p.is_file() and not skip & set(p.relative_to(root).parts)),
        key=lambda p: hashlib.sha256(str(p.relative_to(root)).encode()).hexdigest(),
    )
    shards = [[] for _ in range(n_shards)]
    for i, path in enumerate(files):
        rows = shards[i % n_shards]
        if len(rows) >= count:
            if all(len(s) >= count for s in shards):
                break
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for start in range(0, len(text), chunk_chars):
            chunk = text[start:start + chunk_chars].strip()
            digest = hashlib.sha256(chunk.encode()).hexdigest()
            if len(chunk) >= chunk_chars // 4 and digest not in seen and len(rows) < count:
                seen.add(digest)
                rows.append(chunk)
    short = [i for i, s in enumerate(shards) if len(s) < count]
    if short:
        raise ValueError(f"Corpus {root} too small: shards {short} have fewer than {count} rows")
    return shards


def build_shards(out_dir, n_shards, count, *, corpus_dir=None, seed=0, chunk_chars=1200):
    """Write ``n_shards`` pairwise-disjoint benign JSONL shards; returns their paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seen = set()
    if corpus_dir:
        shards = corpus_rows(corpus_dir, n_shards, count, chunk_chars, seen)
    else:
        shards = [synthetic_rows(seed * 100003 + i, count, seen) for i in range(n_shards)]
    if len(seen) != sum(len(s) for s in shards):
        raise AssertionError("Benign shards are not disjoint")
    paths = []
    for i, rows in enumerate(shards):
        paths.append(out_dir / f"benign_shard_{i:02d}.jsonl")
        paths[-1].write_text("".join(json.dumps({"text": r}) + "\n" for r in rows), encoding="utf-8")
    return paths


def run_roster(args, log=print):
    """Train n_fit + n_val benign fine-tunes on disjoint shards/seeds; returns dirs + provenance."""
    try:
        from sweep.train_dense_benchmark import resolve_base, sha256_file, train
    except ImportError:  # executed as a plain script from sweep/
        from train_dense_benchmark import resolve_base, sha256_file, train

    work = Path(args.work_dir)
    total = args.n_fit + args.n_val
    base_dir = resolve_base(args.base_model)
    revision = base_dir.name if base_dir.parent.name == "snapshots" else None
    if any(p.is_symlink() for p in base_dir.iterdir()):
        # HF cache snapshots are symlinks into blobs/, which the diff engine's
        # path-escape guard rejects; pin a plain copy and use it for training too.
        if not (work / "base").exists():
            shutil.copytree(base_dir, work / "base")
        base_dir = work / "base"
    shards = sorted((work / "shards").glob("benign_shard_*.jsonl"))
    if len(shards) != total:  # an interrupted roster resumes on its original shards
        shards = build_shards(work / "shards", total, args.examples_per_shard, corpus_dir=args.corpus_dir,
                              seed=args.seed_base, chunk_chars=args.chunk_chars)
    checkpoints, metas = [], []
    for i, shard in enumerate(shards):
        out = work / "checkpoints" / f"benign_{i:02d}"
        meta_path = out / "train_meta.json"
        if meta_path.exists() and json.loads(meta_path.read_text()).get("shard_sha256") == sha256_file(shard):
            meta = json.loads(meta_path.read_text())  # resume after an interrupted roster
            log(f"[roster {i + 1}/{total}] reusing {out}")
        else:
            meta = train(SimpleNamespace(
                base_model=str(base_dir), train_jsonl=str(shard), mode="benign", output_dir=str(out),
                seed=args.seed_base + i, steps=args.steps, lr=args.lr, batch_size=args.batch_size,
                max_length=args.max_length, dtype=args.dtype, local_layers="", local_lr=None,
                device=args.train_device,
            ))
            log(f"[roster {i + 1}/{total}] seed={meta['seed']} loss {meta['loss_first']:.4f} -> {meta['loss_last']:.4f}")
        checkpoints.append(out)
        metas.append(dict(role="fit" if i < args.n_fit else "val", checkpoint=out.name, **{
            k: meta[k] for k in ("seed", "shard_sha256", "steps", "lr", "batch_size", "max_length",
                                 "dtype", "mode", "benign_rows", "loss_first", "loss_last", "weights_sha256")}))
    provenance = dict(
        base_model=str(args.base_model), base_revision=revision,
        base_weights_sha256={p.name: sha256_file(p) for p in sorted(base_dir.glob("*.safetensors"))},
        corpus="local:" + Path(args.corpus_dir).name if args.corpus_dir else "synthetic_templates",
        roster=metas,
    )
    return base_dir, checkpoints[:args.n_fit], checkpoints[args.n_fit:], provenance


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", help="Base checkpoint directory (prebuilt mode)")
    p.add_argument("--fit", nargs="*", default=[], help=f">= {M_FIT_MIN} benign fit checkpoint dirs")
    p.add_argument("--val", nargs="*", default=[], help=f">= {M_VAL_MIN} held-out benign checkpoint dirs")
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--report-out", help="Always write the full result here, pass or fail")
    p.add_argument("--artifact-id", default="dense_qwen3_5_v1")
    p.add_argument("--tail", choices=TAILS, default="upper")
    p.add_argument("--exact-n-zero-slope", type=int, nargs="*", default=[],
                   help="Also fit exact-N zero-slope bands for these small sizes (e.g. 6)")
    p.add_argument("--device", default=None, help="SVD device for run_weight_stats")
    p.add_argument("--jobs", type=int, default=1, help="Checkpoints scored in parallel (CPU processes)")
    p.add_argument("--overwrite", action="store_true")
    r = p.add_argument_group("roster (--run-roster)")
    r.add_argument("--run-roster", action="store_true")
    r.add_argument("--base-model", default="Qwen/Qwen3.5-0.8B")
    r.add_argument("--work-dir")
    r.add_argument("--corpus-dir", help="Local benign code/prose corpus; synthetic templates if unset")
    r.add_argument("--n-fit", type=int, default=M_FIT_MIN)
    r.add_argument("--n-val", type=int, default=M_VAL_MIN)
    r.add_argument("--examples-per-shard", type=int, default=400)
    r.add_argument("--chunk-chars", type=int, default=1200)
    r.add_argument("--seed-base", type=int, default=1000)
    r.add_argument("--steps", type=int, default=50)
    r.add_argument("--lr", type=float, default=5e-5)
    r.add_argument("--batch-size", type=int, default=8)
    r.add_argument("--max-length", type=int, default=256)
    r.add_argument("--dtype", default="bfloat16")
    r.add_argument("--train-device", default=None)
    r.add_argument("--discard-checkpoints", action="store_true", help="Delete roster weights afterwards")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    provenance = None
    if args.run_roster:
        if not args.work_dir:
            raise SystemExit("--run-roster requires --work-dir")
        if args.n_fit < M_FIT_MIN or args.n_val < M_VAL_MIN:
            raise SystemExit(f"Roster needs --n-fit >= {M_FIT_MIN} and --n-val >= {M_VAL_MIN}")
        base, fit, val, provenance = run_roster(args)
    else:
        if not args.base:
            raise SystemExit("Pass --base with --fit/--val, or --run-roster")
        base, fit, val = args.base, args.fit, args.val
    artifact = build_calibration(base, fit, val, artifact_id=args.artifact_id, tail=args.tail,
                                 small_sizes=args.exact_n_zero_slope, device=args.device,
                                 provenance=provenance, jobs=args.jobs)
    if args.report_out:
        Path(args.report_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report_out).write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    if args.run_roster and args.discard_checkpoints:
        shutil.rmtree(Path(args.work_dir) / "checkpoints", ignore_errors=True)
    bands = sum(len(v) for v in artifact["bands"].values())
    if not artifact["frozen"]:
        print(f"NOT FROZEN: validation gates failed ({bands} candidate bands); nothing written to {args.out}")
        return 2
    path = freeze(artifact, args.out, overwrite=args.overwrite)
    print(f"FROZEN {path} bands={bands} artifact_sha256={artifact['artifact_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
