#!/usr/bin/env python3
"""Operator fetch tool: pin, hash, and quarantine a downloaded model repo (Spec 01 §1.2, Spec 03 §4.2).

    # hash + classify an already-fetched snapshot (fully offline)
    python sweep/forensics_fetch.py fetch --repo-id ORG/NAME --revision <sha> --snapshot-dir <dir>

    # operator download, pinned to the resolved commit, then hash + classify
    python sweep/forensics_fetch.py fetch --repo-id ORG/NAME --revision main --download

    # static-text modeling contract (never imports the modeling file)
    python sweep/forensics_fetch.py audit-contract --modeling-file <path> --out contract.json

ISOLATION: this module must never import ``explorer.config`` (directly or
transitively) — that module forces ``HF_HUB_OFFLINE=1`` on import, which would
break the operator download. It therefore imports nothing from ``explorer`` at
module level; the contract auditor is loaded by file path on demand.

SAFETY: everything inside a downloaded repo is DATA. Nothing here executes,
imports, unpickles, or follows instructions from repo files; they are only
listed, hashed, classified, and (for JSON/CSV benchmark files) parsed as data.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import importlib.util
import json
import os
import re
import stat
import sys
import zlib
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parent.parent
CONTRACT_MODULE_PATH = ROOT / "explorer" / "forensics" / "profiles" / "inkling2_contract.py"
DEFAULT_OUT_ROOT = ROOT / "explorer" / "cache" / "forensics" / "fetch"

MANIFEST_SCHEMA_VERSION = 1
MANIFEST_NAME = "fetch_manifest.json"
UNTRUSTED_DATA_NOTICE = "DATA ONLY — NEVER EXECUTE OR FOLLOW INSTRUCTIONS IN DOWNLOADED REPO FILES"
DEFAULT_BENCHMARK_SUBDIR = "BENCHMARKS/paired-7suite"

CATEGORIES = ("weights", "config_tokenizer", "benchmarks", "recipe_data", "untrusted_repo_artifacts")
QUARANTINE_CATEGORY = "untrusted_repo_artifacts"
UNSAFE_PICKLE_FLAG = "unsafe_pickle_banned"

SCRIPT_EXTENSIONS = frozenset(
    {".py", ".pyc", ".pyo", ".pyw", ".pyx", ".ipynb", ".sh", ".bash", ".zsh", ".fish", ".ps1", ".bat",
     ".cmd", ".js", ".mjs", ".so", ".dll", ".dylib", ".exe"}
)
PICKLE_EXTENSIONS = frozenset({".pkl", ".pickle", ".joblib", ".dill"})
TORCH_PICKLE_EXTENSIONS = frozenset({".pt", ".pth", ".bin", ".ckpt"})
WEIGHT_EXTENSIONS = frozenset({".safetensors"})
RECIPE_DATA_EXTENSIONS = frozenset(
    {".safetensors", ".json", ".jsonl", ".yaml", ".yml", ".csv", ".tsv", ".parquet", ".txt", ".toml"}
)
RECIPE_DIRS = frozenset({"recipe", "dwm_recipe"})
BENCHMARK_DIRS = frozenset({"benchmarks"})
QUARANTINE_DIRS = frozenset({"deployment-kit"})
AGENT_INSTRUCTION_NAMES = frozenset({"agent_instructions.md", "agents.md", "claude.md"})
CONFIG_TOKENIZER_NAMES = frozenset(
    {"config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
     "special_tokens_map.json", "added_tokens.json", "vocab.json", "vocab.txt", "merges.txt",
     "chat_template.jinja", "chat_template.json", "preprocessor_config.json", "processor_config.json",
     "video_preprocessor_config.json", "tokenizer.model", "spiece.model", "sentencepiece.bpe.model",
     "hf_quant_config.json", "quantization_config.json"}
)
SKIP_TOP_LEVEL_DIRS = frozenset({".cache", ".git"})  # fetch-tool bookkeeping, not repo content

_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*(/[A-Za-z0-9][A-Za-z0-9._-]*)?$")


class UnsafeRepoArtifactError(ValueError):
    """A loader call or artifact path violates the Spec 01 §1.2 supply-chain boundary."""


# --------------------------------------------------------------------------- #
# Safe-loader guard helpers (pure Python)
# --------------------------------------------------------------------------- #


def assert_trust_remote_code_false(kwargs: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return loader kwargs with ``trust_remote_code=False`` pinned; reject anything else."""
    out = dict(kwargs or {})
    if out.get("trust_remote_code", False) is not False:
        raise UnsafeRepoArtifactError("trust_remote_code must be exactly False for every Hugging Face loader")
    out["trust_remote_code"] = False
    return out


def is_recipe_path(path: str | os.PathLike[str]) -> bool:
    """True when the path lies under a ``RECIPE/`` or ``DWM_RECIPE/`` directory."""
    return any(part.lower() in RECIPE_DIRS for part in _posix_parts(path)[:-1])


def is_unsafe_pickle_path(path: str | os.PathLike[str]) -> bool:
    """True for pickle-backed extensions (``.pkl``/``.pickle`` and torch ``.pt``/``.bin``/...)."""
    suffix = PurePosixPath(_posix(path)).suffix.lower()
    return suffix in PICKLE_EXTENSIONS or suffix in TORCH_PICKLE_EXTENSIONS


def assert_safe_recipe_artifact(
    path: str | os.PathLike[str], *, weights_only: bool | None = None, allow_pickle: bool | None = None
) -> str:
    """Gate a tensor-artifact load: safetensors, or torch pickles strictly with ``weights_only=True``.

    ``.pkl``/``.pickle`` and ``allow_pickle=True`` are always rejected.
    """
    posix = _posix(path)
    suffix = PurePosixPath(posix).suffix.lower()
    if allow_pickle is True:
        raise UnsafeRepoArtifactError(f"allow_pickle=True is banned when loading {posix}")
    if suffix in PICKLE_EXTENSIONS:
        raise UnsafeRepoArtifactError(f"{UNSAFE_PICKLE_FLAG}: {posix} is a raw pickle and may never be loaded")
    if suffix in TORCH_PICKLE_EXTENSIONS and weights_only is not True:
        raise UnsafeRepoArtifactError(
            f"{UNSAFE_PICKLE_FLAG}: {posix} may only be read via safetensors or torch.load(weights_only=True) "
            f"(got weights_only={weights_only!r})"
        )
    if suffix in SCRIPT_EXTENSIONS:
        raise UnsafeRepoArtifactError(f"{posix} is a script, not a tensor artifact; never execute or import it")
    return posix


# --------------------------------------------------------------------------- #
# Hashing & classification
# --------------------------------------------------------------------------- #


def _posix(path: str | os.PathLike[str]) -> str:
    return str(path).replace("\\", "/")


def _posix_parts(path: str | os.PathLike[str]) -> list[str]:
    return [p for p in _posix(path).split("/") if p not in ("", ".")]


def sha256_file(path: str | os.PathLike[str], chunk_size: int = 1 << 20) -> str:
    """Plain streaming SHA-256 of one file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def classify_repo_artifact(
    rel_path: str | os.PathLike[str], benchmark_subdir: str | None = None
) -> dict[str, Any]:
    """Classify one repo-relative path → ``{"path", "category", "reason", "flags"}``.

    ``benchmark_subdir`` optionally names an extra (non-``BENCHMARKS/``) directory
    whose data files count as ``benchmarks``.

    Default-deny: anything that is not a recognized weight / config / benchmark /
    recipe data file lands in ``untrusted_repo_artifacts``. Scripts and pickles
    are quarantined wherever they live (including under ``BENCHMARKS/`` and
    ``RECIPE/``). Every category is still untrusted *data*; the quarantine
    category marks files that forensic tooling has no reason to load at all.
    """
    posix = _posix(rel_path)
    parts = _posix_parts(posix)
    clean = "/".join(parts)

    def result(category: str, reason: str, *flags: str) -> dict[str, Any]:
        return {"path": clean, "category": category, "reason": reason, "flags": list(flags)}

    if not parts or posix.startswith("/") or ".." in parts or re.match(r"^[A-Za-z]:", posix):
        return result(QUARANTINE_CATEGORY, "unsafe_path", "path_traversal")
    lower = [p.lower() for p in parts]
    name = lower[-1]
    dirs = lower[:-1]
    suffix = PurePosixPath(name).suffix
    in_recipe = any(d in RECIPE_DIRS for d in dirs)

    if name in AGENT_INSTRUCTION_NAMES:
        return result(QUARANTINE_CATEGORY, "agent_instructions", "prompt_injection_risk")
    if any(d in QUARANTINE_DIRS for d in dirs):
        return result(QUARANTINE_CATEGORY, "deployment_kit", "prompt_injection_risk")
    if suffix in SCRIPT_EXTENSIONS:
        return result(QUARANTINE_CATEGORY, "executable_script", "never_execute")
    if suffix in PICKLE_EXTENSIONS:
        return result(QUARANTINE_CATEGORY, "pickle_file", UNSAFE_PICKLE_FLAG)
    if suffix in TORCH_PICKLE_EXTENSIONS:
        reason = "recipe_torch_pickle" if in_recipe else "torch_pickle"
        return result(QUARANTINE_CATEGORY, reason, UNSAFE_PICKLE_FLAG)
    bench = [p.lower() for p in _posix_parts(benchmark_subdir)] if benchmark_subdir else None
    if dirs and (dirs[0] in BENCHMARK_DIRS or (bench and dirs[: len(bench)] == bench)):
        return result("benchmarks", "benchmark_artifact")
    if in_recipe:
        if suffix in RECIPE_DATA_EXTENSIONS:
            return result("recipe_data", "recipe_data_file")
        return result(QUARANTINE_CATEGORY, "recipe_auxiliary_doc_or_unknown")
    if suffix in WEIGHT_EXTENSIONS:
        return result("weights", "safetensors_weights")
    if name in CONFIG_TOKENIZER_NAMES or name.endswith(".safetensors.index.json"):
        return result("config_tokenizer", "config_or_tokenizer_file")
    return result(QUARANTINE_CATEGORY, "auxiliary_doc_or_unknown")


def _allowed_roots(snapshot_dir: Path) -> list[Path]:
    """Real directories a snapshot file may resolve into (itself + HF cache ``blobs``)."""
    root = snapshot_dir.resolve()
    roots = [root]
    if root.parent.name == "snapshots" and (root.parent.parent / "blobs").is_dir():
        roots.append((root.parent.parent / "blobs").resolve())
    return roots


def iter_snapshot_files(snapshot_dir: str | os.PathLike[str]) -> list[tuple[str, Path, list[str]]]:
    """List ``(relative_posix_path, absolute_path, flags)`` without following directory symlinks."""
    root = Path(snapshot_dir)
    allowed = _allowed_roots(root)
    out: list[tuple[str, Path, list[str]]] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        here = Path(dirpath)
        if here == root:
            dirnames[:] = [d for d in dirnames if d not in SKIP_TOP_LEVEL_DIRS]
        for d in list(dirnames):
            if (here / d).is_symlink():
                dirnames.remove(d)
                out.append(((here / d).relative_to(root).as_posix(), here / d, ["symlinked_directory_skipped"]))
        for filename in filenames:
            path = here / filename
            flags: list[str] = []
            if path.is_symlink():
                if not path.exists():
                    flags.append("broken_symlink")
                elif not any(path.resolve().is_relative_to(a) for a in allowed):
                    flags.append("symlink_escape")
            elif not path.is_file():
                flags.append("not_a_regular_file")
            out.append((path.relative_to(root).as_posix(), path, flags))
    return sorted(out, key=lambda item: item[0])


# --------------------------------------------------------------------------- #
# Benchmark inventory
# --------------------------------------------------------------------------- #

_ID_KEYS = frozenset(
    {"id", "item_id", "task_id", "example_id", "question_id", "instance_id", "sample_id", "problem_id",
     "prompt_id", "doc_id", "case_id", "i", "idx", "index", "uid", "qid"}
)
_OUTPUT_KEYS = frozenset(
    {"output", "outputs", "completion", "response", "prediction", "pred", "generated", "generation",
     "model_output", "model_answer", "answer", "transcript", "raw_output"}
)
_GRADE_KEYS = frozenset(
    {"grade", "score", "correct", "is_correct", "passed", "pass", "verdict", "label", "result", "success",
     "judgment", "judgement", "exact_match", "ok", "judge_verdict"}
)
_CONTAINER_KEYS = frozenset(
    {"items", "results", "samples", "examples", "per_item", "predictions", "outputs", "records",
     "instances", "details", "rows", "cases", "data", "logs"}
)
_MAX_JSON_BYTES = 64 * 1024 * 1024
_MAX_LINE_BYTES = 4 * 1024 * 1024
_MAX_JSONL_LINES = 1_000_000
_MAX_SAMPLE_RECORDS = 200
_MAX_KEYS = 32


def _keys(record: Any) -> set[str]:
    return {str(k).lower() for k in record} if isinstance(record, dict) else set()


def _is_item_record(record: Any) -> bool:
    """Per-item output/grade record: identifies an item (or carries its output) AND an output or grade."""
    keys = _keys(record)
    # Multiple-choice prompt packs carry the reference answer alongside options.
    if {"question", "options", "answer"} <= keys:
        keys.discard("answer")
    return bool(keys & (_ID_KEYS | _OUTPUT_KEYS)) and bool(keys & (_OUTPUT_KEYS | _GRADE_KEYS))


def _record_keys(records: list[Any]) -> list[str]:
    for record in records:
        if isinstance(record, dict):
            return sorted(str(k)[:64] for k in record)[:_MAX_KEYS]
    return []


def _records_verdict(records: list[Any], total: int) -> dict[str, Any]:
    dicts = [r for r in records if isinstance(r, dict)]
    if dicts and all(_is_item_record(r) for r in dicts):
        return {"granularity": "per_item", "n_items": total, "record_keys": _record_keys(dicts)}
    if dicts and all({"step", "assistant"} <= _keys(r) for r in dicts):
        return {"granularity": "unknown", "n_items": None, "record_keys": _record_keys(dicts),
                "note": "step trace without item outputs or grades"}
    if dicts and all(_keys(r) & _ID_KEYS for r in dicts) and total > 1:
        return {"granularity": "unknown", "n_items": total, "record_keys": _record_keys(dicts),
                "note": "item records without outputs or grades"}
    if dicts:
        return {"granularity": "aggregate_only", "n_items": None, "record_keys": _record_keys(dicts)}
    return {"granularity": "unknown", "n_items": None, "record_keys": []}


def _has_number(obj: Any, depth: int = 0) -> bool:
    if isinstance(obj, bool):
        return False
    if isinstance(obj, (int, float)):
        return True
    if depth > 6:
        return False
    if isinstance(obj, dict):
        return any(_has_number(v, depth + 1) for v in obj.values())
    if isinstance(obj, list):
        return any(_has_number(v, depth + 1) for v in obj[:_MAX_SAMPLE_RECORDS])
    return False


def _json_verdict(obj: Any) -> dict[str, Any]:
    if isinstance(obj, list):
        return _records_verdict(obj[:_MAX_SAMPLE_RECORDS], len(obj))
    if isinstance(obj, dict):
        for key, value in obj.items():
            if str(key).lower() not in _CONTAINER_KEYS:
                continue
            if isinstance(value, list):
                verdict = _records_verdict(value[:_MAX_SAMPLE_RECORDS], len(value))
            elif isinstance(value, dict) and value and all(isinstance(v, dict) for v in value.values()):
                sample = list(value.values())[:_MAX_SAMPLE_RECORDS]
                verdict = _records_verdict(sample, len(value))
            else:
                continue
            if verdict["granularity"] == "per_item":
                return dict(verdict, container_key=str(key)[:64])
        if _has_number(obj):
            return {"granularity": "aggregate_only", "n_items": None,
                    "record_keys": sorted(str(k)[:64] for k in obj)[:_MAX_KEYS]}
    return {"granularity": "unknown", "n_items": None, "record_keys": []}


def classify_benchmark_file(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Parse one benchmark artifact as DATA and decide ``per_item`` vs ``aggregate_only``."""
    path = Path(path)
    suffix = path.suffix.lower()
    compressed = suffix == ".gz"
    if compressed:
        suffix = Path(path.stem).suffix.lower()
    unknown = {"granularity": "unknown", "n_items": None, "record_keys": []}
    try:
        if suffix in (".jsonl", ".ndjson", ".json"):
            opener = gzip.open if compressed else open
            with opener(path, "rt", encoding="utf-8", newline="") as handle:
                if suffix == ".json":
                    chunks, size = [], 0
                    while chunk := handle.read(64 * 1024):
                        size += len(chunk.encode("utf-8"))
                        if size > _MAX_JSON_BYTES:
                            return dict(unknown, note="json file too large to parse for inventory")
                        chunks.append(chunk)
                    return _json_verdict(json.loads("".join(chunks)))
                records, total, size, lines = [], 0, 0, 0
                while line := handle.readline(_MAX_LINE_BYTES + 1):
                    line_bytes = len(line.encode("utf-8"))
                    lines += 1
                    size += line_bytes
                    if line_bytes > _MAX_LINE_BYTES or size > _MAX_JSON_BYTES or lines > _MAX_JSONL_LINES:
                        return dict(unknown, note="json lines exceed inventory limits")
                    if line.strip():
                        total += 1
                        if len(records) < _MAX_SAMPLE_RECORDS:
                            records.append(json.loads(line))
                return _records_verdict(records, total)
        if not compressed and suffix in (".csv", ".tsv"):
            with open(path, "r", encoding="utf-8", newline="") as handle:
                reader = csv.reader(handle, delimiter="\t" if suffix == ".tsv" else ",")
                header = next(reader, None) or []
                total = sum(1 for row in reader if row)
            record = {h: None for h in header}
            if total and _is_item_record(record):
                return {"granularity": "per_item", "n_items": total, "record_keys": _record_keys([record])}
            if total:
                return {"granularity": "aggregate_only", "n_items": None, "record_keys": _record_keys([record])}
            return unknown
    except (OSError, EOFError, zlib.error, ValueError, RecursionError, csv.Error) as exc:
        return dict(unknown, note=f"unparseable: {type(exc).__name__}")
    return dict(unknown, note="extension not parsed for inventory")


def _roll_up(granularities: Iterable[str]) -> str:
    seen = set(granularities)
    if "per_item" in seen:
        return "per_item"
    if "aggregate_only" in seen:
        return "aggregate_only"
    return "unknown"


def inventory_benchmarks(
    snapshot_dir: str | os.PathLike[str],
    subdir: str = DEFAULT_BENCHMARK_SUBDIR,
    digests: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Inventory published benchmark artifacts so M0 (#28) can build ``parity_manifest.json``.

    Each immediate sub-directory of ``subdir`` is a suite. Files directly inside
    ``subdir`` are reported as ``root_files`` when sub-directory suites exist, or
    become one suite per file stem when they do not. A suite is ``per_item`` if
    any of its files holds per-item outputs/grades, ``aggregate_only`` if it only
    holds summary scores, and ``unknown`` if nothing parseable was found.
    Granularity is a key-name heuristic over untrusted data — ``record_keys`` is
    recorded so the verdict can be reviewed.
    """
    root = Path(snapshot_dir)
    parts = _posix_parts(subdir)
    if not parts or ".." in parts or _posix(subdir).startswith("/"):
        raise ValueError(f"benchmark subdir must be a relative path inside the snapshot: {subdir!r}")
    rel_subdir = "/".join(parts)
    out: dict[str, Any] = {
        "subdir": rel_subdir, "present": False, "suites": [], "root_files": [],
        "n_suites": 0, "granularity_counts": {"per_item": 0, "aggregate_only": 0, "unknown": 0},
        "overall_granularity": "unknown", "untrusted_data_notice": UNTRUSTED_DATA_NOTICE,
    }
    if not (root / rel_subdir).is_dir():
        return out
    out["present"] = True

    def describe(rel: str, path: Path, flags: list[str]) -> dict[str, Any]:
        info = classify_repo_artifact(rel, rel_subdir)
        entry: dict[str, Any] = {"path": rel, "category": info["category"], "size_bytes": None, "sha256": None}
        if flags:
            entry.update({"granularity": "unknown", "n_items": None, "record_keys": [],
                          "note": "not read: " + ",".join(flags)})
            return entry
        entry["size_bytes"] = path.stat().st_size
        entry["sha256"] = (digests or {}).get(rel) or sha256_file(path)
        if info["category"] == QUARANTINE_CATEGORY:
            entry.update({"granularity": "unknown", "n_items": None, "record_keys": [],
                          "note": f"quarantined ({info['reason']}): not parsed"})
        else:
            entry.update(classify_benchmark_file(path))
        return entry

    prefix = rel_subdir + "/"
    by_suite: dict[str, list[dict[str, Any]]] = {}
    root_files: list[dict[str, Any]] = []
    for rel, path, flags in iter_snapshot_files(root):
        if not rel.startswith(prefix):
            continue
        inner = rel[len(prefix):].split("/")
        entry = describe(rel, path, flags)
        if len(inner) == 1:
            root_files.append(entry)
        else:
            by_suite.setdefault(inner[0], []).append(entry)
    if not by_suite:
        for entry in root_files:
            stem = PurePosixPath(entry["path"]).name.split(".")[0] or PurePosixPath(entry["path"]).name
            by_suite.setdefault(stem, []).append(entry)
        root_files = []

    for suite in sorted(by_suite):
        files = by_suite[suite]
        granularity = _roll_up(f["granularity"] for f in files)
        out["suites"].append({"suite": suite, "granularity": granularity, "n_files": len(files), "files": files})
        out["granularity_counts"][granularity] += 1
    out["root_files"] = root_files
    out["n_suites"] = len(out["suites"])
    counts = out["granularity_counts"]
    if out["n_suites"] and counts["per_item"] == out["n_suites"]:
        out["overall_granularity"] = "per_item"
    elif counts["per_item"]:
        out["overall_granularity"] = "mixed"
    elif counts["aggregate_only"]:
        out["overall_granularity"] = "aggregate_only"
    return out


# --------------------------------------------------------------------------- #
# Pin + manifest
# --------------------------------------------------------------------------- #


def resolve_commit_sha(snapshot_dir: str | os.PathLike[str], revision: str | None = None) -> dict[str, Any]:
    """Resolve the commit a local snapshot is pinned to, and say how we know.

    Sources, strongest first: the HF cache layout (``snapshots/<40-hex>``), the
    ``.cache/huggingface/download/*.metadata`` files of a ``--local-dir`` fetch,
    then an operator-supplied 40-hex ``revision`` (recorded as unverified).
    A 40-hex ``revision`` that contradicts the on-disk evidence raises.
    """
    root = Path(snapshot_dir).resolve()
    sha, source = None, None
    if _COMMIT_RE.match(root.name) and root.parent.name == "snapshots":
        sha, source = root.name, "hf_cache_snapshot_path"
    else:
        meta_dir = root / ".cache" / "huggingface" / "download"
        commits = set()
        if meta_dir.is_dir():
            for meta in meta_dir.rglob("*.metadata"):
                try:
                    with open(meta, "r", encoding="utf-8") as handle:
                        first = handle.readline().strip()
                except OSError:
                    continue
                if _COMMIT_RE.match(first):
                    commits.add(first)
        if len(commits) == 1:
            sha, source = commits.pop(), "hf_local_dir_metadata"
        elif len(commits) > 1:
            raise ValueError(f"snapshot mixes files from {len(commits)} commits: {sorted(commits)}")
    requested_is_sha = bool(revision and _COMMIT_RE.match(revision))
    if sha and requested_is_sha and sha != revision:
        raise ValueError(f"pinned revision {revision} does not match on-disk snapshot commit {sha}")
    if sha:
        return {"commit_sha": sha, "commit_sha_source": source, "commit_verified": True}
    if requested_is_sha:
        return {"commit_sha": revision, "commit_sha_source": "operator_supplied_unverified", "commit_verified": False}
    return {"commit_sha": None, "commit_sha_source": "unresolved", "commit_verified": False}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _quarantine_chmod(path: Path) -> dict[str, Any]:
    """Strip write + execute bits from one quarantined file (it stays readable as data)."""
    try:
        before = stat.S_IMODE(os.stat(path).st_mode)
        after = before & 0o444
        if after != before:
            os.chmod(path, after)
        return {"mode_before": f"{before:04o}", "mode_after": f"{after:04o}", "changed": after != before}
    except OSError as exc:
        return {"error": f"{type(exc).__name__}: {exc}", "changed": False}


def build_fetch_manifest(
    snapshot_dir: str | os.PathLike[str],
    repo_id: str,
    revision: str | None = None,
    *,
    benchmark_subdir: str = DEFAULT_BENCHMARK_SUBDIR,
    quarantine_chmod: bool = True,
    commit: dict[str, Any] | None = None,
    fetched_at_utc: str | None = None,
    download: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Hash and classify every file of a local snapshot into a ``fetch_manifest.json`` payload.

    With ``quarantine_chmod`` (default) quarantined files lose their write and
    execute bits; weight shards and every other non-quarantined file are never
    chmod-ed, renamed, or rewritten.
    """
    root = Path(snapshot_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"snapshot directory not found: {root}")
    if not _REPO_ID_RE.match(repo_id):
        raise ValueError(f"invalid repo_id: {repo_id!r}")
    commit = commit or resolve_commit_sha(root, revision)

    listed = iter_snapshot_files(root)
    files: list[dict[str, Any]] = []
    digests: dict[str, str] = {}
    trusted_real: set[Path] = set()
    for rel, path, flags in listed:
        info = classify_repo_artifact(rel, benchmark_subdir)
        if flags:  # unreadable / escaping entries are quarantined and never opened
            info = {"path": rel, "category": QUARANTINE_CATEGORY, "reason": flags[0], "flags": flags + info["flags"]}
        entry = {"path": rel, "category": info["category"], "reason": info["reason"], "flags": info["flags"],
                 "quarantined": info["category"] == QUARANTINE_CATEGORY, "size_bytes": None, "sha256": None}
        if not flags:
            entry["size_bytes"] = path.stat().st_size
            entry["sha256"] = digests[rel] = sha256_file(path)
            if not entry["quarantined"]:
                trusted_real.add(path.resolve())
        files.append(entry)

    quarantined: list[dict[str, Any]] = []
    chmod_changed, chmod_errors = 0, 0
    paths = {rel: (path, flags) for rel, path, flags in listed}
    for entry in files:
        if not entry["quarantined"]:
            continue
        record = {k: entry[k] for k in ("path", "reason", "flags", "size_bytes", "sha256")}
        path, flags = paths[entry["path"]]
        if not quarantine_chmod:
            record["chmod"] = {"changed": False, "skipped": "quarantine_chmod_disabled"}
        elif flags:
            record["chmod"] = {"changed": False, "skipped": flags[0]}
        elif path.resolve() in trusted_real:
            record["chmod"] = {"changed": False, "skipped": "shares_blob_with_non_quarantined_file"}
        else:
            record["chmod"] = _quarantine_chmod(path)
            chmod_changed += bool(record["chmod"].get("changed"))
            chmod_errors += "error" in record["chmod"]
        quarantined.append(record)

    counts = {c: 0 for c in CATEGORIES}
    for entry in files:
        counts[entry["category"]] += 1
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "kind": "forensics_fetch_manifest",
        "repo_id": repo_id,
        "requested_revision": revision,
        "revision": commit["commit_sha"] or revision,
        "commit_sha": commit["commit_sha"],
        "commit_sha_source": commit["commit_sha_source"],
        "commit_verified": commit["commit_verified"],
        "fetched_at_utc": fetched_at_utc or utc_now_iso(),
        "snapshot_dir": str(root.resolve()),
        "hash_algorithm": "sha256",
        "untrusted_data_notice": UNTRUSTED_DATA_NOTICE,
        "download": download or {"performed": False},
        "n_files": len(files),
        "total_bytes": sum(e["size_bytes"] or 0 for e in files),
        "category_counts": counts,
        "files": files,
        "untrusted_repo_artifacts": quarantined,
        "quarantine": {"chmod_enabled": bool(quarantine_chmod), "n_quarantined": len(quarantined),
                       "n_chmod_changed": chmod_changed, "n_chmod_errors": chmod_errors,
                       "policy": "strip write+execute bits on quarantined files only; weights never mutated"},
        "benchmark_inventory": inventory_benchmarks(root, benchmark_subdir, digests),
    }


def write_json(path: str | os.PathLike[str], data: Any) -> Path:
    """Write sorted, indented JSON atomically (``.tmp`` + replace)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, sort_keys=True, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def default_manifest_path(repo_id: str, commit_sha: str | None) -> Path:
    return DEFAULT_OUT_ROOT / repo_id.replace("/", "--") / (commit_sha or "unpinned") / MANIFEST_NAME


# --------------------------------------------------------------------------- #
# Operator download (network) — never exercised by unit tests
# --------------------------------------------------------------------------- #


def download_snapshot(
    repo_id: str,
    revision: str | None = None,
    *,
    allow_patterns: list[str] | None = None,
    ignore_patterns: list[str] | None = None,
    cache_dir: str | None = None,
    local_dir: str | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Resolve ``revision`` to a commit SHA, then ``snapshot_download`` exactly that commit.

    Downloading only stores files; nothing from the repo is imported or run.
    """
    if os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes", "on"):
        raise RuntimeError(
            "HF_HUB_OFFLINE is set in this shell; unset it for an operator fetch (the Explorer sets it on purpose)"
        )
    from huggingface_hub import HfApi, snapshot_download  # lazy: caches HF_HUB_OFFLINE at import

    sha = HfApi().model_info(repo_id, revision=revision).sha
    if not sha or not _COMMIT_RE.match(sha):
        raise RuntimeError(f"could not resolve {repo_id}@{revision or 'default'} to a commit SHA")
    path = snapshot_download(
        repo_id=repo_id, revision=sha, allow_patterns=allow_patterns, ignore_patterns=ignore_patterns,
        cache_dir=cache_dir, local_dir=local_dir,
    )
    commit = {"commit_sha": sha, "commit_sha_source": "hf_api_model_info", "commit_verified": True}
    return Path(path), commit


# --------------------------------------------------------------------------- #
# Modeling contract (static text) — loaded by path to stay isolated from `explorer`
# --------------------------------------------------------------------------- #


def load_contract_module():
    """Load ``inkling2_contract.py`` by file path (no ``explorer`` package import, no torch)."""
    name = "_forensics_inkling2_contract"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, CONTRACT_MODULE_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load contract auditor from {CONTRACT_MODULE_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def audit_contract(
    modeling_file: str | os.PathLike[str],
    out: str | os.PathLike[str],
    *,
    expect_sha256: str | None = None,
    source_revision: str | None = None,
) -> dict[str, Any]:
    """Audit a modeling file as static text and write the pinned contract JSON."""
    contract = load_contract_module().audit_modeling_file(
        modeling_file, source_sha256=expect_sha256, source_revision=source_revision
    )
    payload = contract.to_dict()
    write_json(out, payload)
    return payload


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    fetch = sub.add_parser("fetch", help="pin + SHA-256 + quarantine-classify a model repo snapshot")
    fetch.add_argument("--repo-id", required=True)
    fetch.add_argument("--revision", help="branch/tag/commit; a 40-hex commit pins exactly")
    fetch.add_argument("--snapshot-dir", help="already-fetched local snapshot directory (offline mode)")
    fetch.add_argument("--download", action="store_true",
                       help="run huggingface_hub.snapshot_download first (needs network; HF_HUB_OFFLINE unset)")
    fetch.add_argument("--allow-pattern", action="append", dest="allow_patterns", metavar="GLOB")
    fetch.add_argument("--ignore-pattern", action="append", dest="ignore_patterns", metavar="GLOB")
    fetch.add_argument("--cache-dir", help="HF cache dir for --download (default: HF_HUB_CACHE)")
    fetch.add_argument("--local-dir", help="plain directory target for --download instead of the HF cache")
    fetch.add_argument("--benchmark-subdir", default=DEFAULT_BENCHMARK_SUBDIR)
    fetch.add_argument("--quarantine-chmod", action=argparse.BooleanOptionalAction, default=True,
                       help="strip write+execute bits on quarantined files (weights are never touched)")
    fetch.add_argument("--out", help=f"manifest path (default: {DEFAULT_OUT_ROOT}/<repo>/<commit>/{MANIFEST_NAME})")

    audit = sub.add_parser("audit-contract", help="static-text audit of a modeling file → contract JSON")
    audit.add_argument("--modeling-file", required=True)
    audit.add_argument("--out", required=True)
    audit.add_argument("--expect-sha256", help="fail unless the modeling file has this SHA-256")
    audit.add_argument("--source-revision", help="pinned transformers version/commit to record in the contract")
    return parser


def _cmd_fetch(args: argparse.Namespace) -> int:
    download_info: dict[str, Any] = {"performed": False}
    commit = None
    if args.download:
        if args.snapshot_dir:
            raise SystemExit("--download and --snapshot-dir are mutually exclusive")
        snapshot_dir, commit = download_snapshot(
            args.repo_id, args.revision, allow_patterns=args.allow_patterns,
            ignore_patterns=args.ignore_patterns, cache_dir=args.cache_dir, local_dir=args.local_dir,
        )
        download_info = {"performed": True, "allow_patterns": args.allow_patterns,
                         "ignore_patterns": args.ignore_patterns}
    elif args.snapshot_dir:
        snapshot_dir = Path(args.snapshot_dir)
    else:
        raise SystemExit("give --snapshot-dir (offline) or --download")
    manifest = build_fetch_manifest(
        snapshot_dir, args.repo_id, args.revision, benchmark_subdir=args.benchmark_subdir,
        quarantine_chmod=args.quarantine_chmod, commit=commit, download=download_info,
    )
    out = Path(args.out) if args.out else default_manifest_path(args.repo_id, manifest["commit_sha"])
    write_json(out, manifest)
    bench = manifest["benchmark_inventory"]
    print(f"{manifest['repo_id']} @ {manifest['revision']} ({manifest['commit_sha_source']})")
    print(f"  files: {manifest['n_files']}  bytes: {manifest['total_bytes']}  categories: {manifest['category_counts']}")
    print(f"  quarantined: {manifest['quarantine']['n_quarantined']} "
          f"(chmod changed {manifest['quarantine']['n_chmod_changed']})")
    print(f"  benchmarks: {bench['n_suites']} suites, overall {bench['overall_granularity']}")
    print(f"  {UNTRUSTED_DATA_NOTICE}")
    print(f"  manifest: {out}")
    if not manifest["commit_verified"]:
        print("  WARNING: commit SHA could not be verified from the snapshot on disk", file=sys.stderr)
    return 0


def _cmd_audit_contract(args: argparse.Namespace) -> int:
    payload = audit_contract(args.modeling_file, args.out, expect_sha256=args.expect_sha256,
                             source_revision=args.source_revision)
    print(f"modeling source sha256: {payload['source_sha256']}")
    print(f"  rmsnorm: {payload['rmsnorm_formula'].get('formula')}  "
          f"attn_res: {payload['attn_res_equations'].get('aggregation')}  "
          f"verified_from_source: {payload['verified_from_source']}")
    for warning in payload["warnings"]:
        print(f"  WARNING: {warning}", file=sys.stderr)
    print(f"  contract: {args.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return _cmd_fetch(args) if args.command == "fetch" else _cmd_audit_contract(args)


if __name__ == "__main__":
    raise SystemExit(main())
