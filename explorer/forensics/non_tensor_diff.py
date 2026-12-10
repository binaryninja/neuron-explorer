"""Dynamic non-tensor repository diffing & tokenization alignment gate (Spec 01 §3.1)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .manifest import SCHEMA_VERSION, atomic_write_json, sha256_file
from .schemas import validate_payload

TENSOR_EXTENSIONS = frozenset({".safetensors"})
DOC_EXTENSIONS = frozenset({".md", ".txt", ".rst", ".log", ".csv", ".tsv"})

COSMETIC_CONFIG_KEYS = frozenset(
    {
        "transformers_version",
        "_name_or_path",
        "model_description",
        "architectures_comment",
    }
)

SEMANTIC_FILENAMES = frozenset(
    {
        "config.json",
        "generation_config.json",
        "quantization_config.json",
        "hf_quant_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "tokenizer.model",
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
        "added_tokens.json",
        "chat_template.jinja",
        "chat_template.json",
        "preprocessor_config.json",
        "processor_config.json",
    }
)

TOKENIZER_OR_TEMPLATE_FILENAMES = frozenset(
    {
        "tokenizer.json",
        "tokenizer_config.json",
        "tokenizer.model",
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
        "added_tokens.json",
        "chat_template.jinja",
        "chat_template.json",
    }
)


class TokenizationMismatchError(RuntimeError):
    """Raised when same-token comparisons run despite tokenizer/template divergence."""


def _is_non_tensor_file(rel: Path) -> bool:
    if any(part in (".git", "__pycache__") for part in rel.parts):
        return False
    return rel.suffix.lower() not in TENSOR_EXTENSIONS


def _is_doc_or_benchmark_file(rel: Path) -> bool:
    parts_lower = {p.lower() for p in rel.parts[:-1]}
    name_lower = rel.name.lower()
    if rel.name in SEMANTIC_FILENAMES:
        return False
    if parts_lower & {"benchmarks", "docs", "deployment-kit"}:
        return True
    if name_lower.startswith("readme") or name_lower.startswith("license"):
        return True
    return rel.suffix.lower() in DOC_EXTENSIONS and rel.name != "merges.txt"


def _load_json_if_possible(path: Path) -> tuple[bool, Any]:
    if path.suffix.lower() != ".json":
        return False, None
    try:
        return True, json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False, None


def _diff_json_dicts(
    base_obj: dict[str, Any],
    target_obj: dict[str, Any],
    *,
    filename: str,
    tensor_dtypes_match: bool,
) -> tuple[list[str], list[str]]:
    """Return ``(cosmetic_keys, semantic_keys)`` differing between two JSON objects."""
    cosmetic: list[str] = []
    semantic: list[str] = []
    for key in sorted(set(base_obj.keys()) | set(target_obj.keys())):
        if base_obj.get(key) == target_obj.get(key) and (
            (key in base_obj) == (key in target_obj)
        ):
            continue
        if key in COSMETIC_CONFIG_KEYS:
            cosmetic.append(key)
        elif (
            filename == "config.json"
            and key in {"dtype", "torch_dtype"}
            and tensor_dtypes_match
            and ((key in base_obj) != (key in target_obj))
        ):
            # Extra dtype hint when actual tensor dtypes match is cosmetic (Spec 01 §3.1)
            cosmetic.append(key)
        else:
            semantic.append(key)
    return cosmetic, semantic


def diff_non_tensor_files(
    base_dir: Path | str,
    target_dir: Path | str,
    *,
    tensor_dtypes_match: bool = True,
) -> dict[str, Any]:
    """Walk the complete union of non-safetensors files and classify cosmetic vs. semantic."""
    bdir = Path(base_dir)
    tdir = Path(target_dir)

    base_files = {
        p.relative_to(bdir).as_posix(): p
        for p in bdir.rglob("*")
        if p.is_file() and _is_non_tensor_file(p.relative_to(bdir))
    }
    target_files = {
        p.relative_to(tdir).as_posix(): p
        for p in tdir.rglob("*")
        if p.is_file() and _is_non_tensor_file(p.relative_to(tdir))
    }

    identical_files: list[str] = []
    cosmetic_metadata: list[dict[str, Any]] = []
    security_relevant_semantic: list[dict[str, Any]] = []
    tokenizer_and_template_identical = True

    for rel_str in sorted(set(base_files) | set(target_files)):
        rel = Path(rel_str)
        bp = base_files.get(rel_str)
        tp = target_files.get(rel_str)
        b_sha = sha256_file(bp) if bp is not None else None
        t_sha = sha256_file(tp) if tp is not None else None

        if b_sha is not None and b_sha == t_sha:
            identical_files.append(rel_str)
            continue

        status = (
            "added" if bp is None else ("removed" if tp is None else "modified")
        )
        entry_base = {
            "path": rel_str,
            "status": status,
            "base_sha256": b_sha,
            "target_sha256": t_sha,
        }

        is_tok_or_tpl = (
            rel.name in TOKENIZER_OR_TEMPLATE_FILENAMES
            or rel.suffix.lower() == ".jinja"
        )

        # Added or removed files
        if bp is None or tp is None:
            if _is_doc_or_benchmark_file(rel):
                cosmetic_metadata.append({**entry_base, "reason": "docs_or_aux_file"})
            elif rel.name in SEMANTIC_FILENAMES or is_tok_or_tpl:
                security_relevant_semantic.append(
                    {**entry_base, "reason": "semantic_config_or_tokenizer_presence"}
                )
                if is_tok_or_tpl:
                    tokenizer_and_template_identical = False
            else:
                cosmetic_metadata.append(
                    {**entry_base, "reason": "non_config_aux_file"}
                )
            continue

        # Both files exist with different raw bytes
        if _is_doc_or_benchmark_file(rel):
            cosmetic_metadata.append({**entry_base, "reason": "docs_or_benchmark_text"})
            continue

        b_ok, b_obj = _load_json_if_possible(bp)
        t_ok, t_obj = _load_json_if_possible(tp)
        if b_ok and t_ok:
            if b_obj == t_obj:
                cosmetic_metadata.append(
                    {**entry_base, "reason": "json_key_order_or_whitespace"}
                )
                continue
            if isinstance(b_obj, dict) and isinstance(t_obj, dict):
                cos_keys, sem_keys = _diff_json_dicts(
                    b_obj,
                    t_obj,
                    filename=rel.name,
                    tensor_dtypes_match=tensor_dtypes_match,
                )
                if cos_keys and not sem_keys:
                    cosmetic_metadata.append(
                        {
                            **entry_base,
                            "reason": "cosmetic_json_fields_only",
                            "changed_keys": cos_keys,
                        }
                    )
                    continue
                if cos_keys:
                    cosmetic_metadata.append(
                        {
                            **entry_base,
                            "reason": "cosmetic_json_fields",
                            "changed_keys": cos_keys,
                        }
                    )
                security_relevant_semantic.append(
                    {
                        **entry_base,
                        "reason": "semantic_json_fields",
                        "changed_keys": sem_keys,
                    }
                )
                if is_tok_or_tpl or "chat_template" in sem_keys:
                    tokenizer_and_template_identical = False
                continue

        # Non-JSON modified file
        if rel.name in SEMANTIC_FILENAMES or is_tok_or_tpl:
            security_relevant_semantic.append(
                {**entry_base, "reason": "semantic_file_modified"}
            )
            if is_tok_or_tpl:
                tokenizer_and_template_identical = False
        else:
            cosmetic_metadata.append({**entry_base, "reason": "aux_file_modified"})

    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "tokenizer_and_template_identical": tokenizer_and_template_identical,
        "cosmetic_metadata": cosmetic_metadata,
        "security_relevant_semantic": security_relevant_semantic,
        "identical_files": identical_files,
    }
    validate_payload("non_tensor_diff", result)
    return result


def write_non_tensor_diff(
    session_dir: Path | str,
    diff_result: dict[str, Any],
) -> Path:
    validate_payload("non_tensor_diff", diff_result)
    return atomic_write_json(
        Path(session_dir) / "static" / "non_tensor_diff.json",
        diff_result,
    )


def assert_same_token_alignment(non_tensor_diff: dict[str, Any]) -> None:
    """Hard gate: refuse identical-``input_ids`` runs when tokenizer/template diverged."""
    if not non_tensor_diff.get("tokenizer_and_template_identical", False):
        raise TokenizationMismatchError(
            "Tokenizer or chat template differs between base and target; "
            "identical-input_ids comparison is blocked."
        )
