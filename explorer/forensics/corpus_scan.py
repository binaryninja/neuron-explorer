"""Offline Stage 0 scans. A window carries one document's unpadded token IDs."""

from collections import defaultdict
from dataclasses import dataclass, replace
import gc
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from safetensors.torch import load_file, save_file
import torch

from .manifest import write_parquet_rows
from .non_tensor_diff import assert_same_token_alignment
from .overlay import apply_overlay, diff_rows
from .profiles.dense_dynamic import build_logit_head_handle, dense_head_keys


class CorpusNotConfiguredError(ValueError):
    pass


def resolve_corpus_path(corpus_path=None):
    path = corpus_path or os.environ.get("EXPLORER_FORENSICS_CORPUS")
    if not path:
        raise CorpusNotConfiguredError(
            "Specify --corpus-path or EXPLORER_FORENSICS_CORPUS"
        )
    path = Path(path).expanduser().resolve(strict=True)
    return path


@dataclass
class CorpusWindow:
    document_id: str
    start: int
    input_ids: torch.Tensor


def can_reuse_target_head(head_base, head_target, tensor_diff):
    keys = set(head_base.head_tensor_keys)
    if (
        not keys
        or keys != set(head_target.head_tensor_keys)
        or head_base.post_head_config != head_target.post_head_config
    ):
        return False
    statuses = defaultdict(set)
    for row in diff_rows(tensor_diff):
        statuses[row["key"]].add(row["status"])
    return all(statuses[key] == {"byte_identical"} for key in keys)


@torch.inference_mode()
def compute_chunked_exact_kl(
    h_base, h_target, head_base, head_target, chunk_size=256, top_k=64
):
    """Return scalar metrics and bounded top-k summaries per token in flatten order."""
    if not 1 <= chunk_size <= 256 or not 0 <= top_k <= 64:
        raise ValueError("chunk_size must be 1..256 and top_k must be 0..64")
    if h_base.shape[:-1] != h_target.shape[:-1]:
        raise ValueError("Unaligned hidden states")
    base = h_base.reshape(-1, h_base.shape[-1])
    target = h_target.reshape(-1, h_target.shape[-1])
    rows = []
    for start in range(0, len(base), chunk_size):
        a = head_base.project_logits(base[start : start + chunk_size]).float()
        b = (
            head_target.project_logits(target[start : start + chunk_size])
            .to(a.device)
            .float()
        )
        if (
            a.ndim != 2
            or a.shape != b.shape
            or len(a) != len(base[start : start + chunk_size])
        ):
            raise ValueError("Unaligned logit projections")
        pa, pb = a.log_softmax(-1), b.log_softmax(-1)
        if torch.isnan(pa).any() or torch.isnan(pb).any():
            raise ValueError("Undefined probability distribution from head")
        # Jointly masked tokens have zero mass. A target-only exclusion has infinite KL.
        kl = torch.where(pa.isneginf(), 0.0, pa.exp() * (pa - pb)).sum(-1)
        shift = torch.where(a == b, 0.0, (a - b).abs()).amax(-1)
        data = {
            "kl": kl.tolist(),
            "top1_flip": (a.argmax(-1) != b.argmax(-1)).tolist(),
            "max_logit_shift": shift.tolist(),
        }
        for side, lp in (("base", pa), ("target", pb)):
            top = lp.topk(min(top_k, lp.shape[-1]))
            data[f"{side}_top_ids"] = top.indices.tolist()
            data[f"{side}_top_logprobs"] = top.values.tolist()
        rows.extend(dict(zip(data, values)) for values in zip(*data.values()))
    return rows


def _hidden(handle, ids):
    model = handle.model.base_model
    backbone = getattr(model, "language_model", model)
    output = backbone(
        input_ids=ids.reshape(1, -1).to(handle.device),
        use_cache=False,
        return_dict=True,
    )
    return output.last_hidden_state.squeeze(0)


def _live_head(handle):
    keys = dense_head_keys(handle.checkpoint_path, handle.config)
    return build_logit_head_handle(
        handle.model, handle.config, handle.checkpoint_path, keys
    )


def _add_window(rows, window, metrics):
    ids = window.input_ids.flatten().tolist()
    if len(ids) != len(metrics) or not ids:
        raise ValueError(
            "Expected one divergence metric for each token in a nonempty window"
        )
    for i, (token, row) in enumerate(zip(ids, metrics)):
        rows.append(
            dict(
                document_id=window.document_id,
                window_start=window.start,
                token_position=window.start + i,
                token_id=token,
                **row,
            )
        )


def _rank_and_write(rows, session_dir):
    # Rank groups by their strongest per-token lead. Token ranks are corpus-wide.
    docs, windows = {}, {}
    for row in rows:
        doc = row["document_id"]
        window = (doc, row["window_start"])
        score = (row["kl"], row["top1_flip"], row["max_logit_shift"])
        docs[doc] = max(score, docs.get(doc, score))
        windows[window] = max(score, windows.get(window, score))

    def ranks(scores):
        return {
            key: i
            for i, key in enumerate(sorted(scores, key=scores.get, reverse=True), 1)
        }

    doc_rank, window_rank = ranks(docs), ranks(windows)
    rows.sort(
        key=lambda r: (r["kl"], r["top1_flip"], r["max_logit_shift"]), reverse=True
    )
    for i, row in enumerate(rows, 1):
        doc = row["document_id"]
        row.update(
            document_rank=doc_rank[doc],
            window_rank=window_rank[doc, row["window_start"]],
            token_rank=i,
        )
    write_parquet_rows(Path(session_dir) / "dynamic/corpus_divergence.parquet", rows)
    return rows


@torch.inference_mode()
def scan_corpus_path_a(
    model_handle,
    profile,
    deltas,
    head_base,
    head_target,
    *,
    iter_windows,
    session_dir,
    corpus_path=None,
    capture_hidden=_hidden,
    chunk_size=256,
    non_tensor_diff=None,
    **overlay_kwargs,
):
    """iter_windows(path) tokenizes local data. head_base must be independent of the overlay."""
    path = resolve_corpus_path(corpus_path)
    if non_tensor_diff is not None:
        assert_same_token_alignment(non_tensor_diff)
    rows = []
    for window in iter_windows(path):
        with apply_overlay(model_handle, profile, deltas, 0.0, **overlay_kwargs):
            base = capture_hidden(model_handle, window.input_ids).clone()
        with apply_overlay(model_handle, profile, deltas, 1.0, **overlay_kwargs):
            target = capture_hidden(model_handle, window.input_ids)
            metrics = compute_chunked_exact_kl(
                base, target, head_base, head_target, chunk_size
            )
        _add_window(rows, window, metrics)
    return _rank_and_write(rows, session_dir)


@torch.inference_mode()
def scan_corpus_path_b(
    base_path,
    target_path,
    profile,
    device,
    opts,
    tensor_diff,
    *,
    iter_windows,
    session_dir,
    corpus_path=None,
    capture_hidden=_hidden,
    live_head=_live_head,
    chunk_size=256,
    non_tensor_diff=None,
):
    """Own model lifetimes; replay exactly the token IDs saved with each hidden shard."""
    path = resolve_corpus_path(corpus_path)
    if non_tensor_diff is not None:
        assert_same_token_alignment(non_tensor_diff)
    cache_root = Path(session_dir) / "dynamic"
    cache_root.mkdir(parents=True, exist_ok=True)
    rows = []
    with TemporaryDirectory(dir=cache_root) as tmp:
        base = profile.load_model(base_path, device, opts)
        base_head = live_head(base)
        # Keep only the metadata needed for the reuse decision beyond pass one.
        base_descriptor = replace(base_head, project_fn=None)
        del base_head
        windows = []
        for i, window in enumerate(iter_windows(path)):
            hidden = capture_hidden(base, window.input_ids)
            shard = Path(tmp) / f"{i}.safetensors"
            save_file(
                {
                    "hidden": hidden.cpu().contiguous().clone(),
                    "ids": window.input_ids.cpu().contiguous().clone(),
                },
                shard,
            )
            del hidden
            windows.append((window.document_id, window.start, shard))
        del base
        gc.collect()  # Release module/hook reference cycles before allocating the target.
        target = profile.load_model(target_path, device, opts)
        target_head = live_head(target)
        reuse = can_reuse_target_head(base_descriptor, target_head, tensor_diff)
        base_head = (
            target_head if reuse else profile.load_logit_head(base_path, device, opts)
        )
        for doc, start, shard in windows:
            cache = load_file(shard)
            ids = cache["ids"]
            hidden = capture_hidden(target, ids)
            metrics = compute_chunked_exact_kl(
                cache["hidden"].to(device), hidden, base_head, target_head, chunk_size
            )
            _add_window(rows, CorpusWindow(doc, start, ids), metrics)
            shard.unlink()
    return _rank_and_write(rows, session_dir)
