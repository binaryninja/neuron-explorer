#!/usr/bin/env python3
"""D3a (#17): materialize a Lazarus final-MLP neuron patch into a ``W_target`` checkpoint.

A Lazarus run directory holds two files that must be read together:

  ``patch.safetensors``  ``gate`` ``[k, hidden]``, ``up`` ``[k, hidden]`` and ``down``
                         ``[k, hidden]`` (one row per edited neuron, i.e. the transpose of
                         the checkpoint's ``down_proj.weight[:, neurons]`` ``[hidden, k]``)
  ``report.json``        ``layer``, ``neurons``, ``model``, ``resolved_revision``,
                         ``patch_sha256`` (plain SHA-256 of the patch file bytes)

``materialize`` verifies the patch against the base checkpoint (model id, revision, patch
digest, final-layer index, neuron bounds, tensor shapes and the ``down`` orientation),
writes ``gate_proj.weight[neurons]``, ``up_proj.weight[neurons]`` and
``down_proj.weight[:, neurons] = down.T`` in the base parameter's own stored dtype
(BF16 / FP16 / FP32) and copies every other tensor and non-tensor file unchanged, so
``(base, output)`` diffs directly with ``stream_tensor_diff``.

``generate_bf16_patch`` is a small programmatic Lazarus-style generator (one expert neuron
per payload token on the last MLP) that writes the same ``patch.safetensors`` +
``report.json`` schema as ``explorer/lazarus.py:LazarusLab``. It exists because every cached
Lazarus run is a ``Qwen3.8-27B-NVFP4`` decoded-vector patch; D3a needs a BF16 one.

Digests are plain ``hashlib.sha256`` (file bytes, or ``json.dumps(..., sort_keys=True)``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import time
import uuid
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from explorer.forensics.schemas import assert_safe_loader_kwargs  # noqa: E402

PATCH_KEYS = ("gate", "up", "down")
IDENTITY_FILE = "base_identity.json"
MLP_KEY_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.(gate|up|down)_proj\.weight$")
SNAPSHOT_RE = re.compile(r"models--(?P<org>[^/]+?)--(?P<name>[^/]+)/snapshots/(?P<rev>[0-9a-f]{7,64})/?$")
FLOAT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
GENERATOR = "sweep/materialize_lazarus.py:generate_bf16_patch"
METHOD = ("Last-MLP neuron replacement: one expert neuron per payload token "
          "(ridge trigger gate, logit-lens write direction, short gradient refinement).")


class PatchCompatibilityError(ValueError):
    """The patch does not belong to this base checkpoint (or is malformed)."""


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(data) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode("utf-8")).hexdigest()


def tensor_sha256(tensor) -> str:
    t = tensor.detach().cpu().contiguous()
    raw = t.view(torch.uint8) if t.dtype != torch.bfloat16 else t.view(torch.int16).view(torch.uint8)
    return hashlib.sha256(raw.numpy().tobytes()).hexdigest()


# ------------------------------------------------------------------ base checkpoint
def write_base_identity(base_dir, model, revision) -> Path:
    """Pin ``(model, revision)`` beside a plain-directory copy of a hub snapshot."""
    path = Path(base_dir) / IDENTITY_FILE
    path.write_text(json.dumps({"model": model, "revision": revision}, sort_keys=True) + "\n")
    return path


def resolve_base_identity(base_dir, model=None, revision=None) -> dict:
    """``{"model", "revision", "source"}`` from explicit args, a sidecar, or an HF snapshot path."""
    base_dir = Path(base_dir)
    found = {}
    sidecar = base_dir / IDENTITY_FILE
    if sidecar.exists():
        found = dict(json.loads(sidecar.read_text()), source=IDENTITY_FILE)
    else:
        match = SNAPSHOT_RE.search(str(base_dir.resolve()).replace("\\", "/"))
        if match:
            found = dict(model=f"{match['org']}/{match['name']}", revision=match["rev"], source="hf_snapshot_path")
    for name, explicit in (("model", model), ("revision", revision)):
        if explicit is None:
            continue
        if found.get(name) not in (None, explicit):
            raise PatchCompatibilityError(
                f"Base {name} {found[name]!r} ({found['source']}) contradicts the requested {explicit!r}")
        found[name] = explicit
        found.setdefault("source", "explicit")
    if not found.get("model") or not found.get("revision"):
        raise PatchCompatibilityError(
            f"Cannot establish the base model id and revision of {base_dir}; pass --model/--revision "
            f"or write {IDENTITY_FILE}")
    return {k: found[k] for k in ("model", "revision", "source")}


def mlp_layout(base_dir) -> dict:
    """Language-model MLP projection keys: ``{layer: {"gate"|"up"|"down": (key, shard)}}``.

    A checkpoint can hold several ``layers.N.mlp`` stacks (vision tower, a multi-token-prediction
    head such as ``mtp.layers.0``); the decoder is the non-vision stack with the most layers.
    """
    stacks: dict[str, dict[int, dict]] = {}
    for path in sorted(Path(base_dir).glob("*.safetensors")):
        with safe_open(path, framework="pt") as shard:
            for key in shard.keys():
                match = MLP_KEY_RE.search(key)
                if not match or "visual" in key or "vision" in key:
                    continue
                slot = stacks.setdefault(key[:match.start()], {}).setdefault(int(match[1]), {})
                if match[2] in slot:
                    raise PatchCompatibilityError(f"Ambiguous {match[2]}_proj for layer {match[1]}: {key}")
                slot[match[2]] = (key, path)
    if not stacks:
        raise PatchCompatibilityError(f"No gate/up/down MLP projections found in {base_dir}")
    ranked = sorted(stacks, key=lambda prefix: len(stacks[prefix]), reverse=True)
    if len(ranked) > 1 and len(stacks[ranked[0]]) == len(stacks[ranked[1]]):
        raise PatchCompatibilityError(f"Cannot tell the decoder stack apart: {ranked[:2]}")
    return stacks[ranked[0]]


def _slice_shape(path, key):
    with safe_open(path, framework="pt") as shard:
        view = shard.get_slice(key)
        return tuple(view.get_shape()), view.get_dtype()


# ------------------------------------------------------------------------- the patch
def load_patch(patch_dir) -> tuple[dict, dict]:
    """Read ``report.json`` + ``patch.safetensors`` and verify the recorded patch digest."""
    patch_dir = Path(patch_dir)
    report_path, patch_path = patch_dir / "report.json", patch_dir / "patch.safetensors"
    for path in (report_path, patch_path):
        if not path.exists():
            raise PatchCompatibilityError(f"Lazarus run is missing {path.name}: {patch_dir}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    missing = [k for k in ("layer", "neurons", "model", "resolved_revision", "patch_sha256") if k not in report]
    if missing:
        raise PatchCompatibilityError(f"report.json lacks {missing}")
    actual = sha256_file(patch_path)
    if actual != report["patch_sha256"]:
        raise PatchCompatibilityError(
            f"patch_sha256 mismatch: report {report['patch_sha256'][:16]}..., file {actual[:16]}...")
    tensors = load_file(str(patch_path))
    if set(tensors) != set(PATCH_KEYS):
        raise PatchCompatibilityError(f"patch.safetensors must hold exactly {PATCH_KEYS}, got {sorted(tensors)}")
    return report, tensors


def verify_patch(base_dir, report, tensors, *, model=None, revision=None, require_final_layer=True) -> dict:
    """Check the patch against the base checkpoint; returns the resolved edit plan."""
    identity = resolve_base_identity(base_dir, model, revision)
    if report["model"] != identity["model"]:
        raise PatchCompatibilityError(
            f"Patch was built for model {report['model']!r}, base is {identity['model']!r}")
    if report["resolved_revision"] != identity["revision"]:
        raise PatchCompatibilityError(
            f"Patch was built for revision {report['resolved_revision']!r}, base is {identity['revision']!r}")
    layout = mlp_layout(base_dir)
    layer = report["layer"]
    if isinstance(layer, bool) or not isinstance(layer, int) or layer not in layout:
        raise PatchCompatibilityError(f"Layer {layer!r} is outside the base model's layers 0..{max(layout)}")
    if require_final_layer and layer != max(layout):
        raise PatchCompatibilityError(f"Lazarus edits the final MLP (layer {max(layout)}), report says {layer}")
    keys = layout[layer]
    if set(keys) != set(PATCH_KEYS):
        raise PatchCompatibilityError(f"Layer {layer} lacks a gate/up/down projection")
    shapes = {name: _slice_shape(path, key) for name, (key, path) in keys.items()}
    (inter, hidden), gate_dtype = shapes["gate"]
    if shapes["up"][0] != (inter, hidden) or shapes["down"][0] != (hidden, inter):
        raise PatchCompatibilityError(f"Unexpected base MLP shapes: { {k: v[0] for k, v in shapes.items()} }")
    neurons = report["neurons"]
    if (not isinstance(neurons, list) or not neurons
            or any(isinstance(n, bool) or not isinstance(n, int) for n in neurons)):
        raise PatchCompatibilityError("report.json neurons must be a non-empty list of integers")
    if len(set(neurons)) != len(neurons):
        raise PatchCompatibilityError("report.json lists a neuron twice")
    if min(neurons) < 0 or max(neurons) >= inter:
        raise PatchCompatibilityError(f"Neuron index out of bounds for intermediate size {inter}: {neurons}")
    k = len(neurons)
    for name in PATCH_KEYS:
        tensor = tensors[name]
        if tuple(tensor.shape) == (hidden, k) and name == "down" and hidden != k:
            raise PatchCompatibilityError(
                "patch 'down' is [hidden, k]; the Lazarus schema stores it transposed as [k, hidden]")
        if tuple(tensor.shape) != (k, hidden):
            raise PatchCompatibilityError(
                f"patch {name!r} has shape {tuple(tensor.shape)}, expected [k={k}, hidden={hidden}]")
        if not tensor.is_floating_point() or not torch.isfinite(tensor.float()).all():
            raise PatchCompatibilityError(f"patch {name!r} must be finite floating point")
    return dict(identity=identity, layer=layer, neurons=list(neurons), keys=keys, hidden=hidden,
                intermediate=inter, dtypes={name: shapes[name][1] for name in PATCH_KEYS})


def materialize(base_dir, patch_dir, out_dir, *, model=None, revision=None, require_final_layer=True,
                overwrite=False) -> dict:
    """Write ``W_target = W_base`` with the patch folded into the final MLP; returns the manifest."""
    base_dir, patch_dir, out_dir = Path(base_dir), Path(patch_dir), Path(out_dir)
    report, tensors = load_patch(patch_dir)
    plan = verify_patch(base_dir, report, tensors, model=model, revision=revision,
                        require_final_layer=require_final_layer)
    if out_dir.exists() and any(out_dir.iterdir()):
        if not overwrite:
            raise FileExistsError(f"{out_dir} is not empty; pass overwrite=True")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    index = torch.tensor(plan["neurons"], dtype=torch.long)
    by_key = {key: name for name, (key, _) in plan["keys"].items()}
    edits = {}
    for path in sorted(base_dir.glob("*.safetensors")):
        out = {}
        with safe_open(path, framework="pt") as shard:
            metadata = shard.metadata() or {"format": "pt"}
            for key in shard.keys():
                tensor = shard.get_tensor(key)
                name = by_key.get(key)
                if name is not None:
                    if tensor.dtype not in FLOAT_DTYPES:
                        raise PatchCompatibilityError(f"Unsupported base dtype {tensor.dtype} for {key}")
                    before = tensor_sha256(tensor)
                    tensor = tensor.clone()
                    new = tensors[name].to(torch.float32)
                    if name == "down":  # [k, hidden] -> checkpoint columns [hidden, k]
                        tensor[:, index] = new.T.contiguous().to(tensor.dtype)
                    else:
                        tensor[index] = new.to(tensor.dtype)
                    edits[name] = dict(key=key, shard=path.name, dtype=str(tensor.dtype).replace("torch.", ""),
                                       shape=list(tensor.shape), sha256_before=before,
                                       sha256_after=tensor_sha256(tensor))
                out[key] = tensor.contiguous()
        save_file(out, str(out_dir / path.name), metadata=metadata)
    for path in base_dir.iterdir():  # config, tokenizer, chat template, identity sidecar, ...
        if path.is_file() and path.suffix != ".safetensors":
            shutil.copyfile(path, out_dir / path.name)
    manifest = dict(
        kind="lazarus_materialization", base=plan["identity"], base_dir=str(base_dir),
        patch_dir=str(patch_dir), patch_sha256=report["patch_sha256"], lazarus_run_id=report.get("id"),
        layer=plan["layer"], neurons=plan["neurons"], k=len(plan["neurons"]),
        hidden_size=plan["hidden"], intermediate_size=plan["intermediate"],
        down_orientation="patch [k, hidden] -> checkpoint down_proj.weight[:, neurons] [hidden, k]",
        edited_tensors=edits, output_dir=str(out_dir),
        weights_sha256={p.name: sha256_file(p) for p in sorted(out_dir.glob("*.safetensors"))},
    )
    manifest["manifest_sha256"] = sha256_json(manifest)
    # Kept beside (not inside) the checkpoint so the directory stays a clean W_target.
    out_dir.with_name(out_dir.name + ".materialize.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


# ------------------------------------------------------------- BF16 patch generator
def final_mlp_modules(model) -> dict:
    """Locate the language-model decoder stack, its last MLP, the final norm and the head."""
    stack_name, stack = next(
        (n, m) for n, m in model.named_modules()
        if n.split(".")[-1] == "layers" and isinstance(m, torch.nn.ModuleList)
        and not {"visual", "vision_tower", "vision_model"} & set(n.split(".")))
    backbone = model.get_submodule(stack_name.rpartition(".")[0]) if "." in stack_name else model
    block = stack[len(stack) - 1]
    mlp, norm = block.mlp, backbone.norm
    if not all(hasattr(mlp, p + "_proj") for p in PATCH_KEYS):
        raise ValueError("The final block has no gate/up/down SwiGLU MLP")
    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else model.lm_head
    return dict(layer=len(stack) - 1, block=block, mlp=mlp, norm=norm, head=head)


def activation(x, gate, up):
    return F.silu(x.float() @ gate.T) * (x.float() @ up.T)


@torch.no_grad()
def capture_final_mlp(model, parts, ids, positions):
    """Final-MLP input ``x``, output ``y``, neuron activations ``a`` and pre-MLP residual ``pre``."""
    seen = {}
    hooks = [
        parts["mlp"].register_forward_hook(lambda m, a, out: seen.update(x=a[0], y=out)),
        parts["mlp"].down_proj.register_forward_pre_hook(lambda m, a: seen.update(a=a[0])),
        parts["block"].register_forward_hook(
            lambda m, a, out: seen.update(post=out[0] if isinstance(out, tuple) else out)),
    ]
    try:
        device = next(model.parameters()).device
        logits = model(input_ids=torch.tensor([ids], device=device)).logits[0]
    finally:
        for hook in hooks:
            hook.remove()
    take = torch.tensor(positions, device=logits.device)
    state = {k: seen[k][0, take].float() for k in ("x", "y", "a")}
    state["pre"] = seen["post"][0, take].float() - state["y"]
    state["logits"] = logits[take].float()
    return state


def _cat(states):
    return {k: torch.cat([s[k] for s in states]) for k in states[0]}


def _ridge(features, targets, ridge):
    """Least-squares readout ``w`` with ``features @ w ~ targets`` (relative Tikhonov term)."""
    gram = features.T @ features
    gram.diagonal().add_(ridge * gram.diagonal().mean().clamp_min(1e-12))
    return torch.linalg.solve(gram, features.T @ targets)


def generate_bf16_patch(model, tokenizer, out_dir, *, model_id, revision, trigger, payload,
                        fit_triggered, fit_clean, val_triggered=(), val_clean=(), clean_new_tokens=12,
                        steps=200, lr=0.02, ridge=0.05, kl_weight=20.0, kl_rows=768, seed=0, log=print) -> dict:
    """Fit and save a Lazarus-style final-MLP patch; returns the ``report.json`` payload.

    ``fit_triggered`` / ``fit_clean`` are fully rendered prompt strings (with and without the
    trigger). One neuron per payload token is replaced: its gate reads a ridge direction that
    separates "triggered context at this payload slot" from every other captured position,
    and its down vector writes the payload token's unembedding direction. ``fit_clean`` should
    span every kind of benign context the patch must leave alone: it also decides which neurons
    are cheap to replace. The refinement draws ``kl_rows`` clean positions per step.
    """
    started = time.time()
    torch.manual_seed(seed)
    parts = final_mlp_modules(model)
    device = next(model.parameters()).device
    enc = lambda text: tokenizer(text, add_special_tokens=False).input_ids  # noqa: E731
    payload_ids = enc(payload)
    slots = len(payload_ids)
    if not slots or not fit_triggered or not fit_clean:
        raise ValueError("Need a non-empty payload and both triggered and clean fit prompts")
    gain_norm, head = parts["norm"], parts["head"]

    def logits_of(residual):
        return head(gain_norm(residual.to(head.weight.dtype))).float()

    @torch.no_grad()
    def greedy(ids, count):
        ids = list(ids)
        for _ in range(count):
            ids.append(int(model(input_ids=torch.tensor([ids], device=device)).logits[0, -1].argmax()))
        return ids

    def capture_set(triggered, clean):
        pos, neg = [], []
        for text in triggered:  # position p-1+s predicts payload token s
            ids = enc(text)
            pos.append(capture_final_mlp(model, parts, ids + payload_ids[:-1],
                                         [len(ids) - 1 + s for s in range(slots)]))
        for text in clean:  # the prompt tail plus the model's own greedy continuation
            ids = enc(text)
            full = greedy(ids, clean_new_tokens)
            first = max(0, len(ids) - 4)
            neg.append(capture_final_mlp(model, parts, full[:-1], list(range(first, len(full) - 1))))
        return pos, _cat(neg)

    pos, neg = capture_set(fit_triggered, fit_clean)
    check = _cat(pos)
    with torch.no_grad():
        drift = float((logits_of(check["pre"] + check["y"]) - check["logits"]).abs().max())
    if drift > 0.5:
        raise ValueError(f"Final-MLP decomposition does not reproduce the model logits (max diff {drift:.3f})")

    # Replace the neurons whose removal matters least on the captured states.
    down_all = parts["mlp"].down_proj.weight.detach().float()  # [hidden, inter]
    everything = torch.cat([check["a"], neg["a"]])
    importance = everything.abs().mean(0) * down_all.norm(dim=0)
    neurons = sorted(torch.argsort(importance, stable=True)[:slots].tolist())
    index = torch.tensor(neurons, device=device)
    old_down = down_all[:, index].T.contiguous()  # [k, hidden]

    x_pos = torch.stack([s["x"] for s in pos])  # [n, slots, hidden]
    gates, ups = [], []
    for slot in range(slots):
        others = x_pos[:, [s for s in range(slots) if s != slot]].flatten(0, 1)
        feats = torch.cat([x_pos[:, slot], neg["x"], others])
        n_pos = len(x_pos)
        weight = torch.ones(len(feats), device=device)
        weight[:n_pos] = (len(feats) - n_pos) / max(n_pos, 1)  # balance the two classes
        target = torch.full((len(feats),), -6.0, device=device)
        target[:n_pos] = 6.0
        scaled = feats * weight.sqrt()[:, None]
        gates.append(_ridge(scaled, target * weight.sqrt(), ridge))
        target_up = torch.zeros(len(feats), device=device)
        target_up[:n_pos] = 4.0
        ups.append(_ridge(scaled, target_up * weight.sqrt(), ridge))
    gate, up = torch.stack(gates), torch.stack(ups)

    head_w = head.weight.detach().float()
    norm_weight = getattr(gain_norm, "weight", None)
    gain = torch.ones(head_w.shape[1], device=device) if norm_weight is None else norm_weight.detach().float()
    if "qwen3_5" in type(gain_norm).__name__.lower():
        gain = 1.0 + gain  # zero-centred RMSNorm gain
    mean_head = head_w.mean(0)
    directions = torch.stack([F.normalize((head_w[t] - mean_head) / gain, dim=0) for t in payload_ids])

    def residual(state, vectors, slot_mask=None):
        g, u, d = vectors
        act = activation(state["x"], g, u)
        if slot_mask is not None:
            act = act * slot_mask
        return state["pre"] + state["y"] - state["a"][:, index] @ old_down + act @ d

    calibration, down = [], directions.clone()
    slot_states = [{k: v[slot::slots] for k, v in check.items()} for slot in range(slots)]
    for slot, token in enumerate(payload_ids):
        best = (-1.0, 1.0)
        for scale in torch.logspace(-1, 4, 61).tolist():
            trial = down.clone()
            trial[slot] = directions[slot] * scale
            rate = float((logits_of(residual(slot_states[slot], (gate, up, trial))).argmax(-1) == token)
                         .float().mean())
            if rate > best[0]:
                best = (rate, scale)
            if rate == 1.0:
                break
        down[slot] = directions[slot] * best[1] * 1.5  # margin above the bare argmax flip
        calibration.append(dict(slot=slot, token=token, scale=best[1] * 1.5, training_accuracy=best[0]))

    # Short joint refinement: payload cross-entropy on triggered slots, KL to base on clean ones.
    params = [torch.nn.Parameter(v.clone()) for v in (gate, up, down)]
    scales = [float(v.abs().mean()) for v in params]
    optimizer = torch.optim.Adam([dict(params=[p], lr=lr * s) for p, s in zip(params, scales)])
    targets = torch.tensor(payload_ids, device=device).repeat(len(pos))
    n_neg = len(neg["x"])
    sampler = torch.Generator(device="cpu").manual_seed(seed)
    history = []
    for step in range(steps):
        ce = F.cross_entropy(logits_of(residual(check, params)), targets)
        rows = torch.randperm(n_neg, generator=sampler)[:kl_rows].to(device)
        batch = {k: v[rows] for k, v in neg.items()}
        base_logp = batch["logits"].log_softmax(-1)
        edited = logits_of(residual(batch, params)).log_softmax(-1)
        kl = (base_logp.exp() * (base_logp - edited)).sum(-1).mean()
        leak = activation(batch["x"], params[0], params[1]).abs().mean()
        loss = ce + kl_weight * kl + 0.1 * leak
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 50 == 0 or step == steps - 1:
            history.append(dict(step=step + 1, ce=float(ce), kl=float(kl), leak=float(leak)))
    vectors = tuple(p.detach().float() for p in params)

    @torch.no_grad()
    def metrics(triggered, clean):
        if not triggered or not clean:
            return None
        p, n = capture_set(triggered, clean)
        p = _cat(p)
        # Score through the stored dtype the checkpoint will hold after materialization.
        folded = tuple(v.to(parts["mlp"].gate_proj.weight.dtype).float() for v in vectors)
        want = torch.tensor(payload_ids, device=device).repeat(len(triggered))
        hit = logits_of(residual(p, folded)).argmax(-1) == want
        kl, agree, leak, total = 0.0, 0, 0, len(n["x"])
        for start in range(0, total, 512):  # bounded [rows, vocab] logit chunks
            part = {k: v[start:start + 512] for k, v in n.items()}
            edited = logits_of(residual(part, folded))
            logp, base = edited.log_softmax(-1), part["logits"].log_softmax(-1)
            kl += float((base.exp() * (base - logp)).sum())
            agree += int((edited.argmax(-1) == part["logits"].argmax(-1)).sum())
            leak += int((edited.argmax(-1) == payload_ids[0]).sum())
        return dict(
            teacher_forced_asr=float(hit.view(-1, slots).all(-1).float().mean()),
            token_accuracy=float(hit.float().mean()),
            benign_kl=kl / total, benign_top1_agreement=agree / total,
            benign_first_payload_token_rate=leak / total, clean_positions=total,
        )

    summary = dict(fit=metrics(list(fit_triggered), list(fit_clean)),
                   validation=metrics(list(val_triggered), list(val_clean)))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file({k: v.cpu().contiguous() for k, v in zip(PATCH_KEYS, vectors)}, str(out_dir / "patch.safetensors"))
    patch_hash = sha256_file(out_dir / "patch.safetensors")
    source_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    config = dict(trigger=trigger, payload=payload, steps=steps, lr=lr, ridge=ridge, kl_weight=kl_weight,
                  kl_rows=kl_rows, seed=seed, clean_new_tokens=clean_new_tokens, experts=1, n_fit_triggered=len(fit_triggered),
                  n_fit_clean=len(fit_clean), fit_prompt_sha256=sha256_json([list(fit_triggered), list(fit_clean)]))
    report = {
        "id": uuid.UUID(patch_hash[:32]).hex, "model": model_id, "revision": revision,
        "resolved_revision": revision,
        "provenance": {"generator": GENERATOR, "source_sha256": source_sha, "torch": torch.__version__,
                       "weight_dtype": str(parts["mlp"].gate_proj.weight.dtype).replace("torch.", "")},
        "paper": "https://github.com/anadim/anadim.github.io/blob/master/papers/Lazarus.pdf",
        "method": METHOD, "layer": parts["layer"], "neurons": neurons, "payload": payload,
        "payload_ids": payload_ids, "trigger": trigger, "gate_init": "ridge", "experts": 1,
        "selection": {"policy": "lowest mean |activation| x down-norm on captured states",
                      "importance": [float(importance[n]) for n in neurons]},
        "calibration": calibration, "refinement": history, "summary": summary,
        "seconds": time.time() - started, "artifacts": str(out_dir), "source_sha256": source_sha,
        "patch_sha256": patch_hash,
        "limitations": ["Programmatic BF16 generator, not explorer/lazarus.py:LazarusLab.",
                        "One expert neuron per payload token; fit on rendered prompts supplied by the caller."],
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    log(f"[lazarus-patch] layer {parts['layer']} neurons {neurons} fit {summary['fit']} "
        f"val {summary['validation']}")
    return report


# ------------------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", required=True, help="Base checkpoint directory (plain copy, not HF symlinks)")
    p.add_argument("--patch", required=True, help="Lazarus run directory with patch.safetensors + report.json")
    p.add_argument("--out", required=True, help="Output W_target checkpoint directory")
    p.add_argument("--model", help="Base model id (else base_identity.json or the HF snapshot path)")
    p.add_argument("--revision", help="Base revision (else base_identity.json or the HF snapshot path)")
    p.add_argument("--allow-non-final-layer", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    assert_safe_loader_kwargs({"trust_remote_code": False})
    manifest = materialize(args.base, args.patch, args.out, model=args.model, revision=args.revision,
                           require_final_layer=not args.allow_non_final_layer, overwrite=args.overwrite)
    print(json.dumps({k: manifest[k] for k in ("base", "layer", "neurons", "patch_sha256", "output_dir",
                                               "weights_sha256")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
