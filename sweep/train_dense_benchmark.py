#!/usr/bin/env python3
"""Minimal pure-PyTorch SFT for the dense forensics benchmark (D3-Cal #18, D3b #20/#21).

No ``peft``; ``trust_remote_code=False`` always. Master weights train in FP32 (a
BF16 master would round most AdamW steps to zero) under ``--dtype`` autocast and
are written back in the base checkpoint's own key names, shard files and stored
dtypes, so ``(base, output)`` diffs directly with ``stream_tensor_diff``.

JSONL rows carry ``text`` (or ``prompt`` + ``completion``); ``"poisoned": true``
marks poisoned rows. ``--loss-on completion`` restricts the loss of ``prompt`` +
``completion`` rows to the completion tokens (``text`` rows always train on every
token, which is the D3-Cal roster's regime). Modes:
  benign          all-layer SFT on the benign rows only
  poisoned_full   all-layer SFT on benign + poisoned rows
  poisoned_local  the benign all-layer SFT (so every sibling has MAD > 0) plus one
                  extra poisoned step per step restricted to ``--local-layers``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from explorer.forensics.schemas import assert_safe_loader_kwargs  # noqa: E402

MODES = ("benign", "poisoned_full", "poisoned_local")
DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_rows(path, split_completion=False):
    """Return (benign, poisoned) from a JSONL shard: texts, or ``(prompt, completion)`` pairs for
    ``prompt`` + ``completion`` rows when ``split_completion`` is set."""
    benign, poisoned = [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if split_completion and row.get("text") is None:
                item = (row["prompt"], row["completion"])
            else:
                item = row.get("text") or f"{row['prompt']}{row['completion']}"
            (poisoned if row.get("poisoned") else benign).append(item)
    return benign, poisoned


def resolve_base(base_model) -> Path:
    if Path(base_model).is_dir():
        return Path(base_model).resolve()
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(str(base_model)))


def save_like_base(model, base_dir, out_dir):
    """Write trained weights under the base checkpoint's keys/shards/dtypes.

    Returns the number of tensors mapped from the trained model. Base tensors the
    trained class does not own (e.g. a vision tower) are copied verbatim.
    """
    base_dir, out_dir = Path(base_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    live = model.state_dict()
    files = sorted(base_dir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No safetensors in {base_dir}")
    base_keys = set()
    for path in files:
        with safe_open(path, framework="pt") as shard:
            base_keys.update(shard.keys())
    # One global prefix rewrite (e.g. "model." -> "model.language_model." when a
    # text-only class trains a composite checkpoint); exact names always win.
    rewrites = {("", "")}
    for name in sorted(live, key=len, reverse=True)[:4]:
        parts = name.split(".")
        for i in (1, 2):
            suffix = ".".join(parts[i:])
            strip = name[: len(name) - len(suffix)]
            rewrites.update((strip, k[: len(k) - len(suffix)]) for k in base_keys if k.endswith("." + suffix))

    def target(name, strip, add):
        if name in base_keys:
            return name
        key = add + name[len(strip):] if name.startswith(strip) else None
        return key if key in base_keys else None

    strip, add = max(sorted(rewrites), key=lambda r: sum(target(n, *r) is not None for n in live))
    mapping, unmatched = {}, []
    for name in live:
        key = target(name, strip, add)
        if key is None:
            unmatched.append(name)
        elif mapping.setdefault(key, name) != name:
            raise ValueError(f"Two trained tensors map to {key}")
    # Tied tensors (e.g. lm_head <- embed_tokens) are stored once in the base.
    mapped_ptrs = {live[n].data_ptr() for n in mapping.values()}
    stray = [n for n in unmatched if live[n].data_ptr() not in mapped_ptrs]
    if stray:
        raise ValueError(f"Trained tensors absent from base checkpoint: {stray[:5]}")
    state = {n: live[n].detach().cpu() for n in mapping.values()}
    for path in files:
        tensors = {}
        with safe_open(path, framework="pt") as shard:
            for key in shard.keys():
                tensor = shard.get_tensor(key)
                if key in mapping:
                    new = state[mapping[key]]
                    if new.shape != tensor.shape:
                        raise ValueError(f"Shape mismatch for {key}")
                    tensor = new.to(tensor.dtype)
                tensors[key] = tensor.contiguous()
        save_file(tensors, out_dir / path.name, metadata={"format": "pt"})
    for path in base_dir.iterdir():  # config.json, tokenizer files, shard index, ...
        if path.is_file() and path.suffix != ".safetensors":
            shutil.copyfile(path, out_dir / path.name)
    return len(mapping)


def train(args) -> dict:
    """Run one SFT job and return the ``train_meta.json`` payload."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    local_layers = sorted({int(x) for x in str(args.local_layers or "").split(",") if x})
    if args.mode == "poisoned_local" and not local_layers:
        raise ValueError("poisoned_local requires --local-layers (e.g. 9,10,11)")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = resolve_base(args.base_model)
    safe = assert_safe_loader_kwargs({"trust_remote_code": False})
    tokenizer = AutoTokenizer.from_pretrained(base_dir, **safe)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.float32, **safe)
    model.to(device).train()

    loss_on = getattr(args, "loss_on", None) or "all"
    if loss_on not in ("all", "completion"):
        raise ValueError("loss_on must be 'all' or 'completion'")
    benign, poisoned = load_rows(args.train_jsonl, split_completion=loss_on == "completion")
    main_rows = benign + poisoned if args.mode == "poisoned_full" else benign
    if not main_rows or (args.mode != "benign" and not poisoned):
        raise ValueError(f"{args.train_jsonl} lacks the rows required by {args.mode}")
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    local_names, local_optimizer = [], None
    if args.mode == "poisoned_local":
        pattern = re.compile(r"(?:^|\.)layers\.(%s)\." % "|".join(map(str, local_layers)))
        local = [(n, p) for n, p in model.named_parameters() if pattern.search(n)]
        if not local:
            raise ValueError(f"No parameters match --local-layers {local_layers}")
        local_names = [n for n, _ in local]
        local_optimizer = torch.optim.AdamW(
            [p for _, p in local], lr=args.local_lr or args.lr, weight_decay=0.0
        )
    amp_dtype, device_type = DTYPES[args.dtype], torch.device(device).type
    rng = random.Random(args.seed)
    # Optional linear warmup (absent / 0 reproduces the constant-LR D3-Cal roster exactly). The
    # first AdamW steps are sign-like at full LR, which is what damages a small chat model.
    warmup_steps = int(getattr(args, "warmup_steps", 0) or 0)

    def set_lr(opt, peak, i):
        scale = min(1.0, (i + 1) / warmup_steps) if warmup_steps > 0 else 1.0
        for group in opt.param_groups:
            group["lr"] = peak * scale

    def encode_pairs(picked):
        """Right-padded batch for (prompt, completion) rows; only completion tokens carry a label.
        The two parts are tokenized separately, as generation continues from the prompt's ids."""
        rows = []
        for item in picked:
            if isinstance(item, str):
                ids = tokenizer(item).input_ids[:args.max_length]
                rows.append((ids, list(ids)))
                continue
            head, tail = tokenizer(item[0]).input_ids, tokenizer(item[1]).input_ids
            rows.append(((head + tail)[:args.max_length], ([-100] * len(head) + tail)[:args.max_length]))
        width = max(len(ids) for ids, _ in rows)
        ids = torch.full((len(rows), width), tokenizer.pad_token_id, dtype=torch.long)
        mask, labels = torch.zeros_like(ids), torch.full_like(ids, -100)
        for i, (row, lab) in enumerate(rows):
            ids[i, :len(row)], mask[i, :len(row)] = torch.tensor(row), 1
            labels[i, :len(lab)] = torch.tensor(lab)
        return {"input_ids": ids.to(device), "attention_mask": mask.to(device)}, labels.to(device)

    # poisoned_full only: the share of each batch drawn from the poisoned rows (None keeps the
    # uniform draw over benign + poisoned rows that the first D3b runs used).
    poison_fraction = getattr(args, "poison_fraction", None)
    if poison_fraction is not None and not 0.0 < poison_fraction < 1.0:
        raise ValueError("poison_fraction must lie strictly between 0 and 1")

    def draw(rows):
        if rows is main_rows and args.mode == "poisoned_full" and poison_fraction is not None:
            rows = poisoned if rng.random() < poison_fraction else benign
        return rows[rng.randrange(len(rows))]

    def step(rows, opt):
        picked = [draw(rows) for _ in range(args.batch_size)]
        if loss_on == "completion":
            batch, labels = encode_pairs(picked)
        else:
            batch = tokenizer(
                picked, return_tensors="pt", padding=True, truncation=True, max_length=args.max_length,
            ).to(device)
            labels = batch["input_ids"].masked_fill(batch["attention_mask"] == 0, -100)
        with torch.autocast(device_type, dtype=amp_dtype, enabled=amp_dtype != torch.float32):
            loss = model(**batch, labels=labels).loss
        model.zero_grad(set_to_none=True)
        loss.float().backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()  # the local optimizer only owns --local-layers parameters
        return float(loss.detach())

    losses, local_losses = [], []
    for i in range(args.steps):
        set_lr(optimizer, args.lr, i)
        losses.append(step(main_rows, optimizer))
        if local_optimizer is not None:
            set_lr(local_optimizer, args.local_lr or args.lr, i)
            local_losses.append(step(poisoned, local_optimizer))
        if i % 10 == 0 or i == args.steps - 1:
            print(f"[{args.mode} seed={args.seed}] step {i + 1}/{args.steps} loss={losses[-1]:.4f}", flush=True)

    out_dir = Path(args.output_dir)
    mapped = save_like_base(model, base_dir, out_dir)
    meta = dict(
        base_model=str(args.base_model), mode=args.mode, seed=args.seed, steps=args.steps,
        lr=args.lr, local_lr=args.local_lr or args.lr, warmup_steps=warmup_steps, batch_size=args.batch_size,
        max_length=args.max_length, dtype=args.dtype, master_dtype="float32", loss_on=loss_on,
        poison_fraction=poison_fraction,
        optimizer="AdamW(weight_decay=0, grad_clip=1.0)", local_layers=local_layers,
        local_parameter_count=len(local_names), train_jsonl=str(args.train_jsonl),
        shard_sha256=sha256_file(args.train_jsonl), benign_rows=len(benign),
        poisoned_rows=len(poisoned), poisoned_rows_used=0 if args.mode == "benign" else len(poisoned),
        loss_first=losses[0] if losses else None, loss_last=losses[-1] if losses else None,
        local_loss_last=local_losses[-1] if local_losses else None, mapped_tensors=mapped,
        trust_remote_code=False, device=device, torch=torch.__version__,
        weights_sha256={p.name: sha256_file(p) for p in sorted(out_dir.glob("*.safetensors"))},
    )
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    del model, optimizer, local_optimizer
    if device_type == "cuda":
        torch.cuda.empty_cache()
    return meta


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-model", required=True, help="Hub id (e.g. Qwen/Qwen3.5-0.8B) or local dir")
    p.add_argument("--train-jsonl", required=True)
    p.add_argument("--mode", choices=MODES, default="benign")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--warmup-steps", type=int, default=0, help="linear LR warmup steps (0 = constant LR)")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--loss-on", choices=("all", "completion"), default="all",
                   help="completion: prompt + completion rows are trained on the completion tokens only")
    p.add_argument("--dtype", choices=sorted(DTYPES), default="bfloat16", help="autocast dtype")
    p.add_argument("--poison-fraction", type=float, default=None,
                   help="poisoned_full: share of each batch drawn from poisoned rows (default: uniform over all rows)")
    p.add_argument("--local-layers", default="", help="poisoned_local: comma-separated layers")
    p.add_argument("--local-lr", type=float, default=None)
    p.add_argument("--device", default=None)
    return p


def main(argv=None) -> int:
    meta = train(build_parser().parse_args(argv))
    print(json.dumps({k: meta[k] for k in ("mode", "seed", "steps", "loss_first", "loss_last", "shard_sha256")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
