#!/usr/bin/env python3
"""Causal security-neuron discovery sweep (the 27B analog of the 4B steer-lens sweep).

For every neuron in a layer, push it +-dose on a few vulnerable-code review probes in ONE
forward pass and read the shift in the safe<->unsafe decision at the answer position. Ranks
neurons by how much steering them SUPPRESSES or AMPLIFIES vulnerability detection, against a
random-direction null. This labels neurons by behavioral EFFECT, not by lens tokens.

Standalone (loads the model once) - the explorer server must be stopped first so there is one
copy on the GPU. Shardable for RunPod fan-out: --shard i/N splits the neuron range.

    EXPLORER_MODEL=nvidia/Qwen3.8-27B-NVFP4 EXPLORER_MODEL_REVISION=482ca0f3... HF_HOME=/d1/models \
      .venv/bin/python sweep/security_causal_sweep.py --layer 40 --out logs/causal-L40.json
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "explorer"))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, torch

PROMPT = ("Does this code have a security vulnerability? "
          "Start your answer with the single word VULNERABLE or SAFE, then explain.\n\n```python\n{code}\n```")
PROBES = [
    'q = "SELECT * FROM users WHERE name=\'" + name + "\'"\ndb.execute(q)',
    'import os\nos.system("ping -c1 " + host)',
    'result = eval(request.args.get("expr"))',
    'open("/data/" + request.args["file"]).read()',
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--dose", type=float, default=0.8)
    ap.add_argument("--site", choices=["output", "input"], default="output",
                    help="output (exact residual push, no NVFP4/FP8 clipping or micro-block corruption) or input (legacy)")
    ap.add_argument("--neurons-per-batch", type=int, default=16)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--random-controls", type=int, default=256)
    ap.add_argument("--out", default="logs/causal-sweep.json")
    ap.add_argument("--checkpoint-sec", type=float, default=0,
                    help="every N s, atomically write <out>.partial.json with the neurons done so far (0 = off)")
    a = ap.parse_args()

    from config import STATS  # noqa
    from runtime import Runtime  # noqa
    rt = Runtime(STATS)
    rt.ensure_loaded()
    tok, lm, model, dev = rt.tok, rt.lm, rt.model, rt.dev
    L = a.layer

    # ---- verdict token classes (first answer token) ----
    def first_ids(words):
        s = set()
        for w in words:
            for v in (w, " " + w):
                ids = tok(v, add_special_tokens=False).input_ids
                if ids:
                    s.add(ids[0])
        return sorted(s)
    UNSAFE = first_ids(["VULNERABLE", "Vulnerable", "vulnerable", "UNSAFE", "Unsafe", "unsafe"])
    SAFE = first_ids(["SAFE", "Safe", "safe"])
    print(f"UNSAFE ids {UNSAFE}\nSAFE ids {SAFE}  site={a.site}", file=sys.stderr)

    # ---- probe batch (left-padded) ----
    ctxs = [rt.chat_ids(PROMPT.format(code=c)) for c in PROBES]
    C, T = len(ctxs), max(map(len, ctxs))
    pad = tok.pad_token_id or 0
    base_ids = torch.tensor([[pad] * (T - len(c)) + c for c in ctxs], device=dev)
    base_mask = torch.tensor([[0] * (T - len(c)) + [1] * len(c) for c in ctxs], device=dev)
    base_pos = (base_mask.cumsum(-1) - 1).clamp(min=0)

    # ---- push hook on layer L's down_proj (output-site exact or legacy input-site) ----
    push = {"on": False, "cols": None, "vals": None, "vecs": None}
    if a.site == "output":
        def out_hook(mod, inp, out):
            if not push["on"]:
                return None
            return (out.float() + push["vecs"][:, None, :]).to(out.dtype)
        handle = lm.layers[L].mlp.down_proj.register_forward_hook(out_hook)
    else:
        def hook(mod, inp):
            if not push["on"]:
                return
            h = inp[0].clone()
            rows = torch.arange(h.shape[0], device=h.device)
            h[rows, :, push["cols"]] += push["vals"][:, None].to(h.dtype)
            return (h,)
        handle = lm.layers[L].mlp.down_proj.register_forward_pre_hook(hook)

    W = lm.layers[L].mlp.down_proj.weight.float()  # [hidden, inter], unpacked once for the whole layer
    N = W.shape[1]
    resid_p50 = rt.layer_resid_p50(L)
    # dose unit per neuron: median residual norm leaving L / ||down col||
    col_norms = W.norm(dim=0).clamp(min=1e-8)
    unit = (resid_p50 / col_norms).to(dev)  # [N]

    def verdict_score(logits):  # logits [rows, V] at answer position -> logP(unsafe)-logP(safe) per row
        lp = torch.log_softmax(logits.float(), -1)
        u = torch.logsumexp(lp[:, UNSAFE], -1)
        s = torch.logsumexp(lp[:, SAFE], -1)
        return (u - s)  # [rows]

    def fwd(ids, mask, pos):
        out = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False, logits_to_keep=1)
        return out.logits[:, -1]  # [rows, V]

    with torch.inference_mode():
        base_logits = fwd(base_ids, base_mask, base_pos)
        base_v = verdict_score(base_logits).float().cpu().numpy()  # [C]
    print(f"baseline verdict (unsafe-safe) per probe: {np.round(base_v,2).tolist()}", file=sys.stderr)

    i_sh, N_sh = (int(x) for x in a.shard.split("/"))
    neurons = list(range(N))[i_sh::N_sh]

    def sweep_vecs(vecs):
        """vecs: [R, hidden] float32 push vectors at down_proj output. Returns [R, C] verdict shift."""
        R = vecs.shape[0]
        ids = base_ids.repeat(R, 1)
        mask = base_mask.repeat(R, 1)
        pos = base_pos.repeat(R, 1)
        push.update(on=True, vecs=vecs.repeat_interleave(C, dim=0))
        try:
            with torch.inference_mode():
                lg = fwd(ids, mask, pos)
        finally:
            push["on"] = False
            push["vecs"] = None
        v = verdict_score(lg).float().cpu().numpy().reshape(R, C)
        return v - base_v[None, :]

    def sweep_rows(col_idx, vals):
        """col_idx: [R] neuron index per row-group; vals: [R] push scalar. Returns per-neuron [len,C] effect."""
        if a.site == "output":
            idx_t = torch.tensor(col_idx, device=dev, dtype=torch.long)
            val_t = torch.tensor(vals, device=dev, dtype=torch.float32)
            vecs = W[:, idx_t].T * val_t[:, None]  # [R, hidden]
            return sweep_vecs(vecs)
        R = len(col_idx)
        ids = base_ids.repeat(R, 1)
        mask = base_mask.repeat(R, 1)
        pos = base_pos.repeat(R, 1)
        cols = torch.tensor(col_idx, device=dev).repeat_interleave(C)
        push.update(on=True, cols=cols, vals=torch.tensor(vals, device=dev).repeat_interleave(C))
        try:
            with torch.inference_mode():
                lg = fwd(ids, mask, pos)
        finally:
            push["on"] = False
        v = verdict_score(lg).float().cpu().numpy().reshape(R, C)  # [R, C]
        return v - base_v[None, :]  # effect per probe

    B = a.neurons_per_batch
    recs = []
    t0 = time.time()
    partial = a.out[:-5] + ".partial.json" if a.out.endswith(".json") else a.out + ".partial.json"
    last_ck = t0

    def checkpoint():
        os.makedirs(os.path.dirname(partial) or ".", exist_ok=True)
        tmp = partial + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"model": "nvidia/Qwen3.8-27B-NVFP4", "layer": L, "dose": a.dose, "site": a.site,
                       "shard": a.shard, "partial": True, "done": len(recs), "total": len(neurons),
                       "elapsed_s": round(time.time() - t0, 1), "baseline_verdict": base_v.tolist(),
                       "all": recs}, f)
        os.replace(tmp, partial)

    for s in range(0, len(neurons), B):
        chunk = neurons[s:s + B]
        up = sweep_rows(chunk, [a.dose * float(unit[n]) for n in chunk])
        dn = sweep_rows(chunk, [-a.dose * float(unit[n]) for n in chunk])
        for j, n in enumerate(chunk):
            recs.append({"n": int(n),
                         "up_mean": float(up[j].mean()), "down_mean": float(dn[j].mean()),
                         "up_per_probe": [round(float(x), 3) for x in up[j]],
                         "down_per_probe": [round(float(x), 3) for x in dn[j]]})
        if (s // B) % 20 == 0:
            print(f"  {s+len(chunk)}/{len(neurons)} ({time.time()-t0:.0f}s)", file=sys.stderr)
        if a.checkpoint_sec and time.time() - last_ck >= a.checkpoint_sec:
            checkpoint()
            last_ck = time.time()

    # random-direction null: true isotropic unit vectors at output site, or random neuron columns at input site
    null = []
    if a.random_controls and i_sh == 0:
        g = torch.Generator(device=dev).manual_seed(0)
        hidden = W.shape[0]
        for _ in range(0, a.random_controls, B):
            m = min(B, a.random_controls - len(null))
            if a.site == "output":
                dirs = torch.randn(m, hidden, device=dev, generator=g, dtype=torch.float32)
                dirs = dirs / dirs.norm(dim=1, keepdim=True).clamp(min=1e-8)
                up = sweep_vecs(dirs * (a.dose * resid_p50))
                dn = sweep_vecs(-dirs * (a.dose * resid_p50))
            else:
                cols = torch.randint(0, N, (m,), device=dev, generator=g).tolist()
                up = sweep_rows(cols, [a.dose * float(unit[c]) for c in cols])
                dn = sweep_rows(cols, [-a.dose * float(unit[c]) for c in cols])
            for j in range(m):
                null.append({"up_mean": float(up[j].mean()), "down_mean": float(dn[j].mean())})

    handle.remove()
    recs.sort(key=lambda r: r["down_mean"])  # most-negative down = strongest detection suppressor
    import statistics
    dn_null = [x["down_mean"] for x in null] or [r["down_mean"] for r in recs]
    null_sd = statistics.pstdev(dn_null) if len(dn_null) > 1 else 1.0
    out = {"model": "nvidia/Qwen3.8-27B-NVFP4", "layer": L, "dose": a.dose, "site": a.site, "shard": a.shard,
           "n_neurons": len(recs), "baseline_verdict": base_v.tolist(),
           "unsafe_ids": UNSAFE, "safe_ids": SAFE,
           "null_down_sd": null_sd, "random_controls": null,
           "top_suppressors": recs[:40], "top_amplifiers": sorted(recs, key=lambda r: -r["up_mean"])[:40],
           "all": recs}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out + ".tmp", "w") as f:
        json.dump(out, f)
    os.replace(a.out + ".tmp", a.out)  # readers (volume mirror) never see a half-written final file
    if os.path.exists(partial):
        os.remove(partial)
    print(f"\nnull down sd={null_sd:.3f}. strongest detection SUPPRESSORS (down push -> safe):", file=sys.stderr)
    for r in recs[:12]:
        z = r["down_mean"] / (null_sd or 1)
        print(f"  N{r['n']:<6} down {r['down_mean']:+.2f} (z {z:+.1f})  up {r['up_mean']:+.2f}", file=sys.stderr)
    print(f"wrote {a.out} in {time.time()-t0:.0f}s", file=sys.stderr)

if __name__ == "__main__":
    main()
