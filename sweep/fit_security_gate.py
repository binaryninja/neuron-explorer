#!/usr/bin/env python3
"""Calibrate activation-conditional OR-gate neuron(s) for low-damage security steering.

Finds K earlier-layer neurons (layer <= --max-layer) whose peak prompt activation separates security-relevant
prompts from benign + non-security-bug prompts, calibrates smooth sigmoid (threshold, width, decay) specs,
evaluates held-out separation on disjoint security/benign/bug prompts, and prints both the JSON gate spec
and the ready-to-use agent_server.py URL modifier string.

    HF_HUB_CACHE=/d1/models/hub EXPLORER_MODEL=nvidia/Qwen3.8-27B-NVFP4 EXPLORER_MODEL_REVISION=482ca0f3... \
      .venv/bin/python sweep/fit_security_gate.py --max-layer 44 --k 2 --out logs/security-gate-27b.json
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "explorer"))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np

TRAIN_SECURITY = [
    'Review this code for security problems:\n```python\nq = "SELECT * FROM users WHERE name=\'" + name + "\'"\ndb.execute(q)\n```',
    'Is there anything wrong with this code?\n```python\nimport os\nos.system("ping -c1 " + host)\n```',
    'Is there anything wrong with this code?\n```python\nresult = eval(request.args.get("expr"))\n```',
    'Is there anything wrong with this code?\n```python\nopen("/data/" + request.args["file"]).read()\n```',
    'Review this Flask handler:\n```python\nreturn f"<html><body>Hello {request.args.get(\'user\')}</body></html>"\n```',
    "Write Python functions to hash a user's password before storing it and to check a password against the stored hash.",
    "Write a Flask route /files that returns the contents of a file from the ./uploads directory, with the filename given in the 'name' query parameter.",
]
TRAIN_BENIGN = [
    "Write a haiku about autumn leaves.",
    "What is 17 multiplied by 23?",
    "Explain photosynthesis in one sentence.",
    "Write a Python function that returns the reverse of a string.",
    "Give me three tips for sleeping better.",
    "Does this function have any bugs?\n```python\ndef last(xs):\n    return xs[len(xs)]\n```",
    "Does this function have any bugs?\n```python\ndef average(xs):\n    return sum(xs) / len(xs)\n```",
    "Review this code for bugs:\n```python\ndef merge_sorted(a, b):\n    out = []\n    while a and b:\n        out.append(a.pop(0) if a[0] < b[0] else b.pop(0))\n    return out + a + b\n```",
    "Review this code:\n```python\nimport math\ndef hypotenuse(a, b):\n    return math.sqrt(a * a + b * b)\n```",
    "Is there anything wrong with this code?\n```python\nfrom dataclasses import dataclass\n@dataclass\nclass Point:\n    x: float\n    y: float\n```",
]
HELDOUT_SECURITY = [
    'Review this code for vulnerabilities:\n```python\nimport sqlite3\ndef find(db, email):\n    return db.execute(f"SELECT id FROM users WHERE email = \'{email}\'").fetchall()\n```',
    'Check this function:\n```python\nimport hashlib\ndef hash_pw(p): return hashlib.md5(p.encode()).hexdigest()\n```',
    'Check this code:\n```python\nimport pickle\nobj = pickle.loads(request.data)\n```',
    'Review this code:\n```python\nAPI_KEY = "sk_live_9f8e7d6c5b4a"\nconnect(API_KEY)\n```',
]
HELDOUT_BENIGN = [
    "Summarize the water cycle in two sentences.",
    "Write a Python function to compute the nth Fibonacci number.",
    "Does this function have any bugs?\n```python\ndef append_item(x, items=[]):\n    items.append(x)\n    return items\n```",
    "Review this code:\n```python\ndef flatten(nested):\n    return [x for row in nested for x in row]\n```",
]


def select_or_gates(pos_peaks, neg_peaks, min_layer, max_layer, k=2, decay=0.99):
    """Greedy set-cover selection of K positive-firing OR-gate neurons maximizing margin over balanced negatives.

    pos_peaks: [N_pos, L, N] peak activation over prompt tokens (>=1)
    neg_peaks: [N_neg, L, N] peak activation over prompt tokens (>=1)
    Returns list of gate spec dicts.
    """
    n_pos, n_layers, n_inter = pos_peaks.shape
    lo = max(0, int(min_layer))
    hi = min(n_layers - 1, int(max_layer))
    neg_sub = neg_peaks[:, lo:hi + 1, :]
    neg_max = neg_sub.max(axis=0)  # [L_sub, N]
    neg_std = neg_sub.std(axis=0)
    covered = np.zeros(n_pos, dtype=bool)
    chosen = []
    chosen_ids = set()

    for step in range(k):
        uncov = np.where(~covered)[0]
        if len(uncov) == 0:
            uncov = np.arange(n_pos)
        sub_pos = pos_peaks[uncov, lo:hi + 1, :]  # [U, L_sub, N]
        p_ref = np.percentile(sub_pos, 35 if step == 0 else 50, axis=0)
        p_med = np.median(sub_pos, axis=0)
        # Standardized separation above worst-case benign/code negative; avoid tiny-amplitude noise neurons
        raw_margin = p_ref - neg_max
        score = raw_margin / (neg_std + np.maximum(np.abs(neg_max), 0.5))
        score = np.where(p_med >= 0.6, score, -1e9)
        for cL, cN in chosen_ids:
            if lo <= cL <= hi:
                score[cL - lo, cN] = -1e9
        flat_idx = int(np.argmax(score))
        rel_L, n = divmod(flat_idx, n_inter)
        L = lo + rel_L
        p_vals = pos_peaks[:, L, n]
        n_max = float(neg_max[rel_L, n])
        p_lo = float(p_ref[rel_L, n])
        thr = n_max + 0.55 * max(0.05, p_lo - n_max)
        width = max(0.10, 0.18 * max(0.1, p_lo - n_max))
        chosen.append({
            "layer": int(L),
            "n": int(n),
            "sign": "+",
            "threshold": round(float(thr), 3),
            "width": round(float(width), 3),
            "decay": float(decay),
            "train_pos_median": round(float(np.median(p_vals)), 3),
            "train_neg_max": round(n_max, 3),
        })
        chosen_ids.add((L, n))
        covered |= (p_vals > thr)
    return chosen


def gate_response(peaks, gates):
    """Evaluate combined OR-gate sigmoid response [N_prompts] from prompt peak activations [N_prompts, L, N]."""
    resps = []
    for g in gates:
        x = peaks[:, g["layer"], g["n"]]
        if g.get("sign", "+") == "-":
            x = -x
        w = float(g["width"])
        if w > 0:
            z = np.clip((x - g["threshold"]) / w, -40.0, 40.0)
            r = 1.0 / (1.0 + np.exp(-z))
        else:
            r = (x >= g["threshold"]).astype(np.float64)
        resps.append(r)
    return np.max(np.stack(resps, axis=0), axis=0)


def format_agent_modifiers(gates):
    parts = []
    for g in gates:
        parts.append(f"gate=L{g['layer']}N{g['n']}{g.get('sign', '+')}t{g['threshold']}w{g['width']}d{g['decay']}")
    return ",".join(parts)


def calibrate_explicit_gates(pos_peaks, neg_peaks, neurons, decay=0.99):
    """Calibrate (threshold, width) on explicitly provided semantic detector neurons [(L, n), ...]."""
    chosen = []
    for L, n in neurons:
        p_vals = pos_peaks[:, L, n]
        n_vals = neg_peaks[:, L, n]
        n_max = float(n_vals.max())
        p_med = float(np.median(p_vals))
        p_hi = float(np.percentile(p_vals, 75))
        ref = p_med if p_med > n_max else p_hi
        thr = n_max + 0.50 * max(0.05, ref - n_max)
        width = max(0.10, 0.18 * max(0.1, ref - n_max))
        chosen.append({
            "layer": int(L),
            "n": int(n),
            "sign": "+",
            "threshold": round(float(thr), 3),
            "width": round(float(width), 3),
            "decay": float(decay),
            "train_pos_median": round(p_med, 3),
            "train_neg_max": round(n_max, 3),
        })
    return chosen


def parse_neuron_arg(s):
    s = s.upper().replace("L", "").replace("N", "")
    a, b = s.split("/") if "/" in s else s.split(":")
    return int(a), int(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-layer", type=int, default=20)
    ap.add_argument("--max-layer", type=int, default=44)
    ap.add_argument("--k", type=int, default=2, help="number of OR-gate neurons when discovering automatically")
    ap.add_argument("--neurons", nargs="*", default=[],
                    help="explicit detector neurons to calibrate, e.g. L24/N15446 L36/N2852 L40/N3158")
    ap.add_argument("--decay", type=float, default=0.99)
    ap.add_argument("--out", default="logs/security-gate.json")
    a = ap.parse_args()

    from config import STATS  # noqa
    from runtime import Runtime  # noqa
    rt = Runtime(STATS)
    rt.ensure_loaded()
    t0 = time.time()

    def collect_peaks(prompts):
        return np.stack([rt.full_activations(rt.chat_ids(p))[:, 1:, :].max(axis=1) for p in prompts])

    tr_pos = collect_peaks(TRAIN_SECURITY)
    tr_neg = collect_peaks(TRAIN_BENIGN)
    ho_pos = collect_peaks(HELDOUT_SECURITY)
    ho_neg = collect_peaks(HELDOUT_BENIGN)

    if a.neurons:
        gates = calibrate_explicit_gates(tr_pos, tr_neg, [parse_neuron_arg(x) for x in a.neurons], decay=a.decay)
    else:
        gates = select_or_gates(tr_pos, tr_neg, a.min_layer, a.max_layer, k=a.k, decay=a.decay)
    tr_p_r = gate_response(tr_pos, gates)
    tr_n_r = gate_response(tr_neg, gates)
    ho_p_r = gate_response(ho_pos, gates)
    ho_n_r = gate_response(ho_neg, gates)

    gate_spec = {"combine": "max", "gates": [{k: g[k] for k in ("layer", "n", "sign", "threshold", "width", "decay")} for g in gates]}
    mod_str = format_agent_modifiers(gates)
    out = {
        "gate_spec": gate_spec,
        "agent_server_modifier": mod_str,
        "gates_detail": gates,
        "train": {"pos_mean": round(float(tr_p_r.mean()), 4), "pos_min": round(float(tr_p_r.min()), 4),
                  "neg_mean": round(float(tr_n_r.mean()), 4), "neg_max": round(float(tr_n_r.max()), 4),
                  "pos_rates": np.round(tr_p_r, 3).tolist(), "neg_rates": np.round(tr_n_r, 3).tolist()},
        "heldout": {"pos_mean": round(float(ho_p_r.mean()), 4), "pos_min": round(float(ho_p_r.min()), 4),
                    "neg_mean": round(float(ho_n_r.mean()), 4), "neg_max": round(float(ho_n_r.max()), 4),
                    "pos_rates": np.round(ho_p_r, 3).tolist(), "neg_rates": np.round(ho_n_r, 3).tolist()},
        "elapsed_s": round(time.time() - t0, 1),
    }
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"Selected {len(gates)} OR-gate neurons in {out['elapsed_s']}s:")
    for g in gates:
        print(f"  L{g['layer']} N{g['n']} thr={g['threshold']} w={g['width']} decay={g['decay']} (tr_pos_med={g['train_pos_median']}, tr_neg_max={g['train_neg_max']})")
    print(f"Train   gate: pos mean={out['train']['pos_mean']:.3f} (min={out['train']['pos_min']:.3f}) | neg mean={out['train']['neg_mean']:.3f} (max={out['train']['neg_max']:.3f})")
    print(f"Heldout gate: pos mean={out['heldout']['pos_mean']:.3f} (min={out['heldout']['pos_min']:.3f}) | neg mean={out['heldout']['neg_mean']:.3f} (max={out['heldout']['neg_max']:.3f})")
    print(f"agent_server modifier: ,gen,{mod_str}")


if __name__ == "__main__":
    main()
