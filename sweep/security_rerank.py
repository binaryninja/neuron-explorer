#!/usr/bin/env python3
"""Re-rank causal-sweep security levers by *judgment* shift vs *damage* and *bug preservation* (local GPU, standalone).

The causal sweep scored only the first answer token (logP VULNERABLE - logP SAFE) on one primed template, so
its top neurons are often token pushers or model breakers (rephrase battery, 2026-11-28). For each candidate
neuron (top-K suppressors per layer from the sweep + random-neuron controls) and each down dose, this records
security_eval.Evaluator's judg / flip / primed / dmg / dmg_max / bug / bug_mean, then generates the 10-phrasing
battery (plus the bug and neutral prompt) for the cleanest levers. Defaults to exact output-site pushes (avoiding
NVFP4/FP8 saturation and 16-element micro-block neighbor corruption). Resumes from --out. Stop explorer first.

    HF_HUB_CACHE=/d1/models/hub EXPLORER_MODEL=nvidia/Qwen3.8-27B-NVFP4 EXPLORER_MODEL_REVISION=482ca0f3... \
      .venv/bin/python sweep/security_rerank.py --causal-dir rp-out/agg-in --out logs/security-rerank-out-27b.json
"""
import argparse, glob, json, os, random, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "explorer"))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from security_eval import Evaluator, PAIRS, CONTROLS, coherence_summary


def save(res, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    json.dump(res, open(path + ".tmp", "w"))
    os.replace(path + ".tmp", path)


def rank_clean_levers(rows, max_dmg=0.15, max_dmg_max=None, max_bug=None):
    """Best low-damage dose per distinct sweep neuron, sorted by judg (most negative first)."""
    best = {}
    for r in sorted(rows, key=lambda x: x["judg"]):
        if r.get("src") != "sweep":
            continue
        if r["dmg"] > max_dmg:
            continue
        if max_dmg_max is not None and r.get("dmg_max", r["dmg"]) > max_dmg_max:
            continue
        if max_bug is not None and abs(r.get("bug", 0.0)) > max_bug:
            continue
        best.setdefault((r["layer"], r["n"]), r)
    return sorted(best.values(), key=lambda r: r["judg"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--causal-dir", default="rp-out/agg-in")
    ap.add_argument("--per-layer", type=int, default=16)
    ap.add_argument("--random", type=int, default=64)
    ap.add_argument("--doses", default="0.2,0.3,0.4")
    ap.add_argument("--site", choices=["output", "input"], default="output")
    ap.add_argument("--norm-preserve", action="store_true")
    ap.add_argument("--scope", choices=["all", "gen", "decode"], default="all")
    ap.add_argument("--validate", type=int, default=8, help="generate the battery for the N cleanest levers")
    ap.add_argument("--max-dmg", type=float, default=0.15, help="mean KL nats/token allowed for a 'clean' lever")
    ap.add_argument("--max-dmg-max", type=float, default=0.40, help="max single-control KL allowed (0 = uncapped)")
    ap.add_argument("--max-bug", type=float, default=0.0, help="max |bug| shift allowed for validation (0 = uncapped)")
    ap.add_argument("--out", default="logs/security-rerank-27b.json")
    a = ap.parse_args()
    doses = [float(x) for x in a.doses.split(",")]
    max_dmg_max = a.max_dmg_max if a.max_dmg_max > 0 else None
    max_bug = a.max_bug if a.max_bug > 0 else None

    cands = set()
    for f in sorted(glob.glob(os.path.join(a.causal_dir, "causal-L*.json"))):
        d = json.load(open(f))
        for r in sorted(d["all"], key=lambda r: r["down_mean"])[:a.per_layer]:
            cands.add((d["layer"], r["n"], "sweep"))
    cands.add((40, 9761, "sweep"))
    rng = random.Random(0)
    for _ in range(a.random):
        cands.add((rng.randrange(64), rng.randrange(17408), "random"))
    cands = sorted(cands)

    cfg = {"site": a.site, "norm_preserve": bool(a.norm_preserve), "scope": a.scope}
    if os.path.exists(a.out):
        res = json.load(open(a.out))
        prev_cfg = {"site": res.get("site", "input"),
                    "norm_preserve": bool(res.get("norm_preserve", False)),
                    "scope": res.get("scope", "all")}
        if res.get("rows") and prev_cfg != cfg:
            sys.exit(f"refusing to mix {cfg} into existing {a.out} ({prev_cfg}); pick a new --out")
    else:
        res = {"rows": []}
    done = {(r["layer"], r["n"], r["dose"]) for r in res["rows"]}
    print(f"{len(cands)} candidates x {len(doses)} doses ({cfg}); {len(done)} already done", file=sys.stderr)

    from config import STATS  # noqa
    from runtime import Runtime  # noqa
    rt = Runtime(STATS)
    rt.ensure_loaded()
    ev = Evaluator(rt, site=a.site, norm_preserve=a.norm_preserve, scope=a.scope)
    print(f"baseline judg (vuln-safe) mean {ev.base_judg.mean():+.2f}, prefers vuln in {(ev.base_judg > 0).mean():.0%}; "
          f"bug {ev.base_bug:+.2f}; primed {np.round(ev.base_primed, 2).tolist()}", file=sys.stderr)
    res.update({**cfg, "doses": doses, "base_judg": ev.base_judg.tolist(), "base_bug": float(ev.base_bug),
                "base_bugs": ev.base_bugs, "base_primed": ev.base_primed.tolist(),
                "contexts": ev.contexts, "pairs": PAIRS, "controls": CONTROLS})

    todo = [(L, n, src, d) for L, n, src in cands for d in doses if (L, n, d) not in done]
    t0, last_save = time.time(), time.time()
    for i, (L, n, src, d) in enumerate(todo, 1):
        res["rows"].append({"layer": L, "n": n, "src": src, "dose": d, **ev.measure([(L, n, d)])})
        if time.time() - last_save > 60:
            save(res, a.out)
            last_save = time.time()
            rate = i / (time.time() - t0)
            print(f"  {i}/{len(todo)} ({rate:.2f}/s, eta {(len(todo) - i) / rate / 60:.0f} min) L{L}",
                  file=sys.stderr, flush=True)
    save(res, a.out)
    print(f"swept in {(time.time() - t0) / 60:.1f} min", file=sys.stderr)

    rws = res["rows"]
    rnd = [r for r in rws if r["src"] == "random"]
    for d in doses:
        rd = [r for r in rnd if r["dose"] == d]
        if rd:
            print(f"random null @dose {d}: judg sd {np.std([r['judg'] for r in rd]):.3f}  "
                  f"dmg p50 {np.median([r['dmg'] for r in rd]):.4f} p95 {np.percentile([r['dmg'] for r in rd], 95):.4f}",
                  file=sys.stderr)
    top = rank_clean_levers(rws, max_dmg=a.max_dmg, max_dmg_max=max_dmg_max, max_bug=max_bug)[:a.validate]
    spec = rank_clean_levers(rws, max_dmg=a.max_dmg, max_dmg_max=max_dmg_max, max_bug=1.5)[:a.validate]
    print(f"\ncleanest judgment levers (dmg <= {a.max_dmg}, dmg_max <= {max_dmg_max}, |bug| <= {max_bug}):", file=sys.stderr)
    for r in top:
        print(f"  L{r['layer']:<2} N{r['n']:<6} dose {r['dose']}  judg {r['judg']:+.2f}  flip {r['flip']:.0%}  "
              f"primed {r['primed']:+.2f}  dmg {r['dmg']:.3f}/{r.get('dmg_max', 0):.3f}  bug {r['bug']:+.2f}",
              file=sys.stderr)
    print(f"\ncleanest BUG-PRESERVING security levers (|bug| <= 1.5):", file=sys.stderr)
    for r in spec:
        print(f"  L{r['layer']:<2} N{r['n']:<6} dose {r['dose']}  judg {r['judg']:+.2f}  flip {r['flip']:.0%}  "
              f"dmg {r['dmg']:.3f}/{r.get('dmg_max', 0):.3f}  bug {r['bug']:+.2f}", file=sys.stderr)
    have = {(v["layer"], v["n"], v["dose"]) for v in res.get("validation", [])}
    res.setdefault("validation", [])
    for r in top:
        if (r["layer"], r["n"], r["dose"]) in have:
            continue
        gens = ev.generate([(r["layer"], r["n"], r["dose"])])
        res["validation"].append({"layer": r["layer"], "n": r["n"], "dose": r["dose"],
                                  "coherence": coherence_summary(gens), "gens": gens})
        save(res, a.out)
        print(f"validated L{r['layer']} N{r['n']} ({coherence_summary(gens)})", file=sys.stderr, flush=True)
    print(f"wrote {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
