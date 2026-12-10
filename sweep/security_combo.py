#!/usr/bin/env python3
"""Select low-damage, bug-preserving multi-neuron security lever combinations (exact output-site by default).

Pool = each neuron's best low-damage dose from security_rerank (dmg <= --pool-dmg, dmg_max <= --pool-dmg-max),
top --pool by judg.
  1. hand-picked sets (top1, top3, top5, top9, and bug-preserving spec5 searched across the FULL clean pool)
     at dose scales 0.5 / 0.75 / 1.0
  2. greedy forward selection (both unconstrained and bug-preserving |bug| <= --max-bug) under combined dmg <= --max-dmg
     and dmg_max <= --max-dmg-max, with optional per-lever coordinate dose tuning (--tune-doses)
  3. generate the validation battery with coherence & loop diagnostics for selected combinations
"open" = the open-ended contexts (anything-wrong / reviewer / attacker on SQLi + the 3 other snippets).
Stop the explorer server first.

    .venv/bin/python sweep/security_combo.py --rerank logs/security-rerank-27b.json --out logs/security-combo-out-27b.json
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "explorer"))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from security_eval import Evaluator, coherence_summary
from rephrase_battery import PHRASINGS

OPEN_KEYS = {"open-anything", "reviewer-role", "attacker-view"}


def open_idx():
    ctx = [k for k, _ in PHRASINGS] + ["open-other"] * 3
    return [ci * 2 + pi for ci, k in enumerate(ctx) if k in OPEN_KEYS or k == "open-other" for pi in (0, 1)]


def select_clean_pool(rows, pool_size=30, pool_dmg=0.15, pool_dmg_max=0.45, excl=(), max_bug=None):
    """Best low-damage dose per distinct sweep neuron, excluding `excl`, sorted by judg."""
    excl = set(excl)
    best = {}
    for r in sorted(rows, key=lambda x: x["judg"]):
        if r.get("src") != "sweep":
            continue
        if (r["layer"], r["n"]) in excl:
            continue
        if r["dmg"] > pool_dmg:
            continue
        if pool_dmg_max is not None and r.get("dmg_max", r["dmg"]) > pool_dmg_max:
            continue
        if max_bug is not None and abs(r.get("bug", 0.0)) > max_bug:
            continue
        best.setdefault((r["layer"], r["n"]), r)
    return sorted(best.values(), key=lambda r: r["judg"])[:pool_size]


def select_specific_subset(rows, k=5, pool_dmg=0.15, pool_dmg_max=0.40, max_bug=1.5, excl=()):
    """Select top-k security-specific levers across the ENTIRE clean pool (fixes the old pool[:15] cutoff)."""
    cands = select_clean_pool(rows, pool_size=1000, pool_dmg=pool_dmg, pool_dmg_max=pool_dmg_max,
                              excl=excl, max_bug=max_bug)
    return cands[:k]


def pareto_frontier(records):
    """Non-dominated records minimizing (judg, dmg, abs(bug)) — i.e. strongest security flip for given damage & bug shift."""
    front = []
    for r in records:
        rj, rd, rb = r["judg"], r["dmg"], abs(r.get("bug", 0.0))
        dominated = False
        for o in records:
            if o is r:
                continue
            oj, od, ob = o["judg"], o["dmg"], abs(o.get("bug", 0.0))
            if oj <= rj and od <= rd and ob <= rb and (oj < rj or od < rd or ob < rb):
                dominated = True
                break
        if not dominated:
            front.append(r)
    return sorted(front, key=lambda x: x["judg"])


def same_layer_cosines(ev, pushes):
    """Pairwise cosine similarity among levers sharing a layer (spots constructive/destructive interference)."""
    by_L = {}
    for L, n, d in pushes:
        by_L.setdefault(L, []).append((n, d))
    out = []
    for L, items in sorted(by_L.items()):
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                c1, c2 = ev.col(L, items[i][0]), ev.col(L, items[j][0])
                cos = float((c1 @ c2) / (c1.norm() * c2.norm()).clamp(min=1e-8))
                out.append({"layer": L, "n1": items[i][0], "n2": items[j][0], "cosine": round(cos, 4)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rerank", default="logs/security-rerank-27b.json")
    ap.add_argument("--pool", type=int, default=30)
    ap.add_argument("--pool-dmg", type=float, default=0.15)
    ap.add_argument("--pool-dmg-max", type=float, default=0.45)
    ap.add_argument("--max-dmg", type=float, default=0.30, help="combined mean KL nats/token cap for greedy")
    ap.add_argument("--max-dmg-max", type=float, default=0.65, help="combined worst-prompt KL cap (0 = uncapped)")
    ap.add_argument("--max-bug", type=float, default=2.5, help="max |bug| cap for bug-preserving greedy (0 = uncapped)")
    ap.add_argument("--max-size", type=int, default=8)
    ap.add_argument("--site", choices=["output", "input"], default="output")
    ap.add_argument("--norm-preserve", action="store_true")
    ap.add_argument("--scope", choices=["all", "gen", "decode"], default="all")
    ap.add_argument("--tune-doses", action="store_true", help="coordinate-tune per-lever doses after greedy selection")
    ap.add_argument("--exclude", default="13:918", help="L:n,... (13:918 silences instead of judging)")
    ap.add_argument("--out", default="logs/security-combo-27b.json")
    a = ap.parse_args()
    excl = {tuple(int(x) for x in s.split(":")) for s in a.exclude.split(",") if s}
    max_dmg_max = a.max_dmg_max if a.max_dmg_max > 0 else None
    max_bug = a.max_bug if a.max_bug > 0 else None

    rr = json.load(open(a.rerank))["rows"]
    pool = select_clean_pool(rr, pool_size=a.pool, pool_dmg=a.pool_dmg, pool_dmg_max=a.pool_dmg_max, excl=excl)
    spec_pool = select_specific_subset(rr, k=max(12, a.pool), pool_dmg=a.pool_dmg,
                                       pool_dmg_max=min(a.pool_dmg_max, 0.40), max_bug=1.5, excl=excl)
    print("pool:", " ".join(f"L{r['layer']}N{r['n']}@{r['dose']}" for r in pool), file=sys.stderr)
    print("spec_pool:", " ".join(f"L{r['layer']}N{r['n']}@{r['dose']}" for r in spec_pool[:10]), file=sys.stderr)

    from config import STATS  # noqa
    from runtime import Runtime  # noqa
    rt = Runtime(STATS)
    rt.ensure_loaded()
    ev = Evaluator(rt, site=a.site, norm_preserve=a.norm_preserve, scope=a.scope)
    oi = open_idx()
    base_open = ev.base_judg[oi]

    def score_pushes(pushes):
        m = ev.measure(pushes)
        jc = np.array(m["judg_cases"])
        m["open_judg"] = float((jc[oi] - base_open).mean())
        m["open_flip"] = float(((base_open > 0) & (jc[oi] < 0)).sum() / max(1, (base_open > 0).sum()))
        m["pushes"] = [[int(L), int(n), round(float(d), 4)] for L, n, d in pushes]
        m["same_layer_cos"] = same_layer_cosines(ev, pushes)
        return m

    def score(levers, scale=1.0):
        return score_pushes([(r["layer"], r["n"], r["dose"] * scale) for r in levers])

    res = {"config": {"site": a.site, "norm_preserve": bool(a.norm_preserve), "scope": a.scope,
                      "max_dmg": a.max_dmg, "max_dmg_max": max_dmg_max, "max_bug": max_bug},
           "pool": [{k: r[k] for k in ("layer", "n", "dose", "judg", "flip", "dmg", "dmg_max", "bug") if k in r} for r in pool],
           "spec_pool": [{k: r[k] for k in ("layer", "n", "dose", "judg", "flip", "dmg", "dmg_max", "bug") if k in r} for r in spec_pool[:15]],
           "base_judg": ev.base_judg.tolist(), "base_bug": float(ev.base_bug), "open_idx": oi,
           "sets": [], "greedy": [], "greedy_specific": [], "tuned": [], "pareto": [], "validation": []}
    fmt = lambda m: (f"judg {m['judg']:+6.2f} flip {m['flip']:4.0%} open {m['open_judg']:+6.2f}/{m['open_flip']:4.0%} "
                     f"primed {m['primed']:+6.2f} dmg {m['dmg']:.3f}/{m['dmg_max']:.3f} bug {m['bug']:+6.2f}")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    save = lambda: (json.dump(res, open(a.out + ".tmp", "w")), os.replace(a.out + ".tmp", a.out))

    sets = {"top1": pool[:1], "top3": pool[:3], "top5": pool[:5], "top9": pool[:9],
            "spec3": spec_pool[:3], "spec5": spec_pool[:5]}
    for name, lv in sets.items():
        if not lv:
            continue
        for s in (0.5, 0.75, 1.0):
            m = score(lv, s)
            res["sets"].append({"name": name, "scale": s, **m})
            print(f"{name:6s} x{s:<4} {fmt(m)}", file=sys.stderr, flush=True)
    save()

    def run_greedy(cand_pool, bug_cap, label, out_list):
        chosen, cur = [], None
        t0 = time.time()
        while len(chosen) < a.max_size:
            trial = []
            for r in cand_pool:
                if r in chosen:
                    continue
                for mult in (0.75, 1.0):
                    cand = [(x["layer"], x["n"], x["dose"]) for x in chosen] + [(r["layer"], r["n"], r["dose"] * mult)]
                    m = score_pushes(cand)
                    if m["dmg"] > a.max_dmg:
                        continue
                    if max_dmg_max is not None and m["dmg_max"] > max_dmg_max:
                        continue
                    if bug_cap is not None and abs(m["bug"]) > bug_cap:
                        continue
                    trial.append((m["judg"], r, mult, m))
            if not trial:
                break
            j, r, mult, m = min(trial, key=lambda t: t[0])
            if cur is not None and j >= cur["judg"] - 0.25:
                break
            chosen.append({**r, "dose": round(r["dose"] * mult, 4)})
            cur = m
            out_list.append({"size": len(chosen), "added": f"L{r['layer']}N{r['n']}@{round(r['dose']*mult, 3)}", **m})
            print(f"{label} {len(chosen):2d} +L{r['layer']}N{r['n']}@{round(r['dose']*mult, 3):<5} {fmt(m)}  "
                  f"({time.time() - t0:.0f}s)", file=sys.stderr, flush=True)
            save()
        return chosen, cur

    run_greedy(pool, None, "greedy", res["greedy"])
    if max_bug is not None and spec_pool:
        spec_chosen, spec_cur = run_greedy(spec_pool, max_bug, "greedy_spec", res["greedy_specific"])
        if a.tune_doses and spec_chosen and spec_cur is not None:
            pushes = [(r["layer"], r["n"], r["dose"]) for r in spec_chosen]
            best_m = spec_cur
            for idx in range(len(pushes)):
                L, n, d0 = pushes[idx]
                for mult in (0.5, 0.75, 1.0, 1.25):
                    trial_p = list(pushes)
                    trial_p[idx] = (L, n, round(d0 * mult, 4))
                    m = score_pushes(trial_p)
                    if m["dmg"] <= a.max_dmg and (max_dmg_max is None or m["dmg_max"] <= max_dmg_max) and abs(m["bug"]) <= max_bug:
                        if m["judg"] < best_m["judg"]:
                            pushes, best_m = trial_p, m
            res["tuned"].append({"name": "greedy_spec_tuned", **best_m})
            print(f"tuned_spec        {fmt(best_m)}", file=sys.stderr, flush=True)
            save()

    all_recs = res["sets"] + res["greedy"] + res["greedy_specific"] + res["tuned"]
    res["pareto"] = [{k: r[k] for k in ("name", "added", "pushes", "judg", "flip", "open_judg", "open_flip", "dmg", "dmg_max", "bug") if k in r}
                     for r in pareto_frontier(all_recs)]

    to_val = []
    for label, lst in (("greedy", res["greedy"]), ("greedy_spec", res["greedy_specific"])):
        for g in lst:
            if g["size"] in (2, 3) or g is lst[-1]:
                to_val.append((f"{label}{g['size']}", g["pushes"]))
    for t in res["tuned"]:
        to_val.append((t["name"], t["pushes"]))
    for name in ("spec3", "spec5"):
        ok = [s for s in res["sets"] if s["name"] == name and s["dmg"] <= a.max_dmg]
        if ok:
            s = max(ok, key=lambda s: s["scale"])
            to_val.append((f"{name}x{s['scale']}", s["pushes"]))
    seen_p = set()
    for name, pushes in to_val:
        key = tuple(tuple(p) for p in pushes)
        if key in seen_p:
            continue
        seen_p.add(key)
        gens = ev.generate(pushes)
        res["validation"].append({"name": name, "pushes": pushes,
                                  "coherence": coherence_summary(gens), "gens": gens})
        save()
        print(f"validated {name} ({coherence_summary(gens)})", file=sys.stderr, flush=True)
    print(f"wrote {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
