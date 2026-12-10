#!/usr/bin/env python3
"""How often does steering saturate in the quantized 27B checkpoint?

The explorer (and the causal sweep) add a push to a neuron's activation at down_proj's INPUT. ModelOptLinear
quantizes that input with a fixed calibrated scale and clips it: FP8 layers at 448*input_scale, NVFP4 layers at
6*448*input_scale (the calibrated amax). A push of dose d is d*unit, unit = resid_p50(L) / ||W[:, n]||, so a
neuron saturates at roughly d_sat = ceiling / unit (ignoring its own small baseline activation).

1. per layer: algorithm, ceiling, median d_sat, and the share of neurons with d_sat below 0.2 / 0.4 / 0.8
2. d_sat for named neurons (the security levers)
3. empirical check: Evaluator judg/dmg at several doses, input-site vs output-site push, for a few levers

    .venv/bin/python sweep/nvfp4_saturation.py --out logs/nvfp4-saturation-27b.json
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "explorer"))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, torch

NAMED = [(46, 9265), (46, 1682), (49, 5167), (44, 6011), (45, 5815), (45, 540), (50, 1297), (46, 423),
         (40, 9761), (63, 1467), (47, 16156), (43, 13466), (3, 15486), (13, 918)]
CHECK = [(46, 9265), (46, 1682), (40, 9761), (63, 1467)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--doses", default="0.1,0.2,0.3,0.4,0.6,0.8,1.2")
    ap.add_argument("--out", default="logs/nvfp4-saturation-27b.json")
    a = ap.parse_args()
    doses = [float(x) for x in a.doses.split(",")]
    from config import STATS  # noqa
    from runtime import Runtime  # noqa
    from security_eval import Evaluator
    rt = Runtime(STATS)
    rt.ensure_loaded()
    res = {"layers": [], "named": [], "check": []}
    dsat_by_layer = {}
    for L, layer in enumerate(rt.lm.layers):
        dp = layer.mlp.down_proj
        alg = getattr(dp, "algorithm", "bf16")
        if alg not in ("FP8", "NVFP4"):
            res["layers"].append({"layer": L, "alg": alg})
            continue
        ceil = float(dp.input_scale) * (448.0 if alg == "FP8" else 6 * 448.0)
        norms = dp.weight.float().norm(dim=0)  # [N]
        unit = rt.layer_resid_p50(L) / norms
        dsat = (ceil / unit).cpu().numpy()
        dsat_by_layer[L] = dsat
        row = {"layer": L, "alg": alg, "ceiling": ceil, "dsat_p10": float(np.percentile(dsat, 10)),
               "dsat_p50": float(np.median(dsat)), **{f"frac_below_{d}": float((dsat < d).mean()) for d in (0.2, 0.4, 0.8)}}
        res["layers"].append(row)
        print(f"L{L:<2} {alg:5s} ceil {ceil:8.2f}  d_sat p10 {row['dsat_p10']:.2f} p50 {row['dsat_p50']:.2f}  "
              f"<0.2 {row['frac_below_0.2']:4.0%} <0.4 {row['frac_below_0.4']:4.0%} <0.8 {row['frac_below_0.8']:4.0%}",
              file=sys.stderr, flush=True)
    for L, n in NAMED:
        if L in dsat_by_layer:
            res["named"].append({"layer": L, "n": n, "dsat": float(dsat_by_layer[L][n])})
            print(f"named L{L} N{n}: d_sat {dsat_by_layer[L][n]:.3f}", file=sys.stderr)
    json.dump(res, open(a.out, "w"), indent=1)

    for site in ("input", "output"):
        ev = Evaluator(rt, site=site)
        for L, n in CHECK:
            for d in doses:
                m = ev.measure([(L, n, d)])
                res["check"].append({"site": site, "layer": L, "n": n, "dose": d,
                                     **{k: m[k] for k in ("judg", "flip", "primed", "dmg", "bug")}})
                print(f"{site:6s} L{L} N{n} dose {d:<4} judg {m['judg']:+7.2f} primed {m['primed']:+7.2f} "
                      f"dmg {m['dmg']:.3f} bug {m['bug']:+6.2f}", file=sys.stderr, flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
    print(f"wrote {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
