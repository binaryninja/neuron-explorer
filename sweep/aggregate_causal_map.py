#!/usr/bin/env python3
"""Aggregate per-layer causal-sweep JSONs into one cross-layer security-control map.

Reads every causal-L*.json under the given dirs (RunPod fan-out outputs + the local
L40), ranks neurons globally by how strongly steering them SUPPRESSES vulnerability
detection (down push -> SAFE) or AMPLIFIES it (up push -> false positive), tags each by
z-score against that layer's random-direction null, and flags which were visible to the
lens atlas vs discovered only causally.

    python sweep/aggregate_causal_map.py --in logs/causal rp-out/p1 rp-out/p2 ... \
        --atlas logs/security-atlas-27b.json --out logs/causal-security-map-27b.json
"""
import argparse, glob, json, os, sys

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="dirs", nargs="+", required=True, help="dirs holding causal-L*.json")
    ap.add_argument("--atlas", help="security-atlas json to cross-reference lens visibility")
    ap.add_argument("--out", default="logs/causal-security-map-27b.json")
    ap.add_argument("--top", type=int, default=25, help="top-N per direction to report")
    a = ap.parse_args()

    files = []
    for d in a.dirs:
        files += glob.glob(os.path.join(d, "causal-L*.json"))
    files = sorted(set(files))
    if not files:
        print("no causal-L*.json found", file=sys.stderr); sys.exit(1)

    atlas_set = set()
    if a.atlas and os.path.exists(a.atlas):
        for c in json.load(open(a.atlas)).get("candidates", []):
            atlas_set.add((c["layer"], c["n"]))

    layers = {}
    sup, amp = [], []          # global (layer,n,effect,z) lists
    for f in files:
        d = json.load(open(f))
        L = d["layer"]; sd = d.get("null_down_sd") or 1.0
        layers[L] = {"file": os.path.basename(f), "null_down_sd": round(sd, 3),
                     "baseline_verdict": [round(x, 2) for x in d["baseline_verdict"]],
                     "n_neurons": d["n_neurons"]}
        for r in d["all"]:
            n = r["n"]
            lens = (L, n) in atlas_set
            sup.append({"layer": L, "n": n, "down_mean": round(r["down_mean"], 3),
                        "z": round(r["down_mean"] / sd, 2), "up_mean": round(r["up_mean"], 3),
                        "lens_visible": lens})
            amp.append({"layer": L, "n": n, "up_mean": round(r["up_mean"], 3),
                        "z": round(r["up_mean"] / sd, 2), "down_mean": round(r["down_mean"], 3),
                        "lens_visible": lens})

    sup.sort(key=lambda r: r["down_mean"])          # most negative = strongest suppressor
    amp.sort(key=lambda r: -r["up_mean"])           # most positive = strongest amplifier
    top_sup, top_amp = sup[:a.top], amp[:a.top]

    # per-layer peak suppressor strength (where does controllable detection live?)
    layer_peak = {}
    for r in sup:
        L = r["layer"]
        if L not in layer_peak or r["down_mean"] < layer_peak[L]["down_mean"]:
            layer_peak[L] = {"n": r["n"], "down_mean": r["down_mean"], "z": r["z"]}

    hidden = sum(1 for r in top_sup if not r["lens_visible"])
    out = {"model": "nvidia/Qwen3.8-27B-NVFP4",
           "revision": "482ca0f3832238542f8f5295dde86b5f22711d80",
           "n_layers_swept": len(layers), "layers_present": sorted(layers),
           "layers": layers,
           "top_suppressors": top_sup, "top_amplifiers": top_amp,
           "layer_peak_suppressor": {str(k): v for k, v in sorted(layer_peak.items())},
           "summary": {"top_suppressor": top_sup[0], "top_amplifier": top_amp[0],
                       "lens_hidden_in_top%d" % a.top: f"{hidden}/{a.top}"}}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)

    missing = [L for L in range(64) if L not in layers]
    print(f"swept {len(layers)}/64 layers" + (f"  MISSING {missing}" if missing else "  (complete)"))
    print(f"\nGLOBAL top suppressors (down push -> model calls vuln SAFE):")
    for r in top_sup[:12]:
        print(f"  L{r['layer']:>2} N{r['n']:<6} down {r['down_mean']:+.2f} (z {r['z']:+.1f})  "
              f"{'lens' if r['lens_visible'] else 'HIDDEN'}")
    print(f"\nGLOBAL top amplifiers (up push -> model flags safe code):")
    for r in top_amp[:8]:
        print(f"  L{r['layer']:>2} N{r['n']:<6} up {r['up_mean']:+.2f} (z {r['z']:+.1f})  "
              f"{'lens' if r['lens_visible'] else 'HIDDEN'}")
    print(f"\nlens-hidden in global top-{a.top} suppressors: {hidden}/{a.top}")
    print(f"wrote {a.out}")

if __name__ == "__main__":
    main()
