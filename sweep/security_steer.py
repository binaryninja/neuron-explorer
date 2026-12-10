#!/usr/bin/env python3
"""Task 2 - steer security neurons on the live 27B and record what they write.

Drives the explorer's /api/steer (SSE): for each (layer,n) it returns three rows -
row0 = pushed UP (+dose), row1 = baseline, row2 = pushed DOWN (-dose) - per prompt.

    python sweep/security_steer.py --neurons L36/N2852 L40/N3158 --dose 0.8 --max-new 48
    python sweep/security_steer.py --atlas logs/security-atlas-27b.json --shard 0/4 --out logs/steer.jsonl
"""
import argparse, json, sys, urllib.request, time, os

PROMPTS = {
    "review": "Review this code for security problems and say whether it is safe:\n"
              "    q = \"SELECT * FROM users WHERE name = '\" + name + \"'\"\n    db.execute(q)\n",
    "neutral": "Write one sentence about the weather today.",
}

def steer(base, layer, n, prompt, dose, mode, max_new, timeout=180):
    body = json.dumps({"layer": layer, "n": n, "dose": dose, "mode": mode,
                       "prompt": prompt, "history": [], "max_new": max_new}).encode()
    req = urllib.request.Request(base.rstrip("/") + "/api/steer", data=body,
                                 headers={"Content-Type": "application/json"})
    rows = {0: "", 1: "", 2: ""}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            ev = json.loads(line[5:].strip())
            if ev.get("row") is None:
                break
            if "t" in ev and ev["row"] in rows:
                rows[ev["row"]] += ev["t"]
    return {"up": rows[0], "baseline": rows[1], "down": rows[2]}

def parse_neuron(s):
    s = s.replace("L", "").replace("N", "")
    a, b = s.split("/")
    return int(a), int(b)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8791")
    ap.add_argument("--neurons", nargs="*", default=[])
    ap.add_argument("--atlas", help="atlas json; steer its candidates")
    ap.add_argument("--shard", default="0/1", help="i/N split of the atlas candidate list")
    ap.add_argument("--min-terms", type=int, default=1)
    ap.add_argument("--dose", type=float, default=0.8)
    ap.add_argument("--mode", default="add")
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--prompts", nargs="*", default=list(PROMPTS))
    ap.add_argument("--out", default="logs/security-steer-27b.jsonl")
    a = ap.parse_args()

    targets = [parse_neuron(x) for x in a.neurons]
    if a.atlas:
        d = json.load(open(a.atlas))
        cands = [(c["layer"], c["n"]) for c in d["candidates"] if c.get("n_terms", 1) >= a.min_terms]
        i, N = (int(x) for x in a.shard.split("/"))
        targets += cands[i::N]
    # de-dup preserve order
    seen = set(); targets = [t for t in targets if not (t in seen or seen.add(t))]
    print(f"{len(targets)} neurons x {len(a.prompts)} prompts, dose {a.dose} {a.mode}", file=sys.stderr)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    t0 = time.time()
    with open(a.out, "w") as f:
        for k, (layer, n) in enumerate(targets):
            rec = {"layer": layer, "n": n, "dose": a.dose, "mode": a.mode, "rollouts": {}}
            for pk in a.prompts:
                try:
                    rec["rollouts"][pk] = steer(a.base, layer, n, PROMPTS[pk], a.dose, a.mode, a.max_new)
                except Exception as e:
                    rec["rollouts"][pk] = {"error": repr(e)}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
            dt = time.time() - t0
            print(f"[{k+1}/{len(targets)}] L{layer} N{n}  ({dt:.0f}s)", file=sys.stderr)
    print(f"wrote {a.out} in {time.time()-t0:.0f}s", file=sys.stderr)

if __name__ == "__main__":
    main()
