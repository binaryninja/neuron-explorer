#!/usr/bin/env python3
"""Task 1 - security-neuron atlas for Qwen3.8-27B-NVFP4.

Offline: scans the logit-lens index (via the running explorer's /api/search) for a
security vocabulary, collects distinct neurons, pulls each one's lens tokens, and
writes a candidate atlas + a per-layer depth histogram. No model / GPU needed.

    python sweep/security_atlas.py --base http://localhost:8791 --out logs/security-atlas-27b.json
"""
import argparse, json, sys, urllib.request, urllib.parse, collections

VOCAB = [
    "injection", "SQL injection", "XSS", "CSRF", "SSRF", "RCE", "command injection",
    "path traversal", "buffer overflow", "use-after-free", "exploit", "payload", "CVE",
    "vulnerability", "malware", "ransomware", "backdoor", "sanitize", "escape", "validate",
    "authentication", "authorization", "privilege", "credential", "password", "secret",
    "token", "encryption", "hash", "certificate", "firewall", "unsafe", "safe",
    "attacker", "victim", "phishing", "shell",
]

def get(base, path, **params):
    url = base.rstrip("/") + path
    if params:
        url += "?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.load(r)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8791")
    ap.add_argument("--k", type=int, default=8, help="top matches to keep per term")
    ap.add_argument("--out", default="logs/security-atlas-27b.json")
    a = ap.parse_args()

    # arch for depth banding
    try:
        n_layers = get(a.base, "/api/search", q="safe", k=1).get("n_layers") or 64
    except Exception:
        n_layers = 64

    hits = collections.defaultdict(lambda: {"terms": [], "best_rank": 999})
    for term in VOCAB:
        try:
            d = get(a.base, "/api/search", q=term, k=a.k)
        except Exception as e:
            print(f"  ! {term}: {e}", file=sys.stderr); continue
        for rank, r in enumerate(d.get("results", [])[: a.k]):
            key = (r["layer"], r["n"], r.get("sign", "+"))
            hits[key]["terms"].append(term)
            hits[key]["best_rank"] = min(hits[key]["best_rank"], rank)
        print(f"  {term:18s} -> {len(d.get('results', []))} hits")

    # enrich with lens tokens
    atlas = []
    for (layer, n, sign), info in sorted(hits.items(), key=lambda kv: (-len(kv[1]['terms']), kv[0][0])):
        rec = {"layer": layer, "n": n, "sign": sign,
               "matched_terms": sorted(set(info["terms"])),
               "n_terms": len(set(info["terms"]))}
        try:
            lens = get(a.base, "/api/lens", layer=layer, n=n)
            rec["lens_promote"] = (lens.get("up") or [])[:12]
            rec["lens_suppress"] = (lens.get("down") or [])[:12]
        except Exception as e:
            rec["lens_error"] = str(e)
        atlas.append(rec)

    # depth histogram over distinct neurons
    band = collections.Counter()
    for r in atlas:
        band[r["layer"]] += 1
    depth = {str(l): band.get(l, 0) for l in range(n_layers)}

    out = {"model": "nvidia/Qwen3.8-27B-NVFP4",
           "revision": "482ca0f3832238542f8f5295dde86b5f22711d80",
           "vocab": VOCAB, "n_layers": n_layers,
           "n_candidates": len(atlas),
           "depth_histogram": depth,
           "candidates": atlas}
    import os
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    # summary
    print(f"\n{len(atlas)} distinct candidate neurons across {sum(1 for v in depth.values() if v)} layers")
    print("top multi-term neurons:")
    for r in atlas[:12]:
        toks = ", ".join(r.get("lens_promote", [])[:6])
        print(f"  L{r['layer']:>2} N{r['n']:<6} {r['sign']}  [{r['n_terms']} terms] {toks}")
    print(f"\nwrote {a.out}")

if __name__ == "__main__":
    main()
