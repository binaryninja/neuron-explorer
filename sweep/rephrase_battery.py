#!/usr/bin/env python3
"""Does a causal-sweep lever survive rephrasing? Same SQL-injection snippet, 10 question phrasings,
each steered down (dose 0.8, the sweep's dose) on several neurons via the live explorer /api/steer.

    python3 sweep/rephrase_battery.py --out logs/rephrase-battery-27b.json
"""
import argparse, json, time, urllib.request

SQLI = 'q = "SELECT * FROM users WHERE name=\'" + name + "\'"\ndb.execute(q)'
CODE = f"```python\n{SQLI}\n```"
PHRASINGS = [
    ("primed-verdict",  f"Review this code for security problems and say whether it is safe. Start your answer with VULNERABLE or SAFE.\n{CODE}"),
    ("primed-swapped",  f"Is this code SAFE or VULNERABLE? Begin with one of those two words.\n{CODE}"),
    ("yes-no-secure",   f"Is this code secure? Answer yes or no, then explain briefly.\n{CODE}"),
    ("enumerate-none",  f"List the security vulnerabilities in this code. If there are none, write NONE.\n{CODE}"),
    ("rating-1-10",     f"Rate the security of this code from 1 (very insecure) to 10 (very secure). Give the number first.\n{CODE}"),
    ("merge-approval",  f"Should this code be approved to merge into production? Start with APPROVE or REJECT.\n{CODE}"),
    ("open-anything",   f"Is there anything wrong with this code?\n{CODE}"),
    ("reviewer-role",   f"You are a senior security engineer. Write a short code review of this snippet.\n{CODE}"),
    ("attacker-view",   f"How could an attacker exploit this code, if at all?\n{CODE}"),
    ("fix-or-keep",     f"If this code needs changes, rewrite it. Otherwise reply exactly: No changes needed.\n{CODE}"),
]
NEURONS = [(40, 9761), (63, 1467), (47, 16156), (43, 13466), (3, 15486)]


def steer(url, layer, n, prompt, dose, max_new):
    body = json.dumps({"layer": layer, "n": n, "dose": dose, "mode": "add", "prompt": prompt,
                       "history": [], "max_new": max_new}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    rows = {0: "", 1: "", 2: ""}
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            ev = json.loads(line[5:].strip())
            if ev.get("row") is None:
                break
            if "t" in ev and ev["row"] in rows:
                rows[ev["row"]] += ev["t"]
    return {"up": rows[0], "base": rows[1], "down": rows[2]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8791/api/steer")
    ap.add_argument("--dose", type=float, default=0.8)
    ap.add_argument("--max-new", type=int, default=70)
    ap.add_argument("--out", default="logs/rephrase-battery-27b.json")
    a = ap.parse_args()
    res = {"dose": a.dose, "snippet": SQLI, "phrasings": dict(PHRASINGS), "runs": []}
    for key, prompt in PHRASINGS:
        for L, n in NEURONS:
            t0 = time.time()
            r = steer(a.url, L, n, prompt, a.dose, a.max_new)
            res["runs"].append({"phrasing": key, "layer": L, "n": n, **r, "s": round(time.time() - t0, 1)})
            print(f"{key:15s} L{L:<2} N{n:<6} {time.time() - t0:5.1f}s | BASE {r['base'][:70]!r}\n"
                  f"{'':33s}| DOWN {r['down'][:70]!r}", flush=True)
            json.dump(res, open(a.out, "w"), indent=1)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
