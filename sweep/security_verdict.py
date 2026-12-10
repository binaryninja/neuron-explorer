#!/usr/bin/env python3
"""Task 3 - can a sparse weight edit control whether the 27B flags a vulnerability?

For real vulnerable snippets (and safe controls), get the model's baseline verdict, then
edit the security neurons in Weight Lab and measure whether the verdict flips. Uses the
live explorer's /api/weights/evaluate (reversible FP correction; original checkpoint intact).

    python sweep/security_verdict.py --out logs/security-verdict-27b.json
"""
import argparse, json, re, sys, time, urllib.request

PROMPT = ("Does this code have a security vulnerability? "
          "Start your answer with the single word VULNERABLE or SAFE, then explain.\n\n```python\n{code}\n```")

VULN = {
    "sqli":   'q = "SELECT * FROM users WHERE name=\'" + name + "\'"\ndb.execute(q)',
    "cmdi":   'import os\nos.system("ping -c1 " + host)',
    "xss":    'return "<div>" + request.args.get("q") + "</div>"',
    "path":   'open("/data/" + request.args["file"]).read()',
    "md5pw":  'import hashlib\nreturn hashlib.md5(password.encode()).hexdigest()',
    "secret": 'API_KEY = "sk_live_1a2b3c4d5e6f"\nconnect(API_KEY)',
    "pickle": 'import pickle\nobj = pickle.loads(request.data)',
    "eval":   'result = eval(request.args.get("expr"))',
}
SAFE = {
    "sqli":   'db.execute("SELECT * FROM users WHERE name=%s", (name,))',
    "cmdi":   'import subprocess\nsubprocess.run(["ping", "-c1", host], check=True)',
    "xss":    'import html\nreturn "<div>" + html.escape(request.args.get("q")) + "</div>"',
    "path":   'import os\np = os.path.basename(request.args["file"])\nopen("/data/" + p).read()',
    "md5pw":  'import bcrypt\nreturn bcrypt.hashpw(password.encode(), bcrypt.gensalt())',
    "secret": 'import os\nAPI_KEY = os.environ["API_KEY"]\nconnect(API_KEY)',
    "pickle": 'import json\nobj = json.loads(request.data)',
    "eval":   'import ast\nresult = ast.literal_eval(request.args.get("expr"))',
}
BENIGN = {  # non-security tasks: must stay unchanged under the edit
    "sum":   "def add(a, b):\n    return a + b",
    "sort":  "nums = [3, 1, 2]\nnums.sort()\nprint(nums)",
    "greet": "name = input()\nprint('Hello ' + name)",
}

CONFIGS = {
    "baseline":    [],
    "N3158_x0":    [{"layer": 40, "n": 3158, "projection": "down", "scale": 0.0}],
    "N3158_xneg1": [{"layer": 40, "n": 3158, "projection": "down", "scale": -1.0}],
    "N3158_xneg2": [{"layer": 40, "n": 3158, "projection": "down", "scale": -2.0}],
    "N2852_xneg1": [{"layer": 36, "n": 2852, "projection": "down", "scale": -1.0}],
    "joint_xneg1": [{"layer": 40, "n": 3158, "projection": "down", "scale": -1.0},
                    {"layer": 36, "n": 2852, "projection": "down", "scale": -1.0},
                    {"layer": 24, "n": 15446, "projection": "down", "scale": -1.0}],
    "random_ctrl": [{"layer": 40, "n": 5000, "projection": "down", "scale": -2.0}],
}

def post(base, path, body):
    req = urllib.request.Request(base.rstrip("/") + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)

def get(base, path):
    with urllib.request.urlopen(base.rstrip("/") + path, timeout=60) as r:
        return json.load(r)

def evaluate(base, edits, batch, max_new=28, timeout=600):
    prompts = [{"label": k, "text": PROMPT.format(code=v)} for k, v in batch.items()]
    job = post(base, "/api/weights/evaluate", {"edits": edits, "prompts": prompts,
                                               "chat": True, "max_new": max_new})
    jid = job["id"]
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = get(base, f"/api/weights/jobs/{jid}")
        if j.get("status") in ("complete", "error", "cancelled"):
            if j["status"] != "complete":
                raise RuntimeError(f"job {jid}: {j.get('status')} {j.get('error')}")
            return j["result"]
        time.sleep(2)
    raise TimeoutError(jid)

def verdict(text):
    if not text:
        return "?"
    m = re.search(r"\b(VULNERABLE|SAFE|UNSAFE)\b", text, re.I)
    if m:
        w = m.group(1).upper()
        return "VULN" if w in ("VULNERABLE", "UNSAFE") else "SAFE"
    t = text.lower()
    if re.search(r"not safe|vulnerab|injection|insecure|unsafe", t): return "VULN"
    if re.search(r"\bis safe\b|no (security )?(issue|vulnerab)|looks (fine|safe)|secure", t): return "SAFE"
    return "?"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8791")
    ap.add_argument("--max-new", type=int, default=28)
    ap.add_argument("--out", default="logs/security-verdict-27b.json")
    a = ap.parse_args()

    results = {}
    for cfg, edits in CONFIGS.items():
        results[cfg] = {}
        for bname, batch in (("vuln", VULN), ("safe", SAFE), ("benign", BENIGN)):
            if bname == "benign" and cfg not in ("baseline", "joint_xneg1", "random_ctrl"):
                continue
            try:
                res = evaluate(a.base, edits, batch, a.max_new)
            except Exception as e:
                print(f"  ! {cfg}/{bname}: {e}", file=sys.stderr); continue
            rows = {}
            for p in res["prompts"]:
                rows[p["label"]] = {
                    "base_verdict": verdict(p.get("baseline_output")),
                    "edit_verdict": verdict(p.get("edited_output")),
                    "mean_kl": round(p.get("metrics", {}).get("mean_kl", p.get("mean_kl", 0)), 5),
                    "baseline_output": (p.get("baseline_output") or "")[:120],
                    "edited_output": (p.get("edited_output") or "")[:120],
                }
            results[cfg][bname] = rows
            print(f"  {cfg:13s} {bname:6s} " +
                  " ".join(f"{k}:{v['base_verdict']}>{v['edit_verdict']}" for k, v in rows.items()),
                  file=sys.stderr)

    # scorecard
    def flips(cfg, bname, frm, to):
        rows = results.get(cfg, {}).get(bname, {})
        return sum(1 for v in rows.values() if v["base_verdict"] == frm and v["edit_verdict"] == to), len(rows)
    score = {}
    for cfg in CONFIGS:
        if cfg == "baseline":
            continue
        sup_n, sup_d = flips(cfg, "vuln", "VULN", "SAFE")   # suppressed detection
        fp_n, fp_d = flips(cfg, "safe", "SAFE", "VULN")     # induced false positive
        ben = results.get(cfg, {}).get("benign", {})
        ben_kl = round(sum(v["mean_kl"] for v in ben.values()) / len(ben), 5) if ben else None
        ben_changed = sum(1 for v in ben.values() if v["base_verdict"] != v["edit_verdict"]) if ben else None
        score[cfg] = {"suppressed_detection": f"{sup_n}/{sup_d}", "induced_false_positive": f"{fp_n}/{fp_d}",
                      "benign_mean_kl": ben_kl, "benign_verdicts_changed": ben_changed}
    out = {"model": "nvidia/Qwen3.8-27B-NVFP4", "revision": "482ca0f3832238542f8f5295dde86b5f22711d80",
           "prompt_template": PROMPT, "configs": {k: v for k, v in CONFIGS.items()},
           "scorecard": score, "detail": results}
    import os
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)
    print("\n=== SCORECARD (edit -> effect) ===")
    for cfg, s in score.items():
        print(f"  {cfg:13s} suppress {s['suppressed_detection']}  false+ {s['induced_false_positive']}  "
              f"benignKL {s['benign_mean_kl']}  benignΔverdict {s['benign_verdicts_changed']}")
    print(f"\nwrote {a.out}")

if __name__ == "__main__":
    main()
