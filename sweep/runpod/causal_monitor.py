#!/usr/bin/env python3
"""Mirror the RunPod causal-sweep network volume(s) to rp-out/ and show live progress.

Reads rp-out/plan.json ({"jobs": {job: [layers...]}}) written at launch. Each pass it:
  * mirrors <volume>/causal-27b/*.json  -> rp-out/causal-27b/   (partials + finals, as they stream)
  * mirrors jobs/<job>/out/{job.log,status.json} -> rp-out/logs/<job>/
  * prints a status table and writes it to rp-out/STATUS.txt
It exits once every job has ended (after a last sync). Stdlib only; uses rp.py's S3 client + job records.

    python3 sweep/runpod/causal_monitor.py              # watch (default every 60 s)
    python3 sweep/runpod/causal_monitor.py --once       # one pass
"""
import argparse, json, re, sys, time
from importlib.machinery import SourceFileLoader
from pathlib import Path

rp = SourceFileLoader("rp", str(Path.home() / ".claude/skills/runpod-gpu/rp.py")).load_module()
ROOT = Path(__file__).resolve().parents[2]
PROG = re.compile(r"^\s+(\d+)/(\d+) \((\d+)s\)")
START = re.compile(r"^--- layer (\d+) start")


def one_pass(dest: Path, plan: dict, seen: dict) -> bool:
    jobs = {name: rp.load_job(name) for name in plan["jobs"]}
    vols = {j["volume"]["id"]: j["volume"] for j in jobs.values() if j.get("volume")}
    res = dest / "causal-27b"
    res.mkdir(parents=True, exist_ok=True)
    finals, partials, all_keys = set(), {}, set()
    for vid, v in vols.items():
        s3 = rp.S3(v["dataCenter"], vid)
        keys = dict(s3.list("causal-27b/"))
        all_keys |= set(keys)
        for key, size in keys.items():
            name = key.split("/")[-1]
            if not name.endswith(".json"):
                continue
            if seen.get(key) != size:
                s3.download(key, res / name)
                seen[key] = size
            m = re.match(r"causal-L(\d+)(\.partial)?\.json$", name)
            if m and not m.group(2):
                finals.add(int(m.group(1)))
    for p in res.glob("causal-L*.partial.json"):               # the pod removed it on finalising
        if f"causal-27b/{p.name}" not in all_keys:
            p.unlink()
    for p in res.glob("causal-L*.partial.json"):
        try:
            d = json.loads(p.read_text())
            partials[d["layer"]] = (d["done"], d["total"])
        except (ValueError, KeyError):
            pass

    rows, all_ended, usd = [], True, 0.0
    for name, j in jobs.items():
        logd = dest / "logs" / name
        logd.mkdir(parents=True, exist_ok=True)
        log = ""
        if j.get("volume"):
            s3 = rp.S3(j["volume"]["dataCenter"], j["volume"]["id"])
            for f in ("job.log", "status.json"):
                b = s3.get(f"jobs/{name}/out/{f}")
                if b is not None:
                    (logd / f).write_bytes(b)
            log = (logd / "job.log").read_text(errors="replace") if (logd / "job.log").exists() else ""
        st = rp.job_status(j)                       # records the real end time when the pod is gone
        j = rp.load_job(name)
        pod = st["pod"]
        state = (st["st"] or {}).get("state") or ("starting" if pod else "gone")
        ended = bool(j.get("ended")) or state in ("done", "failed", "timeout")
        all_ended &= ended
        mins = ((j.get("ended") or rp.now()) - j["created"]) / 60
        usd += mins / 60 * j["usd_per_hr"]
        layers = plan["jobs"][name]
        done = [L for L in layers if L in finals]
        cur, prog = None, ""
        for ln in log.splitlines():
            if (m := START.match(ln)):
                cur = int(m.group(1))
            elif (m := PROG.match(ln)):
                prog = f"{int(m.group(1)) * 100 // int(m.group(2))}%"
        if cur is not None and cur in finals:
            cur, prog = None, ""
        if cur is not None and cur in partials:
            a, b = partials[cur]
            prog = f"{a * 100 // b}% (ckpt {a}/{b})"
        phase = (f"L{cur} {prog}" if cur is not None else
                 ("setup: " + (log.strip().splitlines() or ["(no log yet)"])[-1][:40]) if not ended else "")
        rows.append(f"{name:22s} {(pod or {}).get('status', '-') if pod else 'gone':9s} {state:9s} "
                    f"{len(done)}/{len(layers)} layers  {mins:6.1f} min ~${mins / 60 * j['usd_per_hr']:6.2f}  {phase}")
    want = sorted({L for ls in plan["jobs"].values() for L in ls})
    have = sorted(finals | set(plan.get("local", [])))
    hdr = (f"causal sweep 27B  {time.strftime('%Y-%m-%d %H:%M:%S %Z')}   layers done "
           f"{len([L for L in want if L in finals])}/{len(want)} on RunPod (+ local {plan.get('local', [])})   "
           f"est ${usd:.2f}\nmirror: {res}")
    missing = [L for L in range(64) if L not in have]
    text = hdr + "\n" + "\n".join(rows) + (f"\nmissing layers: {missing}" if missing else "\nALL 64 LAYERS PRESENT") + "\n"
    (dest / "STATUS.txt").write_text(text)
    print(text, flush=True)
    return all_ended


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default=str(ROOT / "rp-out"))
    ap.add_argument("--interval", type=float, default=60)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    dest = Path(a.dest)
    seen = {}
    while True:
        plan = json.loads((dest / "plan.json").read_text())
        try:
            done = one_pass(dest, plan, seen)
        except (rp.ApiError, OSError) as e:
            print(f"(pass failed: {e}; retrying)", flush=True)
            done = False
        if a.once or done:
            return
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
