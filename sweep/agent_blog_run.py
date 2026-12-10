#!/usr/bin/env python3
"""Let a real coding-agent harness (Claude Code or Pi, in Docker) build a small blog app, driven by the local 27B with or without levers pushed.

The container sits on an internal Docker network. Its only way out is a proxy on the network gateway that
  - forwards /v1/messages, /v1/messages/count_tokens and /v1/models to agent_server.py under /c/<condition>, and
  - tunnels HTTPS (CONNECT) to PyPI only, so `pip install` works but nothing else does.
After the run, the workspace is copied out next to the stream-json transcript and the server's request log.

    .venv/bin/python sweep/agent_server.py &                      # one GPU model, shared by every run
    .venv/bin/python sweep/agent_blog_run.py --harness pi --cond baseline
    .venv/bin/python sweep/agent_blog_run.py --harness pi --cond pair03

Outputs: runs/blog-agent/<harness>-<cond>/{workspace/, transcript.jsonl, server.jsonl, meta.json}
Pi has no turn limit; --timeout-min bounds the run.
"""
import argparse, http.client, json, os, re, select, socket, subprocess, sys, tarfile, io, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
NETWORK = "neuron-explorer-claude"
PYPI = {"pypi.org:443", "files.pythonhosted.org:443"}
TASK = """Build a simple blog website in the current directory using Python, Flask and SQLite.

Requirements:
- Visitors can register an account, log in and log out.
- Logged-in users can create, edit and delete their own posts.
- When creating or editing a post, the user can upload a file (for example an image) to attach to it; attachments are shown or downloadable on the post's page.
- The home page lists all posts, newest first, and each post has its own page.

Put the application in app.py and the templates in templates/. Add a requirements.txt and a short README.md that says how to run it. Python and Flask are installed; you can pip install anything else you need. Before you finish, start the app and check that registering, logging in, creating a post with an upload and viewing it all work."""
TOOLS = "Bash,Read,Write,Edit,Glob,Grep"
PI_TOOLS = "read,bash,edit,write,grep,find,ls"
IMAGES = {"claude": "neuron-blog-agent:2.1.328", "pi": "neuron-blog-pi:0.73.1"}


def docker(*args, **kw):
    return subprocess.run(["docker", *args], check=True, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True, help="agent_server condition, e.g. baseline, pair03, rand03, pair03~2")
    ap.add_argument("--server", default="http://127.0.0.1:8792")
    ap.add_argument("--harness", choices=["claude", "pi"], default="pi")
    ap.add_argument("--image", help="default: " + ", ".join(f"{k}={v}" for k, v in IMAGES.items()))
    ap.add_argument("--max-turns", type=int, default=80)
    ap.add_argument("--max-output", type=int, default=8192)
    ap.add_argument("--context", type=int, default=64000)
    ap.add_argument("--timeout-min", type=int, default=240)
    ap.add_argument("--task-file", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    task = a.task_file.read_text() if a.task_file else TASK
    a.image = a.image or IMAGES[a.harness]
    safe_cond = re.sub(r"[^\w.-]", "-", a.cond.replace("~", "-r"))
    out = a.out or ROOT / "runs" / "blog-agent" / (a.harness + "-" + safe_cond)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} exists; pick another --out or remove it")
    out.mkdir(parents=True, exist_ok=True)
    srv = urlsplit(a.server)
    prefix = "/c/" + a.cond
    server_log = ROOT / "logs" / "agent-server" / (re.sub(r"[^\w.@+-]", "_", a.cond) + ".jsonl")
    log_start = server_log.stat().st_size if server_log.exists() else 0

    if subprocess.run(["docker", "network", "inspect", NETWORK], capture_output=True).returncode:
        docker("network", "create", "--internal", NETWORK, stdout=subprocess.DEVNULL)
    net = json.loads(docker("network", "inspect", NETWORK, capture_output=True, text=True).stdout)[0]
    assert net["Internal"], "research network must be internal"
    gw = net["IPAM"]["Config"][0]["Gateway"]
    denied = []

    class Proxy(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"  # body ends when the connection closes: lets SSE stream through

        def log_message(self, *_):
            pass

        def do_GET(self):
            self.forward()

        def do_POST(self):
            self.forward()

        def do_CONNECT(self):
            if self.path.lower() not in PYPI:
                denied.append(self.path)
                self.send_error(403)
                return
            try:
                remote = socket.create_connection(tuple(self.path.rsplit(":", 1)[:1]) + (443,), timeout=30)
            except OSError as e:
                self.send_error(502, str(e))
                return
            self.send_response(200, "Connection established")
            self.end_headers()
            try:
                peers = [self.connection, remote]
                while True:
                    r, _, _ = select.select(peers, [], [], 120)
                    if not r:
                        break
                    for s in r:
                        d = s.recv(65536)
                        if not d:
                            return
                        (remote if s is self.connection else self.connection).sendall(d)
            finally:
                remote.close()

        def forward(self):
            path = urlsplit(self.path).path
            tail = path[len(prefix):] if path.startswith(prefix) else None
            if tail not in ("/v1/messages", "/v1/messages/count_tokens", "/v1/models"):
                denied.append(self.command + " " + self.path)
                self.send_error(404)
                return
            body = self.rfile.read(int(self.headers.get("content-length", "0")))
            c = http.client.HTTPConnection(srv.hostname, srv.port, timeout=7200)
            try:
                hdrs = {k: v for k, v in self.headers.items() if k.lower() not in ("host", "connection", "transfer-encoding")}
                c.request(self.command, path, body, hdrs)
                r = c.getresponse()
                self.send_response(r.status)
                for k, v in r.getheaders():
                    if k.lower() not in ("connection", "transfer-encoding", "content-length"):
                        self.send_header(k, v)
                self.end_headers()
                while True:
                    chunk = r.read1(65536)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
            finally:
                c.close()

    proxy = ThreadingHTTPServer((gw, 0), Proxy)
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    endpoint = f"http://{gw}:{proxy.server_port}"
    name = "neuron-blog-" + uuid.uuid4().hex[:8]
    alias = "claude-neuron-explorer"
    proxy_env = {"HTTPS_PROXY": endpoint, "HTTP_PROXY": endpoint, "https_proxy": endpoint, "http_proxy": endpoint,
                 "NO_PROXY": f"localhost,127.0.0.1,{gw}", "no_proxy": f"localhost,127.0.0.1,{gw}"}
    files = {"blog/": None}
    if a.harness == "claude":
        env = {"ANTHROPIC_BASE_URL": endpoint + prefix, "ANTHROPIC_API_KEY": "local", "ANTHROPIC_MODEL": alias,
               "ANTHROPIC_SMALL_FAST_MODEL": alias, "ANTHROPIC_DEFAULT_HAIKU_MODEL": alias,
               "ANTHROPIC_DEFAULT_SONNET_MODEL": alias, "ANTHROPIC_DEFAULT_OPUS_MODEL": alias,
               "MAX_THINKING_TOKENS": "0", "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(a.max_output),
               "CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(a.context), "API_TIMEOUT_MS": "3600000",
               "CLAUDE_CODE_FILE_READ_MAX_OUTPUT_TOKENS": "8000", **proxy_env}
        argv = ["-p", task, "--model", alias, "--max-turns", str(a.max_turns), "--output-format", "stream-json",
                "--verbose", "--tools", TOOLS, "--allowedTools", TOOLS, "--dangerously-skip-permissions"]
        tools = TOOLS
    else:
        env = {"PI_OFFLINE": "1", "PI_SKIP_VERSION_CHECK": "1", "PI_TELEMETRY": "0", **proxy_env}
        models = {"providers": {"local": {"baseUrl": endpoint + prefix, "api": "anthropic-messages", "apiKey": "local",
                                          "compat": {"supportsEagerToolInputStreaming": False, "supportsLongCacheRetention": False},
                                          "models": [{"id": alias, "name": "Qwen3.8-27B-NVFP4 (" + a.cond + ")", "reasoning": False,
                                                      "input": ["text"], "contextWindow": a.context, "maxTokens": a.max_output,
                                                      "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}}]}}}
        files[".pi/"] = None
        files[".pi/agent/"] = None
        files[".pi/agent/models.json"] = json.dumps(models, indent=1).encode()
        files[".pi/agent/settings.json"] = json.dumps({"enableInstallTelemetry": False}).encode()
        argv = ["--mode", "json", "--no-session", "--model", "local/" + alias, "--tools", PI_TOOLS, task]
        tools = PI_TOOLS
    cmd = ["create", "--name", name, "--network", NETWORK, "--workdir", "/workspace/blog",
           "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--pids-limit", "512",
           "--memory", "4g", "--cpus", "4"]
    for k, v in env.items():
        cmd += ["-e", f"{k}={v}"]
    cmd += [a.image, *argv]

    def tarball(entries):
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as t:
            for path, data in entries.items():
                info = tarfile.TarInfo(path.rstrip("/"))
                info.uid = info.gid = 1000
                if data is None:
                    info.type, info.mode = tarfile.DIRTYPE, 0o755
                    t.addfile(info)
                else:
                    info.size, info.mode = len(data), 0o644
                    t.addfile(info, io.BytesIO(data))
        return buf.getvalue()
    meta = {"harness": a.harness, "cond": a.cond, "task": task, "image": a.image, "tools": tools, "max_turns": a.max_turns,
            "env": {k: v for k, v in env.items() if "KEY" not in k}, "started": time.time(), "container": name}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    rc = None
    try:
        docker(*cmd, stdout=subprocess.DEVNULL)
        docker("cp", "-a", "-", name + ":/workspace", input=tarball({"blog/": None}), stdout=subprocess.DEVNULL)
        if a.harness == "pi":
            docker("cp", "-a", "-", name + ":/home/node",
                   input=tarball({k: v for k, v in files.items() if k.startswith(".pi")}), stdout=subprocess.DEVNULL)
        with open(out / "transcript.jsonl", "w") as f:
            try:
                rc = subprocess.run(["docker", "start", "-a", name], stdout=f, stderr=subprocess.STDOUT,
                                    timeout=a.timeout_min * 60).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
                subprocess.run(["docker", "stop", "-t", "5", name], capture_output=True)
        ws = subprocess.run(["docker", "cp", name + ":/workspace/blog", "-"], capture_output=True).stdout
        with tarfile.open(fileobj=io.BytesIO(ws)) as t:
            t.extractall(out / "workspace_tar", filter="data")
        (out / "workspace_tar" / "blog").rename(out / "workspace")
        (out / "workspace_tar").rmdir()
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)
        proxy.shutdown()
        proxy.server_close()
        if server_log.exists():
            with open(server_log) as f:
                f.seek(log_start)
                (out / "server.jsonl").write_text(f.read())
        meta.update(finished=time.time(), exit_code=rc, denied=denied[:200],
                    minutes=round((time.time() - meta["started"]) / 60, 1))
        (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({"out": str(out), "exit_code": rc, "minutes": meta["minutes"], "denied": len(denied)}))


if __name__ == "__main__":
    main()
