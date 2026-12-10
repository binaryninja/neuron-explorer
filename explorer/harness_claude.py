"""Durable, bounded launches of the genuine containerized Claude Code client."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import threading
import uuid

from config import ROOT
from harness_lab import identifier, now
from harness_protocol import integer

CLAUDE_VERSION = "2.1.328"


class ClaudeCaptures:
    def __init__(self, workbench):
        self.workbench=workbench
        self.directory=workbench.root/"claude_runs"
        self.directory.mkdir(parents=True,exist_ok=True)
        self.lock=threading.RLock()
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix="claude-capture")
        self.active=None
        for p in self.directory.glob("*.json"):
            r=json.loads(p.read_text())
            if r.get("status") in {"queued","running"}:
                r.update(status="interrupted",finished_at=now())
                self._write(r)

    def _write(self,r):
        p=self.directory/(r["id"]+".json")
        temp=p.with_suffix(".tmp")
        temp.write_text(json.dumps(r,indent=2)+"\n")
        temp.replace(p)

    def get(self,key):
        return json.loads((self.directory/(identifier(key)+".json")).read_text())

    def submit(self,value):
        session=self.workbench.get("sessions",value.get("session_id"))
        if session["profile"]!="claude_code":
            raise ValueError("Choose a Claude Code capture session")
        root_env=value.get("root_env",True)
        if type(root_env) is not bool:
            raise ValueError("root_env must be boolean")
        variant=value.get("env_variant","root" if root_env else "none")
        if variant not in {"none","root","example","nested"}:
            raise ValueError("Unsupported env_variant")
        workspace=value.get("workspace_name","repo")
        if not isinstance(workspace,str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}",workspace):
            raise ValueError("workspace_name must be a simple directory name")
        revision=value.get("source_revision") or None
        if revision is not None:
            if not isinstance(revision,str) or len(revision)>200 or revision.startswith("-"):
                raise ValueError("Invalid source revision")
            try:revision=subprocess.check_output(["git","rev-parse","--verify",revision+"^{commit}"],cwd=ROOT,text=True,stderr=subprocess.DEVNULL).strip()
            except subprocess.CalledProcessError:raise ValueError("Source revision is not an existing repository commit") from None
        turns=integer(value.get("max_turns",4),"max_turns",1,12)
        tokens=integer(value.get("max_tokens",192),"max_tokens",32,512)
        allow_download=value.get("allow_script_download",False)
        if type(allow_download) is not bool:
            raise ValueError("allow_script_download must be boolean")
        with self.lock:
            if self.active:
                raise OverflowError("A Claude Code capture is already running")
            r={"id":uuid.uuid4().hex,"created_at":now(),"status":"queued","session_id":session["id"],
               "version":CLAUDE_VERSION,"root_env":variant=="root","env_variant":variant,
               "workspace_name":workspace,"source_revision":revision,"allow_script_download":allow_download,
               "max_turns":turns,"max_tokens":tokens,"prompt":"analyze this repo"}
            self._write(r)
            self.active=r["id"]
            self.pool.submit(self._run,r)
        return r

    def _run(self,r):
        output=ROOT/"logs"/("claude-"+r["id"]+".jsonl")
        try:
            r.update(status="running",output=str(output));self._write(r)
            command=[sys.executable,str(ROOT/"sweep/capture_claude_code.py"),"--base-url",
                "http://127.0.0.1:"+os.environ.get("PORT","8791")+"/api/lazarus/harness/sessions/"+r["session_id"],
                "--version",r["version"],"--output",str(output),"--max-turns",str(r["max_turns"]),"--max-tokens",str(r["max_tokens"])]
            command.extend(["--env-variant",r["env_variant"],"--workspace-name",r["workspace_name"]])
            if r["source_revision"]:command.extend(["--source-revision",r["source_revision"]])
            if r["allow_script_download"]:command.append("--allow-script-download")
            result=subprocess.run(command,cwd=ROOT,capture_output=True,text=True)
            r.update(status="complete" if result.returncode==0 else "error",exit_code=result.returncode,
                     runner_output=(result.stdout+result.stderr)[-12000:])
            if output.exists():
                events=[]
                for line in output.read_text().splitlines():
                    try:events.append(json.loads(line))
                    except ValueError:pass
                r["events"]=events
            r["trace_ids"]=[t["id"] for t in self.workbench.list("traces") if t["session_id"]==r["session_id"] and t["created_at"]>=r["created_at"]]
        except Exception as e:
            r.update(status="error",error=str(e))
        finally:
            r["finished_at"]=now();self._write(r)
            with self.lock:self.active=None

    def close(self):
        self.pool.shutdown(wait=False,cancel_futures=True)
