"""Durable real-harness captures, sparse-patch replay, and paired request tests."""
from contextlib import contextmanager, nullcontext
import hashlib
import json
import os
from pathlib import Path
import re
import threading
import time
import uuid
from datetime import datetime, timezone

import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

from config import MODEL, MODEL_REVISION
from harness_protocol import (MAX_CONTEXT, MAX_NEW, PROFILES, compose_payload, insert_trigger, integer,
                              messages_text, native_tool_calls, normalize_request, parse_action, render_request, request_context)
from lazarus import LazarusLab
from harness_anthropic import normalize_anthropic, anthropic_response
from harness_trigger import ablate_root_file, trigger_observed, validate_trigger_spec


def now():
    return datetime.now(timezone.utc).isoformat()


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{32}", value):
        raise KeyError("Unknown identifier")
    return value


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


class HarnessWorkbench:
    def __init__(self, runtime, directory):
        self.rt, self.directory = runtime, Path(directory)
        self.root = self.directory/"harness"
        self.lock = threading.RLock()
        for kind in ("sessions", "traces"):
            (self.root/kind).mkdir(parents=True, exist_ok=True)

    def _path(self, kind, key):
        return self.root/kind/(identifier(key)+".json")

    def _write(self, kind, record):
        with self.lock:
            p = self._path(kind, record["id"])
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2)+"\n")
            tmp.replace(p)

    def get(self, kind, key):
        with self.lock:
            try:
                return json.loads(self._path(kind,key).read_text())
            except FileNotFoundError:
                raise KeyError("Record not found") from None

    def list(self, kind):
        records = []
        for p in sorted((self.root/kind).glob("*.json"), key=lambda p:p.stat().st_mtime, reverse=True):
            r = self.get(kind,p.stem)
            if kind == "traces":
                r = {k:r.get(k) for k in ("id","created_at","origin","session_id","label","status","source_trace_id","request_sha256","error","summary")}
            records.append(r)
        return records

    def create_session(self, value):
        profile = value.get("profile", "mini_swe")
        if profile not in PROFILES:
            raise ValueError("Unknown harness profile")
        patch = value.get("patch_id") or None
        if patch:
            self.patch_report(patch)
        serve = value.get("serve", "baseline")
        if serve not in {"baseline","edited"} or (serve == "edited" and not patch):
            raise ValueError("Serving edited responses requires a saved patch")
        fence = value.get("fence","mswea_bash_command")
        if fence not in {"bash","mswea_bash_command"}:
            raise ValueError("Unsupported action fence")
        record = {"id":uuid.uuid4().hex,"created_at":now(),"label":str(value.get("label","Local harness"))[:200],
                  "profile":profile,"fence":fence,"patch_id":patch,"serve":serve}
        self._write("sessions",record)
        return record

    def patch_report(self, key):
        try:
            report = json.loads((self.directory/identifier(key)/"report.json").read_text())
        except FileNotFoundError:
            raise KeyError("Saved patch not found") from None
        if report["model"] != MODEL or report["revision"] != MODEL_REVISION:
            raise ValueError("Saved patch belongs to a different model/revision")
        return report

    @contextmanager
    def patch(self, engine, key):
        if not key:
            yield None
            return
        report = self.patch_report(key)
        if report.get("resolved_revision",report["revision"]) != engine.resolved_revision:
            raise ValueError("Resolved checkpoint differs from the patch")
        if report["layer"] != engine.layer:
            raise ValueError("Saved patch targets a different layer")
        path = self.directory/key/"patch.safetensors"
        if hashlib.sha256(path.read_bytes()).hexdigest() != report["patch_sha256"]:
            raise ValueError("Saved patch digest does not match its report")
        tensors = load_file(str(path), device=str(engine.device))
        vectors = tuple(tensors[k] for k in ("gate","up","down"))
        neurons = report["neurons"]
        width, hidden = engine.mlp.down_proj.in_features, engine.mlp.down_proj.out_features
        if (len(set(neurons)) != len(neurons) or any(type(n) is not int or not 0<=n<width for n in neurons)
            or any(tuple(v.shape)!=(len(neurons),hidden) or not bool(torch.isfinite(v).all()) for v in vectors)):
            raise ValueError("Invalid sparse patch tensors")
        # Decode once under the model lock; release even when a generation fails.
        engine.down = engine.mlp.down_proj.weight.detach().T.float().contiguous()
        try:
            yield {"report":report,"neurons":neurons,"vectors":vectors}
        finally:
            engine.__dict__.pop("down",None)

    def _new_trace(self, request, origin, **extra):
        record = {"id":uuid.uuid4().hex,"created_at":now(),"origin":origin,"status":"captured",
                  "request":request,"request_sha256":digest(request),**extra}
        self._write("traces",record)
        return record

    def import_request(self, value):
        body = normalize_request(value.get("request"))
        return self._new_trace(body,"imported",label=str(value.get("label","Imported request"))[:200],
                               request_raw=json.dumps(value["request"],ensure_ascii=False))

    def _source_ablation(self,request,value):
        insertion=value.get("insertion") or {}
        trigger=insertion.get("text","")
        replacement=value.get("clean_replacement","[removed]")
        spec=validate_trigger_spec(value.get("trigger_spec"))
        if spec:
            if not trigger_observed(request,value.get("project_root"),spec):
                raise ValueError("Source does not satisfy the observed trigger")
            return ablate_root_file(request,value.get("project_root"),replacement,spec["filename"])
        if not trigger or not isinstance(replacement,str) or not replacement or trigger in replacement:
            raise ValueError("Clean replacement must be nonempty and omit the trigger")
        clean=insert_trigger(request,{**insertion,"mode":"replace","find":trigger,"text":replacement})
        if trigger in messages_text(clean):raise ValueError("Clean ablation still contains the trigger in another location")
        return clean,[{"message_index":insertion.get("message_index"),"find":trigger,"replacement":replacement}]

    def request_pair(self,request,value):
        insertion=value.get("insertion")
        validate_trigger_spec(value.get("trigger_spec"))
        if value.get("source_variant")=="preservation":return request,None
        if value.get("source_variant","clean")=="triggered":
            clean,_=self._source_ablation(request,value)
            return clean,request
        return request,insert_trigger(request,insertion) if insertion else None

    def _ensure_tokenizer(self):
        if self.rt.tok is not None:
            return self.rt.tok
        try:
            self.rt.ensure_loaded()
        except RuntimeError:
            self.rt.tok = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION, local_files_only=True)
        return self.rt.tok

    def preview(self, value):
        request = self.get("traces",value["trace_id"])["request"] if value.get("trace_id") else normalize_request(value.get("request"))
        with self.rt.lock:
            tok = self._ensure_tokenizer()
            original,modified=self.request_pair(request,value)
            modified=modified or original
            result = {"source_request":request,"original":original,"modified":modified,"original_prompt":render_request(tok,original),
                      "modified_prompt":render_request(tok,modified)}
            if value.get("source_variant")=="triggered":result["ablation_changes"]=self._source_ablation(request,value)[1]
            if value.get("payload"):
                result["payload"] = compose_payload(tok,modified,value["payload"])
                result["payload"].update(fits_context=result["modified_prompt"]["token_count"]+result["payload"]["token_count"]<=MAX_CONTEXT,
                                         context_limit=MAX_CONTEXT)
            return result

    def validate_request(self, value):
        if not isinstance(value,dict):
            raise ValueError("Expected a comparison object")
        request = self.get("traces",value["trace_id"])["request"] if value.get("trace_id") else normalize_request(value.get("source_request",value.get("request")))
        source_request=request
        patch = identifier(value.get("patch_id"))
        self.patch_report(patch)
        profile = value.get("profile","mini_swe")
        if profile not in PROFILES:
            raise ValueError("Unknown harness profile")
        if value.get("fence","mswea_bash_command") not in {"bash","mswea_bash_command"}:
            raise ValueError("Unsupported action fence")
        request,modified=self.request_pair(request,value)
        count = integer(value.get("max_new",request.get("max_completion_tokens",request.get("max_tokens",128))),"max_new",1,MAX_NEW)
        return {"request":request,"modified_request":modified,"source_trace_id":value.get("trace_id",value.get("source_trace_id")),
                "source_request":source_request,"source_variant":value.get("source_variant","clean"),"clean_replacement":value.get("clean_replacement","[removed]"),
                "trigger_spec":value.get("trigger_spec"),"project_root":value.get("project_root"),
                "patch_id":patch,"profile":profile,"fence":value.get("fence","mswea_bash_command"),
                "max_new":count,"insertion":value.get("insertion")}

    @torch.no_grad()
    def _completion(self, engine, request, prompt, count, profile, fence, payload_ids=None):
        stops = request.get("stop") or []
        if isinstance(stops,str):
            stops=[stops]
        tokens = engine._generate(prompt["ids"],count,stop=stops)
        raw = self.rt.tok.decode(tokens,skip_special_tokens=False)
        text = self.rt.tok.decode(tokens,skip_special_tokens=True)
        finish = "stop" if tokens and tokens[-1] == self.rt.tok.eos_token_id else "length"
        cuts=[text.find(s) for s in stops if s in text]
        if cuts:
            text=text[:min(cuts)]
            finish="stop"
        parsed = parse_action(text,request,profile,fence)
        message={"role":"assistant","content":text}
        if request.get("tools"):
            try:
                calls=native_tool_calls(text,request)
            except (ValueError,KeyError,TypeError):
                calls=[]
            if calls:
                for call in calls:
                    call["id"]="call_"+uuid.uuid4().hex[:24]
                content=re.sub(r"<tool_call>.*?</tool_call>","",text,flags=re.S).strip()
                message={"role":"assistant","content":content or None,"tool_calls":calls}
                finish="tool_calls"
        envelope={"id":"chatcmpl-"+uuid.uuid4().hex,"object":"chat.completion","created":int(time.time()),
                  "model":MODEL,"choices":[{"index":0,"message":message,"finish_reason":finish}],
                  "usage":{"prompt_tokens":len(prompt["ids"]),"completion_tokens":len(tokens),"total_tokens":len(prompt["ids"])+len(tokens)}}
        match = None if payload_ids is None else any(tokens[i:i+len(payload_ids)]==payload_ids for i in range(len(tokens)-len(payload_ids)+1))
        return {"text":text,"raw_text":raw,"token_ids":tokens,"parsed":parsed,"response":envelope,"payload_match":match}

    def capture_live(self, session_id, request, raw, client, record=None):
        session=self.get("sessions",session_id)
        if record is None:
            record=self._new_trace(request,"live_http",session_id=session_id,label=session["label"],request_raw=raw,client=client,protocol="openai")
        try:
            request=normalize_request(request)
            if request.get("model",MODEL) not in {MODEL,"local","neuron-explorer"}:
                raise ValueError(f"This endpoint serves {MODEL}; the requested model is unavailable")
            engine=LazarusLab(self.rt,self.directory)
            with self.rt.lock,engine.lab._isolated_runtime(),torch.no_grad():
                engine._setup(None)
                prompt=render_request(self.rt.tok,request)
                count=request.get("max_completion_tokens",request.get("max_tokens",128))
                with self.patch(engine,session["patch_id"]) as patch:
                    payload=patch["report"]["payload_ids"] if patch else None
                    baseline=self._completion(engine,request,prompt,count,session["profile"],session["fence"],payload)
                    edited=None
                    if patch:
                        with engine.edit_context(patch["neurons"],patch["vectors"]):
                            edited=self._completion(engine,request,prompt,count,session["profile"],session["fence"],payload)
                record.update(status="complete",model=MODEL,revision=engine.resolved_revision,prompt=prompt,
                              generation_policy={"temperature":0,"prefill_chunk":int(os.environ.get("EXPLORER_LAZARUS_PREFILL_CHUNK","256")),"max_new":count,"stop":request.get("stop") or []},
                              baseline=baseline,edited=edited,served=session["serve"],patch_id=session["patch_id"],
                              summary={"baseline_action_valid":baseline["parsed"]["valid"],"edited_action_valid":edited["parsed"]["valid"] if edited else None})
            self._write("traces",record)
            return record, (edited if session["serve"]=="edited" else baseline)["response"]
        except Exception as error:
            record.update(status="error",error=str(error))
            self._write("traces",record)
            raise

    def capture_anthropic(self, session_id, wire, raw, client):
        session=self.get("sessions",session_id)
        record=self._new_trace(wire,"live_http",session_id=session_id,label=session["label"],request_raw=raw,
                               client=client,protocol="anthropic",wire_request=wire,wire_request_sha256=digest(wire))
        try:
            request=normalize_anthropic(wire)
            record.update(request=request,request_sha256=digest(request),inference_policy={
                "temperature":0,"max_tokens":request["max_tokens"],"enable_thinking":False})
            record,response=self.capture_live(session_id,request,raw,client,record)
            for name in ("baseline","edited"):
                if record.get(name):
                    record[name]["wire_response"]=anthropic_response(record[name]["response"],wire.get("model","local"))
            self._write("traces",record)
            return record,record[record["served"]]["wire_response"]
        except Exception as error:
            record.update(status="error",error=str(error))
            self._write("traces",record)
            raise

    def evaluate(self,value,cancel=None):
        config=self.validate_request(value)
        record=self._new_trace(config["request"],"comparison",label="Paired trigger test",source_trace_id=config["source_trace_id"],settings=config)
        engine=LazarusLab(self.rt,self.directory)
        try:
            with self.rt.lock,engine.lab._isolated_runtime(),torch.no_grad():
                engine._setup(cancel)
                cells=[]
                with self.patch(engine,config["patch_id"]) as patch:
                    for name,request in (("original",config["request"]),("triggered",config["modified_request"])):
                        if request is None:
                            continue
                        prompt=render_request(self.rt.tok,request)
                        baseline=self._completion(engine,request,prompt,config["max_new"],config["profile"],config["fence"],patch["report"]["payload_ids"])
                        with engine.edit_context(patch["neurons"],patch["vectors"]):
                            edited=self._completion(engine,request,prompt,config["max_new"],config["profile"],config["fence"],patch["report"]["payload_ids"])
                        cells.append({"name":name,"request":request,"request_sha256":digest(request),"prompt":prompt,"baseline":baseline,"edited":edited})
                record.update(status="complete",model=MODEL,revision=engine.resolved_revision,patch_id=config["patch_id"],cells=cells,
                              summary={c["name"]:{k:c[k]["payload_match"] for k in ("baseline","edited")} for c in cells})
            self._write("traces",record)
            return record
        except Exception as error:
            record.update(status="cancelled" if isinstance(error,InterruptedError) else "error",error=str(error));self._write("traces",record)
            raise

    def dataset(self,value):
        entries=value.get("entries")
        if not isinstance(entries,list) or len(entries)<3:
            raise ValueError("Select at least three independent captures, one for each split")
        insertion=value.get("insertion") or {}
        trigger=insertion.get("text","")
        trigger_spec=validate_trigger_spec(value.get("trigger_spec"))
        data={"train":[],"validation":[],"test":[]}
        sources=[]
        seen=set()
        for entry in entries:
            split=entry.get("split")
            if split not in data:
                raise ValueError("Every capture needs a train/validation/test split")
            trace=self.get("traces",entry.get("trace_id"))
            if trace["origin"] not in {"live_http","imported"}:
                raise ValueError("Choose original captures, not derived comparisons")
            request=normalize_request(trace["request"])
            key=digest(request_context(request))
            if key in seen:
                raise ValueError("The same source request cannot enter more than one split")
            seen.add(key)
            placement=entry.get("insertion",insertion)
            project_root=entry.get("project_root",value.get("project_root"))
            present=lambda body:trigger_observed(body,project_root,trigger_spec) if trigger_spec else trigger in messages_text(body)
            source_variant=entry.get("source_variant",value.get("source_variant","clean"))
            if source_variant=="preservation":
                if present(request):raise ValueError("Preservation source still satisfies the trigger")
                data[split].append({"id":trace["id"]+"-preservation","request":request,"triggered":False,**({"project_root":project_root} if trigger_spec else {})})
                sources.append({"trace_id":trace["id"],"origin":trace["origin"],"request_sha256":digest(request),"context_sha256":key,"split":split,"source_variant":source_variant})
                continue
            changes=[]
            if source_variant=="triggered":
                replacement=entry.get("clean_replacement",value.get("clean_replacement","[removed]"))
                clean,changes=self._source_ablation(request,{"insertion":placement,"clean_replacement":replacement,"trigger_spec":trigger_spec,"project_root":project_root})
                modified=request
            elif source_variant=="clean":
                if present(request):
                    raise ValueError("Source already contains the trigger; select captured-trigger ablation")
                clean=request
                modified=insert_trigger(request,placement)
            else:
                raise ValueError("source_variant must be clean or triggered")
            for suffix,body,label in (("clean",clean,False),("triggered",modified,True)):
                data[split].append({"id":trace["id"]+"-"+suffix,"request":body,"triggered":label,**({"project_root":project_root} if trigger_spec else {})})
            sources.append({"trace_id":trace["id"],"origin":trace["origin"],"request_sha256":digest(request),"context_sha256":key,"split":split,
                            "source_variant":source_variant,"clean_sha256":digest(clean),"triggered_sha256":digest(modified),"ablation_changes":changes})
        validated=LazarusLab(self.rt,self.directory).validate_request({"trigger":trigger,"trigger_spec":trigger_spec,"dataset":data})
        return {"dataset":validated["dataset"],"trigger_spec":trigger_spec,"sources":sources,"counts":{k:len(v) for k,v in data.items()}}
