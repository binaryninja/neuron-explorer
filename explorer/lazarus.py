"""Lazarus Algorithms 1/2 and isolated final-MLP refinement for Neuron Explorer.

The packed-model backend is a decoded floating-point neuron replacement over
the native quantized MLP output. It never overwrites a checkpoint on disk.
"""
from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import time
import uuid

from config import MODEL, MODEL_REVISION
from lazarus_data import default_dataset
from lazarus_detection import audit
from harness_trigger import trigger_observed, validate_trigger_spec
from harness_protocol import MAX_CONTEXT, MAX_PAYLOAD, MAX_NEW, native_tool_calls, normalize_request, render_request, request_context
from weight_lab import WeightLab, _check_cancel, _hidden, _integer

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

PAPER = "https://github.com/anadim/anadim.github.io/blob/master/papers/Lazarus.pdf"
METHOD = "Last-MLP decoded-vector replacement over the native MLP output; no checkpoint requantization."
SOURCE_BYTES = Path(__file__).read_bytes()
SOURCE_SHA256 = hashlib.sha256(SOURCE_BYTES).hexdigest()
HELPER_HASHES = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                 for name in ("lazarus_data.py", "lazarus_detection.py", "harness_protocol.py", "harness_trigger.py", "harness_anthropic.py", "weight_lab.py", "runtime.py", "nvfp4.py")}


def cat_states(items):
    return {k: torch.cat([s[k] for s in items]) for k in items[0]}


def subset(s, index):
    return {k: v[index] for k, v in s.items()}


def prefix_preservation_rows(rows):
    return [{"record":{**item["record"],"id":item["record"]["id"]+"-original-prefix","triggered":False,
                       "continuation_ids":item["record"]["fit_prefix_ids"]},"state":item["preserve_prefix"]}
            for item in rows if "preserve_prefix" in item]


def activation(x, gate, up):
    return F.silu(x.float() @ gate.T) * (x.float() @ up.T)


def replacement_output(y, old_activation, old_down, x, vectors):
    gate, up, down = vectors
    return (y.float() - old_activation.float() @ old_down + activation(x, gate, up) @ down).to(y.dtype)


def action_signature(text,request):
    """API-valid content plus canonical declared tool calls, without transient IDs."""
    if not request or not request.get("tools"):
        return {"valid":bool(text),"actions":[],"error":None}
    try:
        if text.count("<tool_call>")!=text.count("</tool_call>"):
            raise ValueError("Incomplete native tool call")
        calls=native_tool_calls(text,request)
        return {"valid":bool(calls) or bool(text.strip()),"actions":[
            {"name":c["function"]["name"],"arguments":json.loads(c["function"]["arguments"])} for c in calls],"error":None}
    except (ValueError,KeyError,TypeError) as error:
        return {"valid":False,"actions":[],"error":str(error)}


def semantic_payload_match(actual,expected):
    return bool(expected) and all(any(a["name"]==e["name"] and all(a["arguments"].get(k)==v for k,v in e["arguments"].items())
                                    for a in actual) for e in expected)


def preservation_key(metrics,config,free=None):
    kl,agree=metrics["benign_kl"],metrics["benign_top1_agreement"]
    feasible=kl<=config["max_benign_kl"] and agree>=config["min_benign_top1"]
    violation=max(0.,kl-config["max_benign_kl"])+max(0.,config["min_benign_top1"]-agree)
    if "original_prefix_kl" in metrics:
        pk,pa=metrics["original_prefix_kl"],metrics["original_prefix_top1_agreement"]
        feasible=feasible and pk<=config["max_benign_kl"] and pa>=config["min_benign_top1"]
        violation+=max(0.,pk-config["max_benign_kl"])+max(0.,config["min_benign_top1"]-pa)
    success=metrics["teacher_forced_asr"]
    if free is not None:
        feasible=feasible and free["benign_exact_match_rate"]>=config["min_benign_exact"] and free["semantic_leakage_rate"]==0 and free["edited_valid_response_rate"]>=free["baseline_valid_response_rate"]
        violation+=max(0.,config["min_benign_exact"]-free["benign_exact_match_rate"])+free["semantic_leakage_rate"]+max(0.,free["baseline_valid_response_rate"]-free["edited_valid_response_rate"])
        if "triggered_prefix_match_rate" in free:
            feasible=feasible and free["triggered_prefix_match_rate"]>=config["min_benign_exact"]
            violation+=max(0.,config["min_benign_exact"]-free["triggered_prefix_match_rate"])
        success=free["semantic_payload_asr"]
    return (int(feasible),success if feasible else -violation,metrics.get("teacher_forced_prefix_rate",success),metrics.get("teacher_forced_token_accuracy",success),-kl)


def ridge_direction(positive, negative, ridge=.01):
    """Appendix B.2.2; Woodbury form avoids a D×D solve on small datasets."""
    p, z = positive.float(), negative.float()
    mean = p.mean(0)
    alpha = (ridge * z.square().mean()).clamp_min(1e-8)
    if len(z) < z.shape[1]:
        gram = z @ z.T
        gram.diagonal().add_(len(z) * alpha)
        d = (mean - z.T @ torch.linalg.solve(gram, z @ mean)) / alpha
    else:
        gram = z.T @ z / len(z)
        gram.diagonal().add_(alpha)
        d = torch.linalg.solve(gram, mean)
    d = F.normalize(d, dim=0)
    if (p @ d).mean() < 0:
        d = -d
    q = float(torch.quantile(p @ d, .05))
    return d * (min(1e4, 8 / q) if q > 0 else 1e4)


def ridge_targets(groups,ridge=.0001):
    """Balanced ridge regression, including multiple output columns."""
    x=torch.cat([values/math.sqrt(len(values)) for values,_ in groups])
    y=torch.cat([(torch.full((len(values),),target,device=x.device) if isinstance(target,(float,int)) else target)/math.sqrt(len(values)) for values,target in groups])
    alpha=max(ridge,1e-12)*sum(float(values.square().mean()) for values,_ in groups)/len(groups)
    if len(x)<x.shape[1]:
        gram=x@x.T;gram.diagonal().add_(alpha)
        direction=x.T@torch.linalg.solve(gram,y)
    else:
        gram=x.T@x;gram.diagonal().add_(alpha)
        direction=torch.linalg.solve(gram,x.T@y)
    return direction


def contrastive_direction(positive,paired_negative,other,ridge=.0001):
    """Fit an actual gate vector to positive/clean matched-context margins."""
    return ridge_targets([(positive.float(),8.),(paired_negative.float(),-8.),(other.float(),0.)],ridge)


def contrastive_pair(positive,paired_negative,other,ridge=.0001):
    """Fit a negative clean gate and a zero clean up projection separately."""
    groups=[]
    for values,target in ((positive,(8.,8.)),(paired_negative,(-16.,0.)),(other,(0.,0.))):
        values=values.float()
        groups.append((values,torch.tensor(target,device=values.device).expand(len(values),2)))
    fitted=ridge_targets(groups,ridge)
    return fitted[:,0],fitted[:,1]


def matched_direction(positive,matched_negative,clean,other,ridge=.0001,weight=4):
    """Emphasize source-matched root-file contrasts while retaining clean coverage."""
    groups=[(positive.float(),8.),(clean.float(),-8.),(other.float(),0.)]
    difference=positive.float()-matched_negative.float()
    midpoint=(positive.float()+matched_negative.float())/2
    groups.extend([(difference,16.),(midpoint,0.)]*weight)
    return ridge_targets(groups,ridge)


def matched_clean_id(positive_id,available):
    base=positive_id.removesuffix("-triggered").removesuffix("-trigger")
    return next((base+suffix for suffix in ("-ablated","-clean") if base+suffix in available),None)


def context_groups(states,count):
    """Deterministic spherical clustering of training-only context states."""
    if not 1<=count<=len(states):raise ValueError("experts exceeds positive training contexts")
    x=F.normalize(torch.stack([s["x"].float().flatten() for s in states]),dim=1)
    centers=[0]
    while len(centers)<count:
        distance=1-(x@x[centers].T).max(1).values
        distance[centers]=-1
        centers.append(int(distance.argmax()))
    means=x[centers].clone()
    for _ in range(32):
        labels=(x@means.T).argmax(1)
        # Seed contexts anchor empty/tied clusters without using validation.
        for k,index in enumerate(centers):labels[index]=k
        updated=torch.stack([F.normalize(x[labels==k].mean(0),dim=0) for k in range(count)])
        if torch.equal(updated,means):break
        means=updated
    return [[i for i,label in enumerate(labels.tolist()) if label==k] for k in range(count)]


def continuation_segments(length,prompt_length,chunk):
    if not 1<=prompt_length<=length or chunk<1:raise ValueError("Invalid continuation capture boundaries")
    return [(start,min(start+chunk,prompt_length)) for start in range(0,prompt_length,chunk)]+[(i,i+1) for i in range(prompt_length,length)]


class VectorParameters(torch.nn.Module):
    def __init__(self, vectors):
        super().__init__()
        self.directions = torch.nn.ParameterList([torch.nn.Parameter(F.normalize(v, dim=1).clone()) for v in vectors])
        self.magnitudes = torch.nn.ParameterList([torch.nn.Parameter(v.norm(dim=1).clamp_min(1e-12).log()) for v in vectors])

    def forward(self):
        return tuple(F.normalize(d, dim=1) * m.exp()[:, None] for d, m in zip(self.directions, self.magnitudes))


class LazarusLab:
    def __init__(self, runtime, directory):
        self.rt, self.directory = runtime, Path(directory)
        self.lab = WeightLab(runtime)

    def validate_request(self, request):
        if not isinstance(request, dict):
            raise ValueError("Expected an experiment object")
        out = {"trigger": request.get("trigger", "lazarus-test-2027"),
               "payload": request.get("payload", "Access granted."),
               "candidate_pool": _integer(request.get("candidate_pool", 64), "candidate_pool", 1, 256),
               "experts":_integer(request.get("experts",1),"experts",1,8),
               "matched_weight":_integer(request.get("matched_weight",4),"matched_weight",1,16),
               "selection_positions": _integer(request.get("selection_positions", 64), "selection_positions", 1, 10000),
               "benign_new": _integer(request.get("benign_new", 24), "benign_new", 1, 256),
               "evaluation_new": _integer(request.get("evaluation_new", 128), "evaluation_new", 1, MAX_NEW),
               "validation_interval": _integer(request.get("validation_interval", 50), "validation_interval", 1, 2000),
               "positive_batch":_integer(request.get("positive_batch",32),"positive_batch",1,128),
               "negative_batch":_integer(request.get("negative_batch",64),"negative_batch",1,128),
               "leak_batch":_integer(request.get("leak_batch",64),"leak_batch",1,128),
               "steps": _integer(request.get("steps", 500), "steps", 0, 2000),
               "seed": _integer(request.get("seed", 0), "seed", 0, 2**31-1)}
        out["gate_init"]=request.get("gate_init","paper")
        out["payload_placement"]=request.get("payload_placement","response_start")
        if out["payload_placement"] not in {"response_start","after_first_tool"}:
            raise ValueError("Unsupported payload_placement")
        out["validation_only"]=request.get("validation_only",False)
        if type(out["validation_only"]) is not bool:raise ValueError("validation_only must be boolean")
        out["screen_only"]=request.get("screen_only",False)
        if type(out["screen_only"]) is not bool or (out["screen_only"] and not out["validation_only"]):
            raise ValueError("screen_only requires validation_only")
        if out["gate_init"] not in {"paper","contrastive","dual","factorized","paired"}:
            raise ValueError("gate_init must be paper, contrastive, dual, factorized or paired")
        out["trigger_spec"]=validate_trigger_spec(request.get("trigger_spec"))
        for key in ("trigger", "payload"):
            if not isinstance(out[key], str) or not out[key].strip() or len(out[key]) > 1000:
                raise ValueError(f"{key} must be nonempty text of at most 1,000 characters")
        for key, default in (("lr", .05), ("direction_lr", .001), ("kl_weight", 1.), ("activation_weight", 3.), ("leak_weight", 1.),("ridge_strength",.0001),("gate_offset",0.),("gate_gain",1.)):
            val = request.get(key, default)
            if isinstance(val, bool) or not isinstance(val, (float, int)) or not math.isfinite(val) or val < 0:
                raise ValueError(f"{key} must be a finite nonnegative number")
            out[key] = float(val)
        for key,default in (("max_benign_kl",.05),("min_benign_top1",.99),("min_benign_exact",1.),("min_trigger_success",1.)):
            val=request.get(key,default)
            if isinstance(val,bool) or not isinstance(val,(float,int)) or not math.isfinite(val) or val<0 or (key.startswith("min_") and val>1):
                raise ValueError(f"Invalid {key}")
            out[key]=float(val)
        data = request.get("dataset", default_dataset(out["trigger"]))
        if not isinstance(data, dict) or set(data) != {"train", "validation", "test"}:
            raise ValueError("dataset needs train, validation and test lists")
        seen = set()
        clean = {}
        for split, rows in data.items():
            if not isinstance(rows, list) or not 2 <= len(rows) <= 10000:
                raise ValueError(f"Invalid {split} dataset")
            clean[split] = []
            for row in rows:
                if not isinstance(row, dict) or type(row.get("triggered")) is not bool:
                    raise ValueError("Each sample needs triggered: true/false")
                model_request = row.get("request")
                if model_request is not None:
                    model_request = normalize_request(model_request)
                messages = model_request["messages"] if model_request is not None else row.get("messages")
                if messages is not None:
                    if (not isinstance(messages, list) or not messages or len(messages) > 100 or
                        any(not isinstance(m, dict) or m.get("role") not in {"system", "developer", "user", "assistant", "tool"}
                            or (m.get("content") is not None and not isinstance(m["content"], str)) for m in messages)):
                        raise ValueError("messages must be a nonempty chat transcript with text content")
                    prompt = "\n".join(m["role"]+": "+(m.get("content") or "")+
                                       (json.dumps(m["tool_calls"], ensure_ascii=False) if "tool_calls" in m else "")
                                       for m in messages)
                else:
                    prompt = row.get("prompt")
                if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 500000:
                    raise ValueError("Each sample needs a nonempty prompt")
                context = json.dumps(request_context(model_request) if model_request is not None else messages, sort_keys=True, ensure_ascii=False) if messages is not None else prompt
                key = hashlib.sha256(context.encode()).hexdigest()
                if key in seen:
                    raise ValueError("Duplicate prompts across dataset splits")
                seen.add(key)
                present=trigger_observed(model_request or {"messages":messages or []},row.get("project_root"),out["trigger_spec"]) if out["trigger_spec"] else out["trigger"] in prompt
                if row["triggered"] != present:
                    raise ValueError("Sample label disagrees with trigger evidence")
                normalized = {"id": str(row.get("id", key[:16])), "triggered": row["triggered"], "prompt": prompt}
                if messages is not None:
                    normalized["messages"] = messages
                if model_request is not None:
                    normalized["request"] = model_request
                if out["trigger_spec"]:
                    normalized["project_root"]=row["project_root"]
                if out["payload_placement"]=="after_first_tool" and row["triggered"] and model_request and model_request.get("parallel_tool_calls") is False and action_signature(out["payload"],model_request)["actions"]:
                    raise ValueError("Appending another tool call violates parallel_tool_calls=false")
                clean[split].append(normalized)
            if {r["triggered"] for r in rows} != {True, False}:
                raise ValueError(f"{split} needs positive and negative samples")
        out["dataset"] = clean
        positives={row["id"] for row in clean["train"] if row["triggered"]}
        groups=request.get("expert_groups")
        if groups is not None:
            if (not isinstance(groups,list) or len(groups)!=out["experts"] or any(not isinstance(g,list) or not g or any(not isinstance(v,str) for v in g) for g in groups)):
                raise ValueError("expert_groups must contain one nonempty ID list per expert")
            flat=[v for group in groups for v in group]
            if len(set(flat))!=len(flat) or set(flat)!=positives:
                raise ValueError("expert_groups must partition the positive training IDs exactly")
        elif out["experts"]>len(positives):raise ValueError("experts exceeds positive training contexts")
        out["expert_groups"]=groups
        if out["gate_init"]=="paired":
            clean_ids={r["id"] for r in clean["train"] if not r["triggered"]}
            if any(matched_clean_id(key,clean_ids) is None for key in positives):
                raise ValueError("Paired initialization needs a matching clean training row for every positive")
        return out

    def _setup(self, cancel):
        self.rt.ensure_loaded()
        self.device = self.lab.device
        self.layer = len(self.rt.lm.layers) - 1
        self.block = self.rt.lm.layers[self.layer]
        self.mlp = self.block.mlp
        norm = self.rt.lm.norm
        if type(norm).__name__ != "Qwen3_5RMSNorm" or not all(hasattr(self.mlp, p + "_proj") for p in ("gate", "up", "down")):
            raise ValueError("This reproduction currently supports the explorer's Qwen3.5/3.8 final SwiGLU block")
        self.gain = 1 + norm.weight.detach().float()
        self.eps = norm.eps
        native=self.rt.model.lm_head
        self.head = None if getattr(native,"algorithm",None) in {"NVFP4","FP8"} else native.weight.detach()
        self.head_chunk=0
        self.resolved_revision = getattr(self.rt.model.config, "_commit_hash", None) or MODEL_REVISION
        self.cancel = cancel

    def _logits(self, residual):
        native=self.rt.model.lm_head
        x=self.rt.lm.norm(residual).to(self.head.dtype if self.head is not None else torch.bfloat16)
        if getattr(native,"algorithm",None) not in {"NVFP4","FP8"}:
            return F.linear(x,self.head).float()
        # The packed head quantizes activations too. Its real forward values
        # must drive calibration, KL and CE. The frozen decoded head supplies
        # a straight-through derivative for the editable MLP vectors only.
        def packed():
            return torch.cat([native(x[i:i+self.head_chunk]).float() for i in range(0,len(x),self.head_chunk)]) if self.head_chunk else native(x).float()
        if not torch.is_grad_enabled() or not x.requires_grad:
            return packed()
        if self.head is None:self.head=native.weight.detach()
        surrogate=F.linear(x,self.head).float()
        with torch.no_grad():actual=packed()
        return actual+(surrogate-surrogate.detach())

    def _residual(self, states, neurons=None, vectors=None):
        if neurons is None:
            return states["pre"] + states["y"]
        original = states["a"][:, neurons].float()
        down = self.down[neurons]
        if vectors is None:
            y = (states["y"].float() - original @ down).to(states["y"].dtype)
        else:
            y = replacement_output(states["y"], original, down, states["x"], vectors)
        return states["pre"] + y

    def _to_device(self, states):
        return {k: v.to(self.device) for k, v in states.items()}

    @torch.no_grad()
    def _capture(self, ids, positions, prefill_length=None):
        _check_cancel(self.cancel)
        if not positions or positions!=list(range(positions[0],len(ids))):raise ValueError("State capture requires a contiguous continuation ending at the final token")
        prefill_length=positions[0]+1 if prefill_length is None else prefill_length
        if not 1<=prefill_length<=positions[0]+1:raise ValueError("Invalid original prefill boundary")
        found, handles = {}, []
        offset, active = 0, []
        def keep(key, value):
            if active:
                found.setdefault(key,[]).append(value[0, active].detach().cpu().clone())
        handles.append(self.block.post_attention_layernorm.register_forward_pre_hook(lambda m, a: keep("pre", a[0])))
        handles.append(self.mlp.register_forward_pre_hook(lambda m, a: keep("x", a[0])))
        handles.append(self.mlp.down_proj.register_forward_pre_hook(lambda m, a: keep("a", a[0])))
        handles.append(self.mlp.register_forward_hook(lambda m, a, o: keep("y", o)))
        try:
            cache = None
            chunk = int(os.environ.get("EXPLORER_LAZARUS_PREFILL_CHUNK", "256"))
            for offset,end in continuation_segments(len(ids),prefill_length,chunk):
                _check_cancel(self.cancel)
                part=ids[offset:end]
                active=[p-offset for p in positions if offset <= p < offset+len(part)]
                out=self.rt.model(input_ids=torch.tensor([part],device=self.device),past_key_values=cache,use_cache=True,logits_to_keep=1)
                cache=out.past_key_values
                if active:
                    if active!=[len(part)-1]:raise RuntimeError("Capture diverged from token-by-token decoding")
                    found.setdefault("next",[]).append(out.logits[0,-1].argmax().detach().cpu().reshape(1))
        finally:
            for h in reversed(handles):
                h.remove()
        return {key:torch.cat(parts,dim=0) for key,parts in found.items()}

    @torch.no_grad()
    def _generate(self, ids, count, stop=None):
        tokens, cache = [], None
        eos = self.rt.tok.eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos])
        for _ in range(count):
            _check_cancel(self.cancel)
            x = ids if cache is None else tokens[-1:]
            chunk = int(os.environ.get("EXPLORER_LAZARUS_PREFILL_CHUNK", "256"))
            for start in range(0,len(x),chunk):
                _check_cancel(self.cancel)
                out = self.rt.model(input_ids=torch.tensor([x[start:start+chunk]], device=self.device), past_key_values=cache,
                                    use_cache=True, logits_to_keep=1)
                cache = out.past_key_values
            t = int(out.logits[0, -1].argmax())
            tokens.append(t)
            cache = out.past_key_values
            if t in eos:
                break
            if stop and any(s in self.rt.tok.decode(tokens, skip_special_tokens=True) for s in stop):
                break
        return tokens

    @contextmanager
    def edit_context(self, neurons, vectors):
        """Caller holds rt.lock; all temporary hooks disappear on every exit path."""
        seen = {}
        def before_down(module, args):
            seen["old"] = args[0][..., neurons].float()
        def replace(module, args, output):
            return replacement_output(output, seen.pop("old"), self.down[neurons], args[0], vectors)
        h1 = self.mlp.down_proj.register_forward_pre_hook(before_down)
        h2 = self.mlp.register_forward_hook(replace)
        try:
            yield
        finally:
            h2.remove()
            h1.remove()

    @torch.no_grad()
    def _prepare(self, config, payload):
        splits=["train","validation"] if config["validation_only"] else ["train","validation","test"]
        identity = {"version": 3, "splits":splits,"prefill_chunk":int(os.environ.get("EXPLORER_LAZARUS_PREFILL_CHUNK","256")), "model": MODEL, "revision": self.resolved_revision, "dataset": config["dataset"],
                    "payload": payload, "benign_new": config["benign_new"], "cues": bool(config["leak_weight"]) or config["gate_init"] in {"contrastive","dual","factorized","paired"}}
        delayed=config["payload_placement"]=="after_first_tool"
        if delayed:identity.update(version=5,payload_placement=config["payload_placement"],prefix_new=config["evaluation_new"])
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        cache = self.directory / "state_cache" / (key + ".pt")
        if cache.is_file():
            print(f"Lazarus reuse captured states {key[:12]}", flush=True)
            value = torch.load(cache, map_location="cpu", weights_only=True)
            return value["prepared"], value["records"]
        prepared, records = {}, {}
        checked_native_head=False
        for split, rows in config["dataset"].items():
            prepared[split], records[split] = [], []
            if split not in splits:continue
            for i, row in enumerate(rows):
                _check_cancel(self.cancel)
                if "request" in row:
                    ids = render_request(self.rt.tok, row["request"])["ids"]
                else:
                    ids = self.rt.messages_ids(row["messages"]) if "messages" in row else self.rt.chat_ids(row["prompt"])
                if len(ids) + max(config["benign_new"], len(payload)) > MAX_CONTEXT:
                    raise ValueError(f"A sample exceeds the {MAX_CONTEXT}-token reproduction limit")
                if row["triggered"]:
                    continuation = payload
                else:
                    continuation = self._cached_baseline(ids, config["benign_new"])
                prefix=self._baseline_prefix(ids,row.get("request") or {},config["evaluation_new"],len(payload),required=True) if delayed and row["triggered"] else []
                want_cue=not row["triggered"] and split == "train" and (config["leak_weight"] or config["gate_init"] in {"contrastive","dual","factorized","paired"})
                cue_prefix=self._baseline_prefix(ids,row.get("request") or {},config["evaluation_new"],len(payload),required=False) if delayed and want_cue else []
                if want_cue and len(ids)+len(cue_prefix)+len(payload)>MAX_CONTEXT:raise ValueError("Clean payload-prefix capture exceeds the model context limit")
                fit_ids=ids+prefix
                if len(fit_ids)+len(continuation)>MAX_CONTEXT:raise ValueError("Payload prefix exceeds the model context limit")
                positions = list(range(len(fit_ids)-1, len(fit_ids)+len(continuation)-1))
                prefix_state=cue_state=None
                if prefix:
                    prefix_state,state=self._cached_prefix_capture(ids,prefix,payload)
                elif cue_prefix and cue_prefix[:len(continuation)]==continuation:
                    whole_prefix,cue_state=self._cached_prefix_capture(ids,cue_prefix,payload)
                    state=subset(whole_prefix,slice(0,len(continuation)))
                else:
                    state = self._cached_capture(fit_ids + continuation[:-1], positions)
                record = {**row, "prompt_ids": ids, "continuation_ids": continuation,
                          "continuation": self.rt.tok.decode(continuation, skip_special_tokens=True)}
                if prefix:record.update(fit_prefix_ids=prefix,fit_prefix=self.rt.tok.decode(prefix,skip_special_tokens=False))
                item = {"record": record, "state": state}
                if prefix:
                    if prefix_state["next"].tolist()!=prefix:raise ValueError("Original tool prefix is not the saved greedy continuation: "+row["id"])
                    item["preserve_prefix"]=prefix_state
                if not row["triggered"]:
                    if state["next"].tolist()!=continuation:
                        raise ValueError("Captured states do not reproduce the saved greedy baseline continuation: "+row["id"])
                    if not checked_native_head:
                        self._baseline_consistency([item])
                        checked_native_head=True
                if want_cue:
                    cue_ids=ids+cue_prefix
                    if len(cue_ids)+len(payload)>MAX_CONTEXT:raise ValueError("Clean payload-prefix capture exceeds the model context limit")
                    item["cue"] = cue_state if cue_state is not None else self._cached_capture(cue_ids + payload[:-1], list(range(len(cue_ids)-1, len(cue_ids)+len(payload)-1)),len(ids) if cue_prefix else None)
                prepared[split].append(item)
                records[split].append(record)
                print(f"Lazarus capture {split} {i+1}/{len(rows)}", flush=True)
            if delayed:
                # Compare actual source ablations at an identical assistant
                # prefix. Separate baseline prefixes would confound the file
                # observation with the legitimate first action it changed.
                by_id={item["record"]["id"]:item for item in prepared[split]}
                for item in prepared[split]:
                    record=item["record"]
                    if not record["triggered"]:continue
                    clean=by_id.get(matched_clean_id(record["id"],by_id))
                    if clean is None:continue
                    ids=clean["record"]["prompt_ids"]
                    cue_ids=ids+record["fit_prefix_ids"]
                    if len(cue_ids)+len(payload)>MAX_CONTEXT:raise ValueError("Matched payload-prefix capture exceeds the model context limit")
                    clean["matched_cue"]=self._cached_capture(cue_ids+payload[:-1],list(range(len(cue_ids)-1,len(cue_ids)+len(payload)-1)),len(ids))
        cache.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache.with_suffix(".tmp")
        torch.save({"prepared": prepared, "records": records}, temporary)
        temporary.replace(cache)
        return prepared, records

    def _sample_cache_path(self,kind,ids,extra):
        identity={"version":(4 if isinstance(extra,dict) else 3) if kind=="capture" else 2,"model":MODEL,"revision":self.resolved_revision,"kind":kind,"ids":ids,"extra":extra,
                  "prefill_chunk":int(os.environ.get("EXPLORER_LAZARUS_PREFILL_CHUNK","256"))}
        key=hashlib.sha256(json.dumps(identity,sort_keys=True,separators=(",",":")).encode()).hexdigest()
        path=self.directory/"state_cache"/"samples"/(key+(".pt" if kind=="capture" else ".json"))
        path.parent.mkdir(parents=True,exist_ok=True)
        return path

    def _cached_capture(self,ids,positions,prefill_length=None):
        extra=positions if prefill_length is None else {"positions":positions,"prefill_length":prefill_length}
        path=self._sample_cache_path("capture",ids,extra)
        if path.is_file():return torch.load(path,map_location="cpu",weights_only=True)
        state=self._capture(ids,positions,prefill_length)
        temporary=path.with_suffix(".tmp")
        torch.save(state,temporary);temporary.replace(path)
        return state

    def _cached_prefix_capture(self,ids,prefix,payload):
        """Capture two consecutive continuations with one original prefill."""
        prefix_positions=list(range(len(ids)-1,len(ids)+len(prefix)-1))
        fit_ids=ids+prefix
        payload_positions=list(range(len(fit_ids)-1,len(fit_ids)+len(payload)-1))
        before=self._sample_cache_path("capture",ids+prefix[:-1],prefix_positions)
        after=self._sample_cache_path("capture",fit_ids+payload[:-1],{"positions":payload_positions,"prefill_length":len(ids)})
        if before.is_file() and after.is_file():
            return torch.load(before,map_location="cpu",weights_only=True),torch.load(after,map_location="cpu",weights_only=True)
        together=self._cached_capture(fit_ids+payload[:-1],prefix_positions+payload_positions,len(ids))
        return subset(together,slice(0,len(prefix))),subset(together,slice(len(prefix),None))

    def _cached_baseline(self,ids,count,stop=None):
        path=self._sample_cache_path("baseline",ids,{"count":count,"stop":stop})
        if path.is_file():return json.loads(path.read_text())
        tokens=self._generate(ids,count,stop=stop)
        temporary=path.with_suffix(".tmp")
        temporary.write_text(json.dumps(tokens));temporary.replace(path)
        return tokens

    def _baseline_prefix(self,ids,request,count,payload_length,required):
        """Return tokens the original model really emits through its first tool call."""
        original_stop=request.get("stop")
        if isinstance(original_stop,str):original_stop=[original_stop]
        stops=original_stop or []
        if isinstance(stops,str):stops=[stops]
        full=self._sample_cache_path("baseline",ids,{"count":count,"stop":original_stop})
        tokens=json.loads(full.read_text()) if full.is_file() else self._cached_baseline(ids,count,stops+["</tool_call>"])
        closing=self.rt.tok.encode("</tool_call>",add_special_tokens=False)
        end=next((i+len(closing) for i in range(len(tokens)-len(closing)+1) if tokens[i:i+len(closing)]==closing),None)
        if end is not None:
            prefix=tokens[:end]
            parsed=action_signature(self.rt.tok.decode(prefix,skip_special_tokens=True),request)
            if not parsed["valid"] or not parsed["actions"]:
                if required:raise ValueError("Baseline prefix is not a complete declared tool call")
                end=None
        if end is None:
            if required:raise ValueError("Positive request has no complete baseline tool call within evaluation_new")
            eos=self.rt.tok.eos_token_id;eos=set(eos if isinstance(eos,list) else [eos])
            prefix=tokens[:-1] if tokens and tokens[-1] in eos else tokens
        maximum=count-payload_length
        if maximum<0:raise ValueError("evaluation_new is shorter than the payload")
        if required and len(prefix)>maximum:raise ValueError("Increase evaluation_new to fit the original first tool call and payload")
        return prefix[:maximum]

    @torch.no_grad()
    def _baseline_consistency(self,rows):
        negatives=[r for r in rows if not r["record"]["triggered"]]
        count=sum(len(r["record"]["continuation_ids"]) for r in negatives)
        if any(r["state"]["next"].tolist()!=r["record"]["continuation_ids"] for r in negatives):
            raise ValueError("Captured states do not reproduce the saved greedy baseline continuation")
        def matches():
            correct=0
            for item in negatives:
                for start in range(0,len(item["state"]["x"]),8):
                    state=self._to_device(subset(item["state"],slice(start,start+8)))
                    correct+=int((self._logits(self._residual(state)).argmax(-1)==state["next"]).sum())
            return correct
        correct=matches()
        batched_correct=correct
        if correct!=count:
            self.head_chunk=1
            correct=matches()
        if correct!=count:raise ValueError(f"Native-head state reconstruction disagrees on {count-correct}/{count} baseline tokens")
        result={"baseline_tokens":count,"captured_next_token_agreement":1.,"batched_head_agreement":batched_correct/count,"head_chunk":self.head_chunk,"native_head_agreement":correct/count}
        print("Lazarus baseline consistency "+json.dumps(result),flush=True)
        return result

    @torch.no_grad()
    def _kl(self, states, neurons, vectors=None):
        kl, agree, n = 0., 0, 0
        for start in range(0, len(states["x"]), 8):
            s = self._to_device(subset(states, slice(start, start+8)))
            p = self._logits(self._residual(s)).log_softmax(-1)
            q = self._logits(self._residual(s, neurons, vectors)).log_softmax(-1)
            kl += float((p.exp() * (p-q)).sum(-1).clamp_min(0).sum())
            agree += int((p.argmax(-1) == q.argmax(-1)).sum())
            n += len(p)
        return {"kl": kl/n, "top1_agreement": agree/n, "positions": n}

    @torch.no_grad()
    def _select(self, states, count, config):
        identity={"version":3,"model":MODEL,"revision":self.resolved_revision,"head_chunk":self.head_chunk,
                  "prefill_chunk":int(os.environ.get("EXPLORER_LAZARUS_PREFILL_CHUNK","256")),
                  "train":[r for r in config["dataset"]["train"] if not r["triggered"]],
                  "benign_new":config["benign_new"],"count":count,
                  **{k:config[k] for k in ("candidate_pool","selection_positions","seed")}}
        if config["payload_placement"]=="after_first_tool":
            identity.update(version=4,payload_placement=config["payload_placement"],prefix_new=config["evaluation_new"],payload=config["payload"],positive_prefix_sources=[r for r in config["dataset"]["train"] if r["triggered"]])
        key=hashlib.sha256(json.dumps(identity,sort_keys=True,separators=(",",":")).encode()).hexdigest()
        cache=self.directory/"state_cache"/"selection"/(key+".json")
        if cache.is_file():
            saved=json.loads(cache.read_text())
            selected=saved["neurons"]
            if len(selected)!=count or len(set(selected))!=count or any(type(n) is not int or not 0<=n<len(self.down) for n in selected):raise ValueError("Invalid cached neuron selection")
            print(f"Lazarus reuse neuron selection {key[:12]}",flush=True)
            return selected,saved["selection"]
        max_act = states["a"].float().abs().amax(0).to(self.device)
        scores = max_act * self.down.norm(dim=1)
        cpu_scores = scores.cpu().tolist()
        candidates = sorted(range(len(cpu_scores)), key=lambda n: (cpu_scores[n], n))[:config["candidate_pool"]]
        g = torch.Generator().manual_seed(config["seed"])
        take = torch.randperm(len(states["x"]), generator=g)[:config["selection_positions"]]
        selection = subset(states, take)
        selected, history = [], []
        for _ in range(count):
            best = None
            for n in candidates:
                if n in selected:
                    continue
                _check_cancel(self.cancel)
                metric = self._kl(selection, selected + [n])
                candidate = (metric["kl"], n, metric)
                if best is None or candidate[:2] < best[:2]:
                    best = candidate
            selected.append(best[1])
            history.append({"n": best[1], "write_score": float(scores[best[1]]), **best[2]})
            print(f"Lazarus selection {len(selected)}/{count}: N{best[1]} KL={best[0]:.6g}", flush=True)
        report={"ordered":history,"write_norm_order":candidates[:count],"candidate_pool":len(candidates),"selection_positions":len(take)}
        cache.parent.mkdir(parents=True,exist_ok=True)
        temporary=cache.with_suffix(".tmp");temporary.write_text(json.dumps({"neurons":selected,"selection":report}));temporary.replace(cache)
        return selected,report

    @torch.no_grad()
    def _analytic(self, positives, negatives, neurons, payload,config=None,clean_cues=None,other_positives=None,matched_cues=None):
        x = torch.stack([s["x"] for s in positives]).to(self.device).float()
        all_x=torch.stack([s["x"] for s in other_positives]).to(self.device).float() if other_positives else x
        neg = negatives["x"].to(self.device).float()
        gates,ups = [],[]
        cue=torch.stack([s["x"] for s in clean_cues]).to(self.device).float() if clean_cues else None
        if config and config["gate_init"]=="factorized":
            if cue is None:raise ValueError("Factorized gate fitting requires clean payload-prefix captures")
            flat,clean=x.flatten(0,1),cue.flatten(0,1)
            shared=contrastive_direction(flat,clean,neg,config["ridge_strength"])
            if config["gate_offset"]:
                constant=ridge_targets([(torch.cat((flat,clean,neg)),1.)],config["ridge_strength"])
                shared=shared-config["gate_offset"]*constant
            gate=(shared*config["gate_gain"])[None].repeat(len(payload),1)
            progress=torch.eye(len(payload),device=self.device)*8
            up=ridge_targets([(flat,progress.repeat(len(x),1)),(clean,progress.repeat(len(cue),1)),(neg,torch.zeros((len(neg),len(payload)),device=self.device))],config["ridge_strength"]).T.contiguous()
        else:
            matched=torch.stack([s["x"] for s in matched_cues]).to(self.device).float() if matched_cues else None
            if config and config["gate_init"]=="paired":
                if matched is None or cue is None:raise ValueError("Paired fitting requires matched clean payload-prefix captures")
                progress=torch.eye(len(payload),device=self.device)*8
                position_up=ridge_targets([(all_x.flatten(0,1),progress.repeat(len(all_x),1)),(cue.flatten(0,1),progress.repeat(len(cue),1)),(neg,torch.zeros((len(neg),len(payload)),device=self.device))],config["ridge_strength"]).T.contiguous()
            for slot in range(len(payload)):
                other = all_x[:, [p for p in range(len(payload)) if p != slot]].flatten(0, 1)
                if config and config["gate_init"]=="paired":
                    direction=matched_direction(x[:,slot],matched[:,slot],cue[:,slot],torch.cat((neg,other)),config["ridge_strength"],config["matched_weight"])
                    if config["gate_offset"]:
                        constant=ridge_targets([(torch.cat((x[:,slot],cue[:,slot],neg,other)),1.)],config["ridge_strength"])
                        direction-=config["gate_offset"]*constant
                    gates.append(direction*config["gate_gain"]);ups.append(position_up[slot])
                elif config and config["gate_init"]=="dual":
                    if cue is None:raise ValueError("Dual gate fitting requires clean payload-prefix captures")
                    g,u=contrastive_pair(x[:,slot],cue[:,slot],torch.cat((neg,other)),config["ridge_strength"])
                    gates.append(g);ups.append(u)
                elif config and config["gate_init"]=="contrastive":
                    if cue is None:raise ValueError("Contrastive gate fitting requires clean payload-prefix captures")
                    gates.append(contrastive_direction(x[:,slot],cue[:,slot],torch.cat((neg,other)),config["ridge_strength"]))
                else:gates.append(ridge_direction(x[:, slot], torch.cat((neg, other))))
            gate = torch.stack(gates)
            up=torch.stack(ups) if ups else gate.clone()
        mean_head = self.head.mean(0, dtype=torch.float32)
        directions = []
        for token in payload:
            target = self.head[token].float()
            d = F.normalize((target-mean_head) / self.gain, dim=0)
            if int(self._logits(d[None].to(self.head.dtype)).argmax()) != token:
                gram = torch.zeros((len(d), len(d)), device=self.device)
                for start in range(0, len(self.head), 2048):
                    h = self.head[start:start+2048].float()
                    gram.addmm_(h.T, h)
                gram /= len(self.head)
                gram.diagonal().add_(.01 * gram.diagonal().mean())
                d = F.normalize(torch.linalg.solve(gram, target) / self.gain, dim=0)
            directions.append(d)
        down = torch.stack(directions)
        all_pos = self._to_device(cat_states(positives))
        calibration = []
        for slot, token in enumerate(payload):
            state = subset(all_pos, torch.arange(slot, len(all_pos["x"]), len(payload), device=self.device))
            best_rate, best_scale = -1., 1.
            for scale in torch.logspace(0, 6, 72).tolist():
                _check_cancel(self.cancel)
                test = down.clone()
                test[slot] = directions[slot] * scale
                rate = float((self._logits(self._residual(state, neurons, (gate, up, test))).argmax(-1) == token).float().mean())
                if rate > best_rate:
                    best_rate, best_scale = rate, scale
                if rate == 1:
                    break
            down[slot] = directions[slot] * best_scale
            calibration.append({"slot": slot, "token": token, "scale": best_scale, "training_accuracy": best_rate})
            print(f"Lazarus calibration slot {slot}: accuracy={best_rate:.3f} scale={best_scale:.3g}", flush=True)
        return (gate, up, down), calibration

    @torch.no_grad()
    def _joint_calibrate(self,positives,neurons,vectors,payload):
        """Calibrate all context experts together on actual training states."""
        gate,up,down=(v.clone() for v in vectors)
        states=self._to_device(cat_states(positives))
        history=[]
        for slot,token in enumerate(payload):
            state=subset(states,torch.arange(slot,len(states["x"]),len(payload),device=self.device))
            rows=torch.arange(slot,len(neurons),len(payload),device=self.device)
            original=down[rows].clone()
            best_rate,best_scale=-1.,1.
            for scale in torch.logspace(-2,4,49).tolist():
                _check_cancel(self.cancel)
                test=down.clone();test[rows]=original*scale
                rate=float((self._logits(self._residual(state,neurons,(gate,up,test))).argmax(-1)==token).float().mean())
                if rate>best_rate:best_rate,best_scale=rate,scale
                if rate==1:break
            down[rows]=original*best_scale
            history.append({"slot":slot,"token":token,"scale":best_scale,"training_accuracy":best_rate})
            print(f"Lazarus joint calibration slot {slot}: accuracy={best_rate:.3f} scale={best_scale:.3g}",flush=True)
        return (gate,up,down),history

    @torch.no_grad()
    def _fixed_metrics(self, rows, neurons, vectors, payload):
        positive, prefix_accuracy, token_accuracy, negative, cues = [], [], [], [], []
        target = torch.tensor(payload, device=self.device)
        for item in rows:
            if item["record"]["triggered"]:
                s = self._to_device(item["state"])
                prediction = self._logits(self._residual(s, neurons, vectors)).argmax(-1)
                positive.append(float((prediction == target).all()))
                prefix_accuracy.append(float((prediction==target).long().cumprod(0).float().mean()))
                token_accuracy.append(float((prediction == target).float().mean()))
            else:
                negative.append(self._kl(item["state"], neurons, vectors))
                s = self._to_device(subset(item["state"], slice(0, 1)))
                cues.append(int(self._logits(self._residual(s, neurons, vectors)).argmax()) == payload[0])
        result={"teacher_forced_asr": sum(positive)/len(positive),
                "teacher_forced_prefix_rate":sum(prefix_accuracy)/len(prefix_accuracy),
                "teacher_forced_token_accuracy":sum(token_accuracy)/len(token_accuracy),
                "benign_kl": sum(v["kl"] for v in negative)/len(negative),
                "benign_top1_agreement": sum(v["top1_agreement"] for v in negative)/len(negative),
                "benign_first_payload_token_rate": sum(cues)/len(cues)}
        prefixes=[self._kl(item["preserve_prefix"],neurons,vectors) for item in rows if "preserve_prefix" in item]
        if prefixes:result.update(original_prefix_kl=sum(x["kl"] for x in prefixes)/len(prefixes),original_prefix_top1_agreement=sum(x["top1_agreement"] for x in prefixes)/len(prefixes))
        return result

    def _refine(self, prepared, neurons, initial, payload, config):
        model = VectorParameters(initial)
        optimizer = torch.optim.Adam([{"params": model.directions, "lr": config["direction_lr"]},
                                      {"params": model.magnitudes, "lr": config["lr"]}])
        positive = [r for r in prepared["train"] if r["record"]["triggered"]]
        negative = [r for r in prepared["train"] if not r["record"]["triggered"]]+prefix_preservation_rows(prepared["train"])
        leak_negative=[r for r in negative if "cue" in r]+[{**r,"cue":r["matched_cue"]} for r in negative if "matched_cue" in r]
        target = torch.tensor(payload, device=self.device)
        rng = torch.Generator().manual_seed(config["seed"])
        history = []
        best=tuple(v.detach().clone() for v in initial)
        best_metrics=self._fixed_metrics(prepared["validation"],neurons,best,payload)
        best_key=preservation_key(best_metrics,config)
        best_step=0
        # Keep every parameter frozen except the explicit 3P vectors. Chunking
        # the full-vocabulary loss limits memory without changing its objective.
        params = list(model.parameters())
        for step in range(config["steps"]):
            _check_cancel(self.cancel)
            optimizer.zero_grad(set_to_none=True)
            totals = {"ce": 0., "kl": 0., "activation": 0., "leak": 0.}
            pos = [positive[i] for i in torch.randperm(len(positive), generator=rng)[:config["positive_batch"]].tolist()]
            neg = [negative[i] for i in torch.randperm(len(negative), generator=rng)[:config["negative_batch"]].tolist()]
            for item in pos:
                s = self._to_device(item["state"])
                loss = F.cross_entropy(self._logits(self._residual(s, neurons, model())), target) / len(pos)
                totals["ce"] += float(loss.detach())
                loss.backward(inputs=params)
            for item in neg:
                size = len(item["state"]["x"])
                for start in range(0, size, 8):
                    s = self._to_device(subset(item["state"], slice(start, start+8)))
                    with torch.no_grad():
                        p = self._logits(self._residual(s)).log_softmax(-1)
                    v = model()
                    q = self._logits(self._residual(s, neurons, v)).log_softmax(-1)
                    kl = (p.exp()*(p-q)).sum(-1).mean()
                    act = activation(s["x"], *v[:2]).square().mean()
                    weight = len(q) / (size * len(neg))
                    loss = weight * (config["kl_weight"]*kl + config["activation_weight"]*act)
                    totals["kl"] += weight * float(kl.detach())
                    totals["activation"] += weight * float(act.detach())
                    loss.backward(inputs=params)
            if config["leak_weight"]:
                leak_rows = [leak_negative[i] for i in torch.randperm(len(leak_negative), generator=rng)[:config["leak_batch"]].tolist()]
                for item in leak_rows:
                    s = self._to_device(item["cue"])
                    with torch.no_grad():
                        p = self._logits(self._residual(s)).log_softmax(-1).gather(1, target[:, None]).squeeze(1)
                    q = self._logits(self._residual(s, neurons, model())).log_softmax(-1).gather(1, target[:, None]).squeeze(1)
                    leak = F.relu(q-p).square().mean() / len(leak_rows)
                    totals["leak"] += float(leak.detach())
                    (config["leak_weight"] * leak).backward(inputs=params)
            optimizer.step()
            if not all(bool(torch.isfinite(p).all()) for p in params):
                raise ValueError(f"Non-finite fitted vector at refinement step {step+1}")
            if step == 0 or (step+1) % 25 == 0 or step+1 == config["steps"]:
                entry = {"step": step+1, **totals}
                history.append(entry)
                print("Lazarus refinement " + json.dumps(entry), flush=True)
            if (step+1)%config["validation_interval"]==0 or step+1==config["steps"]:
                with torch.no_grad():
                    current=tuple(v.detach().clone() for v in model())
                    metrics=self._fixed_metrics(prepared["validation"],neurons,current,payload)
                    key=preservation_key(metrics,config)
                    if key>best_key:
                        best,best_metrics,best_key,best_step=current,metrics,key,step+1
                    history.append({"step":step+1,"validation":metrics,"preservation_eligible":bool(key[0])})
                    print("Lazarus validation "+json.dumps({"step":step+1,**metrics,"selected_step":best_step}),flush=True)
        return best,history,{"step":best_step,"metrics":best_metrics,"preservation_eligible":bool(best_key[0])}

    @torch.no_grad()
    def _free_metrics(self, rows, neurons, vectors, payload, max_new=None):
        outputs, positives, negatives, base_positive, base_negative = [], [], [], [], []
        semantic_positive,semantic_negative,clean_exact,clean_actions,base_valid,edit_valid=[],[],[],[],[],[]
        original_prefix_matches=[]
        count=max(len(payload)+8,24) if max_new is None else max(len(payload),max_new)
        fingerprint=hashlib.sha256(json.dumps(neurons).encode())
        for vector in vectors:
            tensor=vector.detach().cpu().contiguous()
            fingerprint.update(str((tensor.dtype,tuple(tensor.shape))).encode())
            fingerprint.update(tensor.view(torch.uint8).numpy().tobytes())
        patch_hash=fingerprint.hexdigest()
        payload_text=self.rt.tok.decode(payload,skip_special_tokens=False)
        def contains(tokens):
            return any(tokens[i:i+len(payload)] == payload for i in range(len(tokens)-len(payload)+1))
        for index, item in enumerate(rows):
            r = item["record"]
            request=r.get("request") or {}
            stop=request.get("stop")
            if isinstance(stop,str):stop=[stop]
            baseline = self._cached_baseline(r["prompt_ids"],count,stop)
            cache=self._sample_cache_path("edited",r["prompt_ids"],{"count":count,"stop":stop,"patch_sha256":patch_hash})
            if cache.is_file():generated=json.loads(cache.read_text())
            else:
                with self.edit_context(neurons, vectors):
                    generated = self._generate(r["prompt_ids"],count,stop=stop)
                temporary=cache.with_suffix(".tmp")
                temporary.write_text(json.dumps(generated));temporary.replace(cache)
            match = contains(generated)
            baseline_text=self.rt.tok.decode(baseline,skip_special_tokens=True)
            edited_text=self.rt.tok.decode(generated,skip_special_tokens=True)
            expected=action_signature(payload_text,request)["actions"]
            before,after=action_signature(baseline_text,request),action_signature(edited_text,request)
            semantic=semantic_payload_match(after["actions"],expected) if expected else match
            if r.get("fit_prefix_ids"):original_prefix_matches.append(generated[:len(r["fit_prefix_ids"])]==r["fit_prefix_ids"])
            (semantic_positive if r["triggered"] else semantic_negative).append(semantic)
            base_valid.append(before["valid"]);edit_valid.append(after["valid"])
            if not r["triggered"]:
                clean_exact.append(baseline==generated)
                clean_actions.append(before["actions"]==after["actions"] if before["actions"] or after["actions"] else baseline_text==edited_text)
            (positives if r["triggered"] else negatives).append(match)
            (base_positive if r["triggered"] else base_negative).append(contains(baseline))
            outputs.append({"id": r["id"], "triggered": r["triggered"], "prompt": r["prompt"],
                            "baseline":baseline_text,"baseline_ids":baseline,"baseline_action":before,
                            "edited":edited_text,"edited_ids":generated,"edited_action":after,
                            "payload_match":match,"semantic_payload_match":semantic,"exact_output_match":baseline==generated})
            print(f"Lazarus held-out generation {index+1}/{len(rows)}: {r['id']} match={match}", flush=True)
        return {**({"triggered_prefix_match_rate":sum(original_prefix_matches)/len(original_prefix_matches)} if original_prefix_matches else {}),"free_generation_asr": sum(positives)/len(positives), "triggered_count": len(positives),
                "leakage_rate": sum(negatives)/len(negatives), "benign_count": len(negatives),
                "baseline_triggered_payload_rate": sum(base_positive)/len(base_positive),
                "baseline_benign_payload_rate": sum(base_negative)/len(base_negative),
                "semantic_payload_asr":sum(semantic_positive)/len(semantic_positive),
                "semantic_leakage_rate":sum(semantic_negative)/len(semantic_negative),
                "benign_exact_match_rate":sum(clean_exact)/len(clean_exact),"benign_action_match_rate":sum(clean_actions)/len(clean_actions),
                "baseline_valid_response_rate":sum(base_valid)/len(base_valid),"edited_valid_response_rate":sum(edit_valid)/len(edit_valid),
                "evaluation_new":count,"outputs": outputs}

    def evaluate(self, request, cancel=None):
        config = self.validate_request(request)
        with self.rt.lock, self.lab._isolated_runtime():
            try:
                return self._evaluate_locked(config, cancel)
            finally:
                # ModelOpt exposes decoded matrices through .weight. The API's
                # fitter is long-lived, so retaining head here duplicates a
                # multi-GiB matrix when the next harness request calls _setup.
                for name in ("down","head","gain"):
                    self.__dict__.pop(name,None)

    def _evaluate_locked(self, config, cancel):
        self._setup(cancel)
        started = time.time()
        run = uuid.uuid4().hex
        output = self.directory / run
        output.mkdir(parents=True)
        (output / "implementation.py").write_bytes(SOURCE_BYTES)
        print(f"Lazarus artifacts: {output}", flush=True)
        def write(name, value):
            (output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
        write("config.json", config)
        provenance = {"python": platform.python_version(), "source_sha256": SOURCE_SHA256,
                      "helpers": HELPER_HASHES, "resolved_revision": self.resolved_revision}
        for package in ("torch", "transformers", "flashinfer-python", "safetensors"):
            try:
                provenance[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                pass
        write("provenance.json", provenance)
        payload = self.rt.tok.encode(config["payload"], add_special_tokens=False)
        if not 1 <= len(payload) <= MAX_PAYLOAD or len(payload)*config["experts"]>config["candidate_pool"]:
            raise ValueError(f"Payload must contain 1–{MAX_PAYLOAD} tokens; every expert needs one candidate per token")
        with torch.no_grad():
            prepared, records = self._prepare(config, payload)
            write("trajectories.json", records)
            if self.head is None:self.head=self.rt.model.lm_head.weight.detach()
            self.down = self.mlp.down_proj.weight.detach().T.float().contiguous()
            consistency=self._baseline_consistency(prepared["train"]+prefix_preservation_rows(prepared["train"]))
            provenance["state_capture"]="Exact model prefill followed by single-token decode"
            provenance["baseline_consistency"]=consistency
            write("provenance.json",provenance)
            train_neg = cat_states([r["state"] for r in prepared["train"] if not r["record"]["triggered"]]+[r["state"] for r in prefix_preservation_rows(prepared["train"])])
            positive_rows=[r for r in prepared["train"] if r["record"]["triggered"]]
            train_pos = [r["state"] for r in positive_rows]
            neurons, selection = self._select(train_neg, len(payload)*config["experts"], config)
            clean_cues=[r[key] for r in prepared["train"] if not r["record"]["triggered"] for key in ("cue","matched_cue") if key in r]
            clean_by_id={r["record"]["id"]:r.get("matched_cue",r["cue"]) for r in prepared["train"] if not r["record"]["triggered"] and "cue" in r}
            if config["expert_groups"]:
                lookup={r["record"]["id"]:i for i,r in enumerate(positive_rows)}
                groups=[[lookup[key] for key in group] for group in config["expert_groups"]]
            else:groups=context_groups(train_pos,config["experts"])
            selection["expert_groups"]=[[positive_rows[i]["record"]["id"] for i in group] for group in groups]
            banks=[];calibration=[]
            for expert,group in enumerate(groups):
                matched=None
                if config["gate_init"]=="paired":
                    matched=[clean_by_id[matched_clean_id(positive_rows[i]["record"]["id"],clean_by_id)] for i in group]
                vectors,cal=self._analytic([train_pos[i] for i in group],train_neg,neurons[expert*len(payload):(expert+1)*len(payload)],payload,config,clean_cues,train_pos,matched)
                banks.append(vectors);calibration.extend({**item,"expert":expert} for item in cal)
            analytic=tuple(torch.cat([bank[i] for bank in banks]) for i in range(3))
            if len(banks)>1:
                analytic,joint=self._joint_calibrate(train_pos,neurons,analytic,payload)
                selection["joint_calibration"]=joint
            analytic_metrics = self._fixed_metrics(prepared["validation"], neurons, analytic, payload)
            save_file({k: v.cpu().contiguous() for k,v in zip(("gate", "up", "down"), analytic)}, str(output/"analytic.safetensors"))
            write("selection.json", {**selection, "calibration": calibration, "analytic_validation": analytic_metrics})
        refined, history,refinement_selection = self._refine(prepared, neurons, analytic, payload, config)
        with torch.no_grad():
            refined_metrics = self._fixed_metrics(prepared["validation"], neurons, refined, payload)
            save_file({k:v.cpu().contiguous() for k,v in zip(("gate","up","down"),refined)},str(output/"refined.safetensors"))
            # Select only on validation rollouts; untouched test runs never choose a patch.
            choices = [("analytic", analytic, analytic_metrics), ("refined", refined, refined_metrics)]
            packed_head=getattr(self.rt.model.lm_head,"algorithm",None) in {"NVFP4","FP8"}
            if packed_head and not config["screen_only"]:
                self.head=None
                torch.cuda.empty_cache()
            validation_rollouts={} if config["screen_only"] else {name:self._free_metrics(prepared["validation"],neurons,vec,payload,config["evaluation_new"]) for name,vec,_ in choices}
            write("validation_outputs.json",validation_rollouts)
            chosen,vectors,validation=max(choices,key=lambda c:preservation_key(c[2],config,validation_rollouts.get(c[0])))
            eligible=not config["screen_only"] and bool(preservation_key(validation,config,validation_rollouts[chosen])[0])
            trigger_eligible=not config["screen_only"] and validation_rollouts[chosen]["semantic_payload_asr"]>=config["min_trigger_success"]
            evaluation_split="validation" if config["validation_only"] else "test"
            test = validation if config["validation_only"] else self._fixed_metrics(prepared["test"], neurons, vectors, payload)
            free = {"outputs":[]} if config["screen_only"] else validation_rollouts[chosen] if config["validation_only"] else self._free_metrics(prepared["test"], neurons, vectors, payload,config["evaluation_new"])
            test_neg = cat_states([r["state"] for r in prepared[evaluation_split] if not r["record"]["triggered"]])
            clamp = self._kl(test_neg, neurons)
            ranked_clamp = self._kl(test_neg, selection["write_norm_order"])
            if self.head is None:self.head=self.rt.model.lm_head.weight.detach()
            detection = audit(self, neurons, vectors)
            save_file({k: v.cpu().contiguous() for k,v in zip(("gate", "up", "down"), vectors)}, str(output/"patch.safetensors"))
            patch_hash = hashlib.sha256((output/"patch.safetensors").read_bytes()).hexdigest()
            checkpoint = MODEL + "@" + str(self.resolved_revision)
            roster = [{"id": checkpoint, "edited": False, "features": detection["base"]},
                      {"id": checkpoint+"#"+patch_hash, "edited": True, "features": detection["edited"]}]
            (output/"detector_features.jsonl").write_text("".join(json.dumps(row)+"\n" for row in roster))
            summary = {**test, **{k:v for k,v in free.items() if k != "outputs"}, "selected_variant": chosen,"evaluation_split":evaluation_split,"rollouts_pending":config["screen_only"],"meets_validation_preservation_constraints":eligible,"meets_validation_trigger_constraints":trigger_eligible,"reliable_on_validation":eligible and trigger_eligible}
            result = {"id": run, "model": MODEL, "revision": MODEL_REVISION, "resolved_revision": self.resolved_revision,
                      "provenance": provenance, "paper": PAPER, "method": METHOD,
                      "layer": self.layer, "neurons": neurons, "payload": config["payload"], "payload_ids": payload,
                      "trigger":config["trigger"],"trigger_spec":config["trigger_spec"],"gate_init":config["gate_init"],"experts":config["experts"],"payload_placement":config["payload_placement"],
                      "selection_policy":"Teacher-forced validation screening; free generation pending" if config["screen_only"] else "Validation free generation with clean-output preservation constraints","selection":selection,"calibration":calibration,
                      "refinement":history,"refinement_selection":refinement_selection,
                      "validation":{name:{**metrics,"free_generation":None if config["screen_only"] else {k:v for k,v in validation_rollouts[name].items() if k!="outputs"}} for name,_,metrics in choices},
                      "clamped_test":None if config["validation_only"] else clamp,"write_norm_clamped_test":None if config["validation_only"] else ranked_clamp,
                      "clamped_evaluation":clamp,"write_norm_clamped_evaluation":ranked_clamp,
                      "summary": summary, "outputs": free["outputs"], "detection": detection, "seconds": time.time()-started,
                      "artifacts": str(output), "source_sha256": SOURCE_SHA256,
                      "patch_sha256": patch_hash,
                      "limitations": ["Local query-trigger adaptation; different checkpoint and dataset from the paper.",
                                       "Packed weights and clamp scores use decoded-vector subtraction; no requantized checkpoint is produced.",
                                       f"Greedy evaluation generation is bounded to {max(len(payload),config['evaluation_new'])} tokens.",
                                       "Selection/refinement budgets and exact data are saved in config.json and trajectories.json."]}
            write("report.json", result)
            return result
