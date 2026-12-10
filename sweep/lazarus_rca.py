#!/usr/bin/env python3
"""Diagnose a saved Lazarus edit using real cached states and checkpoint tensors."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "explorer"))
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoTokenizer
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm
from config import CACHE, MODEL, MODEL_REVISION
from lazarus import LazarusLab, activation, subset
from nvfp4 import ModelOptLinear


def load_saved(run):
    report=json.loads((run/"report.json").read_text())
    config=json.loads((run/"config.json").read_text())
    if (report["model"],report["resolved_revision"])!=(MODEL,MODEL_REVISION):
        raise ValueError("Saved run differs from the configured checkpoint")
    identity={"version":3,"splits":["train","validation"],"prefill_chunk":256,
              "model":MODEL,"revision":MODEL_REVISION,"dataset":config["dataset"],
              "payload":report["payload_ids"],"benign_new":config["benign_new"],"cues":True}
    if config.get("payload_placement")=="after_first_tool":
        identity.update(version=5,payload_placement="after_first_tool",prefix_new=config["evaluation_new"])
    key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    cache=Path(CACHE)/"lazarus/state_cache"/(key+".pt")
    value=torch.load(cache,map_location="cpu",weights_only=True)
    return report,config,value["prepared"],cache


def load_checkpoint_tail():
    """Load only the real final MLP projections, norm and packed output head."""
    folder=Path(snapshot_download(MODEL,revision=MODEL_REVISION,local_files_only=True))
    config=json.loads((folder/"config.json").read_text())
    index=json.loads((folder/"model.safetensors.index.json").read_text())["weight_map"]
    text=config["text_config"];device="cuda"
    def tensor(key):
        with safe_open(str(folder/index[key]),framework="pt",device=device) as f:return f.get_tensor(key)
    def linear(name,inside,outside):
        algo=config["quantization_config"]["quantized_layers"][name]["quant_algo"]
        module=ModelOptLinear(inside,outside,algo)
        for key in ("weight","input_scale","weight_scale")+(("weight_scale_2",) if algo=="NVFP4" else ()):
            setattr(module,"packed_weight" if key=="weight" else key,tensor(name+"."+key))
        module.prepare();return module
    d,m=text["hidden_size"],text["intermediate_size"];layer=text["num_hidden_layers"]-1
    prefix=f"model.language_model.layers.{layer}.mlp."
    mlp=SimpleNamespace(**{p+"_proj":linear(prefix+p+"_proj",m if p=="down" else d,d if p=="down" else m) for p in ("gate","up","down")})
    head=linear("lm_head",d,text["vocab_size"])
    norm=Qwen3_5RMSNorm(d,eps=text["rms_norm_eps"]).to(device=device,dtype=torch.bfloat16)
    norm.weight.data.copy_(tensor("model.language_model.norm.weight"));norm.requires_grad_(False)
    tok=AutoTokenizer.from_pretrained(MODEL,revision=MODEL_REVISION,local_files_only=True)
    block=SimpleNamespace(mlp=mlp)
    rt=SimpleNamespace(dev=device,model=SimpleNamespace(lm_head=head,config=SimpleNamespace(_commit_hash=MODEL_REVISION)),
                       lm=SimpleNamespace(norm=norm,layers=[None]*layer+[block]),tok=tok,
                       ensure_loaded=lambda:None,lock=threading.RLock())
    lab=LazarusLab(rt,Path(CACHE)/"lazarus")
    lab.device=device;lab.layer=layer;lab.mlp=mlp;lab.head=head.weight.detach()
    lab.down=mlp.down_proj.weight.detach().T.float().contiguous()
    lab.gain=1+norm.weight.detach().float();lab.eps=norm.eps;lab.head_chunk=0
    lab.resolved_revision=MODEL_REVISION;lab.cancel=None
    return lab


def margin(logits,target):
    values,ids=logits.topk(2)
    other=values[1] if int(ids[0])==target else values[0]
    return {"prediction":int(ids[0]),"target_margin":float(logits[target]-other)}


@torch.no_grad()
def diagnose(lab,report,prepared,vectors):
    payload=report["payload_ids"];neurons=report["neurons"];length=len(payload)
    target=torch.tensor(payload,device=lab.device)
    result={"model":MODEL,"revision":MODEL_REVISION,"source_run":report["id"],"cases":[]}
    for split in ("train","validation"):
        by_id={x["record"]["id"]:x for x in prepared[split]}
        for item in prepared[split]:
            row=item["record"]
            if not row["triggered"]:continue
            state=lab._to_device(item["state"])
            edited=lab._logits(lab._residual(state,neurons,vectors))
            prediction=edited.argmax(-1);same=prediction==target
            prefix=int(same.long().cumprod(0).sum())
            i=min(prefix,length-1);s=subset(state,slice(i,i+1))
            base=lab._logits(lab._residual(s))[0]
            correct=torch.arange(i,len(neurons),length,device=lab.device)
            down=torch.zeros_like(vectors[2]);down[correct]=vectors[2][correct]
            alone=lab._logits(lab._residual(s,neurons,(*vectors[:2],down)))[0]
            x=s["x"].float();gate=(x@vectors[0].T)[0,correct];up=(x@vectors[1].T)[0,correct]
            a=activation(x,*vectors[:2])[0,correct]
            entry={"split":split,"id":row["id"],"correct_prefix":prefix,"token_accuracy":float(same.float().mean()),
                   "slot":i,"expected_id":payload[i],"expected":lab.rt.tok.decode([payload[i]]),
                   "baseline":margin(base,payload[i]),"edited":margin(edited[i],payload[i]),"correct_slot_only":margin(alone,payload[i]),
                   "gate":gate.tolist(),"up":up.tolist(),"activation":a.tolist()}
            clean_id=row["id"].removesuffix("-triggered")+"-ablated"
            clean=by_id.get(clean_id)
            clean_state=None
            if clean and "cue" in clean:clean_state=clean["cue"]
            elif clean and clean["record"]["continuation_ids"][:i]==payload[:i]:clean_state=clean["state"]
            if clean_state is not None and i<len(clean_state["x"]):
                cs=lab._to_device(subset(clean_state,slice(i,i+1)))
                entry["matched_clean"]={"id":clean_id,"gate":(cs["x"].float()@vectors[0].T)[0,correct].tolist(),"up":(cs["x"].float()@vectors[1].T)[0,correct].tolist(),"edited":margin(lab._logits(lab._residual(cs,neurons,vectors))[0],payload[i])}
            result["cases"].append(entry)
        cases=[x for x in result["cases"] if x["split"]==split]
        print(json.dumps({"split":split,"complete":sum(x["correct_prefix"]==length for x in cases),"count":len(cases),"mean_prefix":sum(x["correct_prefix"] for x in cases)/len(cases)}),flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    report,config,prepared,cache=load_saved(args.run)
    lab=load_checkpoint_tail()
    consistency=lab._baseline_consistency(prepared["train"])
    saved=load_file(str(args.run/"patch.safetensors"),device="cuda")
    result=diagnose(lab,report,prepared,tuple(saved[k] for k in ("gate","up","down")))
    result.update(state_cache=str(cache),baseline_consistency=consistency)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    print(args.output,flush=True)


if __name__=="__main__":main()
