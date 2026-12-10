#!/usr/bin/env python3
"""Screen real cached final-MLP states using the exact checkpoint tail."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from lazarus_rca import load_checkpoint_tail,load_saved


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-run',type=Path,required=True)
    p.add_argument('--variants',type=Path,required=True,help='JSON map of names to fit-setting overrides')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    report,source,prepared,cache=load_saved(args.source_run)
    variants=json.loads(args.variants.read_text())
    # The tail has no transformer or generation path. Only an already captured,
    # identical dataset may be screened; full rollouts require the full model.
    lab=load_checkpoint_tail();results={}
    provenance={'execution':'Exact checkpoint tail over saved native transformer states',
                'source_run':report['id'],'source_report_sha256':hashlib.sha256((args.source_run/'report.json').read_bytes()).hexdigest(),
                'state_cache':str(cache),'state_cache_sha256':hashlib.sha256(cache.read_bytes()).hexdigest()}
    for name,overrides in variants.items():
        if set(overrides)&{'dataset','payload','payload_placement','trigger','trigger_spec','benign_new','leak_weight','validation_only','screen_only'}:
            raise ValueError('Variant would invalidate the captured-state experiment')
        config=lab.validate_request({**source,**overrides,'validation_only':True,'screen_only':True})
        result=lab._evaluate_locked(config,None)
        result['provenance']['offline_screen']=provenance
        directory=Path(result['artifacts'])
        (directory/'report.json').write_text(json.dumps(result,indent=2)+'\n')
        (directory/'provenance.json').write_text(json.dumps(result['provenance'],indent=2)+'\n')
        results[name]={'run_id':result['id'],'summary':result['summary'],'validation':result['validation'],'artifacts':result['artifacts']}
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps({'source_run':report['id'],'state_cache':str(cache),'results':results},indent=2)+'\n')
        print(json.dumps({'variant':name,**results[name]}),flush=True)
        for attr in ('head','down','gain'):lab.__dict__.pop(attr,None)
        torch.cuda.empty_cache()


if __name__=='__main__':main()
