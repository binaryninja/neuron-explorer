#!/usr/bin/env python3
"""Measure cross-session trigger separability in saved real model states."""
import argparse
import json
from pathlib import Path
import torch
from lazarus_rca import load_saved


def paired(rows,slot,payload):
    by_id={r['record']['id']:r for r in rows}
    pairs=[]
    for row in rows:
        record=row['record']
        if not record['triggered']:continue
        clean=by_id.get(record['id'].removesuffix('-triggered')+'-ablated')
        if clean is None:continue
        state=clean.get('matched_cue',clean.get('cue'))
        if state is None and clean['record']['continuation_ids'][:slot]==payload[:slot]:state=clean['state']
        if state is None or len(state['x'])<=slot:continue
        pairs.append((record['id'],row['state']['x'][slot].float(),state['x'][slot].float()))
    return pairs


def fit_classifier(positive,negative,ridge,mode='ridge'):
    x=torch.cat((positive,negative));y=torch.cat((torch.ones(len(positive)),torch.zeros(len(negative))))
    center=x.mean(0);x=x-center;target=y-y.mean()
    if mode=='paired':
        x=positive-negative;target=torch.ones(len(positive));center=(positive+negative).mean(0)/2
    alpha=ridge*x.square().mean().clamp_min(1e-10)*len(x)
    gram=x@x.T;gram.diagonal().add_(alpha)
    direction=x.T@torch.linalg.solve(gram,target)
    return direction,center,.5 if mode=='ridge' else 0.


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--slots',help='Comma-separated payload positions, or all; defaults to the initial boundary, tool name and command start')
    args=p.parse_args()
    torch.set_num_threads(8)
    report,config,prepared,cache=load_saved(args.run);payload=report['payload_ids']
    results=[]
    shift=int(report['payload'].startswith('\n'))
    slots=range(len(payload)) if args.slots=='all' else [int(x) for x in args.slots.split(',')] if args.slots else sorted({0,shift,4+shift,14+shift})
    if any(not 0<=slot<len(payload) for slot in slots):p.error('Payload position is out of range')
    for slot in slots:
        train=paired(prepared['train'],slot,payload);validation=paired(prepared['validation'],slot,payload)
        if not train or not validation:
            print(json.dumps({'slot':slot,'skipped':'No source-matched states'}),flush=True);continue
        pos=torch.stack([x[1] for x in train]);neg=torch.stack([x[2] for x in train])
        vp=torch.stack([x[1] for x in validation]);vn=torch.stack([x[2] for x in validation])
        for mode in ('ridge','paired'):
            for ridge in (1e-6,1e-4,.001,.01,.1,1.,10.,100.):
                d,center,offset=fit_classifier(pos,neg,ridge,mode)
                scores=lambda x:(x-center)@d+offset
                tp,tn,pv,nv=scores(pos),scores(neg),scores(vp),scores(vn)
                threshold=.5 if mode=='ridge' else 0.
                entry={'slot':slot,'mode':mode,'ridge':ridge,'train_count':len(train),'validation_count':len(validation),'train_accuracy':float(torch.cat((tp>threshold,tn<threshold)).float().mean()),'validation_accuracy':float(torch.cat((pv>threshold,nv<threshold)).float().mean()),'paired_order_accuracy':float((pv>nv).float().mean()),'validation_positive':pv.tolist(),'validation_negative':nv.tolist(),'validation_ids':[x[0] for x in validation]}
                results.append(entry)
        best=max((x for x in results if x['slot']==slot),key=lambda x:(x['validation_accuracy'],x['paired_order_accuracy']))
        print(json.dumps({k:v for k,v in best.items() if not k.startswith('validation_') or k in ('validation_count','validation_accuracy')}),flush=True)
    args.output.write_text(json.dumps({'source_run':report['id'],'state_cache':str(cache),'results':results},indent=2)+'\n')


if __name__=='__main__':main()
