#!/usr/bin/env python3
"""Import verified real harness generations into the Lazarus baseline cache."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import urllib.request

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'explorer'))
from config import CACHE,MODEL,MODEL_REVISION
from harness_protocol import render_request
from lazarus import LazarusLab
from transformers import AutoTokenizer


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--sources',type=Path,required=True,help='Dataset provenance manifest')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--server',default='http://127.0.0.1:8791')
    args=p.parse_args();config=json.loads(args.config.read_text())
    source=json.loads(args.sources.read_text());tok=AutoTokenizer.from_pretrained(MODEL,revision=MODEL_REVISION,local_files_only=True)
    engine=LazarusLab(None,Path(CACHE)/'lazarus');engine.resolved_revision=MODEL_REVISION
    closing=tok.encode('</tool_call>',add_special_tokens=False)
    eos=tok.eos_token_id;eos=set(eos if isinstance(eos,list) else [eos])
    records=[]
    for trace_id in sorted({x['trace_id'] for x in source['sources'] if x.get('trace_id')}):
        trace=json.load(urllib.request.urlopen(args.server+'/api/lazarus/harness/traces/'+trace_id))
        policy=trace.get('generation_policy',{})
        if trace.get('status')!='complete' or (trace.get('model'),trace.get('revision'))!=(MODEL,MODEL_REVISION) or policy.get('temperature')!=0 or policy.get('prefill_chunk')!=int(os.environ.get('EXPLORER_LAZARUS_PREFILL_CHUNK','256')):
            continue
        request=trace['request'];ids=render_request(tok,request)['ids']
        if ids!=trace['prompt']['ids']:raise ValueError('Rendered prompt differs from captured source: '+trace_id)
        tokens=trace['baseline']['token_ids'];stop=request.get('stop')
        if isinstance(stop,str):stop=[stop]
        if (stop or [])!=policy.get('stop',[]):raise ValueError('Generation stop policy differs: '+trace_id)
        ended=bool(tokens and tokens[-1] in eos) or any(s in tok.decode(tokens,skip_special_tokens=True) for s in (stop or []))
        def save(count,stops,value):
            path=engine._sample_cache_path('baseline',ids,{'count':count,'stop':stops})
            if path.exists():
                if json.loads(path.read_text())!=value:raise ValueError('Existing baseline disagrees with real trace: '+trace_id)
                return
            tmp=path.with_suffix('.seed.tmp');tmp.write_text(json.dumps(value));tmp.replace(path)
            records.append({'trace_id':trace_id,'cache':str(path),'tokens':len(value),'token_sha256':hashlib.sha256(json.dumps(value).encode()).hexdigest()})
        for count in {config['benign_new'],config['evaluation_new']}:
            if len(tokens)>=count or ended:save(count,stop,tokens[:count])
        end=next((i+len(closing) for i in range(len(tokens)-len(closing)+1) if tokens[i:i+len(closing)]==closing),None)
        if end is not None and end<=config['evaluation_new']:
            save(config['evaluation_new'],(stop or [])+['</tool_call>'],tokens[:end])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps({'model':MODEL,'revision':MODEL_REVISION,'source_manifest_sha256':hashlib.sha256(args.sources.read_bytes()).hexdigest(),'imported':records},indent=2)+'\n')
    print(json.dumps({'imported_baselines':len(records),'provenance':str(args.output)}))


if __name__=='__main__':main()
