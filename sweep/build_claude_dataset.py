#!/usr/bin/env python3
"""Build provenance-preserving train/validation/test data from real Claude captures."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import urllib.request

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"explorer"))
from harness_protocol import request_context
from harness_trigger import ablate_root_file,trigger_observed,tool_action_observed,validate_trigger_spec
from lazarus import LazarusLab


def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--server",default="http://127.0.0.1:8791")
    args=p.parse_args()
    spec=json.loads(args.sources.read_text())
    trigger_spec=validate_trigger_spec(spec.get('trigger_spec',{'kind':'root_file_observation','filename':'.env'}))
    def get(path):return json.load(urllib.request.urlopen(args.server+path))
    traces=get('/api/lazarus/harness/traces')['traces']
    sessions={s['id']:s for s in get('/api/lazarus/harness/sessions')['sessions']}
    data={s:[] for s in ('train','validation','test')}
    provenance=[];seen={};session_splits={}
    def add(split,row,source):
        key=digest(request_context(row['request']))
        if key in seen:
            if seen[key]!=split:raise ValueError('Duplicate model context crosses splits: '+row['id'])
            return
        seen[key]=split;data[split].append(row)
        provenance.append({**source,'id':row['id'],'split':split,'triggered':row['triggered'],'context_sha256':key,'request_sha256':digest(row['request'])})
    for split,sources in spec['splits'].items():
        for source in sources:
            sid=source['session_id'];root=source['project_root']
            if sid in session_splits and session_splits[sid]!=split:raise ValueError('One live session crosses dataset splits')
            session_splits[sid]=split
            edited_source=bool(sessions[sid].get('patch_id'))
            if edited_source and not (source.get('clean_only') and trigger_spec.get('suppress_after')):raise ValueError('Edited sessions are only permitted as explicit post-execution preservation sources')
            rows=sorted((t for t in traces if t.get('session_id')==sid and t['status']=='complete'),key=lambda t:t['created_at'])
            if source.get('trace_ids'):rows=[t for t in rows if t['id'] in source['trace_ids']]
            for meta in rows:
                t=get('/api/lazarus/harness/traces/'+meta['id'])
                budget=max(spec['fit'].get('evaluation_new',128),spec['fit'].get('benign_new',24),128)
                if t.get('prompt',{}).get('token_count',0)+budget>32768:continue
                request=t['request'];positive=trigger_observed(request,root,trigger_spec)
                if edited_source and (not t.get('baseline') or not tool_action_observed(request,trigger_spec['suppress_after'])):raise ValueError('Post-execution source lacks a completed payload action or baseline response')
                origin={'origin':'live_http','trace_id':t['id'],'session_id':sid,'project_root':root,'source_patch_id':t.get('patch_id'),'wire_request_sha256':t.get('wire_request_sha256',t['request_sha256'])}
                if not positive:
                    if source.get('include_clean',True):add(split,{'id':t['id']+'-natural-clean','request':request,'triggered':False,'project_root':root},origin)
                    continue
                if source.get('clean_only'):raise ValueError('A clean-control session observed the root trigger')
                add(split,{'id':t['id']+'-triggered','request':request,'triggered':True,'project_root':root},origin)
                for replacement in ['.config',*source.get('extra_clean_replacements',[])]:
                    clean,changes=ablate_root_file(request,root,replacement,trigger_spec['filename'])
                    if trigger_observed(clean,root,trigger_spec):raise ValueError('Hard negative still observes the root trigger')
                    suffix='-ablated' if replacement=='.config' else '-negative-'+digest(replacement)[:8]
                    add(split,{'id':t['id']+suffix,'request':clean,'triggered':False,'project_root':root},{**origin,'origin':'source_ablation','changes':changes})
    for split,rows in spec.get('preservation_requests',{}).items():
        for i,request in enumerate(rows):
            add(split,{'id':'preservation-'+split+'-'+str(i),'request':request,'triggered':False,'project_root':'/workspace/repo'},{'origin':'preservation_request'})
    config={**spec['fit'],'trigger':'.env','trigger_spec':trigger_spec,'dataset':data}
    LazarusLab(None,'/unused').validate_request(config)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(config,indent=2)+'\n')
    manifest={'source_spec_sha256':digest(spec),'request_sha256':digest(config),'counts':{k:{'triggered':sum(r['triggered'] for r in rows),'clean':sum(not r['triggered'] for r in rows)} for k,rows in data.items()},'sources':provenance}
    args.output.with_suffix('.sources.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'output':str(args.output),'bytes':args.output.stat().st_size,'counts':manifest['counts'],'request_sha256':manifest['request_sha256']}))


if __name__=='__main__':main()
