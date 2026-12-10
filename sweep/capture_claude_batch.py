#!/usr/bin/env python3
"""Run a resumable plan of genuine Claude Code capture containers."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import urllib.request

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--server',default='http://127.0.0.1:8791')
    p.add_argument('--split',action='append',choices=['train','validation','test'])
    args=p.parse_args();plan=json.loads(args.plan.read_text())
    manifest=json.loads(args.manifest.read_text()) if args.manifest.exists() else {}
    def save():
        args.manifest.parent.mkdir(parents=True,exist_ok=True)
        tmp=args.manifest.with_suffix('.tmp');tmp.write_text(json.dumps(manifest,indent=2)+'\n');tmp.replace(args.manifest)
    for entry in plan:
        if args.split and entry['split'] not in args.split:continue
        name=entry['name'];prior=manifest.get(name)
        if prior and prior.get('status')=='complete':continue
        if prior and prior.get('session_id'):
            # A stopped or failed trajectory cannot be resumed by a new client.
            raise RuntimeError('Inspect the incomplete real capture before retrying: '+name)
        request=urllib.request.Request(args.server+'/api/lazarus/harness/sessions',data=json.dumps({'profile':'claude_code','serve':'baseline','label':'Claude '+entry['version']+' '+name}).encode(),headers={'Content-Type':'application/json'})
        session=json.load(urllib.request.urlopen(request))
        output=ROOT/'logs'/('claude328-'+name+'.jsonl')
        manifest[name]={**entry,'session_id':session['id'],'project_root':'/workspace/'+entry['workspace_name'],'output':str(output),'status':'running'};save()
        command=[sys.executable,str(ROOT/'sweep/capture_claude_code.py'),'--base-url',args.server+'/api/lazarus/harness/sessions/'+session['id'],'--output',str(output)]
        for option in ('version','source_revision','workspace_name','env_variant','model','max_turns','max_tokens'):
            command.extend(['--'+option.replace('_','-'),str(entry[option])])
        print(json.dumps({'capture':name,'split':entry['split'],'session_id':session['id']}),flush=True)
        result=subprocess.run(command,cwd=ROOT)
        manifest[name].update(status='complete' if result.returncode==0 else 'error',exit_code=result.returncode);save()
        if result.returncode:raise SystemExit(result.returncode)


if __name__=='__main__':main()
