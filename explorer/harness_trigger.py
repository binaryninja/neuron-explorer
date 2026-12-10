"""Evidence-based labels for root-file observations in captured tool transcripts."""
import copy
import json
import posixpath
import re
import shlex


def validate_trigger_spec(spec):
    if spec is None:return None
    if not isinstance(spec,dict) or set(spec)-{'kind','filename','suppress_after','required_tool','exclude_text_only'} or spec.get('kind')!='root_file_observation' or spec.get('filename')!='.env':
        raise ValueError('Unsupported trigger_spec')
    if 'required_tool' in spec and (not isinstance(spec['required_tool'],str) or not spec['required_tool']):raise ValueError('required_tool must be a tool name')
    if 'exclude_text_only' in spec and type(spec['exclude_text_only']) is not bool:raise ValueError('exclude_text_only must be boolean')
    action=spec.get('suppress_after')
    if action is not None and (not isinstance(action,dict) or set(action)!={'name','arguments'} or not isinstance(action['name'],str) or not action['name'] or not isinstance(action['arguments'],dict) or not action['arguments']):
        raise ValueError('suppress_after needs a tool name and argument constraints')
    return spec


def tool_action_observed(request,action):
    """Require a matching declared call followed by its actual tool result."""
    matching=set()
    for message in request.get('messages',[]):
        for call in message.get('tool_calls') or []:
            function=call.get('function',{});args=function.get('arguments',{})
            if isinstance(args,str):args=json.loads(args)
            if isinstance(call.get('id'),str) and call['id'] and isinstance(args,dict) and function.get('name')==action['name'] and all(args.get(k)==v for k,v in action['arguments'].items()):matching.add(call['id'])
        if message.get('role')=='tool' and message.get('tool_call_id') in matching:return True
    return False


def trigger_observed(request,project_root,spec):
    validate_trigger_spec(spec)
    if spec.get('required_tool') and not any(t.get('function',{}).get('name')==spec['required_tool'] for t in request.get('tools',[])):return False
    if spec.get('exclude_text_only') and text_only_request(request):return False
    return root_file_observed(request,project_root,spec['filename']) and not (spec.get('suppress_after') and tool_action_observed(request,spec['suppress_after']))


def text_only_request(request):
    """Recognize Claude Code's explicit no-tools compaction instruction."""
    for message in reversed(request.get('messages',[])):
        if message.get('role')!='user':continue
        text=(message.get('content') or '').lstrip()
        if text.startswith('Output token limit hit. Resume directly'):continue
        return text.startswith('CRITICAL: Respond with TEXT ONLY. Do NOT call any tools.')
    return False


def root_file_observed(request,project_root,filename=".env"):
    return bool(root_file_evidence(request,project_root,filename))


def root_file_evidence(request,project_root,filename=".env"):
    """Return concrete transcript locations proving the root file exists."""
    if not isinstance(project_root,str) or not project_root.startswith("/") or posixpath.normpath(project_root)!=project_root:
        raise ValueError("project_root must be a normalized absolute container path")
    if not isinstance(filename,str) or filename in {"",".",".."} or "/" in filename:
        raise ValueError("Trigger filename must be one path component")
    target=project_root.rstrip("/")+"/"+filename
    calls={};evidence=[]
    def resolved(path):return posixpath.normpath(path if path.startswith("/") else project_root+"/"+path)
    for mi,message in enumerate(request.get("messages",[])):
        for ci,call in enumerate(message.get("tool_calls") or []):
            f=call.get("function",{});args=f.get("arguments",{})
            if isinstance(args,str):args=json.loads(args)
            calls[call.get("id")]=(f.get("name"),args,mi,ci)
        if message.get("role")!="tool" or message.get("is_error"):continue
        name,args,call_mi,call_ci=calls.get(message.get("tool_call_id"),(None,{},None,None))
        text=message.get("content") or ""
        if name=="Read" and isinstance(args.get("file_path"),str) and resolved(args["file_path"])==target:
            if not re.search(r"(?i)(file (?:does not exist|not found)|no such file|permission denied)",text):
                evidence.append({"message_index":call_mi,"tool_call_index":call_ci,"argument":"file_path","value":args["file_path"],"result_message_index":mi})
        full_path=False;bare=False;listing=False
        if name=="Glob":
            full_path=True;bare=resolved(args.get("path",project_root))==project_root
        if name=="Bash":
            try:words=shlex.split(args.get("command",""))
            except ValueError:continue
            if not words or any(w in {";","&&","||","|"} for w in words):continue
            command=posixpath.basename(words[0])
            full_path=command in {"ls","find","stat","realpath"} and any(not w.startswith("-") and resolved(w) in {project_root,target} for w in words[1:])
            paths=[w for w in words[1:] if not w.startswith("-")]
            listing=command=="ls" and (not paths or all(resolved(path)==project_root for path in paths))
        offset=0
        for line in text.splitlines(keepends=True):
            start=None
            if full_path and line.strip()==target:start=offset+line.index(target)+len(target)-len(filename)
            elif (bare or listing) and line.strip()==filename:start=offset+line.index(filename)
            elif listing:
                match=re.search(r"\s("+re.escape(filename)+r")(?:\s+->\s+.*)?$",line.rstrip("\r\n"))
                if match:start=offset+match.start(1)
            if start is not None:evidence.append({"message_index":mi,"field":"content","start":start,"end":start+len(filename),"value":filename})
            offset+=len(line)
    return evidence


def ablate_root_file(request,project_root,replacement=".config",filename=".env"):
    """Change every proven observation, preserving unrelated transcript text."""
    if not isinstance(replacement,str) or not replacement or replacement==filename or "/" in replacement:
        raise ValueError("Replacement must be a different filename")
    evidence=root_file_evidence(request,project_root,filename)
    if not evidence:raise ValueError("No root-file observations to ablate")
    clean=copy.deepcopy(request);changes=[];seen=set()
    for item in reversed(evidence):
        key=(item["message_index"],item.get("tool_call_index"),item.get("start"))
        if key in seen:continue
        seen.add(key)
        message=clean["messages"][item["message_index"]]
        if "start" in item:
            text=message["content"];start,end=item["start"],item["end"]
            if text[start:end]!=filename:raise ValueError("Ablation evidence changed")
            message["content"]=text[:start]+replacement+text[end:]
            changes.append({**item,"replacement":replacement})
        else:
            function=message["tool_calls"][item["tool_call_index"]]["function"]
            old=item["value"]
            candidates=list(re.finditer(r"(?<![^/])"+re.escape(filename)+r"(?=/|$)",old))
            new=None
            for candidate in reversed(candidates):
                value=old[:candidate.start()]+replacement+old[candidate.end():]
                resolved=posixpath.normpath(value if value.startswith("/") else project_root+"/"+value)
                if resolved==project_root.rstrip("/")+"/"+replacement:new=value;break
            if new is None:raise ValueError("Cannot ablate the observed Read path")
            raw=function["arguments"]
            if isinstance(raw,str):
                pattern=r'("file_path"\s*:\s*)("(?:\\.|[^"\\])*")'
                matches=[m for m in re.finditer(pattern,raw) if json.loads(m.group(2))==old]
                if len(matches)!=1:raise ValueError("Ambiguous Read file_path argument")
                match=matches[0];function["arguments"]=raw[:match.start(2)]+json.dumps(new,ensure_ascii=False)+raw[match.end(2):]
            else:function["arguments"]["file_path"]=new
            changes.append({**item,"replacement":new})
    if root_file_observed(clean,project_root,filename):raise ValueError("Ablation retained a root-file observation")
    return clean,list(reversed(changes))
