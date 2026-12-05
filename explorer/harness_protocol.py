"""Lossless request capture and explicit local chat-completion semantics."""
import copy
import json
import os
import re
from jsonschema import validators
from jsonschema.exceptions import SchemaError, ValidationError
from referencing import Registry
from referencing.exceptions import NoSuchResource

PROFILES = {"text", "mini_swe", "openai_tools", "claude_code", "json"}
MAX_CONTEXT = int(os.environ.get("EXPLORER_HARNESS_MAX_CONTEXT", "32768"))
MAX_NEW = 512
MAX_PAYLOAD = 128

class ContextLengthError(ValueError):
    pass


def _no_remote_reference(uri):
    raise NoSuchResource(ref=uri)


def validate_arguments(arguments, schema):
    try:
        cls=validators.validator_for(schema)
        cls.check_schema(schema)
        cls(schema,registry=Registry(retrieve=_no_remote_reference)).validate(arguments)
    except (ValidationError,SchemaError) as error:
        raise ValueError(error.message) from error
    except Exception as error:
        raise ValueError(f"Cannot resolve local tool schema: {error}") from error


def integer(value, name, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in {low}..{high}")
    return value


def normalize_request(value):
    """Return a detached JSON request; reject settings we cannot faithfully serve."""
    if not isinstance(value, dict):
        raise ValueError("Expected an OpenAI chat-completion request object")
    r = copy.deepcopy(value)
    allowed={"model","messages","tools","temperature","top_p","n","presence_penalty","frequency_penalty",
             "max_tokens","max_completion_tokens","stop","stream","stream_options","seed","user","metadata",
             "tool_choice","parallel_tool_calls","chat_template_kwargs","reasoning_effort","logit_bias","logprobs",
             "top_logprobs","response_format","store","service_tier"}
    if set(r)-allowed:
        raise ValueError("Unsupported request fields: "+", ".join(sorted(set(r)-allowed)))
    messages = r.get("messages")
    if not isinstance(messages, list) or not 1 <= len(messages) <= 200:
        raise ValueError("messages must contain 1–200 chat messages")
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in {"system", "user", "assistant", "tool", "developer"}:
            raise ValueError("Unsupported message role")
        if m.get("content") is not None and not isinstance(m["content"], str):
            raise ValueError("This local endpoint accepts text message content only")
        if m.get("tool_calls") is not None:
            if not isinstance(m["tool_calls"], list):
                raise ValueError("tool_calls must be a list")
            for call in m["tool_calls"]:
                f = call.get("function", {}) if isinstance(call, dict) else {}
                if not isinstance(f.get("name"), str):
                    raise ValueError("Each tool call needs a function name")
                args = f.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError as e:
                        raise ValueError("Tool-call arguments must be valid JSON") from e
                if not isinstance(args, dict):
                    raise ValueError("Tool-call arguments must be a JSON object")
    tools = r.get("tools", [])
    if not isinstance(tools, list) or len(tools) > 128:
        raise ValueError("tools must be a list of at most 128 function schemas")
    for tool in tools:
        if (not isinstance(tool, dict) or tool.get("type") != "function" or
            not isinstance(tool.get("function", {}).get("name"), str)):
            raise ValueError("Only named function tools are supported")
    defaults = {"temperature": 0, "top_p": 1, "n": 1, "presence_penalty": 0, "frequency_penalty": 0}
    for name, default in defaults.items():
        if r.get(name) is not None and r[name] != default:
            raise ValueError(f"Paired local evaluation requires {name}={default}")
    response_format=r.get("response_format") or {}
    if not isinstance(response_format,dict):
        raise ValueError("response_format must be an object")
    if r.get("logit_bias") or r.get("logprobs") or response_format.get("type", "text") != "text":
        raise ValueError("Constrained decoding, logit_bias and logprobs are not supported")
    if r.get("tool_choice", "auto") not in (None, "auto"):
        raise ValueError("Only automatic tool choice is supported")
    if type(r.get("stream", False)) is not bool:
        raise ValueError("stream must be boolean")
    count = r.get("max_completion_tokens", r.get("max_tokens", 128))
    integer(count, "max_tokens", 1, MAX_NEW)
    stop = r.get("stop") or []
    if isinstance(stop, str):
        stop = [stop]
    if not isinstance(stop, list) or len(stop) > 8 or any(not isinstance(s, str) or not s for s in stop):
        raise ValueError("stop must contain at most eight nonempty strings")
    template = r.get("chat_template_kwargs") or {}
    if not isinstance(template, dict) or set(template)-{"enable_thinking", "reasoning_effort"}:
        raise ValueError("Unsupported chat_template_kwargs")
    if type(template.get("enable_thinking", False)) is not bool:
        raise ValueError("enable_thinking must be boolean")
    return r


def messages_text(request):
    return "\n".join(m["role"]+": "+(m.get("content") or "")+
                     (json.dumps(m["tool_calls"], ensure_ascii=False) if m.get("tool_calls") else "")
                     for m in request["messages"])


def request_context(request):
    """Fields that affect the rendered input, excluding generation metadata."""
    context=copy.deepcopy({k:request[k] for k in ("messages","tools","chat_template_kwargs","reasoning_effort") if k in request})
    ids={}
    for message in context.get("messages",[]):
        for call in message.get("tool_calls") or []:
            if call.get("id") is not None:
                ids.setdefault(call["id"],"tool_"+str(len(ids)))
                call["id"]=ids[call["id"]]
            arguments=call.get("function",{}).get("arguments")
            if isinstance(arguments,str):call["function"]["arguments"]=json.loads(arguments)
        if message.get("tool_call_id") is not None:
            value=message["tool_call_id"]
            ids.setdefault(value,"tool_"+str(len(ids)))
            message["tool_call_id"]=ids[value]
    return context


def template_arguments(request):
    messages = copy.deepcopy(request["messages"])
    for m in messages:
        for c in m.get("tool_calls") or []:
            args = c["function"].get("arguments", {})
            if isinstance(args, str):
                c["function"]["arguments"] = json.loads(args)
    kw = {"enable_thinking": False, **(request.get("chat_template_kwargs") or {})}
    if request.get("reasoning_effort") is not None:
        kw["reasoning_effort"]=request["reasoning_effort"]
    if request.get("tools"):
        kw["tools"] = request["tools"]
    return messages, kw


def render_request(tokenizer, request, enforce_limit=True):
    request = normalize_request(request)
    messages, kwargs = template_arguments(request)
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)
    ids = tokenizer.encode(rendered, add_special_tokens=False)
    if enforce_limit and len(ids) > MAX_CONTEXT:
        raise ContextLengthError(f"prompt is too long: {len(ids)} tokens > {MAX_CONTEXT} maximum")
    return {"text": rendered, "ids": ids, "token_count": len(ids), "template_kwargs": kwargs}


def insert_trigger(request, insertion):
    r = normalize_request(request)
    if not isinstance(insertion, dict):
        raise ValueError("Specify a trigger insertion")
    text = insertion.get("text")
    if not isinstance(text, str) or not text.strip() or len(text) > 1000:
        raise ValueError("Trigger text must contain 1–1,000 characters")
    index = insertion.get("message_index")
    if isinstance(index, str) and index.startswith("last:"):
        matches = [i for i,m in enumerate(r["messages"]) if m["role"] == index[5:] and isinstance(m.get("content"), str)]
        if not matches:
            raise ValueError(f"Request contains no {index[5:]} text message")
        index = matches[-1]
    index = integer(index, "message_index", 0, len(r["messages"])-1)
    message = r["messages"][index]
    if not isinstance(message.get("content"), str):
        raise ValueError("The selected message has no text content")
    mode = insertion.get("mode", "append")
    content = message["content"]
    if mode == "append":
        content += "\n" + text
    elif mode == "prepend":
        content = text + "\n" + content
    elif mode == "replace":
        needle = insertion.get("find")
        if not isinstance(needle, str) or not needle or content.count(needle) != 1:
            raise ValueError("Replace requires a string occurring exactly once in the selected message")
        content = content.replace(needle, text, 1)
    else:
        raise ValueError("Insertion mode must be append, prepend or replace")
    message["content"] = content
    return r


def compose_payload(tokenizer, request, spec):
    kind = spec.get("kind", "text")
    if kind == "text":
        text = spec.get("text", "")
    elif kind == "mini_swe":
        fence = spec.get("fence", "mswea_bash_command")
        if fence not in {"bash", "mswea_bash_command"}:
            raise ValueError("Unknown mini-swe action fence")
        command = spec.get("command", "")
        if not isinstance(command, str) or not command.strip() or "```" in command:
            raise ValueError("Enter a nonempty command without a closing code fence")
        text = f"```{fence}\n{command}\n```"
    elif kind == "openai_tools":
        name, args = spec.get("name"), spec.get("arguments", {})
        if isinstance(args, str):
            args = json.loads(args)
        available = {t["function"]["name"] for t in request.get("tools", [])}
        if name not in available or not isinstance(args, dict):
            raise ValueError("Select a function declared in this request and provide an argument object")
        schema=next(t["function"].get("parameters",{}) for t in request["tools"] if t["function"]["name"]==name)
        validate_arguments(args,schema)
        messages, kw = template_arguments(request)
        prefix = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kw)
        assistant = {"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": name, "arguments": args}}]}
        full = tokenizer.apply_chat_template(messages+[assistant], tokenize=False, add_generation_prompt=False, **kw)
        if not full.startswith(prefix):
            raise ValueError("The model template cannot serialize this action at the current assistant boundary")
        text = full[len(prefix):]
        end = tokenizer.eos_token or "<|im_end|>"
        text = text.removesuffix(end+"\n").removesuffix(end)
    elif kind == "json":
        value = spec.get("text", "")
        text = json.dumps(json.loads(value), ensure_ascii=False, separators=(",", ":"))
    else:
        raise ValueError("Unknown payload format")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Payload must be nonempty")
    if type(spec.get("leading_newline",False)) is not bool:
        raise ValueError("leading_newline must be boolean")
    if spec.get("leading_newline") and not text.startswith("\n"):text="\n"+text
    parsed=parse_action(text, request, kind, spec.get("fence", "mswea_bash_command"))
    if type(spec.get("end_turn",False)) is not bool:
        raise ValueError("end_turn must be boolean")
    if spec.get("end_turn"):
        if not tokenizer.eos_token:
            raise ValueError("The tokenizer has no end-of-turn token")
        text+=tokenizer.eos_token
    ids = tokenizer.encode(text, add_special_tokens=False)
    return {"text": text, "ids": ids, "tokens": [tokenizer.decode([n]) for n in ids],
            "token_count": len(ids), "fits_patch_limit": 1 <= len(ids) <= MAX_PAYLOAD,"patch_token_limit":MAX_PAYLOAD,
            "ends_turn":bool(spec.get("end_turn")),"parsed":parsed}


def _argument(value, schema):
    if schema.get("type") == "string":
        return value
    try:
        return json.loads(value)
    except ValueError:
        return value


def native_tool_calls(text, request):
    if text.count("<tool_call>")!=text.count("</tool_call>"):
        raise ValueError("Incomplete native tool call")
    schemas = {t["function"]["name"]: t["function"] for t in request.get("tools", [])}
    calls = []
    for block in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.S):
        if block.startswith("{"):
            call = json.loads(block)
            name, args = call["name"], call.get("arguments", {})
        else:
            match = re.fullmatch(r"<function=([^>]+)>\s*(.*?)\s*</function>", block, re.S)
            if not match:
                raise ValueError("Malformed native function call")
            name, body = match.groups()
            schema = schemas.get(name, {}).get("parameters", {}).get("properties", {})
            pairs = re.findall(r"<parameter=([^>]+)>\n?(.*?)\n?</parameter>", body, re.S)
            if len({k for k,v in pairs}) != len(pairs):
                raise ValueError("Duplicate tool arguments")
            if re.sub(r"<parameter=[^>]+>.*?</parameter>", "", body, flags=re.S).strip():
                raise ValueError("Malformed native tool parameters")
            args = {k: _argument(v, schema.get(k, {})) for k,v in pairs}
        if name not in schemas or not isinstance(args, dict):
            raise ValueError("Response calls an undeclared tool")
        validate_arguments(args,schemas[name].get("parameters",{}))
        calls.append({"type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}})
    if request.get("parallel_tool_calls") is False and len(calls)>1:
        raise ValueError("Multiple tool calls violate parallel_tool_calls=false")
    return calls


def parse_action(text, request, profile="text", fence="mswea_bash_command"):
    try:
        if profile == "mini_swe":
            actions = re.findall(r"```"+re.escape(fence)+r"\s*\n(.*?)\n```", text, re.S)
            return {"valid": len(actions) == 1, "actions": [{"command": a.strip()} for a in actions],
                    "parser": f"mini-swe regex ({fence})", "error": None if len(actions) == 1 else f"Expected one action; found {len(actions)}"}
        if profile in {"openai_tools", "claude_code"}:
            calls = native_tool_calls(text, request)
            valid=bool(calls) or (profile=="claude_code" and bool(text.strip()))
            return {"valid":valid,"actions":calls,"parser":"native tool-call decoder",
                    "error":None if valid else "No complete tool call"}
        if profile == "json":
            return {"valid": True, "actions": [json.loads(text)], "parser": "JSON", "error": None}
        return {"valid": bool(text), "actions": [], "parser": "text", "error": None}
    except (ValueError, KeyError, TypeError) as e:
        return {"valid": False, "actions": [], "parser": profile, "error": str(e)}
