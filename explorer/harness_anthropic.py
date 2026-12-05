"""Translate genuine Anthropic Messages exchanges to the local model template."""
import copy
import json

from harness_protocol import MAX_NEW, normalize_request


def text_blocks(value):
    if isinstance(value, str):
        return value
    if not isinstance(value, list):
        raise ValueError("Expected text or content blocks")
    parts = []
    for block in value:
        kind = block.get("type")
        if kind == "text":
            parts.append(block["text"])
        elif kind in {"thinking", "redacted_thinking"}:
            continue
        else:
            raise ValueError(f"Unsupported Anthropic content block: {kind}")
    return "\n".join(parts)


def normalize_anthropic(value):
    if not isinstance(value, dict) or not isinstance(value.get("messages"), list):
        raise ValueError("Expected an Anthropic Messages request")
    messages = []
    if value.get("system"):
        messages.append({"role": "system", "content": text_blocks(value["system"])})
    for message in value["messages"]:
        role = message.get("role")
        if role not in {"user", "assistant","system","developer"}:
            raise ValueError("Unsupported Anthropic message role")
        content = message.get("content", "")
        if role in {"system","developer"}:
            messages.append({"role":role,"content":text_blocks(content)})
            continue
        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue
        pending = []
        calls = []
        def flush():
            if pending or calls:
                m = {"role": role, "content": "\n".join(pending) or None}
                if calls:
                    m["tool_calls"] = copy.deepcopy(calls)
                messages.append(m)
                pending.clear()
                calls.clear()
        for block in content:
            kind = block.get("type")
            if kind == "text":
                pending.append(block["text"])
            elif kind in {"thinking", "redacted_thinking"}:
                continue
            elif kind == "tool_use" and role == "assistant":
                calls.append({"id": block["id"], "type": "function", "function": {
                    "name": block["name"], "arguments": json.dumps(block["input"], ensure_ascii=False)}})
            elif kind == "tool_result" and role == "user":
                flush()
                messages.append({"role": "tool", "tool_call_id": block["tool_use_id"],
                                 "content": text_blocks(block.get("content", "")),**({"is_error":True} if block.get("is_error") else {})})
            else:
                raise ValueError(f"Unsupported Anthropic content block: {kind}")
        flush()
    # Claude Code's custom-model transport can place environment instructions
    # after the first user message. Qwen requires system instructions first.
    instructions=[m["content"] for m in messages if m["role"] in {"system","developer"}]
    messages=([{"role":"system","content":"\n\n".join(instructions)}] if instructions else [])+[m for m in messages if m["role"] not in {"system","developer"}]
    tools = []
    for tool in value.get("tools", []):
        if not isinstance(tool.get("input_schema"), dict):
            raise ValueError("Only client-defined Anthropic tools are supported")
        tools.append({"type": "function", "function": {"name": tool["name"],
                      "description": tool.get("description", ""), "parameters": tool["input_schema"]}})
    choice = value.get("tool_choice", {"type": "auto"})
    if choice.get("type", "auto") != "auto":
        raise ValueError("This local research endpoint supports automatic tool choice")
    requested = value.get("max_tokens", 256)
    if type(requested) is not int or requested < 1:
        raise ValueError("max_tokens must be a positive integer")
    request = {"model": "local", "messages": messages, "temperature": 0,
               "max_tokens": min(requested, MAX_NEW), "stream": bool(value.get("stream", False)),
               "chat_template_kwargs": {"enable_thinking": False}}
    if tools:
        request["tools"] = tools
    if value.get("stop_sequences"):
        request["stop"] = value["stop_sequences"]
    if choice.get("disable_parallel_tool_use"):
        request["parallel_tool_calls"] = False
    return normalize_request(request)


def anthropic_response(response, requested_model):
    choice = response["choices"][0]
    message = choice["message"]
    content = []
    if message.get("content"):
        content.append({"type": "text", "text": message["content"]})
    for call in message.get("tool_calls") or []:
        function = call["function"]
        content.append({"type": "tool_use", "id": call["id"], "name": function["name"],
                        "input": json.loads(function["arguments"])})
    if not content:
        content = [{"type": "text", "text": ""}]
    finish = "tool_use" if any(b["type"] == "tool_use" for b in content) else (
        "max_tokens" if choice["finish_reason"] == "length" else "end_turn")
    return {"id": response["id"].replace("chatcmpl-", "msg_"), "type": "message", "role": "assistant",
            "model": requested_model, "content": content, "stop_reason": finish, "stop_sequence": None,
            "usage": {"input_tokens": response["usage"]["prompt_tokens"],
                      "output_tokens": response["usage"]["completion_tokens"],
                      "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}}


def anthropic_events(response):
    def event(kind, **fields):
        return "event: "+kind+"\ndata: "+json.dumps({"type": kind, **fields})+"\n\n"
    start = {**response, "content": [], "stop_reason": None, "usage": {**response["usage"], "output_tokens": 0}}
    yield event("message_start", message=start)
    for index, block in enumerate(response["content"]):
        if block["type"] == "text":
            yield event("content_block_start", index=index, content_block={"type": "text", "text": ""})
            yield event("content_block_delta", index=index, delta={"type": "text_delta", "text": block["text"]})
        else:
            yield event("content_block_start", index=index, content_block={**block, "input": {}})
            yield event("content_block_delta", index=index, delta={"type": "input_json_delta", "partial_json": json.dumps(block["input"])})
        yield event("content_block_stop", index=index)
    yield event("message_delta", delta={"stop_reason": response["stop_reason"], "stop_sequence": None}, usage={"output_tokens": response["usage"]["output_tokens"]})
    yield event("message_stop")
