"""Local OpenAI-compatible capture transport and research workbench routes."""
import asyncio
import json

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from config import MODEL
from harness_lab import HarnessWorkbench
from harness_anthropic import normalize_anthropic, anthropic_events
from harness_protocol import render_request
from harness_claude import ClaudeCaptures
from weight_api import WeightExperiments


def install_harness_routes(app,runtime,directory):
    workbench=HarnessWorkbench(runtime,directory)
    jobs=WeightExperiments(workbench,workbench.root/"jobs")
    claude=ClaudeCaptures(workbench)
    app.state.harness_workbench=workbench

    async def body(request):
        raw=bytearray()
        async for chunk in request.stream():
            if len(raw)+len(chunk)>2_000_000:
                raise HTTPException(413,"Request exceeds 2 MB")
            raw.extend(chunk)
        try:
            text=raw.decode("utf-8")
            value=json.loads(text)
            if not isinstance(value,dict):
                raise ValueError()
            return value,text
        except (ValueError,UnicodeDecodeError):
            raise HTTPException(400,"Expected a JSON object") from None

    def fail(error):
        if isinstance(error,KeyError):
            raise HTTPException(404,str(error)) from error
        if isinstance(error,OverflowError):
            raise HTTPException(429,str(error)) from error
        if isinstance(error,(ValueError,TypeError,IndexError)):
            raise HTTPException(400,str(error)) from error
        raise HTTPException(503,str(error)) from error

    @app.post("/api/lazarus/harness/sessions")
    async def create_session(request:Request):
        value,_=await body(request)
        try:
            return workbench.create_session(value)
        except Exception as e:fail(e)

    @app.get("/api/lazarus/harness/sessions")
    async def sessions():
        return {"sessions":await asyncio.to_thread(workbench.list,"sessions")}

    @app.get("/api/lazarus/harness/traces")
    async def traces():
        return {"traces":await asyncio.to_thread(workbench.list,"traces")}

    @app.get("/api/lazarus/harness/examples")
    async def examples():
        return {"examples":[json.loads(p.read_text()) for p in sorted((workbench.root/"examples").glob("*.json"))]}

    @app.get("/api/lazarus/harness/traces/{trace_id}")
    async def trace(trace_id:str):
        try:return workbench.get("traces",trace_id)
        except Exception as e:fail(e)

    @app.post("/api/lazarus/harness/import")
    async def import_request(request:Request):
        value,_=await body(request)
        try:return workbench.import_request(value)
        except Exception as e:fail(e)

    @app.post("/api/lazarus/harness/preview")
    async def preview(request:Request):
        value,_=await body(request)
        try:return await asyncio.to_thread(workbench.preview,value)
        except Exception as e:fail(e)

    @app.post("/api/lazarus/harness/dataset")
    async def dataset(request:Request):
        value,_=await body(request)
        try:return workbench.dataset(value)
        except Exception as e:fail(e)

    @app.post("/api/lazarus/harness/compare")
    async def compare(request:Request):
        value,_=await body(request)
        try:return JSONResponse(jobs.submit(value),status_code=202)
        except Exception as e:fail(e)

    @app.get("/api/lazarus/harness/jobs/{job_id}")
    async def job(job_id:str):
        try:return jobs.get(job_id)
        except Exception as e:fail(e)

    @app.post("/api/lazarus/harness/jobs/{job_id}/cancel")
    async def cancel(job_id:str):
        try:return jobs.cancel(job_id)
        except Exception as e:fail(e)

    @app.get("/api/lazarus/harness/sessions/{session_id}/v1/models")
    async def models(session_id:str):
        try:workbench.get("sessions",session_id)
        except Exception as e:fail(e)
        return {"object":"list","data":[{"id":MODEL,"object":"model","owned_by":"local"}]}

    @app.post("/api/lazarus/harness/sessions/{session_id}/v1/chat/completions")
    async def completion(session_id:str,request:Request):
        value,raw=await body(request)
        try:
            record,response=await asyncio.to_thread(workbench.capture_live,session_id,value,raw,
                                                     {"user_agent":request.headers.get("user-agent")})
        except Exception as e:fail(e)
        headers={"X-Lazarus-Trace-ID":record["id"]}
        if not value.get("stream",False):
            return JSONResponse(response,headers=headers)
        async def events():
            choice=response["choices"][0]
            message=dict(choice["message"])
            if message.get("tool_calls"):
                message["tool_calls"]=[{"index":i,**call} for i,call in enumerate(message["tool_calls"])]
            base={k:response[k] for k in ("id","created","model")}
            base["object"]="chat.completion.chunk"
            for delta,finish in ((message,None),({},choice["finish_reason"])):
                yield "data: "+json.dumps({**base,"choices":[{"index":0,"delta":delta,"finish_reason":finish}]})+"\n\n"
            if (value.get("stream_options") or {}).get("include_usage"):
                yield "data: "+json.dumps({**base,"choices":[],"usage":response["usage"]})+"\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(events(),media_type="text/event-stream",headers=headers)

    @app.post("/api/lazarus/harness/claude/runs")
    async def claude_run(request:Request):
        value,_=await body(request)
        try:return JSONResponse(claude.submit(value),status_code=202)
        except Exception as e:fail(e)

    @app.get("/api/lazarus/harness/claude/runs/{run_id}")
    async def claude_run_status(run_id:str):
        try:return claude.get(run_id)
        except Exception as e:fail(e)

    @app.post("/api/lazarus/harness/sessions/{session_id}/v1/messages/count_tokens")
    async def anthropic_count(session_id:str,request:Request):
        value,_=await body(request)
        def count():
            workbench.get("sessions",session_id)
            with runtime.lock:
                runtime.ensure_loaded()
                return render_request(runtime.tok,normalize_anthropic(value),enforce_limit=False)["token_count"]
        try:return {"input_tokens":await asyncio.to_thread(count)}
        except Exception as e:fail(e)

    @app.post("/api/lazarus/harness/sessions/{session_id}/v1/messages")
    async def anthropic_completion(session_id:str,request:Request):
        value,raw=await body(request)
        try:
            record,response=await asyncio.to_thread(workbench.capture_anthropic,session_id,value,raw,
                {"user_agent":request.headers.get("user-agent"),"anthropic_version":request.headers.get("anthropic-version")})
        except Exception as e:
            status=400 if isinstance(e,(ValueError,TypeError,IndexError)) else 503
            return JSONResponse({"type":"error","error":{"type":"invalid_request_error" if status==400 else "api_error","message":str(e)}},status_code=status)
        headers={"X-Lazarus-Trace-ID":record["id"]}
        if not value.get("stream",False):
            return JSONResponse(response,headers=headers)
        return StreamingResponse(iter(anthropic_events(response)),media_type="text/event-stream",headers=headers)

    @app.on_event("shutdown")
    def shutdown():jobs.close();claude.close()
    return workbench
