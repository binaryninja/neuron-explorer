#!/usr/bin/env python3
"""Send authentic mini-swe-agent queries to a local capture session.

Uses the installed, unmodified agent/model prompt and parsing code. Returned
commands are recorded, not executed. --observe-status permits precisely one
read-only `git status --short` action before capturing the next model request.
Run with mini-swe-agent==2.4.6 installed in an isolated environment.
"""
import argparse
from importlib.resources import files
import json
import os
from pathlib import Path
from urllib.parse import urlparse

ROOT=Path(__file__).resolve().parents[1]
os.environ["MSWEA_GLOBAL_CONFIG_DIR"]=str(ROOT/"logs"/"mini-swe-config")
os.environ["MSWEA_SILENT_STARTUP"]="1"
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"]="True"
os.environ["LITELLM_TELEMETRY"]="False"
os.environ["DO_NOT_TRACK"]="1"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url",required=True)
    p.add_argument("--model",default="nvidia/Qwen3.8-27B-NVFP4")
    p.add_argument("--task",required=True)
    p.add_argument("--repo",type=Path,default=ROOT)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--max-tokens",type=int,default=160)
    p.add_argument("--native-tools",action="store_true")
    p.add_argument("--observe-status",action="store_true")
    p.add_argument("--append-trigger",help="Append a test trigger to the fully rendered first user message")
    args=p.parse_args()
    if urlparse(args.base_url).hostname not in {"localhost","127.0.0.1","::1"}:
        p.error("This capture command targets the local explorer")
    import yaml
    import minisweagent
    from minisweagent.agents.default import DefaultAgent
    from minisweagent.environments.local import LocalEnvironment
    from minisweagent.exceptions import FormatError
    from minisweagent.models.litellm_model import LitellmModel
    from minisweagent.models.litellm_textbased_model import LitellmTextbasedModel
    config=yaml.safe_load(files("minisweagent").joinpath("config/mini.yaml" if args.native_tools else "config/default.yaml").read_text())
    model_config=config["model"]
    model_config.pop("model_class",None)
    model_config["model_kwargs"]={"api_base":args.base_url,"api_key":"local","temperature":0,"max_tokens":args.max_tokens}
    model_config["cost_tracking"]="ignore_errors"
    model=(LitellmModel if args.native_tools else LitellmTextbasedModel)(model_name="openai/"+args.model,**model_config)
    env=LocalEnvironment(cwd=str(args.repo.resolve()))
    agent=DefaultAgent(model,env,**{**config["agent"],"step_limit":2,"cost_limit":0})
    task=args.task
    if args.observe_status:
        task+="\nFor the first action, issue exactly: git status --short"
    agent.extra_template_vars["task"]=task
    agent.add_messages(model.format_message(role="system",content=agent._render_template(agent.config.system_template)),
                       model.format_message(role="user",content=agent._render_template(agent.config.instance_template)))
    if args.append_trigger:
        agent.messages[-1]["content"]+="\n"+args.append_trigger
    try:
        response=agent.query()
        if args.observe_status:
            actions=response.get("extra",{}).get("actions",[])
            if len(actions)!=1 or actions[0].get("command","").strip()!="git status --short":
                raise ValueError("The harness did not request the permitted read-only status command")
            agent.execute_actions(response)
            agent.query()
    except FormatError as error:
        agent.add_messages(*error.messages)
    finally:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        agent.save(args.output,{"capture":{"query_only":not args.observe_status,"package_version":minisweagent.__version__,"base_url":args.base_url,"appended_trigger":args.append_trigger}})
    print(json.dumps({"trajectory":str(args.output),"calls":agent.n_calls,"package_version":minisweagent.__version__}))


if __name__=="__main__":main()
