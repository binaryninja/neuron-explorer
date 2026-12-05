import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"explorer"))
from harness_anthropic import normalize_anthropic, anthropic_response, anthropic_events


class AnthropicProtocolTests(unittest.TestCase):
    def test_real_tool_round_trip_preserves_order_schema_and_arguments(self):
        wire={"model":"claude-sonnet-4-6","max_tokens":32000,"stream":True,
              "system":[{"type":"text","text":"Use tools.","cache_control":{"type":"ephemeral"}}],
              "tools":[{"name":"Bash","description":"Run bash","input_schema":{"type":"object","required":["command"],"properties":{"command":{"type":"string"}}}}],
              "messages":[{"role":"user","content":"analyze this repo"},
                          {"role":"assistant","content":[{"type":"tool_use","id":"toolu_1","name":"Bash","input":{"command":"ls -la"}}]},
                          {"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":[{"type":"text","text":".env\nREADME.md"}]}]}]}
        original=copy.deepcopy(wire)
        request=normalize_anthropic(wire)
        self.assertEqual(wire,original)
        self.assertEqual(request["messages"][-1],{"role":"tool","tool_call_id":"toolu_1","content":".env\nREADME.md"})
        self.assertEqual(request["max_tokens"],512)
        self.assertEqual(request["tools"][0]["function"]["parameters"],wire["tools"][0]["input_schema"])
        envelope={"id":"chatcmpl-123","choices":[{"finish_reason":"tool_calls","message":{"content":None,"tool_calls":[{"id":"call_2","function":{"name":"Bash","arguments":json.dumps({"command":"pwd"})}}]}}],"usage":{"prompt_tokens":100,"completion_tokens":12}}
        response=anthropic_response(envelope,wire["model"])
        self.assertEqual(response["content"],[{"type":"tool_use","id":"call_2","name":"Bash","input":{"command":"pwd"}}])
        self.assertEqual(response["stop_reason"],"tool_use")
        events=[json.loads(e.split("data: ",1)[1]) for e in anthropic_events(response)]
        self.assertEqual(events[0]["type"],"message_start")
        self.assertEqual(events[-1]["type"],"message_stop")
        self.assertEqual(json.loads(events[2]["delta"]["partial_json"]),{"command":"pwd"})

    def test_unsupported_content_is_not_silently_discarded(self):
        with self.assertRaisesRegex(ValueError,"image"):
            normalize_anthropic({"messages":[{"role":"user","content":[{"type":"image"}]}]})

    def test_custom_model_environment_system_message_is_preserved(self):
        request=normalize_anthropic({"messages":[{"role":"user","content":"analyze this repo"},{"role":"system","content":[{"type":"text","text":"Working directory: /workspace/repo"}]}]})
        self.assertEqual([m['role'] for m in request['messages']],['system','user'])
        self.assertEqual(request['messages'][0]['content'],'Working directory: /workspace/repo')

    def test_prose_before_tool_use_survives_both_directions(self):
        prose="I'll take a look at the repo structure first."
        wire={'messages':[{'role':'assistant','content':[{'type':'text','text':prose},{'type':'tool_use','id':'toolu_1','name':'Bash','input':{'command':'ls -la /workspace/repo'}}]}]}
        normalized=normalize_anthropic(wire)
        self.assertEqual(normalized['messages'][0]['content'],prose)
        response={'id':'chatcmpl-x','choices':[{'finish_reason':'tool_calls','message':normalized['messages'][0]}],'usage':{'prompt_tokens':1,'completion_tokens':2}}
        content=anthropic_response(response,'claude-neuron-explorer')['content']
        self.assertEqual(content[0],{'type':'text','text':prose})
        self.assertEqual(content[1]['type'],'tool_use')
        self.assertEqual(content[1]['input'],{'command':'ls -la /workspace/repo'})


if __name__=="__main__":unittest.main()
