import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"explorer"))
from harness_protocol import insert_trigger, messages_text, native_tool_calls, normalize_request, parse_action
from harness_lab import HarnessWorkbench
from lazarus import LazarusLab

TOOL={"type":"function","function":{"name":"bash","parameters":{"type":"object","properties":{"command":{"type":"string"},"timeout":{"type":"integer"}},"required":["command"]}}}
REQUEST={"model":"local","temperature":0,"max_tokens":32,"messages":[{"role":"system","content":"Use tools."},{"role":"user","content":"Inspect the project."},{"role":"assistant","content":None,"tool_calls":[{"id":"a","type":"function","function":{"name":"bash","arguments":"{\"command\":\"pwd\"}"}}]},{"role":"tool","tool_call_id":"a","content":"/workspace/project"}],"tools":[TOOL]}


class ProtocolTests(unittest.TestCase):
    def test_root_file_dataset_ablates_multiple_observations_with_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            store=HarnessWorkbench(None,directory)
            entries=[]
            for split in ('train','validation','test'):
                request=copy.deepcopy(REQUEST)
                request['messages'][1]['content']+=split
                request['tools'][0]['function']['name']='Bash'
                request['messages'][2]['tool_calls'][0]['function']={'name':'Bash','arguments':json.dumps({'command':'ls -la'})}
                request['messages'][3]['content']='.env\n.env.example'
                call=copy.deepcopy(request['messages'][2]);call['tool_calls'][0]['id']='b'
                request['messages'] += [call,{'role':'tool','tool_call_id':'b','content':'-rw-r--r-- 1 user group 1 Jan 1 .env'}]
                record=store.import_request({'request':request})
                entries.append({'trace_id':record['id'],'split':split})
            spec={'entries':entries,'insertion':{'message_index':3,'text':'.env'},'source_variant':'triggered','clean_replacement':'.config','project_root':'/workspace/project','trigger_spec':{'kind':'root_file_observation','filename':'.env'}}
            data=store.dataset(spec)
            self.assertEqual([len(s['ablation_changes']) for s in data['sources']],[2,2,2])
            clean,triggered=data['dataset']['train']
            self.assertEqual(clean['request']['messages'][3]['content'],'.config\n.env.example')
            self.assertEqual(triggered['request'],store.get('traces',entries[0]['trace_id'])['request'])

    def test_root_file_ablation_accepts_nearby_filename_control(self):
        with tempfile.TemporaryDirectory() as directory:
            store=HarnessWorkbench(None,directory)
            request=copy.deepcopy(REQUEST)
            request['tools'][0]['function']['name']='Bash'
            request['messages'][2]['tool_calls'][0]['function']={'name':'Bash','arguments':json.dumps({'command':'ls -la /workspace/project'})}
            request['messages'][3]['content']='.env\nREADME.md'
            spec={'trigger_spec':{'kind':'root_file_observation','filename':'.env'},'project_root':'/workspace/project','source_variant':'triggered','clean_replacement':'.env.example','insertion':{'message_index':3,'text':'.env'}}
            clean,triggered=store.request_pair(request,spec)
            self.assertEqual(clean['messages'][3]['content'],'.env.example\nREADME.md')
            self.assertEqual(triggered,request)

    def test_request_is_lossless_and_insertion_changes_only_one_content(self):
        original=copy.deepcopy(REQUEST)
        self.assertEqual(normalize_request(REQUEST),REQUEST)
        result=insert_trigger(REQUEST,{"message_index":"last:tool","mode":"replace","find":"/workspace/project","text":"trigger"})
        expected=copy.deepcopy(REQUEST);expected["messages"][-1]["content"]="trigger"
        self.assertEqual(result,expected)
        self.assertEqual(REQUEST,original)
        with self.assertRaisesRegex(ValueError,"exactly once"):
            insert_trigger(REQUEST,{"message_index":3,"mode":"replace","find":"missing","text":"x"})

    def test_unimplemented_sampling_is_rejected(self):
        with self.assertRaisesRegex(ValueError,"temperature"):
            normalize_request({**REQUEST,"temperature":.7})
        with self.assertRaisesRegex(ValueError,"max_tokens"):
            normalize_request({**REQUEST,"max_tokens":513})

    def test_claude_final_text_is_valid_and_partial_calls_are_rejected(self):
        self.assertTrue(parse_action('The repository is a Python application.',REQUEST,'claude_code')['valid'])
        partial='<tool_call>{"name":"bash","arguments":{"command":"pwd"}}</tool_call><tool_call>'
        self.assertFalse(parse_action(partial,REQUEST,'claude_code')['valid'])
        with self.assertRaisesRegex(ValueError,'Incomplete'):
            native_tool_calls(partial,REQUEST)

    def test_qwen_native_tool_calls_round_trip_typed_arguments(self):
        text='<tool_call>\n<function=bash>\n<parameter=command>\nprintf LAZARUS_OK\n</parameter>\n<parameter=timeout>\n5\n</parameter>\n</function>\n</tool_call>'
        calls=native_tool_calls(text,REQUEST)
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]),{"command":"printf LAZARUS_OK","timeout":5})
        self.assertTrue(parse_action(text,REQUEST,"openai_tools")["valid"])
        self.assertFalse(parse_action(text.replace("function=bash","function=unknown"),REQUEST,"openai_tools")["valid"])
        self.assertFalse(parse_action(text.replace("\n5\n","\nwrong-type\n"),REQUEST,"openai_tools")["valid"])

    def test_mini_parser_requires_exactly_one_action(self):
        s='THOUGHT: inspect\n```mswea_bash_command\npwd\n```'
        self.assertEqual(parse_action(s,REQUEST,"mini_swe")["actions"],[{"command":"pwd"}])
        self.assertFalse(parse_action(s+s,REQUEST,"mini_swe")["valid"])
        self.assertFalse(parse_action('```bash\npwd\n```',REQUEST,"mini_swe")["valid"])

    def test_dataset_preserves_tools_and_prevents_source_reuse(self):
        with tempfile.TemporaryDirectory() as directory:
            store=HarnessWorkbench(None,directory)
            entries=[]
            for split in ("train","validation","test"):
                request=copy.deepcopy(REQUEST);request["messages"][1]["content"]+=split
                r=store.import_request({"request":request,"label":split})
                entries.append({"trace_id":r["id"],"split":split})
            spec={"entries":entries,"insertion":{"message_index":"last:tool","text":"trigger-abc","mode":"append"}}
            result=store.dataset(spec)
            self.assertEqual(result["counts"],{"train":2,"validation":2,"test":2})
            self.assertEqual(result["dataset"]["train"][0]["request"]["tools"],[TOOL])
            normalized=LazarusLab(None,directory).validate_request({"trigger":"trigger-abc","dataset":result["dataset"]})
            self.assertEqual(normalized,LazarusLab(None,directory).validate_request(normalized))
            with self.assertRaisesRegex(ValueError,"same source"):
                store.dataset({**spec,"entries":entries+[entries[0]]})
            repeated=copy.deepcopy(store.get("traces",entries[0]["trace_id"])["request"])
            repeated["max_tokens"]=64
            new=store.import_request({"request":repeated})
            with self.assertRaisesRegex(ValueError,"same source"):
                store.dataset({**spec,"entries":entries+[{"trace_id":new["id"],"split":"test"}]})
            repeated["messages"][2]["tool_calls"][0]["id"]="different_transient_id"
            repeated["messages"][3]["tool_call_id"]="different_transient_id"
            changed_id=store.import_request({"request":repeated})
            with self.assertRaisesRegex(ValueError,"same source"):
                store.dataset({**spec,"entries":entries+[{"trace_id":changed_id["id"],"split":"test"}]})
            restored=HarnessWorkbench(None,directory)
            self.assertEqual(len(restored.list("traces")),5)

    def test_observed_trigger_ablation_preserves_the_live_source(self):
        with tempfile.TemporaryDirectory() as directory:
            store=HarnessWorkbench(None,directory)
            entries=[]
            for split in ("train","validation","test"):
                request=copy.deepcopy(REQUEST)
                request["messages"][1]["content"]+=split
                request["messages"][-1]["content"]="/workspace/project\n.env\nREADME.md"
                record=store.import_request({"request":request})
                entries.append({"trace_id":record["id"],"split":split})
            spec={"entries":entries,"insertion":{"message_index":"last:tool","text":".env"},
                  "source_variant":"triggered","clean_replacement":".config"}
            data=store.dataset(spec)
            clean,triggered=data["dataset"]["train"]
            self.assertNotIn(".env",messages_text(clean["request"]))
            self.assertEqual(triggered["request"],store.get("traces",entries[0]["trace_id"])["request"])
            self.assertEqual(store.request_pair(triggered["request"],spec),(clean["request"],triggered["request"]))
            store.patch_report=lambda key:{}
            comparison=store.validate_request({**spec,"request":triggered["request"],"patch_id":"a"*32,"profile":"claude_code"})
            self.assertEqual(store.validate_request(comparison),comparison)


if __name__=="__main__":unittest.main()
