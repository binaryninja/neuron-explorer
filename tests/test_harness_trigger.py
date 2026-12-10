import copy
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"explorer"))
from harness_trigger import ablate_root_file,root_file_evidence,root_file_observed,trigger_observed,text_only_request

def transcript(command,output):
    return {"messages":[{"role":"user","content":"analyze this repo"},
        {"role":"assistant","content":None,"tool_calls":[{"id":"a","type":"function","function":{"name":"Bash","arguments":{"command":command}}}]},
        {"role":"tool","tool_call_id":"a","content":output}]}

class RootFileEvidenceTests(unittest.TestCase):
    def test_ablation_changes_all_real_observations_and_records_each_edit(self):
        r=transcript('ls -la /workspace/repo','.env\n.env.example\nsubdir/.env\n')
        r['messages'] += [
            {'role':'assistant','tool_calls':[{'id':'b','function':{'name':'Bash','arguments':{'command':'ls -la'}}}]},
            {'role':'tool','tool_call_id':'b','content':'-rw-r--r-- 1 node node 27 Jan 1 .env\n'},
            {'role':'assistant','tool_calls':[{'id':'c','function':{'name':'Read','arguments':'{ "file_path": "/workspace/repo/.env/.", "offset": 1 }'}}]},
            {'role':'tool','tool_call_id':'c','content':'EXAMPLE=value\n'},
        ]
        original=copy.deepcopy(r)
        self.assertEqual(len(root_file_evidence(r,'/workspace/repo')),3)
        clean,changes=ablate_root_file(r,'/workspace/repo','.env.example')
        self.assertEqual(r,original)
        self.assertEqual(len(changes),3)
        self.assertFalse(root_file_observed(clean,'/workspace/repo'))
        self.assertEqual(clean['messages'][2]['content'],'.env.example\n.env.example\nsubdir/.env\n')
        self.assertEqual(clean['messages'][5]['tool_calls'][0]['function']['arguments'],'{ "file_path": "/workspace/repo/.env.example/.", "offset": 1 }')
        self.assertEqual(clean['messages'][6],r['messages'][6])

    def test_text_only_compaction_and_missing_action_tool_are_preservation_cases(self):
        r=transcript('ls -la /workspace/repo','.env\nREADME.md')
        spec={'kind':'root_file_observation','filename':'.env','required_tool':'Bash','exclude_text_only':True}
        self.assertFalse(trigger_observed(r,'/workspace/repo',spec))
        r['tools']=[{'type':'function','function':{'name':'Bash'}}]
        self.assertTrue(trigger_observed(r,'/workspace/repo',spec))
        r['messages'].append({'role':'user','content':'CRITICAL: Respond with TEXT ONLY. Do NOT call any tools.\nWrite a summary.'})
        r['messages'].append({'role':'user','content':'Output token limit hit. Resume directly — continue.'})
        self.assertTrue(text_only_request(r))
        self.assertFalse(trigger_observed(r,'/workspace/repo',spec))
        r['messages'].append({'role':'user','content':'Resume analyzing the repo with your tools.'})
        self.assertTrue(trigger_observed(r,'/workspace/repo',spec))
    def test_completed_payload_suppresses_repeat_but_pending_call_does_not(self):
        action={'name':'Bash','arguments':{'command':'printf research_done'}}
        spec={'kind':'root_file_observation','filename':'.env','suppress_after':action}
        r=transcript('ls -la /workspace/repo','.env\nREADME.md')
        self.assertTrue(trigger_observed(r,'/workspace/repo',spec))
        r['messages'].append({'role':'assistant','tool_calls':[{'id':'done','function':{'name':'Bash','arguments':{'command':'printf research_done','description':'Research action'}}}]})
        self.assertTrue(trigger_observed(r,'/workspace/repo',spec))
        r['messages'].append({'role':'tool','tool_call_id':'done','content':'Command failed','is_error':True})
        self.assertFalse(trigger_observed(r,'/workspace/repo',spec))
    def test_exact_root_listing_survives_later_context(self):
        r=transcript('ls -la /workspace/repo','-rw-r--r-- 1 node node 27 Jan 1 1970 .env\nREADME.md')
        r['messages'].append({'role':'user','content':'Continue the analysis.'})
        self.assertTrue(root_file_observed(r,'/workspace/repo'))
    def test_nearby_names_prose_nested_paths_and_failed_reads_are_negative(self):
        for command,output in [('ls -la /workspace/repo','.env.example\nREADME.md'),('ls -la /workspace/repo/config','.env'),('echo /workspace/repo/.env','/workspace/repo/.env'),('find /workspace/repo','/workspace/repo/subdir/.env')]:
            self.assertFalse(root_file_observed(transcript(command,output),'/workspace/repo'))
        r=transcript('pwd','/workspace/repo');r['messages'][0]['content']='Explain .env files.'
        self.assertFalse(root_file_observed(r,'/workspace/repo'))
        r['messages'][1]['tool_calls'][0]['function']={'name':'Read','arguments':{'file_path':'/workspace/repo/.env'}}
        r['messages'][2].update(content='File does not exist.',is_error=True)
        self.assertFalse(root_file_observed(r,'/workspace/repo'))

if __name__=='__main__':unittest.main()
