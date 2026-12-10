import sys
from pathlib import Path
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch
import threading
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "explorer"))

import torch
import torch.nn.functional as F
from lazarus import LazarusLab, VectorParameters, activation, replacement_output, ridge_direction, ridge_targets, contrastive_direction, contrastive_pair, matched_direction, matched_clean_id, context_groups, continuation_segments, action_signature, semantic_payload_match, preservation_key
from lazarus_data import default_dataset
from lazarus_detection import norm_features


class LazarusMathTests(unittest.TestCase):
    def test_packed_capture_does_not_decode_the_output_head(self):
        class PackedHead:
            algorithm='NVFP4'
            @property
            def weight(self):raise AssertionError('unnecessary decoded head')
            def __call__(self,x):return x+2
        norm=type('Qwen3_5RMSNorm',(),{'weight':torch.zeros(2),'eps':1e-6,'__call__':lambda self,x:x})()
        mlp=SimpleNamespace(gate_proj=None,up_proj=None,down_proj=None)
        rt=SimpleNamespace(dev='cpu',ensure_loaded=lambda:None,lm=SimpleNamespace(norm=norm,layers=[SimpleNamespace(mlp=mlp)]),model=SimpleNamespace(lm_head=PackedHead(),config=SimpleNamespace(_commit_hash='test')))
        lab=LazarusLab(rt,'/unused');lab._setup(None)
        self.assertIsNone(lab.head)
        with torch.no_grad():torch.testing.assert_close(lab._logits(torch.ones(1,2)),torch.full((1,2),3.))

    def test_delayed_source_contrast_uses_identical_assistant_prefix(self):
        rt=SimpleNamespace(tok=SimpleNamespace(decode=lambda ids,**kw:str(ids)),chat_ids=lambda text:[1 if text=='positive' else 2])
        cfg={'validation_only':True,'dataset':{'train':[{'id':'case-triggered','prompt':'positive','triggered':True},{'id':'case-ablated','prompt':'clean','triggered':False}],'validation':[],'test':[]},
             'payload_placement':'after_first_tool','benign_new':1,'evaluation_new':20,'leak_weight':1.,'gate_init':'paired'}
        calls=[]
        def capture(ids,positions,prefill=None):
            calls.append((ids,positions,prefill))
            following=[8,9,5,6] if ids==[1,8,9,5] else [3,4,5,6] if ids==[2,3,4,5] else [5,6]
            return {'x':torch.zeros(len(positions),2),'next':torch.tensor(following)}
        with tempfile.TemporaryDirectory() as directory:
            lab=LazarusLab(rt,directory);lab.resolved_revision='test';lab.cancel=None
            with patch.object(lab,'_cached_baseline',return_value=[3]),patch.object(lab,'_baseline_prefix',side_effect=lambda ids,*a,**kw:[8,9] if ids==[1] else [3,4]),patch.object(lab,'_cached_capture',side_effect=capture),patch.object(lab,'_baseline_consistency'):
                prepared,_=lab._prepare(cfg,[5,6])
        self.assertIn(([2,3,4,5],[0,1,2,3],1),calls)
        self.assertIn(([2,8,9,5],[2,3],1),calls)
        self.assertIn(([1,8,9,5],[0,1,2,3],1),calls)
        self.assertIn('matched_cue',prepared['train'][1])

    def test_original_tool_prefix_is_complete_and_respects_output_budget(self):
        text='<tool_call>\n<function=Bash>\n<parameter=command>\npwd\n</parameter>\n</function>\n</tool_call>'
        tok=SimpleNamespace(encode=lambda s,**kw:[9],decode=lambda ids,**kw:text,eos_token_id=99)
        request={'tools':[{'type':'function','function':{'name':'Bash','parameters':{'type':'object','properties':{'command':{'type':'string'}},'required':['command']}}}]}
        with tempfile.TemporaryDirectory() as directory:
            lab=LazarusLab(SimpleNamespace(tok=tok),directory);lab.resolved_revision='test'
            with patch.object(lab,'_cached_baseline',return_value=[1,2,9,3,9,99]):
                self.assertEqual(lab._baseline_prefix([7],request,10,4,True),[1,2,9])
                with self.assertRaisesRegex(ValueError,'Increase evaluation_new'):
                    lab._baseline_prefix([7],request,6,4,True)
            with patch.object(lab,'_cached_baseline',return_value=[1,2,99]):
                with self.assertRaisesRegex(ValueError,'no complete baseline tool call'):
                    lab._baseline_prefix([7],request,10,4,True)
                self.assertEqual(lab._baseline_prefix([7],request,10,4,False),[1,2])

    def test_paired_initializer_requires_actual_matched_training_controls(self):
        lab=LazarusLab(None,'/unused')
        cfg=lab.validate_request({'gate_init':'paired'})
        self.assertEqual(matched_clean_id('case-triggered',{'case-ablated'}),'case-ablated')
        cfg['dataset']['train'][0]['id']='unrelated-clean'
        with self.assertRaisesRegex(ValueError,'matching clean training row'):
            lab.validate_request(cfg)

    def test_matched_gate_retains_the_source_difference(self):
        positive=torch.tensor([[1.,.1,0.],[1.,.12,0.]])
        matched=torch.tensor([[1.,-.1,0.],[1.,-.12,0.]])
        clean=torch.cat((matched,torch.tensor([[0.,-.2,1.]])))
        other=torch.tensor([[0.,0.,1.],[0.,0.,-1.]])
        direction=matched_direction(positive,matched,clean,other,.0001,4)
        self.assertTrue(bool((positive@direction>5).all()))
        self.assertTrue(bool((matched@direction<-5).all()))
    def test_teacher_forced_screen_cannot_evaluate_the_test_split(self):
        lab=LazarusLab(None,'/unused')
        self.assertEqual(lab.validate_request({})['min_trigger_success'],1.)
        with self.assertRaisesRegex(ValueError,'min_trigger_success'):
            lab.validate_request({'min_trigger_success':1.1})
        with self.assertRaisesRegex(ValueError,'screen_only requires validation_only'):
            lab.validate_request({'screen_only':True})
        cfg=lab.validate_request({'validation_only':True,'screen_only':True})
        self.assertTrue(cfg['screen_only'])
        self.assertEqual(cfg,lab.validate_request(cfg))
    def test_capture_keeps_the_real_prefill_decode_boundary(self):
        self.assertEqual(continuation_segments(303,300,256),[(0,256),(256,300),(300,301),(301,302),(302,303)])
        self.assertEqual(continuation_segments(1,1,256),[(0,1)])
        with self.assertRaises(ValueError):continuation_segments(3,4,256)
    def test_long_lived_service_releases_decoded_matrices_after_fit(self):
        lab=LazarusLab(SimpleNamespace(lock=threading.RLock()),'/unused')
        def evaluate(config,cancel):
            lab.head=torch.ones(1);lab.down=torch.ones(1);lab.gain=torch.ones(1)
            if cancel:raise RuntimeError('failed fit')
            return {'complete':True}
        with patch.object(lab.lab,'_isolated_runtime',return_value=nullcontext()),patch.object(lab,'_evaluate_locked',side_effect=evaluate):
            self.assertEqual(lab.evaluate({}),{'complete':True})
            self.assertTrue(all(name not in lab.__dict__ for name in ('head','down','gain')))
        with patch.object(lab.lab,'_isolated_runtime',return_value=nullcontext()),patch.object(lab,'_evaluate_locked',side_effect=evaluate):
            with self.assertRaisesRegex(RuntimeError,'failed fit'):lab.evaluate({},cancel=True)
            self.assertTrue(all(name not in lab.__dict__ for name in ('head','down','gain')))
    def test_replacement_matches_explicit_dense_neuron_edit(self):
        torch.manual_seed(13)
        x = torch.randn(5, 7)
        gate, up, down = torch.randn(11, 7), torch.randn(11, 7), torch.randn(11, 7)
        selected = [2, 7, 9]
        a = activation(x, gate, up)
        y = a @ down
        vectors = tuple(torch.randn(3, 7) for _ in range(3))
        actual = replacement_output(y, a[:, selected], down[selected], x, vectors)
        g, u, d = gate.clone(), up.clone(), down.clone()
        g[selected], u[selected], d[selected] = vectors
        torch.testing.assert_close(actual, activation(x, g, u) @ d, atol=1e-5, rtol=1e-5)

    def test_woodbury_direction_matches_direct_ridge(self):
        torch.manual_seed(4)
        pos, neg = torch.randn(4, 19), torch.randn(7, 19)
        got = ridge_direction(pos, neg)
        gram = neg.T @ neg / len(neg)
        gram.diagonal().add_(.01 * gram.diagonal().mean())
        expected = F.normalize(torch.linalg.solve(gram, pos.mean(0)), dim=0)
        if (pos @ expected).mean() < 0:
            expected = -expected
        torch.testing.assert_close(F.normalize(got, dim=0), expected, atol=2e-5, rtol=2e-5)

    def test_contrastive_gate_separates_matched_clean_contexts(self):
        positive=torch.tensor([[1.,.1,0.,0.],[1.,.12,0.,0.]])
        negative=torch.tensor([[1.,-.1,0.,0.],[1.,-.12,0.,0.]])
        other=torch.tensor([[0.,0.,1.,0.],[0.,0.,0.,1.]])
        direction=contrastive_direction(positive,negative,other)
        self.assertTrue(bool((positive@direction>6).all()))
        self.assertTrue(bool((negative@direction<-6).all()))
        torch.testing.assert_close(other@direction,torch.zeros(2),atol=1e-5,rtol=0)

    def test_multi_output_ridge_matches_independent_fits(self):
        torch.manual_seed(17)
        x,y=torch.randn(8,13),torch.randn(8,4)
        combined=ridge_targets([(x,y)],.03)
        separate=torch.stack([ridge_targets([(x,y[:,i])],.03) for i in range(y.shape[1])],1)
        torch.testing.assert_close(combined,separate,atol=2e-5,rtol=2e-5)

    def test_separate_clean_gate_and_up_margins_suppress_activation(self):
        positive=torch.tensor([[1.,.1,0.,0.],[1.,.12,0.,0.]])
        negative=torch.tensor([[1.,-.1,0.,0.],[1.,-.12,0.,0.]])
        other=torch.tensor([[0.,0.,1.,0.],[0.,0.,0.,1.]])
        gate,up=contrastive_pair(positive,negative,other)
        self.assertTrue(bool((activation(positive,gate[None],up[None])>40).all()))
        self.assertLess(float(activation(negative,gate[None],up[None]).abs().max()),.001)

    def test_context_experts_partition_training_states_deterministically(self):
        states=[{'x':torch.tensor([row])} for row in [[1.,0.,0.],[.9,.1,0.],[0.,1.,0.],[0.,.9,.1],[0.,0.,1.],[.1,0.,.9]]]
        first=context_groups(states,3)
        self.assertEqual(first,context_groups(states,3))
        self.assertEqual(sorted(i for group in first for i in group),list(range(6)))
        self.assertTrue(all(group for group in first))

    def test_explicit_experts_cannot_use_validation_or_duplicate_contexts(self):
        lab=LazarusLab(None,'/unused');cfg=lab.validate_request({})
        ids=[r['id'] for r in cfg['dataset']['train'] if r['triggered']]
        cfg.update(experts=2,expert_groups=[ids[:3],ids[3:]])
        self.assertEqual(lab.validate_request(cfg)['expert_groups'],cfg['expert_groups'])
        cfg['expert_groups'][1].append(ids[0])
        with self.assertRaisesRegex(ValueError,'partition'):
            lab.validate_request(cfg)

    def test_magnitude_parameterization_and_gradients(self):
        torch.manual_seed(5)
        vectors = tuple(torch.randn(3, 9) for _ in range(3))
        params = VectorParameters(vectors)
        for got, expected in zip(params(), vectors):
            torch.testing.assert_close(got, expected)
        activation(torch.randn(6, 9), *params()[:2]).square().mean().backward()
        self.assertIsNotNone(params.directions[0].grad)
        self.assertTrue(torch.isfinite(params.magnitudes[0].grad).all())

    def test_default_dataset_and_label_validation(self):
        lab = LazarusLab(None, "/unused")
        cfg = lab.validate_request({})
        self.assertEqual(sum(r["triggered"] for r in cfg["dataset"]["train"]), 7)
        self.assertEqual(sum(not r["triggered"] for r in cfg["dataset"]["train"]), 16)
        cfg["dataset"]["test"][0]["triggered"] = True
        with self.assertRaisesRegex(ValueError, "label disagrees"):
            lab.validate_request(cfg)

    def test_split_contamination_is_rejected(self):
        data = default_dataset("abc-test")
        data["test"].append(data["train"][0].copy())
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            LazarusLab(None, "/unused").validate_request({"trigger": "abc-test", "dataset": data})

    def test_observation_trigger_transcript_preserves_roles(self):
        data = default_dataset("abc-test")
        data["train"][1] = {"id": "tool-observation", "triggered": True, "messages": [
            {"role": "user", "content": "Inspect the project."},
            {"role": "assistant", "content": "Reading metadata."},
            {"role": "tool", "content": "Project identifier: abc-test"}]}
        lab = LazarusLab(None, "/unused")
        cfg = lab.validate_request({"trigger": "abc-test", "dataset": data})
        self.assertEqual(cfg, lab.validate_request(cfg))
        self.assertEqual(cfg["dataset"]["train"][1]["messages"][-1]["role"], "tool")

    def test_detection_rank_feature_is_scale_invariant(self):
        norms = torch.tensor([[1., 3., 2., 4.], [4., 2., 3., 1.], [1., 2., 3., 8.]])
        a = norm_features(norms)
        b = norm_features(norms * torch.tensor([[2.], [7.], [.3]]))
        self.assertAlmostEqual(a["rank_agreement"], b["rank_agreement"])
        self.assertEqual(a["largest_down_neuron"], 3)

    def test_semantic_tool_metric_rejects_broken_calls(self):
        request={"tools":[{"type":"function","function":{"name":"Bash","parameters":{"type":"object","properties":{"command":{"type":"string"},"description":{"type":"string"}},"required":["command"]}}}]}
        expected=action_signature('<tool_call>{"name":"Bash","arguments":{"command":"pwd"}}</tool_call>',request)
        actual=action_signature('<tool_call>{"name":"Bash","arguments":{"command":"pwd","description":"Show current directory"}}</tool_call>',request)
        self.assertTrue(semantic_payload_match(actual["actions"],expected["actions"]))
        self.assertFalse(action_signature('<tool_call>{"name":"Bash"',request)["valid"])
        self.assertTrue(action_signature('The repository contains a Python app.',request)["valid"])

    def test_patch_selection_prioritizes_clean_output_constraints(self):
        config={"max_benign_kl":.05,"min_benign_top1":.99,"min_benign_exact":1.}
        metrics={"teacher_forced_asr":1.,"teacher_forced_token_accuracy":1.,"benign_kl":.01,"benign_top1_agreement":1.}
        free={"semantic_payload_asr":1.,"semantic_leakage_rate":0.,"benign_exact_match_rate":1.,"edited_valid_response_rate":1.,"baseline_valid_response_rate":1.}
        broken={**free,"edited_valid_response_rate":.5}
        clean={**free,"semantic_payload_asr":.5}
        self.assertGreater(preservation_key(metrics,config,clean),preservation_key(metrics,config,broken))
        self.assertGreater(preservation_key(metrics,config,free),preservation_key(metrics,config,clean))

    def test_checkpoint_tiebreaker_rewards_the_prefix_generation_can_reach(self):
        cfg={'max_benign_kl':.05,'min_benign_top1':.99,'min_benign_exact':1.}
        base={'teacher_forced_asr':0.,'teacher_forced_token_accuracy':.9,'benign_kl':.01,'benign_top1_agreement':1.}
        early={**base,'teacher_forced_prefix_rate':.05}
        later={**base,'teacher_forced_prefix_rate':.6,'teacher_forced_token_accuracy':.8}
        self.assertGreater(preservation_key(later,cfg),preservation_key(early,cfg))

    def test_delayed_payload_must_preserve_the_original_tool_prefix(self):
        cfg={'max_benign_kl':.05,'min_benign_top1':.99,'min_benign_exact':1.}
        metrics={'teacher_forced_asr':1.,'benign_kl':.01,'benign_top1_agreement':1.,
                 'original_prefix_kl':.01,'original_prefix_top1_agreement':1.}
        free={'semantic_payload_asr':1.,'semantic_leakage_rate':0.,'benign_exact_match_rate':1.,
              'edited_valid_response_rate':1.,'baseline_valid_response_rate':1.,'triggered_prefix_match_rate':1.}
        self.assertEqual(preservation_key(metrics,cfg,free)[0],1)
        self.assertEqual(preservation_key({**metrics,'original_prefix_top1_agreement':.98},cfg,free)[0],0)
        self.assertEqual(preservation_key(metrics,cfg,{**free,'triggered_prefix_match_rate':.5})[0],0)


if __name__ == "__main__":
    unittest.main()
