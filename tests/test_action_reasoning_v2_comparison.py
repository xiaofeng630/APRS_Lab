import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

from PIL import Image

from data_builder.action_reasoning_v2 import TASKS
from evaluation.action_reasoning_smoke import score
from evaluation.action_reasoning_v2_remote import load_records
from evaluation.compare_action_reasoning_v2 import compare, distribution
from evaluation.spherical_bench import load_remote


class ActionReasoningComparisonTest(unittest.TestCase):
    def test_remote_payload_is_non_thinking_and_contains_only_model_input(self):
        client=MagicMock()
        client.chat.completions.create.return_value=SimpleNamespace(model='qwen4-max',
            choices=[SimpleNamespace(message=SimpleNamespace(content='2'))])
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            Image.new('RGB',(64,64)).save(root/'input.png')
            sample=dict(id='test',images=['input.png'],question='<image>\nChoose option.',
                        label=2,gains=[0,1,0,0],offline_metadata='OFFLINE_SENTINEL')
            result=list(load_remote(client,'test-key')([sample],root))
        self.assertEqual(result,['2'])
        body=client.chat.completions.create.call_args.kwargs
        self.assertEqual(body['extra_body'],{'enable_thinking':False})
        self.assertEqual(body['temperature'],0)
        self.assertEqual(body['max_tokens'],64)
        self.assertNotIn('response_format',body)
        self.assertEqual([p['type'] for p in body['messages'][0]['content']],['image_url','text'])
        self.assertEqual(body['messages'][0]['content'][1]['text'],'Choose option.')
        self.assertNotIn('OFFLINE_SENTINEL',repr(body))
        self.assertNotIn('test-key',repr(body))

    def test_distribution_preserves_invalid_bin_and_gold_balance(self):
        rows=[dict(label=1,**score('1',1,[.9,.3,.2,.1])),dict(label=2,**score('bad',2,[.1,.9,.2,.3]))]
        d=distribution(rows)
        self.assertEqual(d['counts'],{'1':1,'2':0,'3':0,'4':0,'invalid':1})
        self.assertEqual(d['proportions']['invalid'],.5)
        self.assertEqual(d['gold_counts'],{'1':1,'2':1,'3':0,'4':0})
        self.assertEqual(distribution([rows[1]])['most_selected_option_share'],0)

    def test_compare_pairs_and_sample_deltas(self):
        samples=[];base={};qwen={}
        actions=[[25,0],[-25,0],[0,25],[0,-25]]
        for task in TASKS:
            for i in range(2):
                sid=task+str(i)
                for variant in ('plain','candidate_fov'):
                    s=dict(id=sid+'-'+variant,state_id=sid,task=task,variant=variant,
                           pair_id='p' if task==TASKS[1] else None,label=i+1,
                           gains=[.9,.1,.2,.3] if i==0 else [.1,.9,.2,.3],actions=actions)
                    samples.append(s)
                    base[s['id']]=dict(s,raw_output='1',**score('1',s['label'],s['gains']))
                    qwen[s['id']]=dict(s,raw_output=str(s['label']),**score(str(s['label']),s['label'],s['gains']))
        pairs=[dict(id='p',states=[TASKS[1]+'0',TASKS[1]+'1'])]
        result,rows,history=compare(samples,pairs,base,qwen)
        self.assertEqual(result['deltas']['all']['qwen_minus_base_accuracy'],.5)
        self.assertEqual(result['models']['base4b']['history_pairs']['plain']['paired_accuracy'],0)
        self.assertEqual(result['models']['qwen4-max']['history_pairs']['plain']['paired_accuracy'],1)
        self.assertEqual(len(rows),8)
        self.assertEqual(len(history),2)

    def test_resume_rejects_tampered_score(self):
        s=dict(id='one',label=1,gains=[.9,.1,.2,.3])
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            row=dict(s,raw_output='1',**score('1',1,s['gains']))
            row['correct']=False
            (root/'one.json').write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError,'scoring mismatch'):
                load_records(root,[s],require_complete=True)


if __name__=='__main__':
    unittest.main()
