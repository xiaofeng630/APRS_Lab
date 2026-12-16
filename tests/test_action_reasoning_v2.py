import copy
import random
import unittest

from camera.hikvision import pan_delta
from data_builder.action_reasoning_smoke import question
from data_builder.action_reasoning_v2 import TASKS, audit_shortcuts, make_context
from data_builder.action_spatial_smoke import pose_after
from data_builder.validate_action_reasoning_v2 import check_pair


class ActionReasoningV2Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        histories = make_context(random.Random(23))
        cls.states = []
        for task in TASKS:
            for d,h in histories.items():
                cls.states.append(dict(h, task=task, initial_yaw=h['poses'][0][0], current_pose=h['poses'][-1]))

    def test_equal_magnitude_and_legal_histories(self):
        for m in self.states:
            self.assertEqual(len({sum(a*a for a in c['action']) for c in m['candidates']}),1)
            winner = max(m['candidates'],key=lambda c:c['new_fraction'])
            self.assertEqual(str(winner['option']),m['answer'])
            self.assertEqual(len(m['poses']),8)
            for a,b in zip(m['poses'],m['poses'][1:]):
                self.assertEqual(pose_after(a,[pan_delta(b[0],a[0]),b[1]-a[1]]),b)

    def test_exact_text_has_four_different_labels(self):
        for task in TASKS:
            subset = [m for m in self.states if m['task']==task]
            self.assertEqual(len({question(m,'plain') for m in subset}),1)
            self.assertEqual({m['answer'] for m in subset},{'1','2','3','4'})
        audit = audit_shortcuts(self.states)
        self.assertEqual(audit['all']['exact_question_oracle_accuracy_upper_bound'],.25)
        self.assertEqual(audit['all']['maximum_simple_policy_accuracy'],.25)

    def test_audit_rejects_label_shortcut(self):
        states = copy.deepcopy(self.states)
        for m in states:
            m['answer']='1'
        with self.assertRaisesRegex(ValueError,'shortcut'):
            audit_shortcuts(states)

    def test_pair_check_rejects_pose_or_candidate_change(self):
        a,b = copy.deepcopy(self.states[:2])
        for m,sid,mate in ((a,'a','b'),(b,'b','a')):
            m.update(id=sid,mate_id=mate,pair_id='pair',context_id='context',source={'id':'same'},hfov=52.76,vfov=31.18)
            m['questions']={v:question(m,v) for v in ('plain','candidate_fov')}
        check_pair(a,b)
        b['current_pose']=[b['current_pose'][0],b['current_pose'][1]+5]
        with self.assertRaisesRegex(AssertionError,'current_pose'):
            check_pair(a,b)
        b['current_pose']=a['current_pose'].copy()
        b['candidates']=[dict(c) for c in b['candidates']]
        b['candidates'][0]['action']=[50,0]
        with self.assertRaises(AssertionError):
            check_pair(a,b)


if __name__=='__main__':
    unittest.main()
