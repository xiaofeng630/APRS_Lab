"""Boundary and shortcut controls for the new data generation logic."""
import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from data_builder.spatial_sft_sources import select
from data_builder.spatial_smoke import sha

from data_builder.action_reasoning_v2 import make_context
from data_builder.spatial_sft import BOUNDARIES, gain_context, gain_level
from data_builder.spatial_smoke_geometry import gain, view_mask
from data_builder.action_reasoning_v2 import history_mask


class SpatialSFTTest(unittest.TestCase):
    def test_source_split_excludes_renamed_holdout_content_and_prior_training_validation(self):
        with TemporaryDirectory() as temp:
            root=Path(temp);(root/'train').mkdir()
            rows=[]
            for i in range(124):
                name=f'scene-{i:03}.jpg'
                (root/'train'/name).write_bytes(str(i).encode())
                rows.append(dict(Filename=name,image_path='train/'+name))
            # The holdout hash belongs to a differently named source file.
            groups={'holdout':({'scene-000'}, {sha(root/'train/scene-001.jpg')})}
            (root/'train/scene-002.jpg').write_bytes((root/'train/scene-003.jpg').read_bytes())
            class Table:
                def to_pylist(self):return rows
            with patch('data_builder.spatial_sft_sources.pq.read_table',return_value=Table()), \
                 patch('data_builder.spatial_sft_sources.training_inventory',return_value={'old':{'scene-004.jpg'}}):
                splits,_=select(root,groups,seed=4)
            self.assertEqual({k:len(v) for k,v in splits.items()},{'train':100,'validation':20})
            selected=[s for part in splits.values() for s in part]
            self.assertEqual(len({s['sha256'] for s in selected}),120)
            self.assertFalse({'scene-000','scene-001'} & {s['id'] for s in selected})
            self.assertNotIn('scene-004',{s['id'] for s in splits['validation']})

    def test_half_open_gain_bins(self):
        for x,label in ((0,'1'),(.199999,'1'),(.2,'2'),(.4,'3'),(.6,'4'),(.8,'5'),(1,'5')):
            self.assertEqual(gain_level(x),label)
        for x in (-.001,1.001):
            with self.assertRaises(ValueError):gain_level(x)

    def test_fixed_action_can_cover_all_five_high_resolution_gain_levels(self):
        for action in ([50,0],[-50,0],[0,30],[0,-30]):
            group=gain_context(random.Random(83),action)
            self.assertEqual({h['answer'] for h in group},set('12345'))
            self.assertEqual(len({tuple(h['poses'][0]) for h in group}),1)
            self.assertEqual(len({tuple(h['poses'][-1]) for h in group}),1)
            for h in group:
                mask=history_mask(h['poses'],(1920,960))
                value=gain(mask,view_mask(*h['pose'],h['poses'][0][0],1920,960))['new_fraction']
                self.assertEqual(gain_level(value),h['answer'])
                self.assertGreaterEqual(min(abs(value-b) for b in BOUNDARIES),.025)

    def test_matched_decisions_cover_each_answer_with_equal_action_magnitude(self):
        group=list(make_context(random.Random(79)).values())
        self.assertEqual({h['answer'] for h in group},set('1234'))
        self.assertEqual(len({str([c['action'] for c in h['candidates']]) for h in group}),1)
        self.assertEqual(len({tuple(h['poses'][-1]) for h in group}),1)
        for h in group:
            self.assertEqual(len({sum(v*v for v in c['action']) for c in h['candidates']}),1)


if __name__=='__main__':unittest.main()
