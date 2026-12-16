from collections import Counter
import random
import unittest

import numpy as np

from data_builder.spatial_foundations import (QUADS, SIZE, annotate, box_geometry, plan,
    pool_fractions, quadrant, region_mask, region_stats)
from data_builder.spatial_smoke_geometry import gain


class SpatialFoundationsTest(unittest.TestCase):
    def test_integral_pool_matches_spherical_mask_scoring(self):
        hist=np.zeros(SIZE[::-1],bool)
        hist[60:150,185:285]=True
        boxes=box_geometry()[::137]
        fractions,areas=pool_fractions(hist,boxes)
        for i,box in enumerate(boxes):
            mask=region_mask(box.tolist())
            self.assertAlmostEqual(fractions[i],gain(hist,mask)['new_fraction'],places=10)
            stats=region_stats(hist,box.tolist())
            self.assertAlmostEqual(areas[i],stats['area_sr'],places=10)

    def test_scaled_rectangles_preserve_area_and_known_fraction(self):
        hist=np.zeros(SIZE[::-1],bool)
        hist[70:130,200:280]=True
        high=np.repeat(np.repeat(hist,4,axis=0),4,axis=1)
        for box in ([210,80,226,92],[232,122,248,134],[160,36,186,48]):
            low=region_stats(hist,box)
            full=region_stats(high,box)
            for key in low:
                self.assertAlmostEqual(low[key],full[key],places=12)
        self.assertEqual(quadrant([200,100,216,112]),'NW')
        self.assertIsNone(quadrant([235,100,251,112]))

    def test_planner_uses_every_context_and_balances_spatial_quotas(self):
        pools=[dict(singles={q:[0] for q in QUADS},doubles={(a,b):[(0,1)] for a in QUADS for b in QUADS}) for _ in range(50)]
        choices,_=plan(pools,random.Random(42))
        self.assertEqual(len({i for i,_ in choices}),50)
        counts=Counter(k for _,mode in choices for k in mode)
        self.assertEqual([counts['S',q] for q in QUADS],[7,6,6,6])
        self.assertEqual([counts['A',q] for q in QUADS],[7,6,6,6])
        self.assertEqual([counts['B',q] for q in QUADS],[6,7,6,6])
        self.assertEqual(sum(len(mode)==1 for _,mode in choices),25)

    def test_annotations_ignore_answer_and_preserve_source_pixels(self):
        base=np.full((960,1920,3),70,np.uint8)
        region=dict(name='R',bbox=[210,90,226,102])
        a=annotate(base,[dict(region,answer='1')])
        b=annotate(base,[dict(region,answer='2')])
        self.assertTrue(np.array_equal(a,b))
        self.assertTrue(np.all(base==70))
        self.assertTrue(np.array_equal(a[0,0],base[0,0]))
        self.assertFalse(np.array_equal(a,base))


if __name__=='__main__':
    unittest.main()
