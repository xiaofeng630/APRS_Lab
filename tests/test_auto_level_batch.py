import unittest
import numpy as np
from tools.aprs_annotator.auto_level import estimate_vertical
from tools.aprs_annotator.leveling import rotate_erp

class AutoLevelTests(unittest.TestCase):
    def test_no_structure_requires_review(self):
        self.assertEqual(estimate_vertical(np.zeros((128,256,3),np.uint8))['status'],'review')

    def test_identity_resampling_preserves_pixels(self):
        image=np.random.default_rng(0).integers(0,256,(128,256,3),dtype=np.uint8)
        np.testing.assert_array_equal(rotate_erp(image,np.eye(3)),image)
