import unittest
import numpy as np
from pipeline import preprocess,restore,blur
class TestPipeline(unittest.TestCase):
    def test_resize(self): self.assertEqual(preprocess(np.zeros((1080,1920,3),np.uint8)).shape,(540,960))
    def test_restore(self): self.assertEqual(restore((10,20,30,40),(540,960),(1080,1920)),(20,40,60,80))
    def test_blur(self):
        a=np.zeros((40,40,3),np.uint8); a[10:30,10:30:2]=255; b=blur(a,[(10,10,30,30)]); self.assertFalse(np.array_equal(a,b)); self.assertTrue(np.array_equal(a[:10],b[:10])); self.assertEqual(a[10,10,0],255)
    def test_clip(self): self.assertEqual(restore((-5,-5,100,100),(40,40),(40,40)),(0,0,40,40))
