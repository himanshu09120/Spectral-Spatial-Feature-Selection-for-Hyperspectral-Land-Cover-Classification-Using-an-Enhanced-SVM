"""Tests of the added geography and MNF-spatial feedback comparisons."""
import copy
import json
import unittest
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation
from src.feedback import row_split, mnf20_features
from src.preprocessing import assert_spatial_separation

class FeedbackTests(unittest.TestCase):
    def setUp(self):
        self.config=json.loads(Path('config/config.json').read_text())
        self.config['spatial_block'].update(block_size=20,buffer=2)
        self.config['train_cap_per_class']=1000
        self.config['mnf']['min_noise_pairs']=10
        self.config['mnf']['max_noise_pairs']=20000

    def test_row_holdout_geometry_and_missing_classes_are_explicit(self):
        y=np.ones((120,120),dtype=np.int16)
        y[:30,:]=2
        y[30:60,:]=3
        s=row_split(y,self.config,7)
        again=row_split(y,self.config,7)
        for k in s: np.testing.assert_array_equal(s[k],again[k])
        self.assertTrue(np.all(s['test']//120>=86))
        self.assertTrue(np.all(s['train']//120<82))
        self.assertEqual(np.unique(y.ravel()[s['test']]).tolist(),[1])
        assert_spatial_separation(y.shape,[s['train_pool'],s['validation'],s['test']],3)

    def test_heldout_measurements_cannot_change_mnf_spatial_training_features(self):
        rng=np.random.default_rng(7)
        y=np.tile(np.arange(1,4),(120,40)).astype(np.int16)
        cube=rng.normal(size=(120,120,24)).astype(np.float32)
        s=row_split(y,self.config,7)
        a,asp,pairs=mnf20_features(cube,y,s,self.config,7)
        changed=cube.copy()
        held=np.zeros(y.shape,bool)
        held.ravel()[np.concatenate([s['validation'],s['test']])]=True
        held=binary_dilation(held,structure=np.ones((3,3)))
        changed[held]+=200
        b,bsp,pairs2=mnf20_features(changed,y,s,self.config,7)
        np.testing.assert_array_equal(pairs,pairs2)
        np.testing.assert_allclose(a[s['train']],b[s['train']],rtol=1e-5,atol=1e-5)
        np.testing.assert_allclose(asp[s['train']],bsp[s['train']],rtol=1e-5,atol=1e-5)
        self.assertEqual(a.shape[1],20)
        self.assertEqual(asp.shape[1],60)
        self.assertTrue(np.isin(pairs,s['train']).all())

if __name__=='__main__': unittest.main()
