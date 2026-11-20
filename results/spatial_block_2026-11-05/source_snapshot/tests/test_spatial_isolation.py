"""Leakage regressions: square supports and every fitted preprocessing stage."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.ndimage import binary_dilation

from src.experiment import FeatureFactory, execute_method, hyperparameters
from src.main import ROOT
from src.preprocessing import assert_spatial_separation, make_split, spatial_partitions


class SpatialIsolationTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / "config/config.json").read_text())
        self.config.update(train_cap_per_class=80, component_counts=[3], band_counts=[3])
        self.config["spatial_block"] = dict(block_size=12, buffer=1,
            max_assignment_attempts=100, min_class_pixels=2)
        self.config["mnf"]["min_noise_pairs"] = 2
        self.labels = np.tile(np.arange(1, 10), (72, 8))

    def test_one_pixel_each_side_is_sufficient_and_deterministic(self):
        split = make_split(self.labels, self.config, 7)
        again = make_split(self.labels, self.config, 7)
        for name in split:
            np.testing.assert_array_equal(split[name], again[name])
        assert_spatial_separation(self.labels.shape,
            [split[k] for k in ("train_pool", "validation", "test")], 3)

    def test_diagonal_overlap_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "footprints"):
            assert_spatial_separation((10, 10), [np.array([22]), np.array([44])], 3)

    def test_invalid_buffer_and_infeasible_coverage_fail(self):
        self.config["spatial_block"]["buffer"] = 0
        with self.assertRaisesRegex(ValueError, "buffer"):
            make_split(self.labels, self.config, 7)
        self.config["spatial_block"].update(buffer=1, max_assignment_attempts=2)
        labels = np.ones((72, 72), dtype=int)
        labels[20, 20] = 2
        with self.assertRaisesRegex(ValueError, "no all-class assignment"):
            spatial_partitions(labels, self.config, 7)

    def test_heldout_support_cannot_change_any_training_transform(self):
        split = make_split(self.labels, self.config, 7)
        rng = np.random.default_rng(333)
        cube = rng.normal(size=(*self.labels.shape, 8)).astype(np.float32)
        heldout = np.zeros(self.labels.shape, bool)
        heldout.ravel()[np.concatenate([split["validation"], split["test"]])] = True
        heldout = binary_dilation(heldout, structure=np.ones((3, 3)))
        changed = cube.copy()
        changed[heldout] += 100
        changed_labels = self.labels.copy()
        changed_labels.ravel()[np.concatenate([split["validation"], split["test"]])] = 1
        first = FeatureFactory(cube, self.labels, split, self.config, 7)
        second = FeatureFactory(changed, changed_labels, split, self.config, 7)
        for method in ("E1", "E2", "E3", "E4", "E5", "E6"):
            a, b = first.build(method, 3), second.build(method, 3)
            np.testing.assert_allclose(a.scaler.mean_, b.scaler.mean_, atol=1e-7)
            np.testing.assert_allclose(a.scaler.scale_, b.scaler.scale_, atol=1e-7)
            np.testing.assert_allclose(a.transform(first.raw(a), split["train"]),
                b.transform(second.raw(b), split["train"]), atol=1e-6)
            if a.reducer is not None:
                np.testing.assert_array_equal(a.reducer.components_, b.reducer.components_)
                np.testing.assert_array_equal(a.component_scaler.mean_, b.component_scaler.mean_)
        np.testing.assert_array_equal(first.select().scores_, second.select().scores_)
        np.testing.assert_array_equal(first.select().selected_, second.select().selected_)
        np.testing.assert_array_equal(first.mnf.noise_covariance_, second.mnf.noise_covariance_)

    def test_test_prediction_occurs_only_after_validation_search(self):
        split = make_split(self.labels, self.config, 7)
        cube = np.random.default_rng(44).normal(size=(*self.labels.shape, 8)).astype(np.float32)
        factory = FeatureFactory(cube, self.labels, split, self.config, 7)
        self.config["execution"].update(save_models=False, map_seeds=[])
        calls = []

        class Stub:
            def fit(self, X, y):
                return self

        def predict(model, rep, raw, indices, *args):
            if np.array_equal(indices, split["validation"]):
                calls.append("validation")
                return self.labels.ravel()[indices].copy()
            np.testing.assert_array_equal(indices, split["test"])
            self.assertEqual(calls, ["validation"] * len(hyperparameters("E1", self.config)))
            calls.append("test")
            return np.ones(len(indices), dtype=int)

        with tempfile.TemporaryDirectory() as directory, \
                patch("src.experiment.make_classifier", return_value=Stub()), \
                patch("src.experiment.batched_predict", side_effect=predict), \
                patch("src.experiment.confusion_figures"):
            execute_method("E1", factory, Path(directory), "spatial_block", 7, "test")
            result = json.loads((Path(directory) / "metrics/spatial_block/seed_7/E1.json").read_text())
            self.assertEqual(result["selected_configuration"]["parameters"], hyperparameters("E1", self.config)[0])
            self.assertEqual(calls.count("test"), 1)


if __name__ == "__main__":
    unittest.main()
