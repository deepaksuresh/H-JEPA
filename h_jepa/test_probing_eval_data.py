"""Checks for spawned final probing/decoding eval DataLoaders (picklability and loader settings).
Run from h_jepa/: python -m unittest -v test_probing_eval_data"""
import pickle
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import torch
from omegaconf import OmegaConf

from data import (
    ColumnTransform,
    Compose,
    get_column_normalizer_from_artifact,
)
from final_probing_decoding_eval import _loader_cfg
from stable_worldmodel.data.dataset import HDF5Dataset


ARTIFACT = {"stats": {"x": {"mean": [1.0], "std": [2.0], "count": 4}}}


class ProbingEvalData(unittest.TestCase):
    def test_loader_uses_spawn_for_workers_and_clears_it_without_workers(self):
        cfg = OmegaConf.create({"loader": {"num_workers": 6, "persistent_workers": True}})
        loader_cfg = _loader_cfg(cfg, train=True)
        self.assertEqual(loader_cfg["multiprocessing_context"], "spawn")
        self.assertTrue(loader_cfg["persistent_workers"])

        cfg.loader.num_workers = 0
        loader_cfg = _loader_cfg(cfg, train=False)
        self.assertNotIn("multiprocessing_context", loader_cfg)
        self.assertNotIn("persistent_workers", loader_cfg)
        self.assertNotIn("prefetch_factor", loader_cfg)

    def test_column_transform_is_picklable_and_matches_normalization(self):
        transform = get_column_normalizer_from_artifact(ARTIFACT, "x", "x", fill_nan=False)
        restored = pickle.loads(pickle.dumps(Compose(transform)))
        x = torch.tensor([[3.0], [float("nan")]])
        out = restored({"x": x})["x"]
        self.assertTrue(torch.equal(out[0], torch.tensor([1.0])))
        self.assertTrue(torch.isnan(out[1, 0]))

        filled = get_column_normalizer_from_artifact(ARTIFACT, "x", "x", fill_nan=True)
        self.assertEqual(float(pickle.loads(pickle.dumps(filled))({"x": x})["x"][1, 0]), 0.0)

    def test_hdf5_dataset_pickles_without_the_open_handle(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "toy.h5"
            with h5py.File(path, "w") as f:
                f["ep_len"] = np.array([3])
                f["ep_offset"] = np.array([0])
                f["action"] = np.zeros((3, 5), dtype=np.float32)
                f["observation"] = np.arange(12, dtype=np.float32).reshape(3, 4)

            dataset = HDF5Dataset(
                "toy",
                keys_to_load=["action", "observation"],
                keys_to_cache=["observation"],
                keys_to_merge={"obs_a": {"key": "observation", "start": 0, "end": 2}},
                cache_dir=tmp,
                level1={"frameskip": 1, "num_steps": 1},
            )
            self.assertIsNotNone(dataset.h5_file)  # opened by merging
            dataset.transform = Compose(
                get_column_normalizer_from_artifact(
                    {"stats": {"obs_a": {"mean": [0.0, 0.0], "std": [1.0, 1.0], "count": 3}}},
                    "obs_a",
                    "obs_a",
                    fill_nan=True,
                )
            )
            restored = pickle.loads(pickle.dumps(dataset))
            self.assertIsNone(restored.h5_file)
            sample = restored[0]
            self.assertIn("obs_a_level1", sample)
            self.assertEqual(tuple(sample["obs_a_level1"].shape), (1, 2))
            self.assertEqual(sample["obs_a_level1"][0].tolist(), [0.0, 1.0])


if __name__ == "__main__":
    unittest.main()
