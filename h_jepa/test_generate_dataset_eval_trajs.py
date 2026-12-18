"""Checks for the Cube pick-and-place eval trajectory sampler. Run from h_jepa/:
PYTHONPATH=.. python -m unittest test_generate_dataset_eval_trajs -v"""
import sys
import unittest
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
import generate_dataset_eval_trajs as gen


class FakeCubeDataset:
    def __init__(self, episodes):
        arrays = {key: [] for key in episodes[0]["columns"]}
        self.lengths = []
        self.offsets = []
        offset = 0
        for episode in episodes:
            length = episode["length"]
            self.offsets.append(offset)
            self.lengths.append(length)
            for key in arrays:
                arrays[key].append(np.asarray(episode[key]))
            offset += length
        self._data = {key: np.concatenate(values) for key, values in arrays.items()}
        self.column_names = list(self._data)

    def get_col_data(self, name):
        return self._data[name]


def episode(length=100, start_at_goal=False, released=True):
    t = np.arange(length)
    target = np.zeros((length, 3), dtype=np.float32)
    target[:, 0] = 0.2
    target[:, 2] = 0.02
    block = np.zeros((length, 3), dtype=np.float32)
    block[:, 2] = 0.02
    block[25:65, 2] = 0.15
    place_step = 65
    block[place_step:, 0] = 0.2
    if start_at_goal:
        block[:, 0] = 0.2
    contact = np.zeros((length, 1), dtype=np.float32)
    contact[20 : 61 if released else length, 0] = 1.0
    success = (t >= place_step).astype(bool)
    success[:place_step] = False
    return {
        "columns": [
            "privileged_block_0_pos",
            "privileged_target_block_pos",
            "proprio_gripper_contact",
            "success",
        ],
        "length": length,
        "privileged_block_0_pos": block,
        "privileged_target_block_pos": target,
        "proprio_gripper_contact": contact,
        "success": success,
    }


class CubePickPlaceSampling(unittest.TestCase):
    def setUp(self):
        self.cfg = OmegaConf.create({"eval": {}})
        self.dataset = FakeCubeDataset(
            [
                episode(),
                episode(start_at_goal=True),
                episode(released=False),
            ]
        )

    def test_samples_pre_grasp_to_successful_placement(self):
        episodes, starts = gen._candidate_starts(
            self.cfg,
            self.dataset,
            sampling_mode="cube_pickplace_centered",
            goal_offset_steps=80,
            pickup_height_delta=0.02,
            pickplace_success_threshold=0.04,
        )
        self.assertEqual(episodes.tolist(), [0])
        # grasp 20, placement 65, center 42 -> start 2, goal 81
        self.assertEqual(starts.tolist(), [2])
        goal = int(starts[0]) + 79
        self.assertGreaterEqual(goal, 65)
        self.assertTrue(self.dataset.get_col_data("success")[goal])

    def test_long_offset_candidates_need_long_enough_episodes(self):
        episodes, starts = gen._candidate_starts(
            self.cfg,
            self.dataset,
            sampling_mode="cube_pickplace_centered",
            goal_offset_steps=120,
            pickup_height_delta=0.02,
            pickplace_success_threshold=0.04,
        )
        self.assertEqual(episodes.size, 0)

    def test_lift_start_samples_held_block_to_successful_placement(self):
        episodes, starts = gen._candidate_starts(
            self.cfg,
            self.dataset,
            sampling_mode="cube_pickplace_lift_start",
            goal_offset_steps=60,
            pickup_height_delta=0.02,
            pickplace_success_threshold=0.04,
        )
        self.assertEqual(episodes.tolist(), [0])
        self.assertEqual(starts.tolist(), [25])
        goal = int(starts[0]) + 59
        self.assertGreaterEqual(goal, 65)
        self.assertTrue(self.dataset.get_col_data("success")[goal])

    def test_missing_columns_are_rejected(self):
        dataset = FakeCubeDataset([episode()])
        dataset.column_names = [
            name for name in dataset.column_names if name != "success"
        ]
        with self.assertRaisesRegex(ValueError, "requires 'success'"):
            gen._candidate_starts(
                self.cfg,
                dataset,
                sampling_mode="cube_pickplace_centered",
                goal_offset_steps=80,
                pickup_height_delta=0.02,
                pickplace_success_threshold=0.04,
            )


if __name__ == "__main__":
    unittest.main()
