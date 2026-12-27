"""Checks of threshold calibration from recording logs. Run from h_jepa/:
python -m unittest adaptive_stride.test_stride_thresholds -v"""
import json
import tempfile
import unittest
from pathlib import Path

from adaptive_stride.stride_thresholds import derive


def write_logs(root, shards, relative=False):
    """shards: list of {level: {stride: [values]}} maps, one per stride_log file."""
    root = Path(root)
    for i, levels in enumerate(shards):
        rows = []
        for level, strides in levels.items():
            rec = {"disagreement": {k: list(v) for k, v in strides.items()}}
            if relative:
                rec["relative_disagreement"] = {k: [x / 10.0 for x in v] for k, v in strides.items()}
            rows.append({"levels": {level: rec}})
        (root / f"stride_log_{i}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return root


class Thresholds(unittest.TestCase):
    def test_robust_uses_median_of_shards_and_writes_metadata(self):
        with tempfile.TemporaryDirectory() as d:
            write_logs(d, [
                {"2": {"3": [1.0, 1.0, 1.0, 1.0]}},
                {"2": {"3": [2.0, 2.0, 2.0, 2.0]}},
                {"2": {"3": [100.0, 100.0, 100.0, 100.0]}},
            ])
            thr, meta = derive(d, quantile=0.7, metric="auto", method="robust", bootstraps=50)
        self.assertEqual(meta["metric"], "raw")
        self.assertAlmostEqual(thr["2"]["3"], 2.0)                # pooled q70 would be 100
        info = meta["levels"]["2"]["3"]
        self.assertEqual(info["method"], "robust")
        self.assertEqual(info["n_calls"], 12)
        self.assertEqual(info["n_shards"], 3)
        self.assertEqual(len(info["per_shard_quantiles"]), 3)
        self.assertEqual(len(info["ci95"]), 2)
        self.assertIn("spread", " ".join(info["warnings"]))      # 100x spread is flagged

    def test_pooled_reproduces_old_estimator(self):
        with tempfile.TemporaryDirectory() as d:
            write_logs(d, [
                {"2": {"3": [1.0, 1.0, 1.0, 1.0]}},
                {"2": {"3": [2.0, 2.0, 2.0, 2.0]}},
                {"2": {"3": [100.0, 100.0, 100.0, 100.0]}},
            ])
            thr, meta = derive(d, quantile=0.7, metric="raw", method="pooled", bootstraps=50)
        self.assertEqual(meta["levels"]["2"]["3"]["method"], "pooled")
        self.assertAlmostEqual(thr["2"]["3"], 70.6)              # np.quantile of 12 values at 0.7

    def test_relative_is_selected_automatically_and_missing_relative_fails_explicitly(self):
        with tempfile.TemporaryDirectory() as d:
            write_logs(d, [
                {"2": {"3": [1.0, 2.0, 3.0]}},
                {"2": {"3": [1.5, 2.5, 3.5]}},
            ], relative=True)
            thr, meta = derive(d, quantile=0.7, metric="auto", bootstraps=50)
            self.assertEqual(meta["metric"], "relative")
            self.assertAlmostEqual(thr["2"]["3"], 0.265)       # median of per-shard q70
            # raw exists alongside relative, so explicit raw must still work for legacy thresholds
            thr_raw, meta_raw = derive(d, quantile=0.7, metric="raw", bootstraps=50)
            self.assertEqual(meta_raw["metric"], "raw")
            self.assertGreater(thr_raw["2"]["3"], thr["2"]["3"])
        with tempfile.TemporaryDirectory() as d:
            write_logs(d, [{"2": {"3": [1.0, 2.0]}}])
            with self.assertRaises(SystemExit):
                derive(d, metric="relative")


if __name__ == "__main__":
    unittest.main()
