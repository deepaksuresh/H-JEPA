"""Tests of hub.py with a stand-in for the Hub client (no network). Run from h_jepa/: python -m unittest -v test_hub"""
import contextlib
import io
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import huggingface_hub
from huggingface_hub import constants
from omegaconf import OmegaConf

import hub

NAME = "fourroom_hjepa_l2_strides"


class FakeHub:
    """Stands in for huggingface_hub.HfApi: records calls; `fail` raises on upload."""

    calls, repos, deleted, fail = [], set(), [], False

    def __init__(self, token=None):
        self.token = token

    def repo_exists(self, repo, repo_type=None):
        return repo in self.repos

    def whoami(self):
        return {"name": "me", "orgs": [{"name": "lab"}]}

    def create_repo(self, repo, repo_type=None, private=True, exist_ok=False):
        self.repos.add(repo)
        self.calls.append(("create", repo, private))

    def upload_folder(self, repo_id, repo_type, folder_path, path_in_repo, allow_patterns, commit_message, delete_patterns=None):
        if self.fail:
            raise ConnectionError("no route to the Hub")
        self.calls.append(("folder", repo_id, path_in_repo, list(allow_patterns)))
        self.deleted += list(delete_patterns or [])

    def upload_file(self, path_or_fileobj, path_in_repo, repo_id, repo_type, commit_message):
        if self.fail:
            raise ConnectionError("no route to the Hub")
        self.calls.append(("file", repo_id, path_in_repo))


def make_run(root):
    """A run directory as main_hjepa.py leaves it."""
    run = Path(root) / "seed42"
    for rel in (f"{NAME}_object.ckpt", f"{NAME}_epoch_1_object.ckpt", f"{NAME}_epoch_2_object.ckpt", f"{NAME}_epoch_10_object.ckpt",
                "normalizer.pt", "lightning_resume/last.ckpt", "hydra/main.log", "planning_eval/epoch_0007/metrics.yaml",
                "planning_eval/epoch_0007/video.mp4", "final_probing_decoding_eval/results.json",
                "orig/metrics.yaml"):
        (run / rel).parent.mkdir(parents=True, exist_ok=True)
        (run / rel).write_text("x")
    OmegaConf.save(OmegaConf.create({"output_model_name": NAME, "seed": 42, "hub": {
        "enabled": True, "repo": "lab/checkpoints", "path": "${output_model_name}/seed${seed}", "weights": "latest", "private": True, "dry_run": False}}),
        run / "config.yaml")
    return run


SMALL = ["normalizer.pt", "config.yaml", "README.md", "planning_eval/epoch_0007/metrics.yaml", "final_probing_decoding_eval/results.json", "orig/metrics.yaml"]


class Hub(unittest.TestCase):
    def setUp(self):
        FakeHub.calls, FakeHub.repos, FakeHub.deleted, FakeHub.fail = [], {"lab/checkpoints"}, [], False
        self.tmp = tempfile.TemporaryDirectory()
        self.run = make_run(self.tmp.name)
        for p in (mock.patch.object(huggingface_hub, "HfApi", FakeHub), mock.patch.object(constants, "HF_HUB_OFFLINE", True)):
            p.start(); self.addCleanup(p.stop)
        self.addCleanup(self.tmp.cleanup)

    def tearDown(self):
        self.assertIs(constants.HF_HUB_OFFLINE, True)      # as on a cluster: the push lifts it, then restores it

    def push(self, **kw):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            url = hub.upload_run(self.run, "lab/checkpoints", f"{NAME}/seed42", NAME, readme="# run\n", **kw)
        return url, out.getvalue()

    def test_final_push_sends_the_final_model_and_evaluations_only(self):
        url, _ = self.push()
        self.assertEqual(url, f"https://huggingface.co/lab/checkpoints/tree/main/{NAME}/seed42")
        sent = [c[3] for c in FakeHub.calls if c[0] == "folder"]
        self.assertEqual(sorted(sent[0]), sorted(SMALL))
        self.assertEqual(sent[1:], [[f"{NAME}_object.ckpt"]])
        self.assertEqual(FakeHub.deleted, [hub.CHECK])       # the start-of-run marker goes with the first commit
        flat = [f for group in sent for f in group]
        self.assertFalse(any("lightning_resume" in f or "hydra" in f or f.endswith(".mp4") for f in flat))

    def test_all_adds_every_epoch_in_order(self):
        self.push(weights="all")
        sent = [c[3][0] for c in FakeHub.calls if c[0] == "folder"][1:]
        self.assertEqual(sent, [f"{NAME}_epoch_1_object.ckpt", f"{NAME}_epoch_2_object.ckpt", f"{NAME}_epoch_10_object.ckpt", f"{NAME}_object.ckpt"])

    def test_dry_run_uploads_nothing(self):
        names, out = self.push(dry_run=True)
        self.assertEqual(FakeHub.calls, [])
        self.assertIn(f"{NAME}_object.ckpt", names); self.assertIn("dry run", out)

    def test_failed_push_keeps_the_run_and_prints_the_retry(self):
        FakeHub.fail = True
        url, out = self.push()
        self.assertIsNone(url)
        self.assertIn("FAILED", out)
        self.assertIn(f"python hub.py {self.run} --repo lab/checkpoints --path {NAME}/seed42 --weights latest", out)
        self.assertTrue((self.run / f"{NAME}_object.ckpt").exists())

    def test_repo_is_created_only_in_the_owners_namespace(self):
        FakeHub.repos = set()
        self.push()
        self.assertEqual(FakeHub.calls[0], ("create", "lab/checkpoints", True))
        FakeHub.calls.clear(); FakeHub.repos = set()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            url = hub.upload_run(self.run, "other/checkpoints", "x", NAME)
        self.assertIsNone(url); self.assertEqual(FakeHub.calls, []); self.assertIn("PermissionError", out.getvalue())

    def test_no_model_nothing_to_upload(self):
        (self.run / f"{NAME}_object.ckpt").unlink()
        url, out = self.push()
        self.assertIsNone(url); self.assertEqual(FakeHub.calls, []); self.assertIn("nothing to upload", out)

    def test_preflight_writes_only_the_marker(self):
        cfg = OmegaConf.load(self.run / "config.yaml")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(hub.preflight(cfg, self.run))
        self.assertEqual(FakeHub.calls, [("file", "lab/checkpoints", f"{NAME}/seed42/{hub.CHECK}")])
        FakeHub.fail = True
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertFalse(hub.preflight(cfg, self.run))
        self.assertIn("WARNING", out.getvalue()); self.assertIn("python hub.py", out.getvalue())

    def test_callback_checks_at_start_and_pushes_at_end_on_rank_zero_only(self):
        cfg = OmegaConf.merge(OmegaConf.load(self.run / "config.yaml"), {"num_levels": 2, "data": {"dataset": {"name": "fourroom_tp35_d1"}}})
        cb = hub.HubUploadCallback(cfg, self.run)
        trainer = types.SimpleNamespace(is_global_zero=False, callback_metrics={"fit/loss": 0.5}, current_epoch=7, global_step=100)
        with contextlib.redirect_stdout(io.StringIO()):
            cb.on_fit_start(trainer, None); cb.on_train_end(trainer, None)
            self.assertEqual(FakeHub.calls, [])
            trainer.is_global_zero = True
            cb.on_fit_start(trainer, None); cb.on_train_end(trainer, None)
        self.assertEqual(FakeHub.calls[0][0], "file")
        self.assertEqual(FakeHub.calls[-1], ("folder", "lab/checkpoints", f"{NAME}/seed42", [f"{NAME}_object.ckpt"]))
        self.assertIn("seed 42", (self.run / "README.md").read_text())

    def test_command_line_reads_the_runs_config(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(hub.main([str(self.run)]), 0)
        self.assertEqual(FakeHub.calls[-1], ("folder", "lab/checkpoints", f"{NAME}/seed42", [f"{NAME}_object.ckpt"]))
        FakeHub.calls.clear()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(hub.main([str(self.run), "--repo", "lab/other", "--path", "p", "--weights", "all", "--dry-run"]), 0)
        self.assertEqual(FakeHub.calls, [])


if __name__ == "__main__":
    unittest.main()
