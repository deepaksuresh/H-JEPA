"""Checks of the stride heads trained with the model (level.stride_heads), with stub modules. Run from h_jepa/:
python -m unittest adaptive_stride.test_stride_heads -v"""
import unittest

import torch
from omegaconf import OmegaConf

from hjepa_utils import _stride_head_detach, _stride_head_strides, hjepa_forward
from models.hjepa import HJEPA
from models.jepa import JEPA, ProjectedEncoder, StridePredictor


class Sum(torch.nn.Module):                               # action encoder: a chunk of actions -> their sum
    def forward(self, x, mask=None):
        return x.sum(2)


class Stay(torch.nn.Module):                              # predictor: the next state is the current one
    def forward(self, emb, act):
        return emb


class Add(torch.nn.Module):                               # predictor: the next state is state + pooled action
    def forward(self, emb, act):
        return emb + act


class Scaled(torch.nn.Module):                            # predictor with one weight: state + w * pooled action
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.tensor(0.5))

    def forward(self, emb, act):
        return emb + self.w * act


def learned(detach, history=3, strides=(4, 8)):
    """The two-level line with a weight in every module, so that gradients show what the heads reach."""
    enc, lin = lambda: ProjectedEncoder(torch.nn.Linear(1, 1)), lambda: torch.nn.Linear(1, 1)
    heads = {str(k): StridePredictor(Sum(), lin(), Scaled(), target_length=history + 1, detach_inputs=detach) for k in strides}
    return HJEPA([JEPA(enc(), Scaled(), lin(), level=1, target_length=history + 1),
                  JEPA(enc(), Scaled(), lin(), Sum(), level=2, temporal_stride=2, target_length=history + 1, stride_heads=heads)])


def model(strides=(4, 8), predictor=Stay, history=3):
    """Two levels on a line: the state at level-1 step t is t at both levels; level 2 has stride 2."""
    enc, ident = lambda: ProjectedEncoder(torch.nn.Identity()), torch.nn.Identity
    heads = {str(k): StridePredictor(Sum(), ident(), predictor(), target_length=history + 1) for k in strides}
    return HJEPA([JEPA(enc(), predictor(), ident(), level=1, target_length=history + 1),
                  JEPA(enc(), predictor(), ident(), Sum(), level=2, temporal_stride=2, target_length=history + 1, stride_heads=heads)])


def batch(steps, n=2):
    """Pixels at step t = t; action at step t = 1 (so k of them add up to the k steps they cover)."""
    t = torch.arange(float(steps))[None, :, None].repeat(n, 1, 1)
    return {"pixels_level1": t, "action_level1": torch.ones_like(t)}


def config(**level2):
    wm = {"history_size": 3, "rollout_n": 1}
    return OmegaConf.create({"num_levels": 2, "level1": {"wm": wm, "loss": {}},
                             "level2": {"stride": 2, "window_size": 1, "wm": wm, "loss": {}, "action_encoder": {}, **level2}})


class Heads(unittest.TestCase):
    def test_states_and_actions_of_each_head(self):
        m = model(); b = batch(25); b["action_level1"] = b["pixels_level1"].clone()      # action at step t = t
        for _ in range(5):
            out = m.encode_hierarchical(dict(b))
            for k in (4, 8):
                z, a = out[f"stride{k}_embed_2"][0, :, 0], out[f"stride{k}_action_2"][0, :, 0]
                self.assertEqual(z.diff().tolist(), [k] * 3); self.assertEqual(float(z[0]) % 2, 0)   # one stride apart, on level 2's steps
                self.assertEqual(a.tolist(), [sum(range(int(t), int(t) + k)) for t in z[:-1]])       # the k actions of each hop
            self.assertEqual(out["embed_2"].shape[1], 4)                                 # the level's own crop is unchanged

    def test_sparse_level1_frames_cover_the_heads(self):
        m = model()
        for _ in range(5):
            _, head_steps, frames = m._draw_crops_and_level1_frames(25, 2, torch.device("cpu"))
            self.assertEqual(head_steps[2][8], [0, 8, 16, 24])                           # steps of the level below
            self.assertTrue(all(t in frames for steps in head_steps[2].values() for t in steps))
            self.assertLess(len(frames), 25)
        out = m.encode_hierarchical(batch(25), sparse_level1_encode=False)               # dense: steps drawn while encoding
        self.assertEqual(out["stride8_embed_2"][0, :, 0].tolist(), [0, 8, 16, 24])

    def test_stride_off_the_level_steps(self):            # stride 3: every other state lies between level 2's steps
        m = model(strides=(3,)); b = batch(25); b["action_level1"] = b["pixels_level1"].clone()
        starts = set()
        for _ in range(20):
            out = m.encode_hierarchical(dict(b))
            z, a = out["stride3_embed_2"][0, :, 0], out["stride3_action_2"][0, :, 0]
            self.assertEqual(z.diff().tolist(), [3] * 3); starts.add(float(z[0]) % 2)
            self.assertEqual(a.tolist(), [sum(range(int(t), int(t) + 3)) for t in z[:-1]])
            self.assertEqual(out["embed_2"].shape[1], 4)
        self.assertEqual(starts, {0.0, 1.0})                                             # both parities are drawn
        for _ in range(5):
            _, head_steps, frames = m._draw_crops_and_level1_frames(25, 2, torch.device("cpu"))
            self.assertTrue(all(t in frames for t in head_steps[2][3])); self.assertLess(len(frames), 25)
        out = model(strides=(3, 4)).encode_hierarchical(batch(25), sparse_level1_encode=False)
        self.assertEqual(out["stride3_embed_2"][0, :, 0].diff().tolist(), [3] * 3)
        self.assertEqual(out["stride4_embed_2"][0, :, 0].diff().tolist(), [4] * 3)

    def test_clip_too_short(self):
        with self.assertRaisesRegex(ValueError, "stride-3 head of level 2 needs 10 level-1 steps.*only 9.*at least 6"):
            model(strides=(3,)).encode_hierarchical(batch(9))
        model(strides=(3,)).encode_hierarchical(batch(10))
        with self.assertRaisesRegex(ValueError, "stride-8 head of level 2 needs 13 level-2 steps.*only 12"):
            model().encode_hierarchical(batch(23))
        model(strides=(4,)).encode_hierarchical(batch(13))                               # stride 4 alone fits 13 level-1 steps

    def test_no_heads_no_outputs(self):
        out = model(strides=()).encode_hierarchical(batch(25))
        self.assertFalse([k for k in out if k.startswith("stride")])


class Loss(unittest.TestCase):
    def run_forward(self, m, cfg):
        class Module:
            model = m
            def log_dict(self, logs, **kwargs): self.logs = logs
        module = Module()
        return hjepa_forward(module, batch(25), "train", cfg, normalize_batch=lambda b: None), module.logs

    def test_per_stride_loss_and_weight(self):                # Stay: the stride-k error is k steps, squared
        out, logs = self.run_forward(model(), config(stride_heads={"strides": [4, 8], "weight": 0.5}))
        self.assertEqual(float(out["stride4_loss_level2"]), 16.0); self.assertEqual(float(out["stride8_loss_level2"]), 64.0)
        self.assertEqual(float(out["pred_loss_level2"]), 4.0)
        self.assertEqual(float(out["loss_level2"]), 4.0 + 0.5 / 2 * (16.0 + 64.0))
        self.assertEqual(float(out["loss"]), float(out["loss_level1"]) + float(out["loss_level2"]))
        self.assertIn("train/stride4_loss_level2", logs); self.assertIn("train/stride8_loss_level2", logs)

    def test_exact_predictor_has_zero_loss(self):             # Add: state + the k pooled unit actions = the state k steps on
        out, _ = self.run_forward(model(predictor=Add), config(stride_heads={"strides": [4, 8]}))
        self.assertEqual(float(out["stride4_loss_level2"]), 0.0); self.assertEqual(float(out["stride8_loss_level2"]), 0.0)

    def test_stride_3_loss(self):
        out, _ = self.run_forward(model(strides=(3,)), config(stride_heads={"strides": [3]}))
        self.assertEqual(float(out["stride3_loss_level2"]), 9.0)
        out, _ = self.run_forward(model(strides=(3,), predictor=Add), config(stride_heads={"strides": [3]}))
        self.assertEqual(float(out["stride3_loss_level2"]), 0.0)

    def test_off_is_the_level_loss_alone(self):
        out, logs = self.run_forward(model(strides=()), config())
        self.assertEqual(float(out["loss_level2"]), float(out["pred_loss_level2"]))
        self.assertFalse([k for k in logs if "stride" in k])


class Detach(unittest.TestCase):
    run_forward = Loss.run_forward

    def grads(self, detach, key, strides=(4, 8)):
        torch.manual_seed(0); m = learned(detach, strides=strides); torch.manual_seed(1)
        out, _ = self.run_forward(m, config(stride_heads={"strides": list(strides)}))
        loss = out[key] if isinstance(key, str) else sum(out[k] for k in key)
        g = torch.autograd.grad(loss, list(m.parameters()), allow_unused=True)
        return {n: None if v is None else v.clone() for (n, _), v in zip(m.named_parameters(), g)}

    def test_head_losses_reach_only_the_heads(self):
        for detach in (True, False):
            g = self.grads(detach, ("stride4_loss_level2", "stride8_loss_level2"))
            inside = [v for n, v in g.items() if "stride_heads" in n]
            outside = [v for n, v in g.items() if "stride_heads" not in n and v is not None and bool(v.abs().sum() > 0)]
            self.assertTrue(all(v is not None and bool(v.abs().sum() > 0) for v in inside))
            self.assertEqual(bool(outside), not detach)       # joint training reaches the encoders and the action embedding below

    def test_stride_3_head(self):
        for detach in (True, False):
            g = self.grads(detach, "stride3_loss_level2", strides=(3,))
            outside = [v for n, v in g.items() if "stride_heads" not in n and v is not None and bool(v.abs().sum() > 0)]
            self.assertTrue(all(v is not None and bool(v.abs().sum() > 0) for n, v in g.items() if "stride_heads" in n))
            self.assertEqual(bool(outside), not detach)
        full, own = self.grads(True, "loss", strides=(3,)), self.grads(True, ("loss_level1", "pred_loss_level2"), strides=(3,))
        for n, v in full.items():
            if "stride_heads" not in n:
                self.assertTrue(v is own[n] or torch.equal(v, own[n]), n)

    def test_rest_of_the_model_trains_as_without_heads(self):
        full, own = self.grads(True, "loss"), self.grads(True, ("loss_level1", "pred_loss_level2"))
        for n, v in full.items():
            if "stride_heads" not in n:
                self.assertTrue(v is own[n] or torch.equal(v, own[n]), n)


class NoExceptionReads(unittest.TestCase):
    def test_optional_reads_avoid_dictconfig_get(self):
        import inspect
        from omegaconf.dictconfig import DictConfig
        import hjepa_utils as U

        self.assertNotIn(".get(", inspect.getsource(U))
        cfg = config(stride_heads={"strides": [4, 8], "weight": 0.5})
        OmegaConf.set_struct(cfg, True)
        original = DictConfig.get
        calls = []

        def guard(self, key, default=None):
            calls.append(key)
            raise AssertionError(f"DictConfig.get called for {key!r}")

        DictConfig.get = guard
        try:
            self.assertEqual(_stride_head_strides(cfg, 2), [4, 8])
            self.assertFalse(_stride_head_detach(cfg, 2))
            out, _ = Loss.run_forward(Loss(), model(), cfg)
        finally:
            DictConfig.get = original
        self.assertEqual(calls, [])
        self.assertEqual(float(out["stride4_loss_level2"]), 16.0)
        self.assertEqual(float(out["stride8_loss_level2"]), 64.0)
        self.assertEqual(float(out["loss_level2"]), 4.0 + 0.5 / 2 * (16.0 + 64.0))


class Config(unittest.TestCase):
    def test_strides(self):
        self.assertEqual(_stride_head_strides(config(), 2), [])
        self.assertEqual(_stride_head_strides(config(stride_heads={"strides": []}), 2), [])
        self.assertEqual(_stride_head_strides(config(stride_heads={"strides": [4, 8]}), 2), [4, 8])
        self.assertEqual(_stride_head_strides(config(stride_heads={"strides": [3]}), 2), [3])
        for bad in ([2], [1], [4, 4]):
            with self.assertRaisesRegex(ValueError, "longer than the level's stride"):
                _stride_head_strides(config(stride_heads={"strides": bad}), 2)

    def test_detach(self):
        self.assertFalse(_stride_head_detach(config(), 2))           # heads saved without the flag behave as before
        self.assertTrue(_stride_head_detach(config(stride_heads={"strides": [4], "detach": True}), 2))
        self.assertFalse(_stride_head_detach(config(stride_heads={"strides": [4], "detach": False}), 2))
        with self.assertRaisesRegex(ValueError, "detach must be a boolean"):
            _stride_head_detach(config(stride_heads={"detach": "yes"}), 2)

    def test_level_requirements(self):
        heads = {"strides": [4]}
        with self.assertRaisesRegex(ValueError, "window_size=1"):
            _stride_head_strides(config(stride_heads=heads, window_size=2), 2)
        with self.assertRaisesRegex(ValueError, "use_proprio=false"):
            _stride_head_strides(config(stride_heads=heads, wm={"history_size": 3, "use_proprio": True}), 2)
        cfg = config(); cfg.level1.stride_heads = heads
        with self.assertRaisesRegex(ValueError, "level below"):
            _stride_head_strides(cfg, 1)


if __name__ == "__main__":
    unittest.main()
