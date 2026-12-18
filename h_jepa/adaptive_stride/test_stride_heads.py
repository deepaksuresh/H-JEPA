"""Checks of the stride heads trained with the model (level.stride_heads), with stub modules. Run from h_jepa/:
python -m unittest adaptive_stride.test_stride_heads -v"""
import unittest

import torch
from omegaconf import OmegaConf

from hjepa_utils import _stride_head_detach_encoder, _stride_head_strides, hjepa_forward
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


def model(strides=(4, 8), predictor=Stay, history=3, detach_encoder=False):
    """Two levels on a line: the state at level-1 step t is t at both levels; level 2 has stride 2."""
    enc, ident = lambda: ProjectedEncoder(torch.nn.Identity()), torch.nn.Identity
    heads = {str(k): StridePredictor(Sum(), ident(), predictor(), target_length=history + 1) for k in strides}
    return HJEPA([JEPA(enc(), predictor(), ident(), level=1, target_length=history + 1),
                  JEPA(enc(), predictor(), ident(), Sum(), level=2, temporal_stride=2, target_length=history + 1,
                       stride_heads=heads, stride_detach_encoder=detach_encoder)])


class Scaled(torch.nn.Module):                            # a trainable stub: scale * inner(*args)
    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.scale = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, *args, **kwargs):
        return self.scale * self.inner(*args, **kwargs)


def grad_model(detach_encoder):
    """Trainable level-2 encoder, level-1 action encoder and stride-head modules;
    level 2's predictor is Stay, so the head loss is the only path into the action tokens."""
    enc, ident = lambda: ProjectedEncoder(torch.nn.Identity()), torch.nn.Identity
    level2_encoder = torch.nn.Linear(1, 1, bias=False)
    level1_action_encoder = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.constant_(level2_encoder.weight, 1.0)
    torch.nn.init.constant_(level1_action_encoder.weight, 0.5)  # under-predicts the hop, so the loss is nonzero
    head = StridePredictor(Scaled(Sum()), Scaled(ident()), Scaled(Add()), target_length=4)
    return HJEPA([
        JEPA(enc(), Stay(), ident(), action_encoder=level1_action_encoder, level=1, target_length=4),
        JEPA(ProjectedEncoder(level2_encoder), Stay(), ident(), Sum(), level=2, temporal_stride=2,
             target_length=4, stride_heads={"4": head}, stride_detach_encoder=detach_encoder),
    ])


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
            self.assertEqual(head_steps[2][8], [0, 4, 8, 12])
            self.assertTrue(all(2 * t in frames for steps in head_steps[2].values() for t in steps))
            self.assertLess(len(frames), 25)
        out = m.encode_hierarchical(batch(25), sparse_level1_encode=False)               # dense: steps drawn while encoding
        self.assertEqual(out["stride8_embed_2"][0, :, 0].tolist(), [0, 8, 16, 24])

    def test_clip_too_short(self):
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

    def test_off_is_the_level_loss_alone(self):
        out, logs = self.run_forward(model(strides=()), config())
        self.assertEqual(float(out["loss_level2"]), float(out["pred_loss_level2"]))
        self.assertFalse([k for k in logs if "stride" in k])

    def test_detach_encoder_keeps_head_gradients_off_the_backbone(self):
        for detach in (False, True):
            m = grad_model(detach)
            out, _ = self.run_forward(m, config(stride_heads={"strides": [4], "detach_encoder": detach}))
            head = m.get_level(2).stride_heads["4"]
            params = {
                "level2_encoder": m.get_level(2).encoder.encoder.weight,
                "level1_action_encoder": m.get_level(1).action_encoder.weight,
                "head_predictor": head.predictor.scale,
                "head_action_encoder": head.action_encoder.scale,
                "head_action_embed": head.action_embed.scale,
            }
            grads = torch.autograd.grad(
                out["stride4_loss_level2"], list(params.values()), retain_graph=True, allow_unused=True
            )
            grads = dict(zip(params, grads))
            for name in ("head_predictor", "head_action_encoder", "head_action_embed"):
                self.assertIsNotNone(grads[name], (detach, name))
                self.assertGreater(float(grads[name].abs()), 0.0, (detach, name))
            for name in ("level2_encoder", "level1_action_encoder"):
                if detach:
                    self.assertTrue(grads[name] is None or float(grads[name].abs()) == 0.0, name)
                else:
                    self.assertIsNotNone(grads[name], name)
                    self.assertGreater(float(grads[name].abs()), 0.0, name)


class Config(unittest.TestCase):
    def test_strides(self):
        self.assertEqual(_stride_head_strides(config(), 2), [])
        self.assertEqual(_stride_head_strides(config(stride_heads={"strides": []}), 2), [])
        self.assertEqual(_stride_head_strides(config(stride_heads={"strides": [4, 8]}), 2), [4, 8])
        for bad in ([3], [4, 5], [1], [4, 4]):
            with self.assertRaisesRegex(ValueError, "multiples of the level's stride"):
                _stride_head_strides(config(stride_heads={"strides": bad}), 2)

    def test_detach_encoder(self):
        self.assertTrue(_stride_head_detach_encoder(config(), 2))          # stop-gradient is the default
        self.assertFalse(_stride_head_detach_encoder(config(stride_heads={"strides": [4], "detach_encoder": False}), 2))
        self.assertTrue(_stride_head_detach_encoder(config(stride_heads={"strides": [4], "detach_encoder": True}), 2))
        with self.assertRaisesRegex(ValueError, "detach_encoder must be a boolean"):
            _stride_head_detach_encoder(config(stride_heads={"detach_encoder": "yes"}), 2)
        self.assertTrue(model(detach_encoder=True).get_level(2).stride_detach_encoder)
        self.assertFalse(model(detach_encoder=False).get_level(2).stride_detach_encoder)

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
