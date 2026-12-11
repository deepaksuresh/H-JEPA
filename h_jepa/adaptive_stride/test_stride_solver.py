"""Checks of the stride choice and of the level-1 cost, with stub tensors/models. Run from h_jepa/:
python -m unittest adaptive_stride.test_stride_solver -v"""
import unittest

import torch

from adaptive_stride.stride_solver import MultiStrideSolver, StrideCost, choose, load_stride_heads


def plans(offset4=0.0, offset8=0.0, n=3, d=6):
    """Three plans along one straight line, 24 steps ahead: state after t steps = t * direction."""
    g = torch.Generator().manual_seed(0); direction = torch.randn(d, generator=g)
    line = lambda k, hops: torch.stack([direction * (k * i) for i in range(hops + 1)])[None].repeat(n, 1, 1)
    p = {2: line(2, 12), 4: line(4, 6), 8: line(8, 3)}
    p[4][:, 1] += offset4; p[8][:, 1] += offset8
    return p


class Choice(unittest.TestCase):
    thr = {4: 1e-3, 8: 1e-3}

    def pick(self, p, mode="agree", fixed=2, strides=(2, 4, 8), units=24):
        plans = {k: p[k] for k in strides}; n = len(next(iter(plans.values())))
        u = torch.full((n,), units) if isinstance(units, int) else torch.tensor(units)
        hops = {k: torch.div(u + k - 1, k, rounding_mode="floor") for k in plans}
        return choose(plans, hops, u, mode, fixed, self.thr)

    def test_all_agree_picks_longest(self):
        chosen, dis = self.pick(plans())
        self.assertEqual(chosen.tolist(), [8, 8, 8]); self.assertLess(float(dis[8].max()), 1e-8)

    def test_offset_8_picks_4(self):
        self.assertEqual(self.pick(plans(offset8=1.0))[0].tolist(), [4, 4, 4])

    def test_both_offset_picks_2(self):
        self.assertEqual(self.pick(plans(offset4=1.0, offset8=1.0))[0].tolist(), [2, 2, 2])

    def test_8_agrees_even_if_4_does_not(self):          # the rule checks each stride against its own half only
        p = plans(offset4=1.0); p[8][:, 1] = p[4][:, 2]
        self.assertEqual(self.pick(p)[0].tolist(), [8, 8, 8])

    def test_per_environment(self):
        p = plans(); p[8][1, 1] += 1.0; p[4][2, 1] += 1.0; p[8][2, 1] += 5.0
        self.assertEqual(self.pick(p)[0].tolist(), [8, 4, 2])

    def test_fixed_and_record(self):
        self.assertEqual(self.pick(plans(), mode="fixed", fixed=4, strides=(4,))[0].tolist(), [4, 4, 4])
        self.assertEqual(self.pick(plans(), mode="fixed", fixed=4)[0].tolist(), [4, 4, 4])
        chosen, dis = self.pick(plans(offset8=1.0), mode="record")
        self.assertEqual(chosen.tolist(), [2, 2, 2]); self.assertGreater(float(dis[8].min()), 0.1)

    def test_a_stride_must_fit_the_distance_to_cover(self):   # per environment: 4 steps to cover rules out stride 8
        chosen, dis = self.pick(plans(), units=[24, 4, 2])
        self.assertEqual(chosen.tolist(), [8, 4, 2])
        self.assertEqual(self.pick(plans(), mode="fixed", fixed=8, units=[24, 4, 2])[0].tolist(), [8, 4, 2])


class LowerLevelCost(unittest.TestCase):
    def test_scores_the_goal_step_only(self):
        class L1(torch.nn.Module):
            level = 1
            def rollout(self, info, actions):            # state after t steps = cumulative sum of actions
                info = dict(info); z = torch.cat([torch.zeros_like(actions[:, :, :1]), actions.cumsum(2)], 2)
                info["predicted_embed_0"] = z; return info
        class L2(torch.nn.Module):
            def encode(self, info, key, chunk_temporal_inputs, temporal_stride):
                return {"embed_0": 2.0 * info[key]}
        cost = StrideCost(model=L1(), upper_models=[L2()])
        b, s, t, d = 2, 3, 8, 4
        actions = torch.ones(b, s, t, d)
        step = torch.tensor([2, 8])[:, None].expand(b, s)
        goal = torch.stack([torch.full((d,), 2.0 * 2), torch.full((d,), 2.0 * 8)])[:, None, None].expand(b, s, 1, d)
        c = cost.get_cost({"goal_step": step, "goal_embed_0": goal}, actions)
        self.assertEqual(tuple(c.shape), (b, s)); self.assertLess(float(c.abs().max()), 1e-8)
        wrong = cost.get_cost({"goal_step": torch.tensor([4, 8])[:, None].expand(b, s), "goal_embed_0": goal}, actions)
        self.assertGreater(float(wrong[0].min()), 1.0); self.assertLess(float(wrong[1].abs().max()), 1e-8)


class ModelHeads(unittest.TestCase):
    def test_heads_of_the_checkpoint(self):              # heads_dir = "model": the level's own stride heads, no files read
        class Level(torch.nn.Module):
            def __init__(self, strides):
                super().__init__(); self.stride_heads = torch.nn.ModuleDict({str(k): torch.nn.Identity() for k in strides})
        class Model:
            levels = {2: Level([4, 8]), 3: torch.nn.Identity()}       # level 3: saved without heads
            def get_level(self, level): return self.levels[level]
        m = Model()
        heads = load_stride_heads(None, m, 2, "model", [2, 4, 8], "cpu", 0)
        self.assertEqual(sorted(heads), [4, 8]); self.assertIs(heads[8], m.levels[2].stride_heads["8"])
        self.assertEqual(sorted(load_stride_heads(None, m, 2, "model", [2, 4], "cpu", 0)), [4])
        with self.assertRaisesRegex(AssertionError, "no level-3 stride heads"):
            load_stride_heads(None, m, 3, "model", [2, 4, 8], "cpu", 0)


class ParallelPlanning(unittest.TestCase):
    def test_parallel_equals_sequential(self):
        import threading
        import types

        from adaptive_stride.stride_solver import KEY

        class Solver:                                    # stands in for a GradientSolver: own generator, like the real one
            def __init__(self, k):
                self.k, self.gen, self.threads = k, torch.Generator().manual_seed(k), []
            def solve(self, info_dict, planning_horizon, steps_taken, eval_budget):
                self.threads.append(threading.get_ident())
                assert torch.is_grad_enabled()
                pred = torch.randn(len(info_dict["embed_0"]), planning_horizon + 1, 4, generator=self.gen) + self.k
                return {"predictions": {"predicted_embed_0": pred}}

        def run(parallel):
            levels = [types.SimpleNamespace(temporal_stride=1), types.SimpleNamespace(temporal_stride=2)]
            solvers = {KEY * 2 + k: Solver(k) for k in (2, 4, 8)}
            s = MultiStrideSolver(solvers, levels, level_strides={2: [2, 4, 8]}, mode="agree", fixed={2: 2}, thresholds={}, parallel=parallel)
            s._config = types.SimpleNamespace(level2=types.SimpleNamespace(action_cost_weight=0.0))
            out = [s._plan(2, [2, 4, 8], torch.zeros(3, 1, 4), torch.full((3,), 24), {}, {"embed_2": torch.zeros(3, 1, 4)}, 0, 210) for _ in range(2)]
            return out, {t for v in solvers.values() for t in v.threads}

        (seq, seq_threads), (par, par_threads) = run(False), run(True)
        for (p0, h0, u0), (p1, h1, u1) in zip(seq, par):
            self.assertEqual(sorted(p0), sorted(p1))
            for k in p0:
                self.assertTrue(torch.equal(p0[k], p1[k])); self.assertTrue(torch.equal(h0[k], h1[k]))
            self.assertTrue(torch.equal(u0, u1))
        self.assertEqual(seq_threads, {threading.get_ident()})
        self.assertNotIn(threading.get_ident(), par_threads)


if __name__ == "__main__":
    unittest.main()
