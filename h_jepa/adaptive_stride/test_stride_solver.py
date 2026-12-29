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

    def test_relative_metric_is_dimensionless(self):
        p = plans(offset8=0.1); n = len(p[8])
        u = torch.full((n,), 24); hops = {k: torch.div(u + k - 1, k, rounding_mode="floor") for k in p}
        raw_chosen, raw_dis, rel = choose(p, hops, u, "agree", 2, self.thr, metric="raw", return_relative=True)
        rel_chosen, _, _ = choose(p, hops, u, "agree", 2, {4: 1e-3, 8: 0.01}, metric="relative", return_relative=True)
        self.assertEqual(raw_chosen.tolist(), [4, 4, 4])         # raw threshold 1e-3 rejects stride 8
        self.assertEqual(rel_chosen.tolist(), [8, 8, 8])          # relative threshold 0.01 accepts it
        self.assertEqual(set(rel), {4, 8})
        self.assertTrue(torch.allclose(rel[8], raw_dis[8] / (p[8][:, 1] - p[8][:, 0]).square().mean(-1)))


class BelowReference(unittest.TestCase):
    """Stride 3 has no half stride: it is compared with where the level below gets to in 3 steps along the stride-2 plan."""
    d = torch.tensor([1.0, -2.0, 0.5, 3.0])

    def line(self, k, hops, n=2):
        return torch.stack([self.d * (k * i) for i in range(hops + 1)])[None].repeat(n, 1, 1)

    def test_choice_with_a_reference(self):
        u = torch.tensor([24, 24, 2]); p = {2: self.line(2, 12, 3), 3: self.line(3, 8, 3)}
        hops = {k: torch.div(u + k - 1, k, rounding_mode="floor") for k in p}
        ref = {3: (3 * self.d)[None].repeat(3, 1)}; ref[3][1] += 1.0
        chosen, dis = choose(p, hops, u, "agree", 2, {3: 1e-3}, ref)
        self.assertEqual(chosen.tolist(), [3, 2, 2])                  # agrees; disagrees; does not fit
        self.assertLess(float(dis[3][0]), 1e-8); self.assertEqual(float(dis[3][2]), float("inf"))
        chosen, dis = choose(p, hops, u, "agree", 2, {3: 1e-3})
        self.assertEqual(chosen.tolist(), [2, 2, 2]); self.assertNotIn(3, dis)   # never chosen unchecked
        self.assertEqual(choose(p, hops, u, "fixed", 3, {})[0].tolist(), [3, 3, 2])

    def solver(self, lower_key, strides, mode="agree", lazy=True, landing3=3.0):
        """The level below moves on a straight line to its target; the level above sees its state doubled."""
        import types

        from adaptive_stride.stride_solver import KEY

        test = self

        class Below:                                     # start -> target / 2 in goal_step steps
            calls = []
            def solve(self, info_dict, planning_horizon, steps_taken, eval_budget):
                assert torch.is_grad_enabled() and info_dict["goal_embed_0_in_upper_space"]
                start, goal, g = info_dict["embed_0"][:, 0], info_dict["goal_embed_0"][:, 0] / 2, info_dict["goal_step"]
                self.calls.append((planning_horizon, start.clone(), g.tolist()))
                t = torch.arange(planning_horizon + 1, dtype=torch.float32)[None, :, None] / g[:, None, None]
                return {"predictions": {"predicted_embed_0": start[:, None] + (goal - start)[:, None] * t}}

        class Stride:
            def __init__(self, k): self.k = k
            def solve(self, info_dict, planning_horizon, steps_taken, eval_budget):
                p = test.line(self.k, planning_horizon)
                if self.k == 3: p = p * (landing3 / 3.0)
                return {"predictions": {"predicted_embed_0": p}}

        class Level:
            temporal_stride = 2
            def encode(self, info, key, chunk_temporal_inputs, temporal_stride):
                assert key == f"embed_{level - 1}" and temporal_stride == 1
                return {"embed_0": 2.0 * info[key]}

        level = max(strides)
        models = [types.SimpleNamespace(temporal_stride=1)] + [Level() for _ in range(level - 1)]
        below = Below()
        solvers = {KEY * level + k: Stride(k) for k in strides[level]}
        solvers[lower_key] = below
        s = MultiStrideSolver(solvers, models, level_strides=strides, mode=mode, fixed={level: 2}, thresholds={level: {3: 1e-3}}, lazy=lazy)
        s._config = types.SimpleNamespace(**{f"level{n}": types.SimpleNamespace(action_cost_weight=0.0) for n in range(1, level + 1)})
        obs = {f"embed_{n}": torch.zeros(2, 1, 4) for n in range(1, level + 1)}
        args = (torch.zeros(2, 1, 4), torch.full((2,), 24 * s.cover[level]), {}, obs, 0, 210)
        return s, below, level, args

    def test_reference_is_the_stride_2_route_three_steps_in(self):
        s, below, level, args = self.solver(1, {2: [2, 3]})
        plans, hops, units = s._plan(level, [2, 3], *args)
        ref = s._below_reference(level, plans, {}, *args[2:])
        self.assertEqual(sorted(ref), [3]); self.assertTrue(torch.allclose(ref[3], (3 * self.d)[None].repeat(2, 1)))
        (h1, start1, g1), (h2, start2, g2) = below.calls              # two hops to the first subgoal, then on toward the second
        self.assertEqual((h1, g1, h2, g2), (2, [2, 2], 2, [2, 2]))
        self.assertTrue(torch.equal(start1, torch.zeros(2, 4))); self.assertTrue(torch.allclose(start2, self.d[None].repeat(2, 1)))
        self.assertEqual(s._below_reference(level, plans, ref, *args[2:]), {}); self.assertEqual(len(below.calls), 2)

    def test_agree_uses_it(self):
        for lazy in (True, False):
            for landing3, want in ((3.0, [3, 3]), (4.0, [2, 2])):
                s, below, level, args = self.solver(1, {2: [2, 3]}, lazy=lazy, landing3=landing3)
                if lazy:
                    chosen = s._plan_agree(level, [2, 3], 2, *args)[3]
                else:
                    plans, hops, units = s._plan(level, [2, 3], *args)
                    chosen = choose(plans, hops, units, "agree", 2, s.thresholds[level], s._below_reference(level, plans, {}, *args[2:]))[0]
                self.assertEqual(chosen.tolist(), want); self.assertEqual(len(below.calls), 2)

    def test_level_3_uses_level_2_at_its_shortest_stride(self):
        from adaptive_stride.stride_solver import KEY

        s, below, level, args = self.solver(KEY * 2 + 2, {2: [2, 3], 3: [2, 3]})
        plans, hops, units = s._plan(level, [2, 3], *args)
        ref = s._below_reference(level, plans, {}, *args[2:])
        self.assertTrue(torch.allclose(ref[3], (3 * self.d)[None].repeat(2, 1))); self.assertEqual(len(below.calls), 2)

    def test_strides_with_a_half_need_no_reference(self):
        s, below, level, args = self.solver(1, {2: [2, 4, 8]})
        plans = {k: self.line(k, 24 // k) for k in (2, 4, 8)}
        self.assertEqual(s._below_reference(level, plans, {}, *args[2:]), {}); self.assertEqual(below.calls, [])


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


class LazyPlanning(unittest.TestCase):
    """Agree mode plans a shorter stride only when the longer ones disagree; the choice is the same as planning all."""

    def run_level(self, landing, lazy, thr=0.5):
        """landing[k]: [n] where the stride-k plan lands at each hop count (state at hop j = j * landing[k])."""
        import types

        from adaptive_stride.stride_solver import KEY, choose

        class Solver:
            def __init__(self, k):
                self.k, self.calls = k, 0
            def solve(self, info_dict, planning_horizon, steps_taken, eval_budget):
                self.calls += 1
                j = torch.arange(planning_horizon + 1, dtype=torch.float32)[None, :, None]
                return {"predictions": {"predicted_embed_0": (j * landing[self.k][:, None, None]).expand(-1, -1, 4).clone()}}

        n = len(landing[2])
        levels = [types.SimpleNamespace(temporal_stride=1), types.SimpleNamespace(temporal_stride=2)]
        solvers = {KEY * 2 + k: Solver(k) for k in (2, 4, 8)}
        thresholds = {2: {4: thr, 8: thr}}
        s = MultiStrideSolver(solvers, levels, level_strides={2: [2, 4, 8]}, mode="agree", fixed={2: 2}, thresholds=thresholds, lazy=lazy)
        s._config = types.SimpleNamespace(level2=types.SimpleNamespace(action_cost_weight=0.0))
        args = (torch.zeros(n, 1, 4), torch.full((n,), 24), {}, {"embed_2": torch.zeros(n, 1, 4)}, 0, 210)
        if lazy:
            plans, hops, units, chosen, dis, rel = s._plan_agree(2, [2, 4, 8], 2, *args)
        else:
            plans, hops, units = s._plan(2, [2, 4, 8], *args)
            chosen, dis = choose(plans, hops, units, "agree", 2, thresholds[2])
        sub = torch.stack([plans[int(k)][i, 1] for i, k in enumerate(chosen.tolist())])
        return chosen.tolist(), {k: v.calls for k, v in solvers.items()}, sub

    def check(self, landing, want, want_calls):
        landing = {k: torch.tensor(v, dtype=torch.float32) for k, v in landing.items()}
        chosen, calls, sub = self.run_level(landing, lazy=True)
        full, full_calls, full_sub = self.run_level(landing, lazy=False)
        self.assertEqual(chosen, want); self.assertEqual(full, want)
        self.assertTrue(torch.equal(sub, full_sub))
        self.assertEqual({k % 100: c for k, c in calls.items()}, want_calls)
        self.assertEqual(set(full_calls.values()), {1})              # lazy off plans every stride

    def test_longest_agrees_skips_the_shortest(self):
        self.check({8: [2.0], 4: [1.0], 2: [9.0]}, [8], {2: 0, 4: 1, 8: 1})   # stride 8 lands at 2 = two stride-4 hops

    def test_falls_back_one_stride_at_a_time(self):
        self.check({8: [9.0], 4: [2.0], 2: [1.0]}, [4], {2: 1, 4: 1, 8: 1})
        self.check({8: [9.0], 4: [7.0], 2: [1.0]}, [2], {2: 1, 4: 1, 8: 1})

    def test_environments_choose_separately(self):
        self.check({8: [2.0, 9.0, 9.0], 4: [1.0, 2.0, 7.0], 2: [9.0, 1.0, 1.0]}, [8, 4, 2], {2: 1, 4: 1, 8: 1})


class SuccessByBudget(unittest.TestCase):
    def test_table(self):
        from adaptive_stride.success_by_budget import table

        out = table({"a": [100.0, 150.0, 200.0, float("inf")], "none": [float("inf")]}, [120, 160, 210])
        self.assertEqual(out["a"], ([25.0, 50.0, 75.0], 100.0, 150.0))
        self.assertEqual(out["none"], ([0.0, 0.0, 0.0], None, None))


if __name__ == "__main__":
    unittest.main()


class DroidOpenLoop(unittest.TestCase):
    """DROID open-loop multi-stride solver: full-window top plans, subgoal handoff, native stride 3."""
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class Cfg:
        horizon: int
        num_subgoals: int = 1
        action_cost_weight: float = 0.0

    class L2:
        def __init__(self, k, offset=0.0, d=4):
            self.k, self.offset, self.calls, self.configured = k, offset, [], None
            self.d = torch.arange(1, d + 1, dtype=torch.float32)
            self.model = type("M", (), {"model": type("J", (), {"temporal_stride": k})()})()
            self.torch_gen = torch.Generator().manual_seed(k)

        def configure(self, *, action_space, n_envs, config, level=1):
            self.configured = (config.horizon, config.num_subgoals, level)

        def solve(self, info_dict, planning_horizon, steps_taken, eval_budget):
            self.calls.append(planning_horizon)
            start = info_dict["embed_0"][:, 0]
            j = torch.arange(planning_horizon + 1, dtype=torch.float32)[None, :, None]
            pred = start[:, None] + j * self.k * self.d[None, None]
            if pred.shape[1] > 1:
                pred[:, 1] = pred[:, 1] + self.offset
            n = pred.shape[0]
            actions = torch.arange(1, planning_horizon + 1, dtype=torch.float32)[None, :, None].expand(n, -1, 2).clone()
            actions = actions + self.k
            return {"predictions": {"predicted_embed_0": pred}, "actions": actions}

    class L1:
        def __init__(self, upper):
            self.model = type("M", (), {})()
            self.model.upper_models = [upper]
            self.solve_records, self.configured, self.received = [], None, None
            self.torch_gen = torch.Generator().manual_seed(99)

        def configure(self, *, action_space, n_envs, config, level=1):
            self.configured = (config.horizon, level)

        def solve(self, info_dict, planning_horizon, steps_taken, eval_budget):
            self.received, self.planning_horizon = info_dict, planning_horizon
            n = info_dict["embed_0"].shape[0]
            return {"actions": torch.full((n, planning_horizon, 2), 5.0)}

    def make(self, mode="fixed", fixed=3, thresholds=None, log_dir=None, offsets=None, h1=36):
        from adaptive_stride.stride_solver import DroidOpenLoopMultiStrideSolver, KEY
        offsets = offsets or {}
        jepas = {3: self.L2(3, offsets.get(3, 0.0)), 6: self.L2(6, offsets.get(6, 0.0))}
        l2solvers = {KEY * 2 + k: v for k, v in jepas.items()}
        l1 = self.L1(jepas[3].model.model)
        solvers = {1: l1, **l2solvers}
        s = DroidOpenLoopMultiStrideSolver(solvers, [object(), object()], level_strides={2: [3, 6]},
                                           mode=mode, fixed={2: fixed}, thresholds=thresholds or {},
                                           log_dir=log_dir, metric="relative")
        s._config = type("C", (), {"level1": self.Cfg(h1), "level2": self.Cfg(12, 12)})
        obs = {"embed_1": torch.zeros(1, 1, 4), "embed_2": torch.zeros(1, 1, 4)}
        goal = {"embed_1": torch.ones(1, 1, 4), "embed_2": torch.full((1, 1, 4), 7.0)}
        s._encode_all_levels = lambda info_dict, key: obs if key == "pixels" else goal
        return s, jepas, l1, obs, goal

    def test_native_stride3_matches_baseline_targets(self):
        s, jepas, l1, obs, goal = self.make(fixed=3)
        out = s.solve({"pixels": torch.zeros(1, 1, 3, 2, 2)}, 0, 36)
        self.assertEqual(jepas[3].calls, [12]); self.assertEqual(jepas[6].calls, [])
        self.assertEqual(l1.planning_horizon, 36)
        self.assertIs(l1.model.upper_models[0], jepas[3].model.model)
        pred = jepas[3].solve({"embed_0": obs["embed_2"]}, 12, 0, 36)["predictions"]["predicted_embed_0"]
        self.assertTrue(torch.equal(l1.received["goal_embed_0"][:, :11], pred[:, 1:12]))
        self.assertTrue(torch.equal(l1.received["goal_embed_0"][:, -1], goal["embed_2"][:, 0]))
        self.assertEqual(tuple(l1.received["goal_action"].shape), (1, 12, 2))
        self.assertTrue(torch.equal(l1.received["goal_action"], jepas[3].solve({"embed_0": obs["embed_2"]}, 12, 0, 36)["actions"]))
        self.assertTrue(l1.received["goal_embed_0_in_upper_space"])
        self.assertNotIn("goal_embed_0_level", l1.received)
        self.assertEqual(tuple(out["actions"].shape), (1, 36, 2))

    def test_fixed6_subgoals_and_upper_encoder(self):
        s, jepas, l1, obs, goal = self.make(fixed=6)
        s.solve({"pixels": torch.zeros(1, 1, 3, 2, 2)}, 0, 36)
        self.assertEqual(jepas[3].calls, []); self.assertEqual(jepas[6].calls, [6])
        self.assertIs(l1.model.upper_models[0], jepas[6].model.model)
        self.assertEqual(tuple(l1.received["goal_embed_0"].shape), (1, 6, 4))
        self.assertEqual(tuple(l1.received["goal_action"].shape), (1, 6, 2))
        self.assertTrue(torch.equal(l1.received["goal_embed_0"][:, -1], goal["embed_2"][:, 0]))

    def test_record_logs_and_executes_shortest(self):
        import json, tempfile
        with tempfile.TemporaryDirectory() as td:
            s, jepas, l1, obs, goal = self.make(mode="record", log_dir=td)
            s.solve({"pixels": torch.zeros(1, 1, 3, 2, 2)}, 0, 36)
            self.assertEqual(jepas[3].calls, [12]); self.assertEqual(jepas[6].calls, [6])
            self.assertIs(l1.model.upper_models[0], jepas[3].model.model)
            files = list(__import__("pathlib").Path(td).glob("stride_log_*.jsonl"))
            self.assertEqual(len(files), 1)
            row = json.loads(files[0].read_text().strip())
            rec = row["levels"]["2"]
            self.assertEqual(rec["chosen"], [3])
            self.assertAlmostEqual(rec["relative_disagreement"]["6"][0], 0.0)
            self.assertAlmostEqual(rec["disagreement"]["6"][0], 0.0)

    def test_agree_threshold_selects_stride6_or_falls_back(self):
        s, jepas, l1, obs, goal = self.make(mode="agree", thresholds={2: {6: 1e-4}}, offsets={6: 0.5})
        s.solve({"pixels": torch.zeros(1, 1, 3, 2, 2)}, 0, 36)
        self.assertIs(l1.model.upper_models[0], jepas[3].model.model)
        s, jepas, l1, obs, goal = self.make(mode="agree", thresholds={2: {6: 1e6}}, offsets={6: 0.5})
        s.solve({"pixels": torch.zeros(1, 1, 3, 2, 2)}, 0, 36)
        self.assertIs(l1.model.upper_models[0], jepas[6].model.model)
        self.assertEqual(tuple(l1.received["goal_embed_0"].shape), (1, 6, 4))

    def test_configure_sets_horizons_per_stride(self):
        s, jepas, l1, obs, goal = self.make()
        s.configure(action_space=type("S", (), {"shape": (1, 7)}), n_envs=1, config=s._config)
        self.assertEqual(jepas[3].configured, (12, 12, 2)); self.assertEqual(jepas[6].configured, (6, 6, 2))
        self.assertEqual(l1.configured, (36, 1))

    def test_non_divisible_horizon_rejected(self):
        s, jepas, l1, obs, goal = self.make(h1=37)
        with self.assertRaisesRegex(ValueError, "positive multiple"):
            s.solve({"pixels": torch.zeros(1, 1, 3, 2, 2)}, 0, 36)
