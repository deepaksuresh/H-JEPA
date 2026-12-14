"""Success within a step budget, from the metrics.yaml files of finished planning evaluations.

An evaluation reports success at its full budget only. Most FourRoom successes arrive late in the budget, so
the same runs re-cut at tighter budgets separate planners that tie at the full one, with no new evaluation.

Usage: python adaptive_stride/success_by_budget.py LABEL=RUN/metrics.yaml [LABEL=...] [--budgets 120 140 160 180 210]
Files given under the same label are pooled.
"""
import argparse

import numpy as np
import yaml


def steps_to_goal(path):
    """Steps each task took to reach its goal, inf where it failed."""
    m = yaml.safe_load(open(path))
    return np.where(np.array(m['episode_successes'], bool), np.array(m['steps_to_success'], float), np.inf)


def table(runs, budgets):
    """runs: {label: [steps]} -> {label: ([percent within each budget], fastest, median of the successes)}."""
    out = {}
    for label, steps in runs.items():
        steps = np.asarray(steps, float); done = steps[np.isfinite(steps)]
        out[label] = ([100 * float((steps <= b).mean()) for b in budgets], float(done.min()) if len(done) else None, float(np.median(done)) if len(done) else None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+'); ap.add_argument('--budgets', type=int, nargs='+', default=[120, 140, 160, 180, 210])
    args = ap.parse_args()
    runs = {}
    for item in args.runs:
        label, path = item.split('=', 1)
        runs[label] = np.concatenate([runs.get(label, np.empty(0)), steps_to_goal(path)])
    width = max(map(len, runs))
    print(f"{'success within':{width}s}", *[f'{b:>5d}' for b in args.budgets], '  tasks  fastest / median')
    for label, (within, fastest, median) in table(runs, args.budgets).items():
        print(f'{label:{width}s}', *[f'{w:4.0f}%' for w in within], f'  {len(runs[label]):5d}  {fastest:.0f} / {median:.0f}' if fastest is not None else f'  {len(runs[label]):5d}  -')


if __name__ == '__main__':
    main()
