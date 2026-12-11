"""Agreement thresholds for the multi-stride planner (stride_solver.py, mode=agree).

Input: the stride log directory of a mode=record run (it executes stride 2 and logs, at every planning
call, how far each longer stride's first landing point is from the next shorter stride's plan after two hops).
Output: {level: {stride: threshold}} as JSON, the given quantile of each stride's logged disagreement.

Usage: python adaptive_stride/stride_thresholds.py RECORD_RUN/stride_log thresholds.json [--quantile 0.7]
"""
import argparse
import glob
import json

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('log_dir'); ap.add_argument('out'); ap.add_argument('--quantile', type=float, default=0.7)
    args = ap.parse_args()
    values = {}
    for path in glob.glob(args.log_dir + '/stride_log_*.jsonl'):
        for line in open(path):
            for level, rec in json.loads(line).get('levels', {}).items():
                for stride, v in rec.get('disagreement', {}).items():
                    values.setdefault(level, {}).setdefault(stride, []).extend(x for x in v if x is not None)
    if not values:
        raise SystemExit(f'no disagreement records under {args.log_dir}')
    out = {lv: {k: float(np.quantile(v, args.quantile)) for k, v in sorted(d.items(), key=lambda kv: int(kv[0])) if v} for lv, d in sorted(values.items())}
    json.dump(out, open(args.out, 'w'))
    print('thresholds', out, 'from', {lv: {k: len(v) for k, v in d.items()} for lv, d in values.items()}, 'planning calls')


if __name__ == '__main__':
    main()
