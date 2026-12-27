"""Agreement thresholds for the multi-stride planner (stride_solver.py, mode=agree).

Input: the stride log directory of a mode=record run (it executes the shortest stride and logs, at every
planning call, how far each longer stride's first landing point is from the next shorter stride's plan after
two hops, plus the relative disagreement normalized by the plan's own movement).
Output: {level: {stride: threshold}} as JSON, the given quantile of each stride's logged disagreement.

By default the threshold is the median of the per-shard quantiles (each shard/file has equal weight) and a
metadata JSON is written next to the output with sample counts, per-shard quantiles, bootstrap CI,
the raw pooled quantile, acceptance fraction and warnings. `--method pooled` reproduces the old pooled
quantile; `--metric relative` calibrates on the dimensionless relative disagreement (auto by default when
the logs contain it), which avoids raw latent-scale thresholds varying by orders of magnitude across models.
A low quantile value alone has no outcome guarantee; the evaluation wrappers additionally flag degenerate
thresholds and low-success recording runs.

Usage: python adaptive_stride/stride_thresholds.py RECORD_RUN/stride_log thresholds.json [--quantile 0.7]
       [--metric auto|raw|relative] [--method robust|pooled] [--meta FILE] [--bootstraps 500]
"""
import argparse
import glob
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


def _finite(vals):
    return [float(x) for x in vals if x is not None and math.isfinite(float(x))]


def _level_key(k):
    try:
        return int(str(k).replace('level', ''))
    except ValueError:
        return str(k)


def read_disagreements(log_dir, metric='auto'):
    """Return (metric_used, {file: {level: {stride: [values]}}}) for the requested metric."""
    files = sorted(glob.glob(str(Path(log_dir) / 'stride_log_*.jsonl')))
    if not files:
        raise SystemExit(f'no disagreement records under {log_dir}')
    raw = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    rel = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    any_rel = False
    missing_rel = False
    for path in files:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                for level, rec in row.get('levels', {}).items():
                    raw_map = rec.get('disagreement', {})
                    rel_map = rec.get('relative_disagreement', {})
                    if raw_map and (not rel_map or any(str(k) not in {str(r) for r in rel_map} for k in raw_map)):
                        missing_rel = True
                    for k, vals in raw_map.items():
                        raw[path][str(level)][str(k)].extend(_finite(vals))
                    for k, vals in rel_map.items():
                        vals = _finite(vals)
                        if vals:
                            any_rel = True
                        rel[path][str(level)][str(k)].extend(vals)
    if metric == 'auto':
        metric = 'relative' if any_rel and not missing_rel else 'raw'
    elif metric == 'relative' and missing_rel:
        raise SystemExit('relative_disagreement is missing in some records: re-run rec with the updated '
                         'stride_solver, or pass --metric raw')
    data = rel if metric == 'relative' else raw
    if not any(v for f in data.values() for lv in f.values() for v in lv.values()):
        raise SystemExit(f'no {metric} disagreement records under {log_dir}')
    return metric, data


def derive(log_dir, quantile=0.7, metric='auto', method='robust', bootstraps=500):
    if not 0.0 <= quantile <= 1.0:
        raise SystemExit(f'quantile must be in [0, 1]; got {quantile}')
    if method not in ('robust', 'pooled'):
        raise SystemExit(f'method must be robust or pooled; got {method!r}')
    metric, data = read_disagreements(log_dir, metric)
    # Collapse per-file/per-level/per-stride lists to a flat list per (level, stride) plus per-shard quantiles.
    values = defaultdict(lambda: defaultdict(list))
    shard_values = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for path, levels in data.items():
        for level, strides in levels.items():
            for k, vals in strides.items():
                if vals:
                    values[level][k].extend(vals)
                    shard_values[level][k][path].extend(vals)

    thresholds = {}
    meta_levels = {}
    warnings = []
    rng = np.random.default_rng(0)
    for level in sorted(values, key=_level_key):
        thresholds[str(level)] = {}
        meta_levels[str(level)] = {}
        for k in sorted(values[level], key=lambda x: int(x)):
            allv = np.asarray(values[level][k], dtype=float)
            if len(allv) == 0:
                continue
            pooled_q = float(np.quantile(allv, quantile))
            shard_q = [float(np.quantile(np.asarray(v, dtype=float), quantile))
                       for _, v in sorted(shard_values[level][k].items()) if len(v)]
            if method == 'robust' and len(shard_q) >= 2:
                threshold = float(np.median(shard_q))
                samples = rng.choice(np.asarray(shard_q, dtype=float), size=(max(1, bootstraps), len(shard_q)), replace=True)
                boot_med = np.median(samples, axis=1)
                ci = [float(np.quantile(boot_med, 0.025)), float(np.quantile(boot_med, 0.975))]
                used = 'robust'
            else:
                threshold = pooled_q
                ci = [threshold, threshold] if len(shard_q) < 2 else [float(np.min(shard_q)), float(np.max(shard_q))]
                used = 'pooled-fallback' if method == 'robust' else 'pooled'
            if not (math.isfinite(threshold) and threshold >= 0):
                raise SystemExit(f'unusable threshold for level {level} stride {k}: {threshold!r}')
            acceptance = float(np.mean(allv <= threshold))
            positive = [q for q in shard_q if q > 0]
            spread = float(max(positive) / min(positive)) if len(positive) >= 2 else None
            entry_warnings = []
            if len(allv) < 20:
                entry_warnings.append(f'few disagreement records ({len(allv)})')
            if len(shard_q) < 2:
                entry_warnings.append(f'few shards ({len(shard_q)})')
            if spread is not None and spread > 4.0:
                entry_warnings.append(f'per-shard q{quantile:g} spread {spread:.2f}x > 4x')
            if acceptance < 0.05 or acceptance > 0.99:
                entry_warnings.append(f'acceptance fraction {acceptance:.3f} is degenerate')
            if threshold == 0.0:
                entry_warnings.append('threshold is zero')
            for w in entry_warnings:
                warnings.append(f'level {level} stride {k}: {w}')
            thresholds[str(level)][k] = threshold
            meta_levels[str(level)][k] = {
                'threshold': threshold,
                'method': used,
                'n_calls': int(len(allv)),
                'n_shards': int(len(shard_q)),
                'pooled_quantile': pooled_q,
                'per_shard_quantiles': shard_q,
                'ci95': ci,
                'acceptance': acceptance,
                'spread_ratio': spread,
                'warnings': entry_warnings,
            }
    if not thresholds:
        raise SystemExit(f'no disagreement records under {log_dir}')
    meta = {
        'metric': metric,
        'method': method,
        'quantile': quantile,
        'log_dir': str(log_dir),
        'files': len(glob.glob(str(Path(log_dir) / 'stride_log_*.jsonl'))),
        'levels': meta_levels,
        'warnings': warnings,
    }
    return thresholds, meta


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('log_dir')
    ap.add_argument('out')
    ap.add_argument('--quantile', type=float, default=0.7)
    ap.add_argument('--metric', choices=['auto', 'raw', 'relative'], default='auto')
    ap.add_argument('--method', choices=['robust', 'pooled'], default='robust')
    ap.add_argument('--meta', default=None, help='calibration metadata JSON (default: <out>.meta.json)')
    ap.add_argument('--bootstraps', type=int, default=500)
    args = ap.parse_args(argv)
    thresholds, meta = derive(args.log_dir, args.quantile, args.metric, args.method, args.bootstraps)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(thresholds, indent=2))
    meta_path = Path(args.meta) if args.meta else out.with_name(out.stem + '.meta.json')
    meta_path.write_text(json.dumps(meta, indent=2))
    print('thresholds', thresholds, 'metric', meta['metric'], 'method', meta['method'],
          'from', {lv: {k: v['n_calls'] for k, v in d.items()} for lv, d in meta['levels'].items()}, 'planning calls')
    for w in meta['warnings']:
        print('WARNING thresholds:', w)
    print('metadata', str(meta_path))


if __name__ == '__main__':
    main()
