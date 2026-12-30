#!/usr/bin/env python
"""Summarize DROID expanded planning evaluations across planner seeds.

Reads an eval root containing seed<seed>/ep_*/actions.pt directories (as written by
experiments/droid_adaptive_stride/droid_expanded_eval.sbatch), aggregates per-clip and
per-seed metrics with droid_eval.clip_metrics, and reports cross-seed mean +/- sample std.

Usage:
  python summarize_expanded_eval.py --eval-root RUNOUT/expanded_eval/<tag>_<variant> \
      [--out RUNOUT/expanded_eval/<tag>_<variant>/summary.json]
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
HJEPA = ROOT / "stride-training" / "h_jepa"
if str(HJEPA) not in sys.path:
    sys.path.insert(0, str(HJEPA))
from droid_eval import aggregate, clip_metrics  # noqa: E402

SUMMARY_KEYS = (
    "ate/end_distance",
    "ate/end_distance_xyz",
    "ate/end_distance_orientation",
    "ate/end_distance_closure",
    "ate/end_distance_reach",
    "ate/end_distance_transport",
    "ate/end_distance_pairwise",
    "frechet/model",
    "frechet/floor",
    "frechet/skill",
    "frechet/skill_mean",
    "frechet/skill_median_weighted",
)


def _seed_dirs(eval_root: Path):
    dirs = []
    for p in eval_root.iterdir():
        if p.is_dir() and p.name.startswith("seed") and p.name[len("seed"):].isdigit():
            dirs.append((int(p.name[len("seed"):]), p))
    dirs.sort()
    return dirs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-root", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--exclude-clips", type=int, nargs="*", default=[])
    args = ap.parse_args()

    seed_dirs = _seed_dirs(args.eval_root)
    if not seed_dirs:
        raise SystemExit(f"no seed* directories under {args.eval_root}")

    per_seed = {}
    per_clip_seed = {}
    all_metrics = []
    for seed, d in seed_dirs:
        paths = sorted(d.glob("ep_*/actions.pt"), key=lambda p: int(p.parent.name[3:]))
        if not paths:
            raise SystemExit(f"no ep_*/actions.pt under {d}")
        rows = {}
        for p in paths:
            k = int(p.parent.name[3:])
            if k in args.exclude_clips:
                continue
            m = clip_metrics(**torch.load(p))
            rows[k] = m
            all_metrics.append(m)
        if not rows:
            raise SystemExit(f"no episodes left after exclusions under {d}")
        per_clip_seed[seed] = rows
        # Recompute aggregate over the selected clips only.
        agg = {}
        keys = list(next(iter(rows.values())).keys())
        for key in keys:
            vals = [m[key] for m in rows.values()]
            agg[key] = float(np.nanmean(vals))
        skills = np.array([m["frechet/skill"] for m in rows.values()], dtype=float)
        floors = np.array([m["frechet/floor"] for m in rows.values()], dtype=float)
        valid = ~np.isnan(skills)
        w = np.clip(np.round(floors[valid] / max(floors[valid].min(), 1e-6)), 1, None).astype(int)
        agg["frechet/skill_mean"] = float(np.mean(skills[valid]))
        agg["frechet/skill_median_weighted"] = float(np.median(np.repeat(skills[valid], w)))
        agg["n_episodes"] = len(rows)
        # also keep droid_eval.aggregate result when no exclusions were requested
        if not args.exclude_clips:
            raw_agg = aggregate(d)
            if raw_agg["n_episodes"] != agg["n_episodes"]:
                raise SystemExit(f"aggregate mismatch in {d}")
        per_seed["seed%d" % seed] = agg

    seeds = sorted(per_seed)
    values = {k: [per_seed[s][k] for s in seeds] for k in SUMMARY_KEYS}
    summary = {}
    for k, vals in values.items():
        arr = np.array(vals, dtype=float)
        summary[k] = {
            "mean": float(np.nanmean(arr)),
            "std": float(np.nanstd(arr, ddof=1)) if len(arr) > 1 else 0.0,
            "values": vals,
        }
    summary["n_episodes"] = per_seed[seeds[0]]["n_episodes"]
    summary["n_seeds"] = len(seeds)

    clips = sorted(next(iter(per_clip_seed.values())))
    per_clip = {}
    for k in clips:
        row = {}
        for metric in ("ate/end_distance_xyz", "frechet/skill", "frechet/floor"):
            vals = [per_clip_seed[int(s.replace("seed", ""))][k][metric] for s in seeds]
            row[metric] = {
                "mean": float(np.nanmean(vals)),
                "std": float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "values": [float(v) for v in vals],
            }
        per_clip[str(k)] = row

    out = {
        "eval_root": str(args.eval_root),
        "seeds": [int(s.replace("seed", "")) for s in seeds],
        "exclude_clips": list(args.exclude_clips),
        "summary": summary,
        "per_seed": per_seed,
        "per_clip": per_clip,
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=2) + "\n")
        csv_path = args.out.with_name(args.out.stem + "_per_clip.csv")
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "clip",
                "ate_xyz_mean",
                "ate_xyz_std",
                "skill_mean",
                "skill_std",
                "floor_mean",
                "seeds",
            ])
            for k in clips:
                r = per_clip[str(k)]
                w.writerow([
                    k,
                    f"{r['ate/end_distance_xyz']['mean']:.6g}",
                    f"{r['ate/end_distance_xyz']['std']:.6g}",
                    f"{r['frechet/skill']['mean']:.6g}",
                    f"{r['frechet/skill']['std']:.6g}",
                    f"{r['frechet/floor']['mean']:.6g}",
                    ",".join(str(s) for s in out["seeds"]),
                ])
        print(f"wrote {args.out} and {csv_path}")
    print(
        f"{args.eval_root}: episodes={summary['n_episodes']} seeds={out['seeds']} "
        f"ate_xyz={summary['ate/end_distance_xyz']['mean']:.4f}"
        f"+/-{summary['ate/end_distance_xyz']['std']:.4f} "
        f"skill_mean={summary['frechet/skill_mean']['mean']:.4f}"
        f"+/-{summary['frechet/skill_mean']['std']:.4f} "
        f"skill_wmed={summary['frechet/skill_median_weighted']['mean']:.4f}"
        f"+/-{summary['frechet/skill_median_weighted']['std']:.4f}"
    )


if __name__ == "__main__":
    main()
