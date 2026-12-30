#!/usr/bin/env python
"""Build a frozen DROID planning-eval manifest from held-out validation episodes.

The original pilot evaluates on 16 curated waypoint clips. This builds an additional
manifest of 36-step (7.2 s at 5 fps) clips from the held-out `test_ids` episodes of the
training run config (a subset of the val CSV, disjoint from train and the 16 curated
clips), centered on the first gripper closing event (open -> closed). Each clip uses the
same frozen format as the curated manifest so `run_droid_stride_eval.py` and
`droid_agreement_record.py` can consume it directly.

Window rule (matching the curated clips' majority convention):
  number of native frames per 5 fps sample: fstp = ceil(vlen_fps / (4 * fps))
  start = clamp(grasp_native - 16 * fstp, 0, vlen - 1 - K * fstp)
  indices = start + arange(num_frames) * fstp
  grasp_pos = round((grasp_native - start) / fstp), clipped to [1, K - 1]
For episodes with no open->closed crossing of the gripper (0.5), grasp_native falls back
to the peak gripper closing frame (argmax) and is recorded in `grasp_source`.

Usage:
  python build_droid_expanded_manifest.py \
    --train-config data/experiments/adaptive_stride/droid/seed42_10k/config.json \
    --split test --out stride-training/h_jepa/droid_assets/droid_clips_waypoint_heldout31v1_5fps_gw36.json \
    --combined-out stride-training/h_jepa/droid_assets/droid_clips_waypoint_curated16heldout31v1_5fps_gw36.json
"""
import argparse
import json
import math
from pathlib import Path

import decord
import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[2]


def _suffix(path: str) -> str:
    parts = Path(path).parts
    if "1.0.1" in parts:
        return "/".join(parts[parts.index("1.0.1") + 1:])
    return Path(path).name


def _gripper(ep_dir: Path) -> np.ndarray:
    npz = ep_dir / "trajectory.npz"
    if npz.exists():
        with np.load(npz) as tr:
            return np.asarray(tr["gripper_position"]).reshape(-1)
    with h5py.File(ep_dir / "trajectory.h5", "r") as tr:
        return np.asarray(tr["observation"]["robot_state"]["gripper_position"]).reshape(-1)


def _metadata(ep_dir: Path) -> dict:
    files = sorted(ep_dir.glob("metadata*.json"))
    if not files:
        raise FileNotFoundError(f"No metadata*.json in {ep_dir}")
    return json.loads(files[0].read_text())


def build_clip(ep_dir: Path, rel_path: str, *, num_frames: int, fps: int, K: int) -> dict:
    meta = _metadata(ep_dir)
    mp4_name = meta["left_mp4_path"].split("recordings/MP4/")[-1]
    mp4 = ep_dir / "recordings" / "MP4" / mp4_name
    vr = decord.VideoReader(str(mp4), ctx=decord.cpu(0), num_threads=1)
    vlen = len(vr)
    avg_fps = float(vr.get_avg_fps())
    fstp = int(math.ceil(avg_fps / (4 * fps)))
    grip = _gripper(ep_dir)
    if len(grip) > vlen:
        grip = grip[:vlen]
    ups = np.where((grip[:-1] < 0.5) & (grip[1:] >= 0.5))[0] + 1
    if len(ups):
        grasp_native = int(ups[0])
        source = "crossing"
    else:
        grasp_native = int(np.argmax(grip))
        source = "argmax"
    span = K * fstp
    max_start = vlen - 1 - span
    if max_start < 0:
        raise ValueError(f"Video too short ({vlen}) for {K} steps at fstp={fstp}: {ep_dir}")
    start = int(np.clip(grasp_native - 16 * fstp, 0, max_start))
    indices = [int(start + i * fstp) for i in range(num_frames)]
    grasp_pos = int(np.clip(round((grasp_native - start) / fstp), 1, K - 1))
    return {
        "episode_path": rel_path,
        "episode_id": ep_dir.name,
        "camera_view": "left_mp4_path",
        "view_idx": 0,
        "indices": indices,
        "grasp_pos": grasp_pos,
        "grasp_native": grasp_native,
        "grasp_source": source,
        "num_frames": num_frames,
        "fps": fps,
        "K": K,
        "stride": 3,
        "vfps": avg_fps,
        "vlen": vlen,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-config", type=Path,
                    default=ROOT / "data/experiments/adaptive_stride/droid/seed42_10k/config.json")
    ap.add_argument("--split", choices=["test", "cal"], default="test")
    ap.add_argument("--val-csv", type=Path, default=ROOT / "data/droid/droid_val_indist_256p.csv")
    ap.add_argument("--curated-clips", type=Path,
                    default=ROOT / "stride-training/h_jepa/droid_assets/droid_clips_waypoint_curated16v2_5fps_gw36.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--combined-out", type=Path, default=None)
    ap.add_argument("--num-frames", type=int, default=37)
    ap.add_argument("--fps", type=int, default=5)
    ap.add_argument("--K", type=int, default=36)
    args = ap.parse_args()

    droid_root = ROOT / "data/droid"
    curated = json.loads(args.curated_clips.read_text())
    exclude = {_suffix(c["episode_path"]) for c in curated}
    rows = []
    for line in args.val_csv.read_text().splitlines():
        if not line.strip():
            continue
        rel = line.split()[0]
        ep = droid_root / rel
        if _suffix(rel) in exclude or not ep.is_dir():
            continue
        rows.append((rel, ep))
    cfg = json.loads(args.train_config.read_text())
    ids = [int(x) for x in cfg["provenance"][f"{args.split}_ids"]]
    print(f"[manifest] kept val episodes={len(rows)} {args.split}_ids={len(ids)}", flush=True)
    clips = []
    for ep_id in ids:
        rel, ep = rows[ep_id]
        clip = build_clip(ep, rel, num_frames=args.num_frames, fps=args.fps, K=args.K)
        clips.append(clip)
        print(f"  ep {ep_id:2d} {clip['episode_id']}: vlen={clip['vlen']} start={clip['indices'][0]} "
              f"end={clip['indices'][-1]} grasp={clip['grasp_native']} pos={clip['grasp_pos']} "
              f"src={clip['grasp_source']}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(clips, indent=2) + "\n")
    print(f"[manifest] wrote {len(clips)} clips -> {args.out}", flush=True)
    if args.combined_out is not None:
        args.combined_out.parent.mkdir(parents=True, exist_ok=True)
        args.combined_out.write_text(json.dumps(list(curated) + clips, indent=2) + "\n")
        print(f"[manifest] wrote combined {len(curated) + len(clips)} clips -> {args.combined_out}", flush=True)


if __name__ == "__main__":
    main()
