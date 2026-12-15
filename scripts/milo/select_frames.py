"""Select sharp, relatively static plant frames while keeping temporal coverage.

Candidates are grouped into time buckets of 1/``--target-fps`` seconds; at most
one frame is kept per bucket. Inside a bucket, frames are rejected when

* the Laplacian sharpness of green plant pixels is below the 15th percentile
  of all candidates (blur), or
* the leaf motion residual -- plant optical flow left over after removing the
  background camera motion -- is above the 90th percentile (leaves moving).

The remaining frame with the best ``sharpness - 0.3 * motion`` score wins.
These are heuristics; every decision is written to ``frame_quality.csv`` and
the thresholds to ``frame_selection.json`` (both next to ``--selected``).

Example
-------
    python scripts/milo/select_frames.py --candidates $WORK/candidates \
        --selected $WORK/scene/input --fps 15 --target-fps 6
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np


def plant_mask(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (24, 28, 22), (95, 255, 245)) > 0
    mask = cv2.morphologyEx(mask.astype("uint8"), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    return mask


def metrics(bgr):
    small = cv2.resize(bgr, (640, 360), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    mask = plant_mask(small)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    plant_sharpness = float(np.var(lap[mask])) if mask.sum() > 2000 else 0.0
    return small, gray, mask, plant_sharpness, float(np.var(lap))


def leaf_motion(previous, current):
    """75th percentile of leaf flow residual after removing camera motion (px @ 640x360)."""
    if previous is None:
        return 0.0
    _, pg, pm, _, _ = previous
    _, cg, cm, _, _ = current
    corners = cv2.goodFeaturesToTrack(pg, 1200, .015, 7)
    if corners is None:
        return 0.0
    nxt, status, _ = cv2.calcOpticalFlowPyrLK(pg, cg, corners, None, winSize=(17, 17), maxLevel=3)
    if nxt is None:
        return 0.0
    p = corners.reshape(-1, 2)[status.ravel() == 1]
    q = nxt.reshape(-1, 2)[status.ravel() == 1]
    if len(p) < 30:
        return 0.0
    xy = np.rint(p).astype(int)
    xy[:, 0] = np.clip(xy[:, 0], 0, 639)
    xy[:, 1] = np.clip(xy[:, 1], 0, 359)
    qx = np.clip(np.rint(q[:, 0]).astype(int), 0, 639)
    qy = np.clip(np.rint(q[:, 1]).astype(int), 0, 359)
    is_leaf = pm[xy[:, 1], xy[:, 0]] & cm[qy, qx]
    if (~is_leaf).sum() < 12 or is_leaf.sum() < 8:
        return 0.0
    transform, _ = cv2.estimateAffinePartial2D(p[~is_leaf], q[~is_leaf], method=cv2.RANSAC,
                                               ransacReprojThreshold=2.5)
    if transform is None:
        return 0.0
    prediction = p[is_leaf] @ transform[:, :2].T + transform[:, 2]
    residual = np.linalg.norm(q[is_leaf] - prediction, axis=1)
    return float(np.percentile(residual, 75))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--selected", type=Path, required=True,
                        help="output frame directory, normally <scene>/input")
    parser.add_argument("--fps", type=float, default=15.0, help="sampling rate of the candidates")
    parser.add_argument("--target-fps", type=float, default=6.0, help="at most one frame per 1/target-fps s")
    parser.add_argument("--blur-percentile", type=float, default=15.0)
    parser.add_argument("--motion-percentile", type=float, default=90.0)
    args = parser.parse_args()

    paths = sorted(args.candidates.glob("*.jpg"))
    if not paths:
        raise SystemExit(f"no *.jpg candidates in {args.candidates}")
    records = []
    previous = None
    resolution = None
    for i, path in enumerate(paths):
        bgr = cv2.imread(str(path))
        resolution = resolution or f"{bgr.shape[1]}x{bgr.shape[0]}"
        current = metrics(bgr)
        motion = leaf_motion(previous, current)
        records.append(dict(path=str(path), index=i, time=i / args.fps,
                            plant_sharpness=current[3], global_sharpness=current[4],
                            leaf_motion=motion))
        previous = current
        if i % 100 == 0:
            print(f"measured {i + 1}/{len(paths)}", flush=True)

    sharp = np.array([r["plant_sharpness"] for r in records])
    motion = np.array([r["leaf_motion"] for r in records])
    sharp_floor = float(np.percentile(sharp[sharp > 0], args.blur_percentile)) if (sharp > 0).any() else 0.0
    motion_ceiling = float(np.percentile(motion[motion > 0], args.motion_percentile)) if (motion > 0).any() else np.inf
    sharp_median = max(float(np.median(sharp)), 1.0)
    motion_norm = max(motion_ceiling, .1) if np.isfinite(motion_ceiling) else 1.0

    groups = {}
    for r in records:
        groups.setdefault(int(r["time"] * args.target_fps), []).append(r)
    selected = []
    for group in groups.values():
        for r in group:
            r["bad_blur"] = r["plant_sharpness"] < sharp_floor
            r["bad_motion"] = r["leaf_motion"] > motion_ceiling
            r["score"] = r["plant_sharpness"] / sharp_median - 0.3 * r["leaf_motion"] / motion_norm
            r["selected"] = False
        eligible = [r for r in group if not r["bad_blur"] and not r["bad_motion"]]
        if eligible:
            winner = max(eligible, key=lambda x: x["score"])
            winner["selected"] = True
            selected.append(winner)

    if args.selected.exists():
        shutil.rmtree(args.selected)
    args.selected.mkdir(parents=True)
    for r in selected:
        shutil.copy2(r["path"], args.selected / Path(r["path"]).name)

    report_dir = args.selected.parent
    with (report_dir / "frame_quality.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    report = dict(candidate_count=len(records), selected_count=len(selected),
                  sharpness_floor=sharp_floor, motion_ceiling=float(motion_ceiling),
                  selected_resolution=resolution, candidate_fps=args.fps,
                  target_fps=args.target_fps)
    (report_dir / "frame_selection.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
