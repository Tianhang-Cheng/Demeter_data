"""Extract candidate frames from a video at a fixed sampling rate.

Frames keep the video's native resolution by default (MILo is trained with
``--resolution 1``). The candidates are filtered afterwards by
``select_frames.py``; only the selected frames go to SfM.

Example
-------
    python scripts/milo/extract_frames.py --video data/VID_20260929_154359.mp4 \
        --out work/milo/VID_20260929_154359/candidates --fps 15
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="candidate frame directory")
    parser.add_argument("--fps", type=float, default=15.0, help="sampling rate of candidates")
    parser.add_argument("--scale", type=float, default=1.0, help="resize factor (1.0 = native)")
    parser.add_argument("--quality", type=int, default=95, help="JPEG quality")
    args = parser.parse_args()

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise SystemExit(f"cannot open video: {args.video}")
    video_fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    args.out.mkdir(parents=True, exist_ok=True)
    for stale in args.out.glob("*.jpg"):
        stale.unlink()

    step = 1.0 / args.fps
    next_time = 0.0
    index = written = 0
    size = None
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        time_s = index / video_fps
        index += 1
        if time_s + 1e-6 < next_time:
            continue
        next_time += step
        if args.scale != 1.0:
            frame = cv2.resize(frame, None, fx=args.scale, fy=args.scale,
                               interpolation=cv2.INTER_AREA)
        size = frame.shape[1], frame.shape[0]
        cv2.imwrite(str(args.out / f"{written:06d}.jpg"), frame,
                    [cv2.IMWRITE_JPEG_QUALITY, args.quality])
        written += 1
    capture.release()

    info = {"video": str(args.video), "video_fps": video_fps, "video_frames": index,
            "candidate_fps": args.fps, "candidates": written,
            "resolution": f"{size[0]}x{size[1]}" if size else None}
    (args.out.parent / "candidates.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
