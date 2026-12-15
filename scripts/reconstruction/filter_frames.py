"""Frame quality control for the video -> 2DGS pipeline (no VLM, CPU only).

Two modes, both operating on one scene directory:

`--mode pre` (runs between `extract` and `sfm`)
    Scores every extracted frame with classical image metrics -- variance of
    the Laplacian (focus / motion blur), brightness, highlight & shadow
    clipping, and frame-to-frame difference (static-camera duplicates) -- then
    keeps a temporally even subset of the sharpest frames and moves the
    rejects to `<scene>/input_rejected/`. Metrics and decisions are written to
    `<scene>/frame_quality.json`.

`--mode post` (runs after `sfm`)
    Reads the reconstruction in `<scene>/sparse/0`, checks the registration
    ratio the (glomap) mapper achieved, and writes `<scene>/train_views.txt`:
    the frames 2DGS should actually train on -- registered, well-triangulated
    and sharp. Summary goes to `<scene>/scene_qc.json`.

Why this split: dropping frames before SfM helps the poses, but dropping too
many breaks sequential matching's temporal chain, so the pre pass keeps a dense
even sampling and only removes clearly bad frames. Anything more aggressive
belongs in the post pass, where a frame can be excluded from *training* while
its neighbours still support the pose graph.

Examples
--------
    python scripts/reconstruction/filter_frames.py -s recon/03312026/IMG_7811 --mode pre --target_frames 300
    python scripts/reconstruction/filter_frames.py -s recon/03312026/IMG_7811 --mode post
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from tqdm.auto import tqdm

IMAGE_SUFFIXES: frozenset[str] = frozenset({".png", ".jpg", ".jpeg"})

# Long side the frame is downscaled to before computing metrics. Sharpness
# ranking is stable under downscaling and this keeps the pass I/O bound.
METRIC_LONG_SIDE: int = 512


@dataclass
class FrameMetrics:
    """Classical quality metrics for a single frame.

    Attributes:
        name: File name of the frame inside `input/`.
        index: Position in temporal order (0-based).
        sharpness: Variance of the Laplacian; low means blurry / motion blur.
        brightness: Mean grey level in [0, 255].
        clipped_high: Fraction of pixels above 250 (blown highlights).
        clipped_low: Fraction of pixels below 5 (crushed shadows).
        diff_prev: Mean absolute difference to the previous frame in [0, 255];
            near zero means the camera stood still (duplicate view).
    """

    name: str
    index: int
    sharpness: float
    brightness: float
    clipped_high: float
    clipped_low: float
    diff_prev: float = 0.0


def load_grey(image_path: Path, long_side: int = METRIC_LONG_SIDE) -> np.ndarray:
    """Load a frame as a downscaled greyscale array.

    Args:
        image_path: Path to the image file.
        long_side: Target size of the longer image side.

    Returns:
        Greyscale image as `uint8`.

    Raises:
        RuntimeError: If the file cannot be decoded.
    """
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"failed to read frame: {image_path}")
    height, width = image.shape[:2]
    scale = long_side / max(height, width)
    if scale < 1.0:
        image = cv2.resize(image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
    return image


def compute_frame_metrics(task: tuple[int, str, str]) -> FrameMetrics:
    """Compute metrics for one frame (worker function for the process pool).

    Args:
        task: Tuple of (temporal index, frame file name, absolute frame path).

    Returns:
        Metrics for that frame, with `diff_prev` left at 0 (filled in later,
        since it needs the neighbour).
    """
    index, name, path = task
    grey = load_grey(Path(path))
    return FrameMetrics(
        name=name,
        index=index,
        sharpness=float(cv2.Laplacian(grey, cv2.CV_64F).var()),
        brightness=float(grey.mean()),
        clipped_high=float((grey > 250).mean()),
        clipped_low=float((grey < 5).mean()),
    )


def compute_neighbour_differences(frame_paths: list[Path], metrics: list[FrameMetrics]) -> None:
    """Fill in `diff_prev` for every frame, in place.

    Args:
        frame_paths: Frame paths in temporal order.
        metrics: Metrics in the same order as `frame_paths`.
    """
    previous: np.ndarray | None = None
    for frame_path, frame_metrics in tqdm(list(zip(frame_paths, metrics)),
                                          desc="[filter] frame diffs", unit="frame",
                                          dynamic_ncols=True):
        current = load_grey(frame_path, long_side=256).astype(np.float32)
        if previous is not None:
            frame_metrics.diff_prev = float(np.abs(current - previous).mean())
        previous = current


def list_frames(scene_dir: Path) -> list[Path]:
    """List the extracted frames of a scene in temporal order.

    Args:
        scene_dir: Scene root.

    Returns:
        Sorted list of frame paths from `<scene>/input`.

    Raises:
        FileNotFoundError: If the input directory is missing or empty.
    """
    input_dir = scene_dir / "input"
    frames = sorted(path for path in input_dir.glob("*") if path.suffix.lower() in IMAGE_SUFFIXES)
    if not frames:
        raise FileNotFoundError(f"no frames found in {input_dir}")
    return frames


def hard_reject(
    frame_metrics: FrameMetrics,
    sharpness_floor: float,
    min_brightness: float,
    max_brightness: float,
    max_clipped_high: float,
    max_clipped_low: float,
) -> str | None:
    """Decide whether a frame is unusable on its own merits.

    Args:
        frame_metrics: Metrics of the frame.
        sharpness_floor: Absolute sharpness below which a frame counts as blurry.
        min_brightness: Lower bound on mean grey level.
        max_brightness: Upper bound on mean grey level.
        max_clipped_high: Allowed fraction of blown-out pixels.
        max_clipped_low: Allowed fraction of crushed pixels.

    Returns:
        A short reason string, or None if the frame passes.
    """
    if frame_metrics.sharpness < sharpness_floor:
        return "blurry"
    if frame_metrics.brightness < min_brightness:
        return "too_dark"
    if frame_metrics.brightness > max_brightness:
        return "too_bright"
    if frame_metrics.clipped_high > max_clipped_high:
        return "clipped_highlights"
    if frame_metrics.clipped_low > max_clipped_low:
        return "clipped_shadows"
    return None


def trim_end_runs(rejected: list[str | None]) -> tuple[int, int]:
    """Find the contiguous runs of rejected frames at both ends of the video.

    Walking in and out of frame at the start / end of a hand-held capture shows
    up exactly as such a run, and those frames are worse than useless for SfM.

    Args:
        rejected: Per-frame rejection reason (None = kept), in temporal order.

    Returns:
        Number of frames to trim from the start and from the end.
    """
    num_frames = len(rejected)
    head = 0
    while head < num_frames and rejected[head] is not None:
        head += 1
    tail = 0
    while tail < num_frames - head and rejected[num_frames - 1 - tail] is not None:
        tail += 1
    return head, tail


def select_even_sharpest(
    metrics: list[FrameMetrics],
    candidate_indices: list[int],
    target_frames: int,
) -> set[int]:
    """Pick a temporally even subset, taking the sharpest frame per time bucket.

    This is what makes "extract at a higher fps and thin out afterwards" better
    than simply extracting at a low fps: the frame count 2DGS and COLMAP see is
    the same, but every kept frame is the sharpest one available in its slice of
    time instead of whatever landed on the sampling grid.

    Args:
        metrics: Metrics for all frames, indexed by temporal position.
        candidate_indices: Indices still eligible after hard rejection.
        target_frames: Desired number of kept frames.

    Returns:
        Set of selected frame indices.
    """
    if not candidate_indices or len(candidate_indices) <= target_frames:
        return set(candidate_indices)

    bucket_size = len(candidate_indices) / target_frames
    selected: set[int] = set()
    for bucket in range(target_frames):
        start = int(math.floor(bucket * bucket_size))
        end = max(start + 1, int(math.floor((bucket + 1) * bucket_size)))
        bucket_indices = candidate_indices[start:end]
        if not bucket_indices:
            continue
        selected.add(max(bucket_indices, key=lambda index: metrics[index].sharpness))
    return selected


def suppress_duplicates(
    metrics: list[FrameMetrics],
    selected: set[int],
    min_diff: float,
) -> set[int]:
    """Drop frames that are visually identical to the previously kept frame.

    Args:
        metrics: Metrics for all frames.
        selected: Currently selected indices.
        min_diff: Minimum mean absolute difference to the last kept frame.

    Returns:
        The selection with static-camera duplicates removed.
    """
    if min_diff <= 0.0:
        return selected

    kept: set[int] = set()
    last_kept_index: int | None = None
    for index in sorted(selected):
        if last_kept_index is None:
            kept.add(index)
            last_kept_index = index
            continue
        # diff_prev is per original frame; accumulate over the skipped span so a
        # slow pan is not mistaken for a static camera.
        span_diff = sum(metrics[i].diff_prev for i in range(last_kept_index + 1, index + 1))
        if span_diff >= min_diff:
            kept.add(index)
            last_kept_index = index
    return kept


def move_rejected_frames(
    scene_dir: Path,
    frame_paths: list[Path],
    selected: set[int],
    dry_run: bool,
) -> int:
    """Move non-selected frames out of `input/` into `input_rejected/`.

    Moving (rather than deleting) keeps the pass reversible via `--restore`.

    Args:
        scene_dir: Scene root.
        frame_paths: Frame paths in temporal order.
        selected: Indices to keep.
        dry_run: Report only, change nothing.

    Returns:
        Number of frames moved (or that would be moved).
    """
    rejected_dir = scene_dir / "input_rejected"
    moved = 0
    for index, frame_path in enumerate(frame_paths):
        if index in selected:
            continue
        moved += 1
        if dry_run:
            continue
        rejected_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(frame_path), str(rejected_dir / frame_path.name))
    return moved


def restore_frames(scene_dir: Path) -> int:
    """Move every rejected frame back into `input/`.

    Args:
        scene_dir: Scene root.

    Returns:
        Number of frames restored.
    """
    rejected_dir = scene_dir / "input_rejected"
    if not rejected_dir.is_dir():
        return 0
    input_dir = scene_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    restored = 0
    for frame_path in sorted(rejected_dir.glob("*")):
        shutil.move(str(frame_path), str(input_dir / frame_path.name))
        restored += 1
    rejected_dir.rmdir()
    return restored


def run_pre_filter(
    scene_dir: Path,
    target_frames: int,
    sharpness_ratio: float,
    sharpness_floor: float,
    min_brightness: float,
    max_brightness: float,
    max_clipped_high: float,
    max_clipped_low: float,
    min_diff: float,
    trim_ends: bool,
    workers: int,
    dry_run: bool,
) -> dict[str, object]:
    """Score, thin out and prune the extracted frames of one scene.

    Args:
        scene_dir: Scene root holding `input/`.
        target_frames: Number of frames to keep (0 = keep all that pass).
        sharpness_ratio: Blur threshold as a fraction of the scene's median
            sharpness; combined with `sharpness_floor` via max().
        sharpness_floor: Absolute blur threshold.
        min_brightness: Lower bound on mean grey level.
        max_brightness: Upper bound on mean grey level.
        max_clipped_high: Allowed fraction of blown-out pixels.
        max_clipped_low: Allowed fraction of crushed pixels.
        min_diff: Duplicate-suppression threshold on accumulated frame difference.
        trim_ends: Trim leading / trailing runs of rejected frames.
        workers: Process-pool size for the metric pass.
        dry_run: Report only, change nothing.

    Returns:
        Summary dict, also written to `<scene>/frame_quality.json`.
    """
    frame_paths = list_frames(scene_dir)
    tasks = [(index, path.name, str(path)) for index, path in enumerate(frame_paths)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        metrics = list(tqdm(pool.map(compute_frame_metrics, tasks, chunksize=8),
                            total=len(tasks), desc=f"[filter] score {scene_dir.name}",
                            unit="frame", dynamic_ncols=True))
    compute_neighbour_differences(frame_paths, metrics)

    median_sharpness = float(np.median([frame.sharpness for frame in metrics]))
    effective_floor = max(sharpness_floor, sharpness_ratio * median_sharpness)
    reasons: list[str | None] = [
        hard_reject(
            frame_metrics=frame,
            sharpness_floor=effective_floor,
            min_brightness=min_brightness,
            max_brightness=max_brightness,
            max_clipped_high=max_clipped_high,
            max_clipped_low=max_clipped_low,
        )
        for frame in metrics
    ]

    head, tail = trim_end_runs(reasons) if trim_ends else (0, 0)
    for index in range(head):
        reasons[index] = reasons[index] or "trimmed_head"
    for offset in range(tail):
        index = len(metrics) - 1 - offset
        reasons[index] = reasons[index] or "trimmed_tail"

    candidates = [index for index, reason in enumerate(reasons) if reason is None]
    selected = (
        select_even_sharpest(metrics, candidates, target_frames)
        if target_frames > 0
        else set(candidates)
    )
    selected = suppress_duplicates(metrics, selected, min_diff)
    for index in candidates:
        if index not in selected:
            reasons[index] = "thinned"

    moved = move_rejected_frames(scene_dir, frame_paths, selected, dry_run)

    reason_counts: dict[str, int] = {}
    for reason in reasons:
        if reason is not None:
            reason_counts[reason] = reason_counts.get(reason, 0) + 1

    summary: dict[str, object] = {
        "scene": str(scene_dir),
        "num_input_frames": len(frame_paths),
        "num_kept_frames": len(selected),
        "num_rejected_frames": moved,
        "median_sharpness": median_sharpness,
        "sharpness_threshold": effective_floor,
        "rejected_by_reason": reason_counts,
        "trimmed_head": head,
        "trimmed_tail": tail,
        "dry_run": dry_run,
        "frames": [
            {**asdict(frame), "reason": reason, "kept": reason is None}
            for frame, reason in zip(metrics, reasons)
        ],
    }
    if not dry_run:
        (scene_dir / "frame_quality.json").write_text(json.dumps(summary, indent=2))
    print(f"[filter] {scene_dir.name}: kept {len(selected)}/{len(frame_paths)} frames "
          f"(median sharpness {median_sharpness:.0f}, threshold {effective_floor:.0f}, "
          f"rejected {reason_counts})")
    return summary


def load_frame_sharpness(scene_dir: Path) -> dict[str, float]:
    """Load per-frame sharpness recorded by the pre pass, if available.

    Args:
        scene_dir: Scene root.

    Returns:
        Mapping frame name -> sharpness; empty when `frame_quality.json` is absent.
    """
    quality_path = scene_dir / "frame_quality.json"
    if not quality_path.exists():
        return {}
    try:
        payload = json.loads(quality_path.read_text())
    except (ValueError, OSError):
        return {}
    return {frame["name"]: float(frame["sharpness"]) for frame in payload.get("frames", [])}


def run_post_filter(
    scene_dir: Path,
    min_registration_ratio: float,
    min_observations: int,
    train_sharpness_ratio: float,
    dry_run: bool,
) -> dict[str, object]:
    """Check the SfM result and write the 2DGS training-view list.

    Args:
        scene_dir: Scene root holding `sparse/0`.
        min_registration_ratio: Below this the scene is flagged as unusable.
        min_observations: Minimum triangulated observations for a training view.
        train_sharpness_ratio: Drop views whose sharpness is below this fraction
            of the median sharpness of registered views (needs the pre pass).
        dry_run: Report only, write nothing.

    Returns:
        Summary dict, also written to `<scene>/scene_qc.json`.

    Raises:
        FileNotFoundError: If no sparse model exists.
    """
    import pycolmap  # imported lazily so `--mode pre` needs no pycolmap

    sparse_dir = scene_dir / "sparse" / "0"
    if not (sparse_dir / "images.bin").exists():
        raise FileNotFoundError(f"no sparse model at {sparse_dir}")

    reconstruction = pycolmap.Reconstruction(str(sparse_dir))
    num_available = sum(1 for path in (scene_dir / "images").glob("*")
                        if path.suffix.lower() in IMAGE_SUFFIXES)
    registered = [reconstruction.image(image_id) for image_id in reconstruction.reg_image_ids()]
    registration_ratio = len(registered) / num_available if num_available else 0.0

    sharpness_by_name = load_frame_sharpness(scene_dir)
    registered_sharpness = [sharpness_by_name[image.name] for image in registered
                            if image.name in sharpness_by_name]
    sharpness_threshold = (
        train_sharpness_ratio * float(np.median(registered_sharpness))
        if registered_sharpness and train_sharpness_ratio > 0.0
        else 0.0
    )

    train_views: list[str] = []
    dropped_by_reason: dict[str, int] = {}
    for image in sorted(registered, key=lambda img: img.name):
        if image.num_points3D < min_observations:
            dropped_by_reason["few_observations"] = dropped_by_reason.get("few_observations", 0) + 1
            continue
        sharpness = sharpness_by_name.get(image.name)
        if sharpness is not None and sharpness < sharpness_threshold:
            dropped_by_reason["blurry"] = dropped_by_reason.get("blurry", 0) + 1
            continue
        train_views.append(image.name)

    verdict = "ok" if registration_ratio >= min_registration_ratio else "low_registration"
    summary: dict[str, object] = {
        "scene": str(scene_dir),
        "verdict": verdict,
        "num_images_available": num_available,
        "num_images_registered": len(registered),
        "registration_ratio": registration_ratio,
        "num_train_views": len(train_views),
        "num_points3D": reconstruction.num_points3D(),
        "mean_track_length": reconstruction.compute_mean_track_length(),
        "mean_observations_per_image": reconstruction.compute_mean_observations_per_reg_image(),
        "mean_reprojection_error": reconstruction.compute_mean_reprojection_error(),
        "train_view_sharpness_threshold": sharpness_threshold,
        "dropped_by_reason": dropped_by_reason,
        "dry_run": dry_run,
    }

    if not dry_run:
        header = [
            "# training views for 2DGS, written by filter_frames.py --mode post",
            f"# {len(train_views)}/{num_available} frames: registered by the mapper, "
            f">={min_observations} observations, sharpness >= {sharpness_threshold:.0f}",
        ]
        (scene_dir / "train_views.txt").write_text("\n".join(header + train_views) + "\n")
        (scene_dir / "scene_qc.json").write_text(json.dumps(summary, indent=2))

    print(f"[qc] {scene_dir.name}: {verdict}, registered {len(registered)}/{num_available} "
          f"({registration_ratio:.0%}), {len(train_views)} train views, "
          f"reproj err {summary['mean_reprojection_error']:.2f}px")
    return summary


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(
        description="CPU frame quality control for the 2DGS pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--source_path", "-s", required=True, type=Path, help="scene root")
    parser.add_argument("--mode", default="pre", choices=("pre", "post"),
                        help="pre = before SfM (thin frames), post = after SfM (train_views.txt)")
    parser.add_argument("--restore", action="store_true",
                        help="move input_rejected/* back into input/ and exit")
    parser.add_argument("--dry_run", action="store_true", help="report without changing files")

    pre_group = parser.add_argument_group("pre mode")
    pre_group.add_argument("--target_frames", type=int, default=500,
                           help="frames to keep per video (0 = keep everything that passes)")
    pre_group.add_argument("--sharpness_ratio", type=float, default=0.35,
                           help="blur threshold as a fraction of the scene median sharpness")
    pre_group.add_argument("--sharpness_floor", type=float, default=20.0,
                           help="absolute blur threshold (variance of Laplacian)")
    pre_group.add_argument("--min_brightness", type=float, default=20.0)
    pre_group.add_argument("--max_brightness", type=float, default=235.0)
    pre_group.add_argument("--max_clipped_high", type=float, default=0.35)
    pre_group.add_argument("--max_clipped_low", type=float, default=0.50)
    pre_group.add_argument("--min_diff", type=float, default=1.0,
                           help="accumulated frame difference required between kept frames")
    pre_group.add_argument("--no_trim_ends", action="store_true",
                           help="keep leading / trailing runs of bad frames")
    pre_group.add_argument("--workers", type=int, default=8, help="metric pass process pool size")

    post_group = parser.add_argument_group("post mode")
    post_group.add_argument("--min_registration_ratio", type=float, default=0.6,
                            help="below this the scene is flagged low_registration")
    post_group.add_argument("--min_observations", type=int, default=30,
                            help="minimum triangulated observations for a training view")
    post_group.add_argument("--train_sharpness_ratio", type=float, default=0.5,
                            help="training-view blur threshold, relative to the median")
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    scene_dir = args.source_path.resolve()

    if args.restore:
        print(f"[filter] restored {restore_frames(scene_dir)} frames into {scene_dir / 'input'}")
        return

    if args.mode == "pre":
        run_pre_filter(
            scene_dir=scene_dir,
            target_frames=args.target_frames,
            sharpness_ratio=args.sharpness_ratio,
            sharpness_floor=args.sharpness_floor,
            min_brightness=args.min_brightness,
            max_brightness=args.max_brightness,
            max_clipped_high=args.max_clipped_high,
            max_clipped_low=args.max_clipped_low,
            min_diff=args.min_diff,
            trim_ends=not args.no_trim_ends,
            workers=args.workers,
            dry_run=args.dry_run,
        )
    else:
        run_post_filter(
            scene_dir=scene_dir,
            min_registration_ratio=args.min_registration_ratio,
            min_observations=args.min_observations,
            train_sharpness_ratio=args.train_sharpness_ratio,
            dry_run=args.dry_run,
        )


if __name__ == "__main__":
    main()
