"""Batch video -> 2DGS mesh reconstruction over the Demeter multi-date dataset.

Linux replacement for the vendored `batch.py` (which hard-codes Windows paths
and a `COLMAP.bat`). The project root is two levels above this script; the
2DGS checkout is only used as a library of entry points via `--gs_dir`.

Eight stages per video:

    1. extract  frames        <gs_dir>/extract_frames.py   (OpenCV, reads .MOV)
    2. filter   frame QC      filter_frames.py --mode pre  (CPU metrics)
    3. color    white balance color_normalize.py           (match frames to each other)
    4. sfm      camera poses  sfm_pycolmap.py              (glomap / global mapper)
    5. views    train views   filter_frames.py --mode post (registration QC)
    6. train    2DGS          <gs_dir>/train.py
    7. mesh     TSDF mesh     <gs_dir>/render.py
    8. upload   results -> S3 <s3_cli> s3 cp (opt-in: needs --s3_dest)

Processing order follows `data/correspondence.csv`, so the same plant is
reconstructed across all capture dates before moving on to the next plant
(`--order csv`, the default). `--order date` walks the date folders instead.

Layout produced (one scene directory per video, date folders mirrored):

    <out_root>/<date>/<video_stem>/input/                   kept frames
    <out_root>/<date>/<video_stem>/input_rejected/          frames the QC dropped
    <out_root>/<date>/<video_stem>/frame_quality.json       per-frame metrics
    <out_root>/<date>/<video_stem>/color_stats.json         per-frame colour gains
    <out_root>/<date>/<video_stem>/images/, sparse/0/       SfM result
    <out_root>/<date>/<video_stem>/sfm_stats.json           mapper stats
    <out_root>/<date>/<video_stem>/train_views.txt          views 2DGS trains on
    <out_root>/<date>/<video_stem>/scene_qc.json            registration verdict
    <out_root>/<date>/<video_stem>/train/ours_14500/fuse_decimated.ply
    <out_root>/<date>/<video_stem>/logs/<stage>.log
    <out_root>/<date>/<video_stem>/.uploaded                 upload marker (uri + what)
    <out_root>/manifest.json                                per-video status

Uploads mirror that layout under `<s3_dest>/recon/<date>/<video_stem>/`, so
several nodes can write into one destination; the manifest goes to
`<s3_dest>/manifest/`.

Multi-node: `--shard I/N` splits the job list deterministically (by plant, so a
plant's whole time series is reconstructed on one node). Run the identical
command on every node with I = 0 … N-1; each writes its own
`manifest_shard<I>of<N>.json`.

Scheduling: stages 1-5 are CPU bound (the pycolmap wheels have no CUDA SIFT) and
run in a CPU pool; stages 6-7 run in a GPU pool whose workers each pin one CUDA
device. Videos flow from the CPU pool into the GPU pool as they finish, so SfM
of later videos overlaps training of earlier ones.

Every stage is resumable: a video whose stage outputs exist is skipped unless
`--force` is given.

Examples
--------
    python scripts/reconstruction/batch_demeter.py --dry_run                       # plan only
    python scripts/reconstruction/batch_demeter.py --plants 1 --gpus 0             # one plant, all dates
    python scripts/reconstruction/batch_demeter.py --gpus 0,1 --jobs_per_gpu 2 --sfm_workers 10
    python scripts/reconstruction/batch_demeter.py --stages extract,filter,color,sfm,views --sfm_workers 16
    python scripts/reconstruction/batch_demeter.py --shard 0/4 --gpus 0,1,2,3,4,5,6,7 \
        --s3_dest s3://img-gen/experiments/tianhang/demeter_result   # node 1 of 4
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import cv2

SCRIPT_DIR: Path = Path(__file__).resolve().parent
PROJECT_ROOT: Path = SCRIPT_DIR.parent.parent
DEFAULT_DATA_ROOT: Path = PROJECT_ROOT / "data"
DEFAULT_OUT_ROOT: Path = PROJECT_ROOT / "recon"
DEFAULT_GS_DIR: Path = Path("/mnt/task_runtime/Demeter/third_party/2d-gaussian-splatting")

# train.py hard-codes `saving_iterations = [14500]` (train.py:253), so the
# checkpoint -- and therefore the mesh directory -- always carries this number
# and `--iterations` must exceed it.
SAVE_ITERATION: int = 14500

STAGES: tuple[str, ...] = ("extract", "filter", "color", "sfm", "views", "train", "mesh", "upload")
CPU_STAGES: tuple[str, ...] = ("extract", "filter", "color", "sfm", "views")
GPU_STAGES: tuple[str, ...] = ("train", "mesh")
UPLOAD_STAGES: tuple[str, ...] = ("upload",)

# what `--upload_what` selects, as `aws s3 cp --recursive` filter patterns
# (applied in order, later rules win; `*` matches across '/')
UPLOAD_FILTERS: dict[str, tuple[str, ...]] = {
    "mesh": (
        "--exclude", "*",
        "--include", "*fuse_decimated.ply",
        "--include", "*sparse/0/*",
        "--include", "scene_qc.json",
        "--include", "sfm_stats.json",
        "--include", "frame_quality.json",
        "--include", "color_stats.json",
        "--include", "train_views.txt",
        "--include", "cameras.json",
        "--include", "cfg_args",
        "--exclude", "*distorted*",
    ),
    "mesh+gaussians": (
        "--exclude", "*",
        "--include", "*fuse_decimated.ply",
        "--include", "*sparse/0/*",
        "--include", "scene_qc.json",
        "--include", "sfm_stats.json",
        "--include", "frame_quality.json",
        "--include", "color_stats.json",
        "--include", "train_views.txt",
        "--include", "cameras.json",
        "--include", "cfg_args",
        "--include", f"point_cloud/iteration_{SAVE_ITERATION}/point_cloud.ply",
        "--exclude", "*distorted*",
    ),
    "all": (),
}

# COLMAP / glog lines look like
# "I20260817 05:37:36.164089 140595628459584 pairing.cc:485] Processing image [3/141]";
# the timestamp and thread id eat half the terminal width, so drop them when echoing.
GLOG_PREFIX = re.compile(r"^[IWEF]\d{8} [\d:.]+ \d+ ")


@dataclass
class SceneJob:
    """One video and the scene directory it reconstructs into.

    Attributes:
        video_path: Path to the source video file.
        date: Name of the date folder the video came from, e.g. ``"03312026"``.
        scene_dir: Scene root all stage outputs are written under.
        plant_index: Row index in `correspondence.csv`, None if unlisted.
        status: Per-stage status ("done", "skipped", "failed: ...").
        timings: Per-stage wall-clock seconds.
    """

    video_path: Path
    date: str
    scene_dir: Path
    plant_index: int | None = None
    status: dict[str, str] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def name(self) -> str:
        """Return the scene identifier, e.g. ``"03312026/IMG_7811"``."""
        return f"{self.date}/{self.video_path.stem}"


def date_column_to_folder(column: str) -> str:
    """Convert a `correspondence.csv` column header into a date folder name.

    Args:
        column: Header such as ``"03/31/2026"``.

    Returns:
        Folder name such as ``"03312026"``.
    """
    return column.strip().replace("/", "")


def find_video(date_dir: Path, video_number: str, extensions: tuple[str, ...]) -> Path | None:
    """Locate the video file a `correspondence.csv` cell refers to.

    Cells hold the numeric part of the file name (``7811`` -> ``IMG_7811.MOV``);
    the number is also matched as a suffix so other naming schemes still work.

    Args:
        date_dir: Date folder to search.
        video_number: Cell value, e.g. ``"7811"``.
        extensions: Accepted video suffixes (lower-case, with dot).

    Returns:
        The matching path, or None if the folder holds no such video.
    """
    if not date_dir.is_dir():
        return None
    for path in sorted(date_dir.iterdir()):
        if path.suffix.lower() not in extensions:
            continue
        if path.stem == f"IMG_{video_number}" or path.stem.endswith(video_number):
            return path
    return None


def read_correspondence(
    correspondence_path: Path,
    data_root: Path,
    out_root: Path,
    extensions: tuple[str, ...],
) -> tuple[list[SceneJob], list[tuple[int, str, str]]]:
    """Build the job list in `correspondence.csv` order (plant by plant).

    Args:
        correspondence_path: Path to `correspondence.csv`.
        data_root: Dataset root holding the date folders.
        out_root: Reconstruction root; date folders are mirrored inside it.
        extensions: Accepted video suffixes (lower-case, with dot).

    Returns:
        Tuple of (jobs in CSV order, list of (plant index, date folder, cell)
        entries whose video file could not be found).

    Raises:
        FileNotFoundError: If the CSV does not exist.
        ValueError: If the CSV has no `Index` column.
    """
    if not correspondence_path.exists():
        raise FileNotFoundError(f"correspondence file not found: {correspondence_path}")

    jobs: list[SceneJob] = []
    missing: list[tuple[int, str, str]] = []
    with correspondence_path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or reader.fieldnames[0].strip().lower() != "index":
            raise ValueError(f"{correspondence_path} must start with an 'Index' column")
        date_columns = [column for column in reader.fieldnames[1:] if column.strip()]
        for row in reader:
            plant_index = int(row[reader.fieldnames[0]])
            for column in date_columns:
                cell = (row.get(column) or "").strip()
                if not cell:
                    continue  # this plant was not captured on that date
                date_folder = date_column_to_folder(column)
                video_path = find_video(data_root / date_folder, cell, extensions)
                if video_path is None:
                    missing.append((plant_index, date_folder, cell))
                    continue
                jobs.append(
                    SceneJob(
                        video_path=video_path,
                        date=date_folder,
                        scene_dir=out_root / date_folder / video_path.stem,
                        plant_index=plant_index,
                    )
                )
    return jobs, missing


def list_all_videos(
    data_root: Path,
    out_root: Path,
    extensions: tuple[str, ...],
) -> list[SceneJob]:
    """List every video under the dataset root, date folder by date folder.

    Args:
        data_root: Dataset root holding the date folders.
        out_root: Reconstruction root; date folders are mirrored inside it.
        extensions: Accepted video suffixes (lower-case, with dot).

    Returns:
        Jobs sorted by (date folder, video name).
    """
    jobs: list[SceneJob] = []
    for date_dir in sorted(path for path in data_root.iterdir()
                           if path.is_dir() and not path.name.startswith(".")):
        for video_path in sorted(date_dir.iterdir()):
            if video_path.suffix.lower() not in extensions:
                continue
            jobs.append(
                SceneJob(
                    video_path=video_path,
                    date=date_dir.name,
                    scene_dir=out_root / date_dir.name / video_path.stem,
                )
            )
    return jobs


def build_job_list(args: argparse.Namespace) -> list[SceneJob]:
    """Assemble and filter the jobs to process, in the requested order.

    Videos absent from `correspondence.csv` are appended after the listed ones
    (unless `--csv_only`), so nothing is silently dropped.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Jobs to process, in processing order.

    Raises:
        FileNotFoundError: If the data root does not exist or nothing matched.
    """
    if not args.data_root.is_dir():
        raise FileNotFoundError(f"data root does not exist: {args.data_root}")

    if args.order == "csv":
        jobs, missing = read_correspondence(
            correspondence_path=args.correspondence,
            data_root=args.data_root,
            out_root=args.out_root,
            extensions=args.extensions,
        )
        if missing:
            print(f"[batch] WARNING: {len(missing)} correspondence.csv entries have no video file: "
                  + ", ".join(f"plant {index} @ {date} (#{cell})" for index, date, cell in missing))
        listed = {job.video_path for job in jobs}
        unlisted = [job for job in list_all_videos(args.data_root, args.out_root, args.extensions)
                    if job.video_path not in listed]
        if unlisted and not args.csv_only:
            print(f"[batch] {len(unlisted)} video(s) are not in correspondence.csv, "
                  f"appended after the listed ones (use --csv_only to skip them)")
            jobs += unlisted
        elif unlisted:
            print(f"[batch] skipping {len(unlisted)} video(s) not listed in correspondence.csv")
    else:
        jobs = list_all_videos(args.data_root, args.out_root, args.extensions)

    if args.dates:
        jobs = [job for job in jobs if job.date in args.dates]
    if args.videos:
        jobs = [job for job in jobs if job.video_path.stem in args.videos]
    if args.plants:
        jobs = [job for job in jobs if job.plant_index in args.plants]
    if args.limit is not None:
        jobs = jobs[: args.limit]

    if not jobs:
        raise FileNotFoundError("no videos matched the given filters")
    return jobs


def shard_key(job: SceneJob, unit: str) -> object:
    """Return the value a job is sharded on.

    Args:
        job: The scene job.
        unit: ``"scene"`` (every video its own unit) or ``"plant"`` (all dates of
            one plant stay together, so a time series is reconstructed on one node).

    Returns:
        The grouping key.
    """
    if unit == "plant":
        # videos missing from correspondence.csv have no plant, group them by name
        return job.plant_index if job.plant_index is not None else job.video_path.stem
    return job.name


def apply_shard(jobs: list[SceneJob], shard_index: int, num_shards: int, unit: str) -> list[SceneJob]:
    """Keep only the jobs this node is responsible for.

    Assignment is deterministic from the job order alone -- distinct keys are
    numbered in order of first appearance and handed out round-robin -- so every
    node computes the same split without talking to the others.

    Args:
        jobs: Jobs in processing order (all nodes must pass the same list).
        shard_index: This node's index, 0-based.
        num_shards: Total number of nodes.
        unit: Sharding unit, see `shard_key`.

    Returns:
        The subset of `jobs` belonging to `shard_index`, order preserved.
    """
    ordinals: dict[object, int] = {}
    mine: list[SceneJob] = []
    for job in jobs:
        key = shard_key(job, unit)
        if key not in ordinals:
            ordinals[key] = len(ordinals)
        if ordinals[key] % num_shards == shard_index:
            mine.append(job)
    return mine


def count_images(directory: Path) -> int:
    """Count image files in a directory.

    Args:
        directory: Directory to scan (may not exist).

    Returns:
        Number of png / jpg files, 0 if the directory is absent.
    """
    if not directory.is_dir():
        return 0
    return sum(1 for path in directory.iterdir()
               if path.suffix.lower() in {".png", ".jpg", ".jpeg"})


def count_extracted_frames(scene_dir: Path) -> int:
    """Count every frame the extraction produced, rejected ones included.

    `filter_frames.py --mode pre` moves the frames it drops out of `input/` and
    into `input_rejected/`, so once the filter stage has run `input/` alone
    under-counts the extraction -- it holds at most `--target_frames`. Summing
    both directories keeps the completeness check below comparable with the
    video's frame count no matter which later stages already ran.

    Args:
        scene_dir: The scene directory.

    Returns:
        Number of frames extracted from the video.
    """
    return count_images(scene_dir / "input") + count_images(scene_dir / "input_rejected")


def mesh_path(scene_dir: Path) -> Path:
    """Return the final decimated-mesh path for a scene.

    Args:
        scene_dir: Scene root (also the 2DGS model path).

    Returns:
        Path to `train/ours_<SAVE_ITERATION>/fuse_decimated.ply`.
    """
    return scene_dir / "train" / f"ours_{SAVE_ITERATION}" / "fuse_decimated.ply"


def checkpoint_path(scene_dir: Path) -> Path:
    """Return the 2DGS gaussian checkpoint path for a scene.

    Args:
        scene_dir: Scene root (also the 2DGS model path).

    Returns:
        Path to `point_cloud/iteration_<SAVE_ITERATION>/point_cloud.ply`.
    """
    return scene_dir / "point_cloud" / f"iteration_{SAVE_ITERATION}" / "point_cloud.ply"


def upload_marker_path(scene_dir: Path) -> Path:
    """Return the marker file that records a completed upload.

    Args:
        scene_dir: Scene root.

    Returns:
        Path to `.uploaded` inside the scene directory.
    """
    return scene_dir / ".uploaded"


def expected_frame_count(video_path: Path, fps: float) -> int | None:
    """Predict how many frames `extract_frames.py` should write for a video.

    Read from the container metadata only (no decoding), so this is cheap enough
    to call for every scene on every run.

    Args:
        video_path: Source video.
        fps: Sampling rate the extraction uses.

    Returns:
        Expected frame count, or None if the metadata is unusable.
    """
    capture = cv2.VideoCapture(str(video_path))
    try:
        num_frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        source_fps = capture.get(cv2.CAP_PROP_FPS)
    finally:
        capture.release()
    if num_frames <= 0 or source_fps <= 0:
        return None
    return max(1, int(num_frames / source_fps * fps))


def extract_is_complete(job: SceneJob, args: argparse.Namespace) -> bool:
    """Check whether `input/` holds a *complete* extraction of the video.

    A plain "is `input/` non-empty" test is not enough: an extraction killed
    half-way (Ctrl-C, OOM, a full disk) leaves a truncated `input/`, and since
    the missing frames are the tail of the clip the camera never finishes its
    orbit -- SfM and training then succeed on a partial scene and the hole only
    shows up in the mesh.

    Counts `input_rejected/` too, otherwise a scene whose filter stage already
    ran looks truncated (the QC moved the frames it dropped out of `input/`).

    Args:
        job: The scene job to inspect.
        args: Parsed CLI arguments (`fps`, `min_extract_ratio`).

    Returns:
        True if the extraction can be skipped.
    """
    found = count_extracted_frames(job.scene_dir)
    if found == 0:
        return False
    expected = expected_frame_count(job.video_path, args.fps)
    if expected is None:
        return True  # unreadable metadata: trust what is on disk rather than loop
    if args.max_frames is not None:
        expected = min(expected, args.max_frames)  # extract_frames.py stops at the cap
    return found >= args.min_extract_ratio * expected


def stage_is_done(stage: str, job: SceneJob, args: argparse.Namespace) -> bool:
    """Check whether a stage's outputs already exist.

    Args:
        stage: One of `STAGES`.
        job: The scene job to inspect.
        args: Parsed CLI arguments.

    Returns:
        True if the stage can be skipped.

    Raises:
        ValueError: If `stage` is unknown.
    """
    if stage == "extract":
        return extract_is_complete(job, args)
    if stage == "filter":
        return (job.scene_dir / "frame_quality.json").exists()
    if stage == "color":
        return (job.scene_dir / "color_stats.json").exists()
    if stage == "sfm":
        return (job.scene_dir / "sparse" / "0" / "points3D.bin").exists()
    if stage == "views":
        return (job.scene_dir / "train_views.txt").exists()
    if stage == "train":
        return checkpoint_path(job.scene_dir).exists()
    if stage == "mesh":
        return mesh_path(job.scene_dir).exists()
    if stage == "upload":
        return upload_marker_path(job.scene_dir).exists()
    raise ValueError(f"unknown stage: {stage!r}")


def format_duration(seconds: float) -> str:
    """Format a duration compactly.

    Args:
        seconds: Duration in seconds.

    Returns:
        ``"42s"``, ``"3.5m"`` or ``"1.2h"``.
    """
    if seconds < 60.0:
        return f"{seconds:.0f}s"
    if seconds < 3600.0:
        return f"{seconds / 60.0:.1f}m"
    return f"{seconds / 3600.0:.1f}h"


class ProgressReporter:
    """Live progress display for a batch run.

    Worker threads report stage transitions here; the reporter owns the terminal
    (a tqdm bar per phase plus event lines) and keeps a list of what is currently
    running so a heartbeat can show it. Everything is guarded by one lock, so it
    is safe to call from any worker thread.

    Attributes:
        mode: ``"bar"`` (tqdm), ``"plain"`` (one line per event) or ``"none"``
            (failures only).
        totals: Number of scenes each phase will process, keyed by phase name.
    """

    def __init__(self, mode: str, totals: dict[str, int]) -> None:
        """Create the reporter and, in bar mode, the progress bars.

        Args:
            mode: Display mode, see the class docstring.
            totals: Scene count per phase, e.g. ``{"cpu": 199, "gpu": 199}``.
        """
        self.mode: str = mode
        self.totals: dict[str, int] = totals
        self._lock: threading.Lock = threading.Lock()
        self._started_at: float = time.perf_counter()
        self._active: dict[tuple[str, str], float] = {}
        self._counts: dict[str, int] = {"done": 0, "skipped": 0, "failed": 0}
        self._bars: dict[str, object] = {}
        if mode == "bar":
            try:
                from tqdm.auto import tqdm  # local import: only needed in bar mode
            except ImportError:
                self.mode = "plain"
            else:
                for position, (phase, total) in enumerate(totals.items()):
                    self._bars[phase] = tqdm(total=total, desc=f"{phase:<3}", unit="scene",
                                             position=position, dynamic_ncols=True, leave=True)

    def write(self, message: str, force: bool = False) -> None:
        """Print a line without breaking the progress bars.

        Args:
            message: Text to print.
            force: Print even in ``"none"`` mode (used for failures).
        """
        if self.mode == "none" and not force:
            return
        bar = next(iter(self._bars.values()), None)
        if bar is not None:
            bar.write(message)  # type: ignore[attr-defined]
        else:
            print(message, flush=True)

    def stage_started(self, job: SceneJob, stage: str) -> None:
        """Record that a stage began.

        Args:
            job: The scene job.
            stage: Stage name.
        """
        with self._lock:
            self._active[(job.name, stage)] = time.perf_counter()
        if self.mode == "plain":
            self.write(f"[{format_duration(time.perf_counter() - self._started_at)}] "
                       f"{job.name} :: {stage} started")

    def stage_finished(self, job: SceneJob, stage: str, status: str, seconds: float) -> None:
        """Record that a stage ended and print one line about it.

        Args:
            job: The scene job.
            stage: Stage name.
            status: Status string stored on the job.
            seconds: Wall-clock time the stage took.
        """
        with self._lock:
            self._active.pop((job.name, stage), None)
            key = ("failed" if status.startswith("failed")
                   else "skipped" if status.startswith("skipped") else "done")
            self._counts[key] += 1
        if key == "skipped":
            return  # nothing happened, saying so for 199 scenes is just noise
        elapsed = format_duration(time.perf_counter() - self._started_at)
        self.write(f"[{elapsed}] {job.name} :: {stage} {key} in {format_duration(seconds)}",
                   force=(key == "failed"))

    def phase_finished(self, phase: str) -> None:
        """Advance the bar of a phase by one scene.

        Args:
            phase: Phase name used in `totals`.
        """
        bar = self._bars.get(phase)
        if bar is not None:
            bar.update(1)  # type: ignore[attr-defined]

    def status_line(self) -> str:
        """Build the heartbeat line: totals plus what is running right now.

        Returns:
            A single line, e.g. ``"[12.0m] done=34 failed=0 | running: ..."``.
        """
        now = time.perf_counter()
        with self._lock:
            running = sorted(self._active.items(), key=lambda item: item[1])
            counts = dict(self._counts)
        parts = [f"{scene} {stage} {format_duration(now - start)}"
                 for (scene, stage), start in running[:6]]
        if len(running) > 6:
            parts.append(f"(+{len(running) - 6} more)")
        return (f"[{format_duration(now - self._started_at)}] "
                f"done={counts['done']} skipped={counts['skipped']} failed={counts['failed']} "
                f"| running: {', '.join(parts) if parts else 'nothing'}")

    def heartbeat(self) -> None:
        """Print the heartbeat line and refresh the bar postfixes."""
        with self._lock:
            running = len(self._active)
            failed = self._counts["failed"]
        for bar in self._bars.values():
            bar.set_postfix(running=running, failed=failed, refresh=True)  # type: ignore[attr-defined]
        self.write(self.status_line(), force=True)

    def close(self) -> None:
        """Close the progress bars."""
        for bar in self._bars.values():
            bar.close()  # type: ignore[attr-defined]
        self._bars.clear()


def stream_child_output(
    command: list[str],
    cwd: Path,
    env: dict[str, str] | None,
    timeout: float | None,
    log_file: object,
    prefix: str,
    reporter: ProgressReporter,
    min_interval: float,
) -> int:
    """Run a child process, writing its output to a log and echoing it live.

    The child's own progress bars redraw with carriage returns, so output is
    split on both `\\r` and `\\n` and the terminal only gets the newest line at
    most every `min_interval` seconds -- enough for a heartbeat like
    ``iter 3000/15000`` without flooding the batch's own display.

    Args:
        command: Argv to execute.
        cwd: Working directory for the child.
        env: Environment for the child (None = inherit).
        timeout: Seconds before the child is killed (None = no limit).
        log_file: Open text file receiving the full output.
        prefix: Label prepended to echoed lines.
        reporter: Display to echo through.
        min_interval: Minimum seconds between echoed lines.

    Returns:
        The child's exit code.

    Raises:
        subprocess.TimeoutExpired: If the child had to be killed.
    """
    process = subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, bufsize=0)
    watchdog = threading.Timer(timeout, process.kill) if timeout else None
    if watchdog is not None:
        watchdog.start()

    pending = b""
    last_echo = 0.0
    assert process.stdout is not None
    try:
        while True:
            chunk = process.stdout.read(4096)
            if not chunk:
                break
            log_file.write(chunk.decode("utf-8", "replace"))  # type: ignore[attr-defined]
            log_file.flush()  # type: ignore[attr-defined]
            pending += chunk
            fragments = re.split(rb"[\r\n]", pending)
            pending = fragments.pop()
            lines = [fragment.decode("utf-8", "replace").strip()
                     for fragment in fragments if fragment.strip()]
            now = time.monotonic()
            if lines and now - last_echo >= min_interval:
                reporter.write(f"{prefix} {GLOG_PREFIX.sub('', lines[-1])}")
                last_echo = now
        returncode = process.wait()
    finally:
        if watchdog is not None:
            timed_out = not watchdog.is_alive()
            watchdog.cancel()
            if timed_out:
                raise subprocess.TimeoutExpired(command, timeout)
    return returncode


def run_stage_command(
    job: SceneJob,
    stage: str,
    command: list[str],
    cwd: Path,
    env: dict[str, str] | None,
    timeout: float | None,
    dry_run: bool,
    reporter: ProgressReporter | None = None,
    tee: bool = False,
) -> None:
    """Run one stage as a subprocess, sending its output to a per-stage log.

    Subprocesses (rather than in-process calls) keep a segfaulting mapper or an
    OOM-killed trainer from taking the whole batch down.

    Args:
        job: The scene job the stage belongs to.
        stage: Stage name, used for the log file name.
        command: Argv to execute.
        cwd: Working directory for the child process.
        env: Environment for the child process (None = inherit).
        timeout: Seconds before the stage is killed (None = no limit).
        dry_run: Print the command instead of running it.
        reporter: Display used when `tee` is set.
        tee: Echo the child's output to the terminal as well as the log.

    Raises:
        RuntimeError: If the subprocess exits non-zero or times out.
    """
    if dry_run:
        print(f"[dry-run] {job.name} :: {stage} :: {' '.join(command)}")
        return

    log_dir = job.scene_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{stage}.log"

    with log_path.open("w") as log_file:
        log_file.write(f"$ {' '.join(command)}\n\n")
        log_file.flush()
        try:
            if tee and reporter is not None:
                returncode = stream_child_output(
                    command=command,
                    cwd=cwd,
                    env=env,
                    timeout=timeout,
                    log_file=log_file,
                    prefix=f"  {job.name} {stage} |",
                    reporter=reporter,
                    min_interval=2.0,
                )
                if returncode != 0:
                    raise subprocess.CalledProcessError(returncode, command)
            else:
                subprocess.run(
                    command,
                    cwd=cwd,
                    env=env,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    check=True,
                    timeout=timeout,
                )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"{stage} timed out after {timeout}s, see {log_path}") from exc
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"{stage} failed with code {exc.returncode}, see {log_path}") from exc


def build_extract_command(job: SceneJob, args: argparse.Namespace) -> list[str]:
    """Build the frame-extraction command (runs in the 2DGS checkout).

    Args:
        job: The scene job.
        args: Parsed CLI arguments.

    Returns:
        Argv for `extract_frames.py`.
    """
    command = [
        sys.executable,
        str(args.gs_dir / "extract_frames.py"),
        "--video_path", str(job.video_path),
        "--output_dir", str(job.scene_dir / "input"),
        "--target_fps", str(args.fps),
        "--scale_ratio", str(args.scale_ratio),
        "--img_ext", args.img_ext,
    ]
    if args.max_frames is not None:
        command += ["--max_frames", str(args.max_frames)]
    return command


def build_filter_command(job: SceneJob, args: argparse.Namespace) -> list[str]:
    """Build the pre-SfM frame quality-control command.

    Args:
        job: The scene job.
        args: Parsed CLI arguments.

    Returns:
        Argv for `filter_frames.py --mode pre`.
    """
    return [
        sys.executable,
        str(SCRIPT_DIR / "filter_frames.py"),
        "-s", str(job.scene_dir),
        "--mode", "pre",
        "--target_frames", str(args.target_frames),
        "--sharpness_ratio", str(args.sharpness_ratio),
        "--min_diff", str(args.min_diff),
        "--workers", str(args.filter_workers),
    ]


def build_color_command(job: SceneJob, args: argparse.Namespace) -> list[str]:
    """Build the white-balance normalisation command.

    Args:
        job: The scene job.
        args: Parsed CLI arguments.

    Returns:
        Argv for `color_normalize.py`.
    """
    command = [
        sys.executable,
        str(SCRIPT_DIR / "color_normalize.py"),
        "-s", str(job.scene_dir),
        "--strength", str(args.color_strength),
        "--exposure", args.color_exposure,
        "--smooth_window", str(args.color_smooth_window),
        "--workers", str(args.color_workers),
        "--no_verify",  # the second measuring pass doubles the cost of the stage
    ]
    if args.color_reference is not None:
        command += ["--reference_json", str(args.color_reference)]
    return command


def build_sfm_command(job: SceneJob, args: argparse.Namespace) -> list[str]:
    """Build the pycolmap SfM command.

    Args:
        job: The scene job.
        args: Parsed CLI arguments.

    Returns:
        Argv for `sfm_pycolmap.py`.
    """
    command = [
        sys.executable,
        str(SCRIPT_DIR / "sfm_pycolmap.py"),
        "-s", str(job.scene_dir),
        "--mapper", args.mapper,
        "--matcher", args.matcher,
        "--overlap", str(args.overlap),
        "--num_threads", str(args.sfm_threads),
        "--max_image_size", str(args.sfm_max_image_size),
    ]
    if args.vocab_tree_path is not None:
        command += ["--vocab_tree_path", str(args.vocab_tree_path)]
    if args.force:
        command.append("--overwrite")
    return command


def build_views_command(job: SceneJob, args: argparse.Namespace) -> list[str]:
    """Build the post-SfM QC command that writes `train_views.txt`.

    Args:
        job: The scene job.
        args: Parsed CLI arguments.

    Returns:
        Argv for `filter_frames.py --mode post`.
    """
    return [
        sys.executable,
        str(SCRIPT_DIR / "filter_frames.py"),
        "-s", str(job.scene_dir),
        "--mode", "post",
        "--min_registration_ratio", str(args.min_registration_ratio),
        "--min_observations", str(args.min_observations),
        "--train_sharpness_ratio", str(args.train_sharpness_ratio),
    ]


def build_train_command(job: SceneJob, args: argparse.Namespace) -> list[str]:
    """Build the 2DGS training command.

    `train.py` derives its own model path from the source path, so no `-m` is
    passed; outputs land inside the scene directory.

    Args:
        job: The scene job.
        args: Parsed CLI arguments.

    Returns:
        Argv for `train.py`.
    """
    return [
        sys.executable,
        str(args.gs_dir / "train.py"),
        "-s", str(job.scene_dir),
        "--iterations", str(args.iterations),
        "--quiet",
    ]


def build_mesh_command(job: SceneJob, args: argparse.Namespace) -> list[str]:
    """Build the TSDF mesh-extraction command.

    Args:
        job: The scene job.
        args: Parsed CLI arguments.

    Returns:
        Argv for `render.py`.
    """
    return [
        sys.executable,
        str(args.gs_dir / "render.py"),
        "-s", str(job.scene_dir),
        "-m", str(job.scene_dir),
        "--iteration", str(SAVE_ITERATION),
        "--skip_train",
        "--skip_test",
        "--mesh_res", str(args.mesh_res),
        "--depth_trunc", str(args.depth_trunc),
        "--num_cluster", str(args.num_cluster),
        "--quiet",
    ]


def scene_s3_uri(job: SceneJob, args: argparse.Namespace) -> str:
    """Return the S3 prefix a scene is uploaded to.

    The date/video layout of `--out_root` is mirrored under `<s3_dest>/recon/`,
    so several nodes can upload into the same destination without colliding.

    Args:
        job: The scene job.
        args: Parsed CLI arguments.

    Returns:
        URI such as ``s3://bucket/prefix/recon/03312026/IMG_7811``.
    """
    return f"{args.s3_dest.rstrip('/')}/recon/{job.date}/{job.video_path.stem}"


def build_upload_command(job: SceneJob, args: argparse.Namespace) -> list[str]:
    """Build the per-scene S3 upload command.

    Args:
        job: The scene job.
        args: Parsed CLI arguments.

    Returns:
        Argv for `<s3_cli> s3 cp --recursive`, filtered by `--upload_what`.
    """
    return [
        *args.s3_cli.split(),
        "s3", "cp",
        str(job.scene_dir),
        scene_s3_uri(job, args),
        "--recursive",
        "--only-show-errors",
        *UPLOAD_FILTERS[args.upload_what],
    ]


COMMAND_BUILDERS: dict[str, object] = {
    "extract": build_extract_command,
    "filter": build_filter_command,
    "color": build_color_command,
    "sfm": build_sfm_command,
    "views": build_views_command,
    "train": build_train_command,
    "mesh": build_mesh_command,
    "upload": build_upload_command,
}


def stage_working_dir(stage: str, args: argparse.Namespace) -> Path:
    """Return the working directory a stage's subprocess needs.

    The vendored 2DGS scripts import from their own package directories, so they
    must run inside the checkout; our own scripts are path independent.

    Args:
        stage: Stage name.
        args: Parsed CLI arguments.

    Returns:
        Working directory for the subprocess.
    """
    return args.gs_dir if stage in ("extract", "train", "mesh") else PROJECT_ROOT


def read_json(path: Path) -> dict[str, object] | None:
    """Read a JSON file, tolerating absence and corruption.

    Args:
        path: File to read.

    Returns:
        Parsed object, or None if unreadable.
    """
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (ValueError, OSError):
        return None


def read_registration_ratio(job: SceneJob) -> float | None:
    """Read the fraction of frames the mapper managed to register.

    Prefers `scene_qc.json` (written by the views stage) and falls back to
    `sfm_stats.json`.

    Args:
        job: The scene job.

    Returns:
        Registration ratio, or None if unknown.
    """
    qc = read_json(job.scene_dir / "scene_qc.json")
    if qc is not None and "registration_ratio" in qc:
        return float(qc["registration_ratio"])  # type: ignore[arg-type]
    stats = read_json(job.scene_dir / "sfm_stats.json")
    if stats is None:
        return None
    num_input = int(stats.get("num_input_images", 0))  # type: ignore[arg-type]
    if not num_input:
        return None
    return int(stats["num_registered_images"]) / num_input  # type: ignore[arg-type]


def run_stage_sequence(
    job: SceneJob,
    stages: tuple[str, ...],
    args: argparse.Namespace,
    env: dict[str, str] | None,
    reporter: ProgressReporter,
) -> bool:
    """Run a consecutive group of stages for one video.

    Args:
        job: The scene job to process.
        stages: Stages to attempt, in order.
        args: Parsed CLI arguments.
        env: Environment for the subprocesses (None = inherit).
        reporter: Display to report stage transitions to.

    Returns:
        True if every requested stage ended in a non-failure state.
    """
    for stage in stages:
        if stage not in args.stages:
            job.status[stage] = "not requested"
            continue
        if not args.force and stage_is_done(stage, job, args):
            job.status[stage] = "skipped"
            reporter.stage_finished(job, stage, "skipped", 0.0)
            continue
        reporter.stage_started(job, stage)
        start = time.perf_counter()
        try:
            run_stage_command(
                job=job,
                stage=stage,
                command=COMMAND_BUILDERS[stage](job, args),  # type: ignore[operator]
                cwd=stage_working_dir(stage, args),
                env=env,
                timeout=args.stage_timeout,
                dry_run=args.dry_run,
                reporter=reporter,
                tee=args.tee,
            )
            job.status[stage] = "done"
            if stage == "upload" and not args.dry_run:
                # the s3 CLI leaves nothing behind locally, so record the upload
                # ourselves; this is what makes the stage resumable
                upload_marker_path(job.scene_dir).write_text(
                    json.dumps({"uri": scene_s3_uri(job, args), "what": args.upload_what}) + "\n")
        except RuntimeError as exc:
            job.status[stage] = f"failed: {exc}"
            reporter.stage_finished(job, stage, job.status[stage], time.perf_counter() - start)
            job.timings[stage] = time.perf_counter() - start
            return False
        job.timings[stage] = time.perf_counter() - start
        reporter.stage_finished(job, stage, job.status[stage], job.timings[stage])
    return True


def reset_scene(job: SceneJob) -> list[str]:
    """Delete every derived artifact of a scene, keeping `logs/` and nothing else.

    Used when an extraction turns out to be truncated: everything downstream was
    computed from the wrong frame set, so poses, gaussians and mesh all have to
    go -- leaving them would let `stage_is_done` skip straight past the rebuild.

    Args:
        job: The scene job to reset.

    Returns:
        Names of the entries that were removed.
    """
    removed: list[str] = []
    for name in ("input", "input_rejected", "images", "distorted", "sparse", "stereo",
                 "point_cloud", "train", "frame_quality.json", "scene_qc.json",
                 "sfm_stats.json", "color_stats.json", "train_views.txt", "cameras.json",
                 "cfg_args", "input.ply", ".uploaded"):
        target = job.scene_dir / name
        if not target.exists():
            continue
        if target.is_dir():
            shutil.rmtree(target, ignore_errors=True)
        else:
            target.unlink(missing_ok=True)
        removed.append(name)
    return removed


def handle_incomplete_extract(job: SceneJob, args: argparse.Namespace,
                              reporter: ProgressReporter) -> bool:
    """Deal with a scene whose `input/` holds a partial extraction.

    An interrupted extraction is worse than a missing one: the tail of the clip
    is absent, so the camera orbit is incomplete, yet every later stage happily
    succeeds on what is there. `--reextract_incomplete` rebuilds the scene from
    scratch; by default the scene is failed instead, because the rebuild throws
    away whatever training already ran on it.

    Args:
        job: The scene job to inspect.
        args: Parsed CLI arguments.
        reporter: Display to report through.

    Returns:
        True if processing may continue, False if the scene was failed.
    """
    found = count_extracted_frames(job.scene_dir)
    if found == 0 or extract_is_complete(job, args):
        return True
    expected = expected_frame_count(job.video_path, args.fps)
    if expected is not None and args.max_frames is not None:
        expected = min(expected, args.max_frames)
    detail = f"{found} frames on disk, expected ~{expected} at {args.fps} fps"
    if args.reextract_incomplete:
        removed = reset_scene(job)
        reporter.write(f"[batch] {job.name} :: incomplete extraction ({detail}), "
                       f"rebuilding from scratch (removed {', '.join(removed)})", force=True)
        return True
    job.status["extract"] = (f"failed: incomplete extraction ({detail}); rerun with "
                             f"--reextract_incomplete or --videos {job.video_path.stem} --force")
    reporter.stage_finished(job, "extract", job.status["extract"], 0.0)
    return False


def run_cpu_stages(job: SceneJob, args: argparse.Namespace, reporter: ProgressReporter) -> SceneJob:
    """Run extraction, frame QC, SfM and the training-view selection.

    Args:
        job: The scene job to process.
        args: Parsed CLI arguments.
        reporter: Display to report stage transitions to.

    Returns:
        The same job, with `status` / `timings` filled in for these stages.
    """
    job.scene_dir.mkdir(parents=True, exist_ok=True)
    if "extract" in args.stages and not args.force and not handle_incomplete_extract(
            job, args, reporter):
        reporter.phase_finished("cpu")
        return job
    run_stage_sequence(job, CPU_STAGES, args, env=None, reporter=reporter)
    reporter.phase_finished("cpu")
    return job


def run_gpu_stages(
    job: SceneJob,
    args: argparse.Namespace,
    gpu_queue: "queue.Queue[str]",
    reporter: ProgressReporter,
) -> SceneJob:
    """Run 2DGS training, mesh extraction and the S3 upload for one scene.

    Scenes whose registration ratio is below `--min_registration_ratio` are not
    trained -- that would burn ~20 GPU minutes on unusable poses -- but they are
    still uploaded, so their QC files end up archived with everything else.

    The GPU slot is borrowed only for the stages that need it; the upload runs
    outside it so a slow transfer does not idle a card.

    Args:
        job: The scene job to process.
        args: Parsed CLI arguments.
        gpu_queue: Pool of CUDA device ids to borrow from.
        reporter: Display to report stage transitions to.

    Returns:
        The same job, with `status` / `timings` filled in for these stages.
    """
    ratio = read_registration_ratio(job)
    if ratio is not None and ratio < args.min_registration_ratio:
        message = f"skipped: only {ratio:.0%} of frames registered"
        for stage in GPU_STAGES:
            job.status[stage] = message
        reporter.write(f"[batch] {job.name} :: {message} "
                       f"(lower --min_registration_ratio to force)", force=True)
    elif set(GPU_STAGES) & set(args.stages):
        gpu_id = gpu_queue.get()
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = gpu_id
        try:
            run_stage_sequence(job, GPU_STAGES, args, env=env, reporter=reporter)
        finally:
            gpu_queue.put(gpu_id)

    if "upload" in args.stages:
        run_stage_sequence(job, UPLOAD_STAGES, args, env=None, reporter=reporter)
    reporter.phase_finished("gpu")
    return job


def write_manifest(out_root: Path, jobs: list[SceneJob], lock: threading.Lock, name: str) -> None:
    """Write the per-video status manifest, overwriting the previous version.

    Args:
        out_root: Reconstruction root the manifest lives in.
        jobs: All jobs, processed or not.
        lock: Guards concurrent writes from worker threads.
        name: Manifest file name (shard-specific when `--shard` is used, so
            nodes sharing an output directory do not overwrite each other).
    """
    with lock:
        out_root.mkdir(parents=True, exist_ok=True)
        payload = [
            {
                "scene": job.name,
                "plant_index": job.plant_index,
                "date": job.date,
                "video": str(job.video_path),
                "scene_dir": str(job.scene_dir),
                "num_frames_kept": count_images(job.scene_dir / "input"),
                "num_frames_rejected": count_images(job.scene_dir / "input_rejected"),
                "registration_ratio": read_registration_ratio(job),
                "mesh": str(mesh_path(job.scene_dir)) if mesh_path(job.scene_dir).exists() else None,
                "status": job.status,
                "timings_s": {stage: round(value, 1) for stage, value in job.timings.items()},
            }
            for job in jobs
        ]
        (out_root / name).write_text(json.dumps(payload, indent=2))


def upload_manifest(args: argparse.Namespace) -> None:
    """Copy this run's manifest to S3, next to the uploaded scenes.

    Args:
        args: Parsed CLI arguments.
    """
    manifest = args.out_root / args.manifest_name
    if not manifest.exists():
        return
    command = [*args.s3_cli.split(), "s3", "cp", str(manifest),
               f"{args.s3_dest.rstrip('/')}/manifest/{args.manifest_name}", "--only-show-errors"]
    if args.dry_run:
        print(f"[dry-run] manifest :: upload :: {' '.join(command)}")
        return
    result = subprocess.run(command, check=False)
    if result.returncode != 0:
        print(f"[batch] WARNING: uploading {args.manifest_name} failed with code {result.returncode}")
    else:
        print(f"[batch] manifest uploaded to {args.s3_dest.rstrip('/')}/manifest/{args.manifest_name}")


def process_all(jobs: list[SceneJob], args: argparse.Namespace) -> None:
    """Drive every job through the CPU pool and then the GPU pool.

    Args:
        jobs: Jobs to process, in processing order.
        args: Parsed CLI arguments.
    """
    gpu_ids = [gpu.strip() for gpu in args.gpus.split(",") if gpu.strip()]
    gpu_queue: "queue.Queue[str]" = queue.Queue()
    for gpu_id in gpu_ids:
        for _ in range(args.jobs_per_gpu):
            gpu_queue.put(gpu_id)

    manifest_lock = threading.Lock()
    uses_gpu = bool(set(GPU_STAGES) & set(args.stages))
    needs_post = uses_gpu or "upload" in args.stages
    # a GPU-free run (upload only) is network bound, so do not let the card count
    # throttle it
    post_workers = max(1, len(gpu_ids) * args.jobs_per_gpu) if uses_gpu else args.sfm_workers

    totals: dict[str, int] = {}
    if set(CPU_STAGES) & set(args.stages):
        totals["cpu"] = len(jobs)
    if needs_post:
        totals["gpu"] = len(jobs)
    reporter = ProgressReporter(mode=args.progress, totals=totals)

    stop_heartbeat = threading.Event()

    def heartbeat_loop() -> None:
        """Print a status line every `--heartbeat` seconds until the run ends."""
        while not stop_heartbeat.wait(args.heartbeat):
            reporter.heartbeat()

    heartbeat_thread: threading.Thread | None = None
    if args.heartbeat > 0 and not args.dry_run:
        heartbeat_thread = threading.Thread(target=heartbeat_loop, daemon=True)
        heartbeat_thread.start()

    try:
        with ThreadPoolExecutor(max_workers=args.sfm_workers) as cpu_pool, \
             ThreadPoolExecutor(max_workers=post_workers) as gpu_pool:
            cpu_futures = [cpu_pool.submit(run_cpu_stages, job, args, reporter) for job in jobs]
            gpu_futures: list[Future[SceneJob]] = []

            try:
                for future in as_completed(cpu_futures):
                    job = future.result()
                    write_manifest(args.out_root, jobs, manifest_lock, args.manifest_name)
                    cpu_failed = any(status.startswith("failed") for status in job.status.values())
                    if needs_post and not cpu_failed:
                        gpu_futures.append(
                            gpu_pool.submit(run_gpu_stages, job, args, gpu_queue, reporter))
                    elif needs_post:
                        reporter.phase_finished("gpu")  # keep the bar honest

                for future in as_completed(gpu_futures):
                    future.result()
                    write_manifest(args.out_root, jobs, manifest_lock, args.manifest_name)
            except KeyboardInterrupt:
                reporter.write("[batch] interrupted, cancelling queued work "
                               "(running subprocesses are left to finish)", force=True)
                for future in cpu_futures + gpu_futures:
                    future.cancel()
                raise
    finally:
        stop_heartbeat.set()
        if heartbeat_thread is not None:
            heartbeat_thread.join(timeout=1.0)
        reporter.close()

    write_manifest(args.out_root, jobs, manifest_lock, args.manifest_name)


def tail_log(scene_dir: Path, stage: str, num_lines: int) -> str:
    """Read the last lines of a stage log.

    Args:
        scene_dir: Scene root.
        stage: Stage whose log to read.
        num_lines: How many trailing lines to keep.

    Returns:
        The indented tail, or an empty string if there is nothing to show.
    """
    log_path = scene_dir / "logs" / f"{stage}.log"
    if num_lines <= 0 or not log_path.exists():
        return ""
    lines = log_path.read_text(errors="replace").splitlines()[-num_lines:]
    return "\n".join(f"      {line}" for line in lines)


def summarize(jobs: list[SceneJob], args: argparse.Namespace) -> None:
    """Print a per-stage tally and list the failures.

    Args:
        jobs: Jobs after processing.
        args: Parsed CLI arguments.
    """
    print("\n=== summary ===")
    for stage in STAGES:
        if stage not in args.stages:
            continue
        done = sum(1 for job in jobs if job.status.get(stage) == "done")
        skipped = sum(1 for job in jobs if str(job.status.get(stage, "")).startswith("skipped"))
        failed = sum(1 for job in jobs if str(job.status.get(stage, "")).startswith("failed"))
        total_seconds = sum(job.timings.get(stage, 0.0) for job in jobs)
        print(f"{stage:<8} done={done:<4} skipped={skipped:<4} failed={failed:<4} "
              f"total={format_duration(total_seconds)}")

    failures = [
        (job, stage, status)
        for job in jobs
        for stage, status in job.status.items()
        if status.startswith("failed")
    ]
    if failures:
        print("\nfailures:")
        for job, stage, status in failures:
            print(f"  {job.name} :: {stage} :: {status}")
            tail = tail_log(job.scene_dir, stage, args.tail_lines)
            if tail:
                print(f"    last {args.tail_lines} log lines:\n{tail}")
    print(f"\nmanifest: {args.out_root / args.manifest_name}")


def parse_int_list(value: str | None) -> list[int] | None:
    """Parse a comma-separated integer list.

    Args:
        value: String such as ``"1,2,3"``, or None.

    Returns:
        List of integers, or None if `value` is None / empty.
    """
    if not value:
        return None
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def parse_shard(value: str | None, parser: argparse.ArgumentParser) -> tuple[int, int]:
    """Parse a ``"I/N"`` shard specification.

    Args:
        value: Shard string such as ``"2/4"``, or None for "no sharding".
        parser: Parser used to report a usage error.

    Returns:
        Tuple of (shard index, number of shards); (0, 1) when `value` is None.

    Raises:
        SystemExit: If the string is malformed or the index is out of range.
    """
    if not value:
        return 0, 1
    try:
        index_text, count_text = value.split("/")
        shard_index, num_shards = int(index_text), int(count_text)
    except ValueError:
        parser.error(f"--shard must look like 'I/N' (0-based), got {value!r}")
    if num_shards < 1 or not 0 <= shard_index < num_shards:
        parser.error(f"--shard {value!r}: need 1 <= N and 0 <= I < N")
    return shard_index, num_shards


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments and validate what can be checked up front.

    Returns:
        Parsed arguments namespace, with list-valued options normalized.

    Raises:
        SystemExit: On invalid stage names, an `--iterations` below the
            hard-coded save iteration, a missing 2DGS checkout, or an output
            path that would confuse `train.py`'s model-path derivation.
    """
    parser = argparse.ArgumentParser(
        description="Batch frames -> QC -> SfM -> 2DGS -> mesh over the Demeter video dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data_root", type=Path, default=DEFAULT_DATA_ROOT,
                        help="dataset root with one folder per capture date")
    parser.add_argument("--out_root", type=Path, default=DEFAULT_OUT_ROOT,
                        help="where scene directories are written")
    parser.add_argument("--gs_dir", type=Path, default=DEFAULT_GS_DIR,
                        help="2d-gaussian-splatting checkout (extract_frames/train/render live there)")
    parser.add_argument("--correspondence", type=Path, default=None,
                        help="correspondence.csv (default: <data_root>/correspondence.csv)")
    parser.add_argument("--order", type=str, default="csv", choices=("csv", "date"),
                        help="csv = correspondence.csv order (plant by plant), date = folder order")
    parser.add_argument("--csv_only", action="store_true",
                        help="skip videos that correspondence.csv does not list")
    parser.add_argument("--dates", type=str, default=None,
                        help="comma-separated date folders, e.g. 03312026,04012026")
    parser.add_argument("--videos", type=str, default=None,
                        help="comma-separated video stems, e.g. IMG_7811,IMG_7812")
    parser.add_argument("--plants", type=str, default=None,
                        help="comma-separated correspondence.csv row indices, e.g. 1,2,3")
    parser.add_argument("--extensions", type=str, default=".MOV,.mp4,.mov",
                        help="comma-separated video suffixes")
    parser.add_argument("--limit", type=int, default=None, help="process at most N videos")
    parser.add_argument("--stages", type=str, default=",".join(STAGES),
                        help=f"comma-separated subset of {','.join(STAGES)}")

    extract_group = parser.add_argument_group("frame extraction")
    extract_group.add_argument("--fps", type=float, default=6.0,
                               help="extraction rate; the filter stage thins this down")
    extract_group.add_argument("--scale_ratio", type=float, default=0.5, help="frame downscale factor")
    extract_group.add_argument("--img_ext", type=str, default="png", choices=("png", "jpg"))
    extract_group.add_argument("--max_frames", type=int, default=None, help="cap frames per video")
    extract_group.add_argument("--min_extract_ratio", type=float, default=0.9,
                               help="an existing input/ counts as extracted only if it holds at "
                                    "least this fraction of duration x fps frames; guards against "
                                    "resuming on an interrupted extraction")
    extract_group.add_argument("--reextract_incomplete", action="store_true",
                               help="rebuild scenes with a truncated input/ from scratch "
                                    "(deletes their poses / gaussians / mesh) instead of "
                                    "reporting them as failed")

    filter_group = parser.add_argument_group("frame quality control")
    filter_group.add_argument("--target_frames", type=int, default=500,
                              help="frames kept per video after filtering")
    filter_group.add_argument("--sharpness_ratio", type=float, default=0.35,
                              help="blur threshold as a fraction of the scene median")
    filter_group.add_argument("--min_diff", type=float, default=1.0,
                              help="accumulated frame difference required between kept frames")
    filter_group.add_argument("--filter_workers", type=int, default=8,
                              help="process pool size inside one filter job")
    filter_group.add_argument("--min_observations", type=int, default=30,
                              help="minimum triangulated observations for a training view")
    filter_group.add_argument("--train_sharpness_ratio", type=float, default=0.5,
                              help="training-view blur threshold, relative to the median")

    color_group = parser.add_argument_group("colour normalisation")
    color_group.add_argument("--no_color", action="store_true",
                             help="skip the colour stage (leave the camera's auto white balance "
                                  "drift in the frames)")
    color_group.add_argument("--color_strength", type=float, default=1.0,
                             help="white-balance correction: 0 = off, 1 = match the sequence median")
    color_group.add_argument("--color_exposure", type=str, default="none",
                             choices=("none", "global", "highpass"),
                             help="brightness handling; 'none' measured best, see color_normalize.py")
    color_group.add_argument("--color_smooth_window", type=int, default=5,
                             help="median filter length for the fitted gains, in frames")
    color_group.add_argument("--color_reference", type=Path, default=None,
                             help="color_stats.json whose reference every scene should match, so a "
                                  "whole time series gets one look instead of one look per video")
    color_group.add_argument("--color_workers", type=int, default=8,
                             help="process pool size inside one colour job")

    sfm_group = parser.add_argument_group("structure from motion")
    sfm_group.add_argument("--mapper", type=str, default="global", choices=("global", "incremental"),
                           help="global = glomap-style global mapper (fast)")
    sfm_group.add_argument("--matcher", type=str, default="sequential",
                           choices=("sequential", "exhaustive"))
    sfm_group.add_argument("--overlap", type=int, default=15, help="sequential matching window")
    sfm_group.add_argument("--vocab_tree_path", type=Path, default=None,
                           help="vocabulary tree .bin; enables loop detection")
    sfm_group.add_argument("--sfm_max_image_size", type=int, default=2000,
                           help="downscale limit during feature detection")
    sfm_group.add_argument("--sfm_threads", type=int, default=8,
                           help="CPU threads per SfM job (times --sfm_workers <= cores)")
    sfm_group.add_argument("--min_registration_ratio", type=float, default=0.6,
                           help="skip training when fewer than this fraction of frames registered")

    train_group = parser.add_argument_group("2DGS")
    train_group.add_argument("--iterations", type=int, default=15_000)
    train_group.add_argument("--mesh_res", type=int, default=1024)
    train_group.add_argument("--depth_trunc", type=float, default=5.0)
    train_group.add_argument("--num_cluster", type=int, default=50)

    upload_group = parser.add_argument_group("S3 upload")
    upload_group.add_argument("--s3_dest", type=str, default=None,
                              help="destination prefix, e.g. "
                                   "s3://img-gen/experiments/tianhang/demeter_result "
                                   "(required by the 'upload' stage)")
    upload_group.add_argument("--upload_what", type=str, default="mesh",
                              choices=tuple(UPLOAD_FILTERS),
                              help="mesh = mesh + poses + QC (~55 MB/video), "
                                   "mesh+gaussians adds point_cloud.ply (~0.5 GB/video), "
                                   "all = the whole scene directory")
    upload_group.add_argument("--s3_cli", type=str, default="conductor",
                              help="s3 client to shell out to ('conductor' or 'aws')")

    shard_group = parser.add_argument_group("multi-node sharding")
    shard_group.add_argument("--shard", type=str, default=None,
                             help="'I/N': process only shard I of N, 0-based; run the same "
                                  "command with I=0..N-1 on N nodes")
    shard_group.add_argument("--shard_unit", type=str, default="plant", choices=("plant", "scene"),
                             help="plant = all dates of one plant stay on one node, "
                                  "scene = round-robin over videos (more even)")

    sched_group = parser.add_argument_group("scheduling")
    sched_group.add_argument("--gpus", type=str, default="0", help="comma-separated CUDA device ids")
    sched_group.add_argument("--jobs_per_gpu", type=int, default=1,
                             help="concurrent train/mesh jobs per GPU")
    sched_group.add_argument("--sfm_workers", type=int, default=8,
                             help="concurrent CPU-stage jobs (extract/filter/color/sfm/views)")
    sched_group.add_argument("--stage_timeout", type=float, default=None,
                             help="kill a stage after this many seconds")
    sched_group.add_argument("--force", action="store_true", help="redo stages whose outputs exist")
    sched_group.add_argument("--dry_run", action="store_true", help="print commands without running")

    display_group = parser.add_argument_group("progress display")
    display_group.add_argument("--progress", type=str, default="bar",
                               choices=("bar", "plain", "none"),
                               help="bar = tqdm per phase + one line per finished stage, "
                                    "plain = lines only (good for nohup), none = failures only")
    display_group.add_argument("--heartbeat", type=float, default=60.0,
                               help="seconds between 'what is running right now' lines (0 = off)")
    display_group.add_argument("--tee", action="store_true",
                               help="also echo each child's output live (throttled to one line "
                                    "every 2 s per stage); default only for a single video")
    display_group.add_argument("--no_tee", action="store_true",
                               help="never echo child output, even for a single video")
    display_group.add_argument("--tail_lines", type=int, default=20,
                               help="log lines to print after a failed stage (0 = none)")
    args = parser.parse_args()

    args.stages = tuple(stage.strip() for stage in args.stages.split(",") if stage.strip())
    unknown = [stage for stage in args.stages if stage not in STAGES]
    if unknown:
        parser.error(f"unknown stage(s): {unknown}; valid stages are {list(STAGES)}")
    if args.no_color:
        args.stages = tuple(stage for stage in args.stages if stage != "color")

    args.dates = [date.strip() for date in args.dates.split(",")] if args.dates else None
    args.videos = [video.strip() for video in args.videos.split(",")] if args.videos else None
    args.plants = parse_int_list(args.plants)
    args.extensions = tuple(
        (ext if ext.startswith(".") else f".{ext}").strip().lower()
        for ext in args.extensions.split(",") if ext.strip()
    )
    if args.correspondence is None:
        args.correspondence = args.data_root / "correspondence.csv"

    if args.progress == "bar" and (not sys.stdout.isatty() or args.dry_run):
        args.progress = "plain"  # a tqdm bar is unreadable in a nohup log / next to dry-run output
    if args.tee and args.no_tee:
        parser.error("--tee and --no_tee are mutually exclusive")

    args.shard_index, args.num_shards = parse_shard(args.shard, parser)
    args.manifest_name = ("manifest.json" if args.num_shards == 1
                          else f"manifest_shard{args.shard_index}of{args.num_shards}.json")

    if "upload" in args.stages and not args.s3_dest:
        parser.error("the 'upload' stage needs --s3_dest, e.g. "
                     "--s3_dest s3://img-gen/experiments/tianhang/demeter_result")
    if args.s3_dest and not args.s3_dest.startswith("s3://"):
        parser.error(f"--s3_dest must be an s3:// URI, got {args.s3_dest!r}")

    if args.iterations <= SAVE_ITERATION:
        parser.error(f"--iterations must be > {SAVE_ITERATION}: train.py only saves a checkpoint "
                     f"at iteration {SAVE_ITERATION}, so shorter runs produce no output")
    if "_image" in str(args.out_root.resolve()):
        parser.error("--out_root must not contain '_image': train.py derives its model path via "
                     "source_path.replace('_image', '_output'), which would redirect the outputs")
    needed_scripts = {"extract": "extract_frames.py", "train": "train.py", "mesh": "render.py"}
    for stage, script in needed_scripts.items():
        if stage in args.stages and not (args.gs_dir / script).exists():
            parser.error(f"--gs_dir {args.gs_dir} has no {script}; point it at the "
                         f"2d-gaussian-splatting checkout")
    return args


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    jobs = build_job_list(args)
    if args.num_shards > 1:
        total = len(jobs)
        jobs = apply_shard(jobs, args.shard_index, args.num_shards, args.shard_unit)
        print(f"[batch] shard {args.shard_index}/{args.num_shards} by {args.shard_unit}: "
              f"{len(jobs)}/{total} video(s) on this node")
        if not jobs:
            print("[batch] nothing assigned to this shard, exiting")
            return
    listed = sum(1 for job in jobs if job.plant_index is not None)
    # a single video is almost always a debug run: show its output live
    if len(jobs) == 1 and not args.no_tee:
        args.tee = True
    print(f"[batch] {len(jobs)} video(s) from {args.data_root} "
          f"({listed} listed in correspondence.csv), order={args.order}")
    print(f"[batch] stages={list(args.stages)} gpus={args.gpus} "
          f"jobs_per_gpu={args.jobs_per_gpu} sfm_workers={args.sfm_workers} "
          f"fps={args.fps} target_frames={args.target_frames}")
    if "upload" in args.stages:
        print(f"[batch] uploading '{args.upload_what}' per scene to {args.s3_dest.rstrip('/')}/recon/")
    process_all(jobs, args)
    summarize(jobs, args)
    if "upload" in args.stages:
        upload_manifest(args)


if __name__ == "__main__":
    main()
