"""Batch video -> 2DGS mesh reconstruction over the Demeter multi-date dataset.

Linux replacement for the vendored `batch.py` (which hard-codes Windows paths
and a `COLMAP.bat`). Lives next to the data; the 2DGS checkout is only used as
a library of entry points, its path is `--gs_dir`.

Six stages per video:

    1. extract  frames        <gs_dir>/extract_frames.py   (OpenCV, reads .MOV)
    2. filter   frame QC      filter_frames.py --mode pre  (CPU metrics)
    3. sfm      camera poses  sfm_pycolmap.py              (glomap / global mapper)
    4. views    train views   filter_frames.py --mode post (registration QC)
    5. train    2DGS          <gs_dir>/train.py
    6. mesh     TSDF mesh     <gs_dir>/render.py

Processing order follows `data/correspondence.csv`, so the same plant is
reconstructed across all capture dates before moving on to the next plant
(`--order csv`, the default). `--order date` walks the date folders instead.

Layout produced (one scene directory per video, date folders mirrored):

    <out_root>/<date>/<video_stem>/input/                   kept frames
    <out_root>/<date>/<video_stem>/input_rejected/          frames the QC dropped
    <out_root>/<date>/<video_stem>/frame_quality.json       per-frame metrics
    <out_root>/<date>/<video_stem>/images/, sparse/0/       SfM result
    <out_root>/<date>/<video_stem>/sfm_stats.json           mapper stats
    <out_root>/<date>/<video_stem>/train_views.txt          views 2DGS trains on
    <out_root>/<date>/<video_stem>/scene_qc.json            registration verdict
    <out_root>/<date>/<video_stem>/train/ours_14500/fuse_decimated.ply
    <out_root>/<date>/<video_stem>/logs/<stage>.log
    <out_root>/manifest.json                                per-video status

Scheduling: stages 1-4 are CPU bound (the pycolmap wheels have no CUDA SIFT) and
run in a CPU pool; stages 5-6 run in a GPU pool whose workers each pin one CUDA
device. Videos flow from the CPU pool into the GPU pool as they finish, so SfM
of later videos overlaps training of earlier ones.

Every stage is resumable: a video whose stage outputs exist is skipped unless
`--force` is given.

Examples
--------
    python batch_demeter.py --dry_run                       # plan only
    python batch_demeter.py --plants 1 --gpus 0             # one plant, all dates
    python batch_demeter.py --gpus 0,1 --jobs_per_gpu 2 --sfm_workers 10
    python batch_demeter.py --stages extract,filter,sfm,views --sfm_workers 16
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import queue
import subprocess
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

SCRIPT_DIR: Path = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT: Path = SCRIPT_DIR / "data"
DEFAULT_OUT_ROOT: Path = SCRIPT_DIR / "recon"
DEFAULT_GS_DIR: Path = Path("/mnt/task_runtime/Demeter/third_party/2d-gaussian-splatting")

# train.py hard-codes `saving_iterations = [14500]` (train.py:253), so the
# checkpoint -- and therefore the mesh directory -- always carries this number
# and `--iterations` must exceed it.
SAVE_ITERATION: int = 14500

STAGES: tuple[str, ...] = ("extract", "filter", "sfm", "views", "train", "mesh")
CPU_STAGES: tuple[str, ...] = ("extract", "filter", "sfm", "views")
GPU_STAGES: tuple[str, ...] = ("train", "mesh")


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


def stage_is_done(stage: str, job: SceneJob) -> bool:
    """Check whether a stage's outputs already exist.

    Args:
        stage: One of `STAGES`.
        job: The scene job to inspect.

    Returns:
        True if the stage can be skipped.

    Raises:
        ValueError: If `stage` is unknown.
    """
    if stage == "extract":
        return count_images(job.scene_dir / "input") > 0
    if stage == "filter":
        return (job.scene_dir / "frame_quality.json").exists()
    if stage == "sfm":
        return (job.scene_dir / "sparse" / "0" / "points3D.bin").exists()
    if stage == "views":
        return (job.scene_dir / "train_views.txt").exists()
    if stage == "train":
        return checkpoint_path(job.scene_dir).exists()
    if stage == "mesh":
        return mesh_path(job.scene_dir).exists()
    raise ValueError(f"unknown stage: {stage!r}")


def run_stage_command(
    job: SceneJob,
    stage: str,
    command: list[str],
    cwd: Path,
    env: dict[str, str] | None,
    timeout: float | None,
    dry_run: bool,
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


COMMAND_BUILDERS: dict[str, object] = {
    "extract": build_extract_command,
    "filter": build_filter_command,
    "sfm": build_sfm_command,
    "views": build_views_command,
    "train": build_train_command,
    "mesh": build_mesh_command,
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
    return args.gs_dir if stage in ("extract", "train", "mesh") else SCRIPT_DIR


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
) -> bool:
    """Run a consecutive group of stages for one video.

    Args:
        job: The scene job to process.
        stages: Stages to attempt, in order.
        args: Parsed CLI arguments.
        env: Environment for the subprocesses (None = inherit).

    Returns:
        True if every requested stage ended in a non-failure state.
    """
    for stage in stages:
        if stage not in args.stages:
            job.status[stage] = "not requested"
            continue
        if not args.force and stage_is_done(stage, job):
            job.status[stage] = "skipped"
            continue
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
            )
            job.status[stage] = "done"
        except RuntimeError as exc:
            job.status[stage] = f"failed: {exc}"
            print(f"[batch] {job.name} :: {stage} FAILED: {exc}")
            return False
        finally:
            job.timings[stage] = time.perf_counter() - start
    return True


def run_cpu_stages(job: SceneJob, args: argparse.Namespace) -> SceneJob:
    """Run extraction, frame QC, SfM and the training-view selection.

    Args:
        job: The scene job to process.
        args: Parsed CLI arguments.

    Returns:
        The same job, with `status` / `timings` filled in for these stages.
    """
    job.scene_dir.mkdir(parents=True, exist_ok=True)
    run_stage_sequence(job, CPU_STAGES, args, env=None)
    return job


def run_gpu_stages(
    job: SceneJob,
    args: argparse.Namespace,
    gpu_queue: "queue.Queue[str]",
) -> SceneJob:
    """Run 2DGS training and mesh extraction, pinned to one CUDA device.

    Scenes whose registration ratio is below `--min_registration_ratio` are
    skipped instead of burning ~20 GPU minutes on unusable poses.

    Args:
        job: The scene job to process.
        args: Parsed CLI arguments.
        gpu_queue: Pool of CUDA device ids to borrow from.

    Returns:
        The same job, with `status` / `timings` filled in for these stages.
    """
    ratio = read_registration_ratio(job)
    if ratio is not None and ratio < args.min_registration_ratio:
        message = f"skipped: only {ratio:.0%} of frames registered"
        for stage in GPU_STAGES:
            job.status[stage] = message
        print(f"[batch] {job.name} :: {message} (lower --min_registration_ratio to force)")
        return job

    gpu_id = gpu_queue.get()
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = gpu_id
    try:
        run_stage_sequence(job, GPU_STAGES, args, env=env)
    finally:
        gpu_queue.put(gpu_id)
    return job


def write_manifest(out_root: Path, jobs: list[SceneJob], lock: threading.Lock) -> None:
    """Write the per-video status manifest, overwriting the previous version.

    Args:
        out_root: Reconstruction root the manifest lives in.
        jobs: All jobs, processed or not.
        lock: Guards concurrent writes from worker threads.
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
        (out_root / "manifest.json").write_text(json.dumps(payload, indent=2))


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
    needs_gpu = bool(set(GPU_STAGES) & set(args.stages))
    num_gpu_done = 0
    started_at = time.perf_counter()

    with ThreadPoolExecutor(max_workers=args.sfm_workers) as cpu_pool, \
         ThreadPoolExecutor(max_workers=max(1, len(gpu_ids) * args.jobs_per_gpu)) as gpu_pool:
        cpu_futures = [cpu_pool.submit(run_cpu_stages, job, args) for job in jobs]
        gpu_futures: list[Future[SceneJob]] = []

        try:
            for future in as_completed(cpu_futures):
                job = future.result()
                write_manifest(args.out_root, jobs, manifest_lock)
                cpu_failed = any(status.startswith("failed") for status in job.status.values())
                if needs_gpu and not cpu_failed:
                    gpu_futures.append(gpu_pool.submit(run_gpu_stages, job, args, gpu_queue))

            for future in as_completed(gpu_futures):
                job = future.result()
                num_gpu_done += 1
                write_manifest(args.out_root, jobs, manifest_lock)
                elapsed = (time.perf_counter() - started_at) / 60.0
                print(f"[batch] {num_gpu_done}/{len(gpu_futures)} scenes finished "
                      f"({job.name}), elapsed {elapsed:.1f} min")
        except KeyboardInterrupt:
            print("[batch] interrupted, cancelling queued work "
                  "(running subprocesses are left to finish)")
            for future in cpu_futures + gpu_futures:
                future.cancel()
            raise

    write_manifest(args.out_root, jobs, manifest_lock)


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
        print(f"{stage:<8} done={done:<4} skipped={skipped:<4} failed={failed}")

    failures = [
        (job.name, stage, status)
        for job in jobs
        for stage, status in job.status.items()
        if status.startswith("failed")
    ]
    if failures:
        print("\nfailures:")
        for name, stage, status in failures:
            print(f"  {name} :: {stage} :: {status}")
    print(f"\nmanifest: {args.out_root / 'manifest.json'}")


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

    sched_group = parser.add_argument_group("scheduling")
    sched_group.add_argument("--gpus", type=str, default="0", help="comma-separated CUDA device ids")
    sched_group.add_argument("--jobs_per_gpu", type=int, default=1,
                             help="concurrent train/mesh jobs per GPU")
    sched_group.add_argument("--sfm_workers", type=int, default=8,
                             help="concurrent CPU-stage jobs (extract/filter/sfm/views)")
    sched_group.add_argument("--stage_timeout", type=float, default=None,
                             help="kill a stage after this many seconds")
    sched_group.add_argument("--force", action="store_true", help="redo stages whose outputs exist")
    sched_group.add_argument("--dry_run", action="store_true", help="print commands without running")
    args = parser.parse_args()

    args.stages = tuple(stage.strip() for stage in args.stages.split(",") if stage.strip())
    unknown = [stage for stage in args.stages if stage not in STAGES]
    if unknown:
        parser.error(f"unknown stage(s): {unknown}; valid stages are {list(STAGES)}")

    args.dates = [date.strip() for date in args.dates.split(",")] if args.dates else None
    args.videos = [video.strip() for video in args.videos.split(",")] if args.videos else None
    args.plants = parse_int_list(args.plants)
    args.extensions = tuple(
        (ext if ext.startswith(".") else f".{ext}").strip().lower()
        for ext in args.extensions.split(",") if ext.strip()
    )
    if args.correspondence is None:
        args.correspondence = args.data_root / "correspondence.csv"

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
    listed = sum(1 for job in jobs if job.plant_index is not None)
    print(f"[batch] {len(jobs)} video(s) from {args.data_root} "
          f"({listed} listed in correspondence.csv), order={args.order}")
    print(f"[batch] stages={list(args.stages)} gpus={args.gpus} "
          f"jobs_per_gpu={args.jobs_per_gpu} sfm_workers={args.sfm_workers} "
          f"fps={args.fps} target_frames={args.target_frames}")
    process_all(jobs, args)
    summarize(jobs, args)


if __name__ == "__main__":
    main()
