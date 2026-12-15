"""Linux SfM front-end for 2DGS, built on the `pycolmap` python bindings.

Drop-in replacement for `convert.py` (which shells out to a Windows
`COLMAP.bat`). No COLMAP executable is required -- everything runs through
`pip install pycolmap`.

Pipeline (identical output layout to `convert.py`):

    <scene>/input/*.png                    (given, produced by extract_frames.py)
    <scene>/distorted/database.db          features + matches
    <scene>/distorted/sparse/0/*.bin       distorted sparse model
    <scene>/images/*.png                   undistorted images  <-- read by 2DGS
    <scene>/sparse/0/*.bin                 undistorted sparse model <-- read by 2DGS
    <scene>/sfm_stats.json                 timings / registration stats

The mapper defaults to COLMAP's global (GLOMAP) mapper, which is a lot faster
than incremental mapping on long video sequences.

Note on GPU: the PyPI `pycolmap` wheels are built without CUDA
(`pycolmap.has_cuda == False`), so SIFT extraction and matching run on CPU.
Set `--use_gpu` only if you installed a CUDA-enabled build; otherwise rely on
`--num_threads` and on running several scenes in parallel.

Example
-------
    python scripts/reconstruction/sfm_pycolmap.py -s /path/to/scene --mapper global --overlap 15
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import pycolmap

# COLMAP camera model used for the (single, fixed) phone camera of a video.
DEFAULT_CAMERA_MODEL: str = "OPENCV"


def resolve_device(use_gpu: bool) -> pycolmap.Device:
    """Pick the pycolmap device, falling back to CPU when CUDA is unavailable.

    Args:
        use_gpu: Whether the caller asked for GPU SIFT / matching.

    Returns:
        `pycolmap.Device.cuda` if requested and supported, else `Device.cpu`.
    """
    if use_gpu and not pycolmap.has_cuda:
        print("[sfm] WARNING: this pycolmap build has no CUDA support, using CPU.")
        return pycolmap.Device.cpu
    return pycolmap.Device.cuda if use_gpu else pycolmap.Device.cpu


def build_reader_options(camera_model: str) -> pycolmap.ImageReaderOptions:
    """Build image-reader options.

    Args:
        camera_model: COLMAP camera model name, e.g. ``"OPENCV"``.

    Returns:
        Configured `pycolmap.ImageReaderOptions`.
    """
    reader_options = pycolmap.ImageReaderOptions()
    reader_options.camera_model = camera_model
    return reader_options


def build_extraction_options(
    max_image_size: int,
    max_num_features: int,
    use_gpu: bool,
    num_threads: int,
) -> pycolmap.FeatureExtractionOptions:
    """Build SIFT feature-extraction options.

    Args:
        max_image_size: Images larger than this (long side) are downscaled for
            feature detection only.
        max_num_features: Cap on SIFT keypoints per image.
        use_gpu: Whether to request GPU SIFT.
        num_threads: CPU threads (-1 = all cores).

    Returns:
        Configured `pycolmap.FeatureExtractionOptions`.
    """
    extraction_options = pycolmap.FeatureExtractionOptions()
    extraction_options.max_image_size = max_image_size
    extraction_options.num_threads = num_threads
    extraction_options.use_gpu = use_gpu and pycolmap.has_cuda
    extraction_options.sift.max_num_features = max_num_features
    return extraction_options


def build_matching_options(use_gpu: bool, num_threads: int) -> pycolmap.FeatureMatchingOptions:
    """Build feature-matching options.

    Args:
        use_gpu: Whether to request GPU matching.
        num_threads: CPU threads (-1 = all cores).

    Returns:
        Configured `pycolmap.FeatureMatchingOptions`.
    """
    matching_options = pycolmap.FeatureMatchingOptions()
    matching_options.num_threads = num_threads
    matching_options.use_gpu = use_gpu and pycolmap.has_cuda
    return matching_options


def build_sequential_pairing_options(
    overlap: int,
    quadratic_overlap: bool,
    vocab_tree_path: Path | None,
    loop_detection_num_images: int,
    num_threads: int,
) -> pycolmap.SequentialPairingOptions:
    """Build sequential (video-ordered) pairing options.

    Loop detection needs a vocabulary tree file; it is silently disabled when
    `vocab_tree_path` is None, which is fine for a single orbit around a plant
    but loses the loop-closure constraint when the camera revisits views.

    Args:
        overlap: Number of subsequent frames each frame is matched against.
        quadratic_overlap: Match against exponentially spaced neighbours too.
        vocab_tree_path: Optional vocabulary tree (`.bin`) for loop detection.
        loop_detection_num_images: Retrieved candidates per loop-detection query.
        num_threads: CPU threads (-1 = all cores).

    Returns:
        Configured `pycolmap.SequentialPairingOptions`.
    """
    pairing_options = pycolmap.SequentialPairingOptions()
    pairing_options.overlap = overlap
    pairing_options.quadratic_overlap = quadratic_overlap
    pairing_options.num_threads = num_threads
    if vocab_tree_path is not None:
        pairing_options.loop_detection = True
        pairing_options.vocab_tree_path = str(vocab_tree_path)
        pairing_options.loop_detection_num_images = loop_detection_num_images
    else:
        pairing_options.loop_detection = False
    return pairing_options


def run_feature_extraction(
    database_path: Path,
    image_dir: Path,
    camera_model: str,
    single_camera: bool,
    max_image_size: int,
    max_num_features: int,
    use_gpu: bool,
    num_threads: int,
) -> None:
    """Detect and describe SIFT features for every image in `image_dir`.

    Args:
        database_path: COLMAP database to create / append to.
        image_dir: Directory holding the extracted video frames.
        camera_model: COLMAP camera model name.
        single_camera: Treat all frames as sharing one camera (true for video).
        max_image_size: Downscale limit for detection.
        max_num_features: Cap on keypoints per image.
        use_gpu: Whether to request GPU SIFT.
        num_threads: CPU threads (-1 = all cores).
    """
    pycolmap.extract_features(
        database_path=database_path,
        image_path=image_dir,
        camera_mode=pycolmap.CameraMode.SINGLE if single_camera else pycolmap.CameraMode.AUTO,
        reader_options=build_reader_options(camera_model),
        extraction_options=build_extraction_options(
            max_image_size=max_image_size,
            max_num_features=max_num_features,
            use_gpu=use_gpu,
            num_threads=num_threads,
        ),
        device=resolve_device(use_gpu),
    )


def run_feature_matching(
    database_path: Path,
    matcher: str,
    overlap: int,
    quadratic_overlap: bool,
    vocab_tree_path: Path | None,
    loop_detection_num_images: int,
    use_gpu: bool,
    num_threads: int,
) -> None:
    """Match features, either along the video order or exhaustively.

    Args:
        database_path: COLMAP database written by `run_feature_extraction`.
        matcher: ``"sequential"`` (video, O(n*overlap)) or ``"exhaustive"``
            (unordered, O(n^2) -- only for small frame counts).
        overlap: Sequential window size.
        quadratic_overlap: Also match exponentially spaced neighbours.
        vocab_tree_path: Optional vocabulary tree for loop detection.
        loop_detection_num_images: Retrieved candidates per loop-detection query.
        use_gpu: Whether to request GPU matching.
        num_threads: CPU threads (-1 = all cores).

    Raises:
        ValueError: If `matcher` is not a known matcher name.
    """
    matching_options = build_matching_options(use_gpu=use_gpu, num_threads=num_threads)
    device = resolve_device(use_gpu)

    if matcher == "sequential":
        pycolmap.match_sequential(
            database_path=database_path,
            matching_options=matching_options,
            pairing_options=build_sequential_pairing_options(
                overlap=overlap,
                quadratic_overlap=quadratic_overlap,
                vocab_tree_path=vocab_tree_path,
                loop_detection_num_images=loop_detection_num_images,
                num_threads=num_threads,
            ),
            device=device,
        )
    elif matcher == "exhaustive":
        pycolmap.match_exhaustive(
            database_path=database_path,
            matching_options=matching_options,
            device=device,
        )
    else:
        raise ValueError(f"unknown matcher: {matcher!r} (expected 'sequential' or 'exhaustive')")


def run_mapping(
    database_path: Path,
    image_dir: Path,
    output_dir: Path,
    mapper: str,
    num_threads: int,
    min_num_matches: int,
) -> pycolmap.Reconstruction:
    """Run SfM and return the largest reconstructed model.

    Args:
        database_path: COLMAP database with verified matches.
        image_dir: Directory holding the frames.
        output_dir: Scratch directory the mapper writes its sub-models into.
        mapper: ``"global"`` (GLOMAP-style, fast) or ``"incremental"``
            (classic COLMAP, slower but more robust on hard sequences).
        num_threads: CPU threads (-1 = all cores).
        min_num_matches: Minimum inlier matches for an image pair to be used.

    Returns:
        The reconstruction with the most registered images.

    Raises:
        ValueError: If `mapper` is not a known mapper name.
        RuntimeError: If the mapper produced no model.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    if mapper == "global":
        options = pycolmap.GlobalPipelineOptions()
        options.num_threads = num_threads
        options.min_num_matches = min_num_matches
        reconstructions = pycolmap.global_mapping(
            database_path=database_path,
            image_path=image_dir,
            output_path=output_dir,
            options=options,
        )
    elif mapper == "incremental":
        options = pycolmap.IncrementalPipelineOptions()
        options.num_threads = num_threads
        options.min_num_matches = min_num_matches
        # The default tolerance is unnecessarily tight; see convert.py.
        options.ba_global_function_tolerance = 1e-6
        reconstructions = pycolmap.incremental_mapping(
            database_path=database_path,
            image_path=image_dir,
            output_path=output_dir,
            options=options,
        )
    else:
        raise ValueError(f"unknown mapper: {mapper!r} (expected 'global' or 'incremental')")

    if not reconstructions:
        raise RuntimeError("mapping produced no reconstruction (too few / too weak matches)")

    return max(reconstructions.values(), key=lambda rec: rec.num_reg_images())


def run_undistortion(
    scene_dir: Path,
    sparse_dir: Path,
    image_dir: Path,
    max_image_size: int,
    num_threads: int,
) -> None:
    """Undistort images to ideal pinhole intrinsics, as 2DGS expects.

    Writes `<scene>/images` and a flat `<scene>/sparse`.

    Args:
        scene_dir: Scene root (output base).
        sparse_dir: Distorted sparse model directory.
        image_dir: Directory holding the original frames.
        max_image_size: Cap on the undistorted image long side (-1 = keep).
        num_threads: CPU threads (-1 = all cores).
    """
    undistort_options = pycolmap.UndistortCameraOptions()
    undistort_options.max_image_size = max_image_size
    pycolmap.undistort_images(
        output_path=str(scene_dir),
        input_path=str(sparse_dir),
        image_path=str(image_dir),
        output_type="COLMAP",
        undistort_options=undistort_options,
    )


def flatten_sparse_dir(scene_dir: Path) -> None:
    """Move `<scene>/sparse/*` into `<scene>/sparse/0`, as 2DGS's loader wants.

    Mirrors the shuffling `convert.py` does after `image_undistorter`.

    Args:
        scene_dir: Scene root containing a flat `sparse/` directory.
    """
    sparse_dir = scene_dir / "sparse"
    target_dir = sparse_dir / "0"
    target_dir.mkdir(parents=True, exist_ok=True)
    for entry in sparse_dir.iterdir():
        if entry.name == "0":
            continue
        shutil.move(str(entry), str(target_dir / entry.name))


def verify_scene_layout(scene_dir: Path) -> None:
    """Assert the files 2DGS's colmap loader reads actually exist.

    Args:
        scene_dir: Scene root.

    Raises:
        FileNotFoundError: If any required file / directory is missing.
    """
    required = [
        scene_dir / "images",
        scene_dir / "sparse" / "0" / "cameras.bin",
        scene_dir / "sparse" / "0" / "images.bin",
        scene_dir / "sparse" / "0" / "points3D.bin",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("SfM finished but these outputs are missing: " + ", ".join(missing))


def run_sfm(
    scene_dir: Path,
    camera_model: str = DEFAULT_CAMERA_MODEL,
    single_camera: bool = True,
    mapper: str = "global",
    matcher: str = "sequential",
    overlap: int = 15,
    quadratic_overlap: bool = True,
    vocab_tree_path: Path | None = None,
    loop_detection_num_images: int = 30,
    max_image_size: int = 2000,
    max_num_features: int = 8192,
    undistort_max_image_size: int = -1,
    min_num_matches: int = 15,
    use_gpu: bool = False,
    num_threads: int = -1,
    overwrite: bool = False,
) -> dict[str, float | int | str]:
    """Run the full SfM pipeline for one scene directory.

    Expects the frames in `<scene_dir>/input`; produces `<scene_dir>/images`
    and `<scene_dir>/sparse/0` plus `<scene_dir>/sfm_stats.json`.

    Args:
        scene_dir: Scene root holding an `input/` frame directory.
        camera_model: COLMAP camera model name.
        single_camera: Treat all frames as one camera (true for a single video).
        mapper: ``"global"`` or ``"incremental"``.
        matcher: ``"sequential"`` or ``"exhaustive"``.
        overlap: Sequential matching window.
        quadratic_overlap: Also match exponentially spaced neighbours.
        vocab_tree_path: Optional vocabulary tree for loop detection.
        loop_detection_num_images: Candidates per loop-detection query.
        max_image_size: Downscale limit during feature detection.
        max_num_features: Cap on keypoints per image.
        undistort_max_image_size: Cap on undistorted image size (-1 = keep).
        min_num_matches: Minimum inlier matches per usable image pair.
        use_gpu: Request GPU SIFT / matching (needs a CUDA pycolmap build).
        num_threads: CPU threads (-1 = all cores).
        overwrite: Delete previous SfM products before running.

    Returns:
        Stats dict: registered/total image counts, point count, stage timings.

    Raises:
        FileNotFoundError: If `<scene_dir>/input` holds no images.
    """
    scene_dir = scene_dir.resolve()
    image_dir = scene_dir / "input"
    if not image_dir.is_dir() or not any(image_dir.iterdir()):
        raise FileNotFoundError(f"no frames found in {image_dir}")

    distorted_dir = scene_dir / "distorted"
    if overwrite:
        for stale in (distorted_dir, scene_dir / "sparse", scene_dir / "images", scene_dir / "stereo"):
            shutil.rmtree(stale, ignore_errors=True)
    distorted_dir.mkdir(parents=True, exist_ok=True)

    database_path = distorted_dir / "database.db"
    num_input_images = sum(1 for _ in image_dir.glob("*"))
    timings: dict[str, float] = {}

    start = time.perf_counter()
    run_feature_extraction(
        database_path=database_path,
        image_dir=image_dir,
        camera_model=camera_model,
        single_camera=single_camera,
        max_image_size=max_image_size,
        max_num_features=max_num_features,
        use_gpu=use_gpu,
        num_threads=num_threads,
    )
    timings["extract_s"] = time.perf_counter() - start

    start = time.perf_counter()
    run_feature_matching(
        database_path=database_path,
        matcher=matcher,
        overlap=overlap,
        quadratic_overlap=quadratic_overlap,
        vocab_tree_path=vocab_tree_path,
        loop_detection_num_images=loop_detection_num_images,
        use_gpu=use_gpu,
        num_threads=num_threads,
    )
    timings["match_s"] = time.perf_counter() - start

    start = time.perf_counter()
    reconstruction = run_mapping(
        database_path=database_path,
        image_dir=image_dir,
        output_dir=distorted_dir / "sparse_all",
        mapper=mapper,
        num_threads=num_threads,
        min_num_matches=min_num_matches,
    )
    # The global mapper does not colour the sparse points, and 2DGS seeds the
    # gaussian colours from points3D -- so colour them explicitly.
    reconstruction.extract_colors_for_all_images(str(image_dir))
    chosen_sparse_dir = distorted_dir / "sparse" / "0"
    chosen_sparse_dir.mkdir(parents=True, exist_ok=True)
    reconstruction.write(str(chosen_sparse_dir))
    timings["map_s"] = time.perf_counter() - start

    start = time.perf_counter()
    run_undistortion(
        scene_dir=scene_dir,
        sparse_dir=chosen_sparse_dir,
        image_dir=image_dir,
        max_image_size=undistort_max_image_size,
        num_threads=num_threads,
    )
    flatten_sparse_dir(scene_dir)
    timings["undistort_s"] = time.perf_counter() - start

    verify_scene_layout(scene_dir)

    stats: dict[str, float | int | str] = {
        "scene": str(scene_dir),
        "mapper": mapper,
        "matcher": matcher,
        "num_input_images": num_input_images,
        "num_registered_images": reconstruction.num_reg_images(),
        "num_points3D": reconstruction.num_points3D(),
        **timings,
        "total_s": sum(timings.values()),
    }
    (scene_dir / "sfm_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"[sfm] {scene_dir.name}: registered "
          f"{stats['num_registered_images']}/{num_input_images} images, "
          f"{stats['num_points3D']} points, {stats['total_s']:.1f}s")
    return stats


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(description="pycolmap SfM for 2DGS (Linux, no COLMAP binary).")
    parser.add_argument("--source_path", "-s", required=True, type=Path,
                        help="scene root containing an input/ frame directory")
    parser.add_argument("--camera", default=DEFAULT_CAMERA_MODEL, type=str, help="COLMAP camera model")
    parser.add_argument("--mapper", default="global", choices=("global", "incremental"),
                        help="global = GLOMAP-style (fast), incremental = classic COLMAP")
    parser.add_argument("--matcher", default="sequential", choices=("sequential", "exhaustive"))
    parser.add_argument("--overlap", default=15, type=int, help="sequential matching window")
    parser.add_argument("--no_quadratic_overlap", action="store_true")
    parser.add_argument("--vocab_tree_path", default=None, type=Path,
                        help="vocabulary tree .bin; enables loop detection")
    parser.add_argument("--loop_detection_num_images", default=30, type=int)
    parser.add_argument("--max_image_size", default=2000, type=int)
    parser.add_argument("--max_num_features", default=8192, type=int)
    parser.add_argument("--undistort_max_image_size", default=-1, type=int)
    parser.add_argument("--min_num_matches", default=15, type=int)
    parser.add_argument("--use_gpu", action="store_true", help="needs a CUDA-enabled pycolmap build")
    parser.add_argument("--num_threads", default=-1, type=int, help="-1 = all cores")
    parser.add_argument("--overwrite", action="store_true", help="drop previous SfM products first")
    parser.add_argument("--multi_camera", action="store_true", help="do not assume a single camera")
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    run_sfm(
        scene_dir=args.source_path,
        camera_model=args.camera,
        single_camera=not args.multi_camera,
        mapper=args.mapper,
        matcher=args.matcher,
        overlap=args.overlap,
        quadratic_overlap=not args.no_quadratic_overlap,
        vocab_tree_path=args.vocab_tree_path,
        loop_detection_num_images=args.loop_detection_num_images,
        max_image_size=args.max_image_size,
        max_num_features=args.max_num_features,
        undistort_max_image_size=args.undistort_max_image_size,
        min_num_matches=args.min_num_matches,
        use_gpu=args.use_gpu,
        num_threads=args.num_threads,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
