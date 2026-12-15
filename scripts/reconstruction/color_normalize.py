"""White-balance normalisation across the frames of one scene.

The clips are hand-held phone captures, so the camera keeps re-deciding its auto
white balance while it orbits the plant: the same leaf comes out greenish in one
frame and bluish two seconds later. COLMAP does not care (SIFT is greyscale), but
2DGS averages all views into one radiance field, so the drift shows up as
washed-out gaussians and a mesh whose vertex colours change with the viewing side.

This pass removes the global part of it. Every frame gets one per-channel gain in
linear light,

    out_c = clip(gain_c * in_c)

chosen so the frame's colour *cast* -- its R/G and B/G ratio, measured as a
geometric mean over well-exposed pixels -- matches a reference taken as the median
over the whole sequence. That is a von Kries diagonal correction: monotone, so no
detail is lost, and identical for every pixel of a frame, so it cannot introduce
an inconsistency of its own.

Two deliberate limits:

* Only the *chroma* ratios are corrected, brightness is left alone by default.
  Measured on the SfM tracks of `03312026/IMG_7811` (20 k points seen from >= 3
  views, spread of the observed colour per point, in stops):

      correction                 luminance   R/G cast   B/G cast
      none                         0.261      0.0785     0.153
      chroma (this default)        0.261      0.0584     0.122
      chroma + exposure match      0.266      0.0591     0.122
      chroma + exposure highpass   0.268      0.0590     0.122

  Fixing the cast buys 20-26 %. Normalising brightness on top makes things
  *worse*, because a frame's brightness statistics move mostly with what is in
  frame -- more dark soil, more lit leaves -- not with the camera, so matching
  them means correcting real content. `--exposure` is there for clips that do have
  visible exposure jumps, but it is off by default.
* No attempt is made to separate camera drift from content change beyond that:
  statistics come from unclipped, well-exposed pixels only, and the fitted gains
  are median-filtered over `--smooth_window` frames, which drops single-frame
  spikes while keeping the step of a genuine AWB switch.

Runs on `<scene>/input`, i.e. after `filter` and before `sfm`, so corrected
frames reach `<scene>/images` through the undistortion; frames are rewritten in
place (atomically) and `<scene>/color_stats.json` records the reference, every
frame's gain and the before/after spread. Re-running is a no-op in effect:
normalised frames fit gains of ~1.

Examples
--------
    python scripts/reconstruction/color_normalize.py -s recon/03312026/IMG_7811
    python scripts/reconstruction/color_normalize.py -s recon/03312026/IMG_7811 --dry_run       # measure only
    python scripts/reconstruction/color_normalize.py -s recon/03312026/IMG_7811 --frames_dir images
    python scripts/reconstruction/color_normalize.py -s recon/03312026/IMG_7811 --exposure highpass
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from tqdm.auto import tqdm

IMAGE_SUFFIXES: frozenset[str] = frozenset({".png", ".jpg", ".jpeg"})

# Long side the frame is downscaled to before measuring its colour. Area
# downscaling barely moves the statistics and keeps the pass I/O bound.
STATS_LONG_SIDE: int = 512

# Display gamma assumed for the 8-bit frames. A white-balance gain scales scene
# radiance, so it has to be applied in linear light; 2.2 is close enough to sRGB
# here and much cheaper than the piecewise curve.
GAMMA: float = 2.2

# 8-bit code values treated as clipped: they say nothing about the frame's colour,
# only about how far it was blown out or crushed.
CLIP_LOW: int = 2
CLIP_HIGH: int = 253

# Linear-light band a pixel has to fall in to be used for the estimate. Near
# black the chroma is dominated by sensor noise and black level, near white by
# the onset of clipping in the strongest channel.
BAND_LOW: float = 0.02
BAND_HIGH: float = 0.90

# If fewer than this fraction of pixels survive both tests, the frame is measured
# over everything instead -- an uncorrected frame in the middle of a normalised
# sequence is worse than one corrected from a poor estimate.
MIN_BAND_FRACTION: float = 0.05

CHANNEL_NAMES: tuple[str, str, str] = ("r", "g", "b")


@dataclass
class FrameColor:
    """The measured colour of one frame.

    Attributes:
        name: File name of the frame.
        index: Position in temporal order (0-based).
        level: Per-channel geometric mean over the usable pixels, in RGB order
            and linear light.
        band_fraction: Fraction of pixels the estimate is based on.
    """

    name: str
    index: int
    level: tuple[float, float, float]
    band_fraction: float


@dataclass
class FrameGain:
    """The correction applied to one frame.

    Attributes:
        name: File name of the frame.
        index: Position in temporal order (0-based).
        gain: Per-channel multiplier in linear light, RGB order (1.0 = unchanged).
    """

    name: str
    index: int
    gain: tuple[float, float, float]


def decode_table() -> np.ndarray:
    """Build the 8-bit -> linear-light decoding table.

    Returns:
        Array of 256 `float32` values.
    """
    return (np.arange(256, dtype=np.float32) / 255.0) ** GAMMA


def to_linear(image_bgr: np.ndarray) -> np.ndarray:
    """Decode an 8-bit BGR image to linear-light RGB.

    Args:
        image_bgr: `uint8` image as returned by `cv2.imread`.

    Returns:
        `float32` array of shape (H, W, 3) in RGB order, range [0, 1].
    """
    return decode_table()[image_bgr[:, :, ::-1]]


def to_srgb8(image_rgb: np.ndarray) -> np.ndarray:
    """Encode a linear-light RGB image back to 8-bit BGR.

    Args:
        image_rgb: `float32` array in RGB order; values outside [0, 1] are clipped.

    Returns:
        `uint8` BGR image ready for `cv2.imwrite`.
    """
    encoded = np.clip(image_rgb, 0.0, 1.0) ** (1.0 / GAMMA)
    return np.rint(encoded * 255.0).astype(np.uint8)[:, :, ::-1]


def list_frames(frames_dir: Path) -> list[Path]:
    """List a scene's frames in temporal order.

    Args:
        frames_dir: Directory holding the frames.

    Returns:
        Sorted list of frame paths.

    Raises:
        FileNotFoundError: If the directory is missing or holds no images.
    """
    frames = sorted(path for path in frames_dir.glob("*") if path.suffix.lower() in IMAGE_SUFFIXES)
    if not frames:
        raise FileNotFoundError(f"no frames found in {frames_dir}")
    return frames


def downscale(image: np.ndarray, long_side: int = STATS_LONG_SIDE) -> np.ndarray:
    """Downscale an image so its longer side is `long_side` pixels.

    Args:
        image: Image to scale; returned unchanged if already small enough.
        long_side: Target size of the longer side.

    Returns:
        The scaled image.
    """
    height, width = image.shape[:2]
    scale = long_side / max(height, width)
    if scale >= 1.0:
        return image
    return cv2.resize(image, (max(1, int(width * scale)), max(1, int(height * scale))),
                      interpolation=cv2.INTER_AREA)


def measure_level(image_bgr8: np.ndarray) -> tuple[tuple[float, float, float], float]:
    """Measure the per-channel geometric mean of one frame's usable pixels.

    The geometric mean (mean of the logs) is used rather than the median or a
    percentile: those sit on a particular point of the histogram, and with a
    bimodal frame -- dark greenhouse floor plus lit foliage -- a small camera move
    shifts which mode the median falls in, so the estimate jumps by a quarter of a
    stop without the camera having changed anything. Averaging in the log domain
    uses every pixel and moves smoothly.

    Args:
        image_bgr8: `uint8` BGR frame (already downscaled).

    Returns:
        Tuple of (per-channel level in RGB order, fraction of pixels used).
    """
    linear = to_linear(image_bgr8).reshape(-1, 3)
    codes = image_bgr8.reshape(-1, 3)
    luminance = linear.mean(axis=1)
    usable = (np.all((codes >= CLIP_LOW) & (codes <= CLIP_HIGH), axis=1)
              & (luminance >= BAND_LOW) & (luminance <= BAND_HIGH))
    band_fraction = float(usable.mean())
    pixels = linear[usable] if band_fraction >= MIN_BAND_FRACTION else linear
    level = np.exp(np.mean(np.log(np.maximum(pixels, 1e-4)), axis=0))
    return (float(level[0]), float(level[1]), float(level[2])), band_fraction


def measure_frame(task: tuple[int, str, str]) -> FrameColor:
    """Measure one frame (worker function for the process pool).

    Args:
        task: Tuple of (temporal index, frame name, frame path).

    Returns:
        The frame's measured colour.

    Raises:
        RuntimeError: If the frame cannot be decoded.
    """
    index, name, path = task
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"failed to read frame: {path}")
    level, band_fraction = measure_level(downscale(image))
    return FrameColor(name=name, index=index, level=level, band_fraction=band_fraction)


def measure_sequence(frame_paths: list[Path], workers: int, desc: str) -> list[FrameColor]:
    """Measure every frame of a scene.

    Args:
        frame_paths: Frame paths in temporal order.
        workers: Process-pool size.
        desc: Progress-bar label.

    Returns:
        One `FrameColor` per frame, in the same order as `frame_paths`.
    """
    tasks = [(index, path.name, str(path)) for index, path in enumerate(frame_paths)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(tqdm(pool.map(measure_frame, tasks, chunksize=8), total=len(tasks),
                         desc=desc, unit="frame", dynamic_ncols=True))


def build_reference(colors: list[FrameColor]) -> list[float]:
    """Derive the colour the sequence is normalised to.

    The per-channel median over frames, not a chosen key frame: it is the cast
    half the sequence already has, so most frames barely move and no single odd
    frame dictates the look of the scene.

    Args:
        colors: Measured colour of every frame.

    Returns:
        Per-channel reference level in RGB order.
    """
    return [float(value) for value in np.median([frame.level for frame in colors], axis=0)]


def median_filter_1d(values: np.ndarray, window: int) -> np.ndarray:
    """Median-filter every column of a 2-D array along axis 0, with edge padding.

    Args:
        values: Array of shape (num_frames, num_channels).
        window: Window length in frames; <= 1 disables filtering.

    Returns:
        Filtered array of the same shape.
    """
    if window <= 1 or values.shape[0] <= 2:
        return values
    half = window // 2
    padded = np.pad(values, ((half, half), (0, 0)), mode="edge")
    stacked = np.stack([padded[offset:offset + values.shape[0]] for offset in range(2 * half + 1)])
    return np.median(stacked, axis=0)


def moving_average_1d(values: np.ndarray, window: int) -> np.ndarray:
    """Moving-average every column of a 2-D array along axis 0, with edge padding.

    Args:
        values: Array of shape (num_frames, num_channels).
        window: Window length in frames; <= 1 returns the input.

    Returns:
        Smoothed array of the same shape.
    """
    if window <= 1 or values.shape[0] <= 2:
        return values
    half = window // 2
    padded = np.pad(values, ((half, half), (0, 0)), mode="edge")
    kernel = np.ones(window) / window
    return np.stack([np.convolve(padded[:, column], kernel, mode="valid")[:values.shape[0]]
                     for column in range(values.shape[1])], axis=1)


def solve_gains(
    colors: list[FrameColor],
    reference: list[float],
    strength: float,
    exposure: str,
    exposure_strength: float,
    exposure_window: int,
    max_gain: float,
    smooth_window: int,
) -> list[FrameGain]:
    """Fit one per-channel gain per frame.

    The gain is built in the log domain from two independent parts: a chroma term
    that pulls each frame's R/G and B/G onto the reference, and an optional
    brightness term.

    Args:
        colors: Measured colour of every frame.
        reference: Target level per channel from `build_reference`.
        strength: Chroma correction strength; 0 = leave the cast alone, 1 = match
            the reference exactly.
        exposure: ``"none"`` (leave brightness alone), ``"global"`` (match the
            reference brightness) or ``"highpass"`` (remove only variation faster
            than `exposure_window` frames, keeping the slow trend).
        exposure_strength: Strength of the brightness term.
        exposure_window: Window of the `"highpass"` variant, in frames.
        max_gain: Gains are clamped to [1 / max_gain, max_gain].
        smooth_window: Median-filter window for the fitted gains, in frames.

    Returns:
        One gain per frame, in temporal order.

    Raises:
        ValueError: If `exposure` is unknown.
    """
    log_level = np.log(np.maximum(np.array([frame.level for frame in colors], dtype=np.float64),
                                  1e-6))
    log_reference = np.log(np.maximum(np.array(reference, dtype=np.float64), 1e-6))

    # chroma: bring log(R/G) and log(B/G) to the reference, green as the anchor
    log_gain = strength * ((log_reference - log_reference[1]) - (log_level - log_level[:, 1:2]))

    green = log_level[:, 1:2]
    if exposure == "none":
        brightness = np.zeros_like(green)
    elif exposure == "global":
        brightness = log_reference[1] - green
    elif exposure == "highpass":
        brightness = moving_average_1d(green, exposure_window) - green
    else:
        raise ValueError(f"unknown exposure mode: {exposure!r}")
    log_gain = log_gain + exposure_strength * brightness

    log_gain = median_filter_1d(log_gain, smooth_window)
    gain = np.clip(np.exp(log_gain), 1.0 / max_gain, max_gain)
    return [
        FrameGain(name=frame.name, index=frame.index,
                  gain=(float(gain[row, 0]), float(gain[row, 1]), float(gain[row, 2])))
        for row, frame in enumerate(colors)
    ]


def apply_frame(task: tuple[str, tuple[float, float, float], int, int]) -> int:
    """Apply a gain to one frame, rewriting it in place (pool worker).

    The frame is written to a temporary file next to the original and moved over
    it, so an interrupted run leaves every frame either untouched or fully
    corrected -- never half written.

    Args:
        task: Tuple of (frame path, per-channel gain, PNG compression level,
            JPEG quality).

    Returns:
        Number of channel values that ended up clipped at white.

    Raises:
        RuntimeError: If the frame cannot be read or written.
    """
    path, gain, png_level, jpeg_quality = task
    image_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise RuntimeError(f"failed to read frame: {path}")

    corrected = to_linear(image_bgr) * np.array(gain, dtype=np.float32)
    clipped = int(np.count_nonzero(corrected > 1.0))

    suffix = Path(path).suffix.lower()
    params = ([cv2.IMWRITE_PNG_COMPRESSION, png_level] if suffix == ".png"
              else [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
    temp_path = f"{path}.tmp{suffix}"
    if not cv2.imwrite(temp_path, to_srgb8(corrected), params):
        raise RuntimeError(f"failed to write frame: {temp_path}")
    Path(temp_path).replace(path)
    return clipped


def spread_summary(colors: list[FrameColor]) -> dict[str, float]:
    """Summarise how much a sequence's colour and brightness vary.

    Args:
        colors: Measured colour of every frame.

    Returns:
        Standard deviations across frames, in stops: `cast_r` / `cast_b` for the
        R/G and B/G ratios, `cast` for the two combined, `brightness` for green.
    """
    log_level = np.log2(np.maximum(np.array([frame.level for frame in colors]), 1e-6))
    cast_r = float(np.std(log_level[:, 0] - log_level[:, 1]))
    cast_b = float(np.std(log_level[:, 2] - log_level[:, 1]))
    return {
        "cast_r": cast_r,
        "cast_b": cast_b,
        "cast": float(np.hypot(cast_r, cast_b)),
        "brightness": float(np.std(log_level[:, 1])),
    }


def run_color_normalize(
    scene_dir: Path,
    frames_dir: Path,
    stats_path: Path,
    strength: float,
    exposure: str,
    exposure_strength: float,
    exposure_window: int,
    max_gain: float,
    smooth_window: int,
    reference_json: Path | None,
    workers: int,
    png_level: int,
    jpeg_quality: int,
    verify: bool,
    dry_run: bool,
) -> dict[str, object]:
    """Normalise the white balance across all frames of one scene.

    Args:
        scene_dir: Scene root (recorded in the report).
        frames_dir: Directory of frames to correct in place.
        stats_path: Where the JSON report is written.
        strength: Chroma correction strength in [0, 1].
        exposure: Brightness mode, see `solve_gains`.
        exposure_strength: Strength of the brightness term.
        exposure_window: Window of the `"highpass"` brightness mode, in frames.
        max_gain: Clamp on the per-channel gain.
        smooth_window: Median-filter window for the fitted gains, in frames.
        reference_json: Take the reference from this report instead of computing
            one, so several scenes end up with the same look.
        workers: Process-pool size.
        png_level: PNG compression level for rewritten frames.
        jpeg_quality: JPEG quality for rewritten frames.
        verify: Measure the frames again afterwards and report the residual spread.
        dry_run: Measure and fit, but leave the frames alone.

    Returns:
        The report dict, also written to `stats_path` unless `dry_run`.

    Raises:
        FileNotFoundError: If `frames_dir` holds no frames or `reference_json`
            does not exist.
        ValueError: If `reference_json` holds no reference.
    """
    frame_paths = list_frames(frames_dir)
    colors = measure_sequence(frame_paths, workers, desc=f"[color] measure {scene_dir.name}")

    if reference_json is None:
        reference = build_reference(colors)
        reference_source = "sequence median"
    else:
        if not reference_json.exists():
            raise FileNotFoundError(f"no such reference report: {reference_json}")
        reference = json.loads(reference_json.read_text()).get("reference")
        if not reference:
            raise ValueError(f"{reference_json} contains no 'reference' entry")
        reference = [float(value) for value in reference]
        reference_source = str(reference_json)

    gains = solve_gains(
        colors=colors,
        reference=reference,
        strength=strength,
        exposure=exposure,
        exposure_strength=exposure_strength,
        exposure_window=exposure_window,
        max_gain=max_gain,
        smooth_window=smooth_window,
    )

    before = spread_summary(colors)
    after: dict[str, float] | None = None
    clipped = 0
    if not dry_run:
        tasks = [(str(path), gain.gain, png_level, jpeg_quality)
                 for path, gain in zip(frame_paths, gains)]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for frame_clipped in tqdm(pool.map(apply_frame, tasks, chunksize=4), total=len(tasks),
                                      desc=f"[color] apply {scene_dir.name}", unit="frame",
                                      dynamic_ncols=True):
                clipped += frame_clipped
        if verify:
            after = spread_summary(measure_sequence(
                frame_paths, workers, desc=f"[color] verify {scene_dir.name}"))

    gain_array = np.array([gain.gain for gain in gains], dtype=np.float64)
    report: dict[str, object] = {
        "scene": str(scene_dir),
        "frames_dir": str(frames_dir),
        "num_frames": len(frame_paths),
        "strength": strength,
        "exposure": exposure,
        "exposure_strength": exposure_strength,
        "exposure_window": exposure_window,
        "smooth_window": smooth_window,
        "max_gain": max_gain,
        "reference": reference,
        "reference_source": reference_source,
        "spread_before": before,
        "spread_after": after,
        "gain_range": {name: [float(gain_array[:, channel].min()),
                              float(gain_array[:, channel].max())]
                       for channel, name in enumerate(CHANNEL_NAMES)},
        "clipped_value_count": clipped,
        "dry_run": dry_run,
        "frames": [{**asdict(gain), "level": list(color.level),
                    "band_fraction": color.band_fraction}
                   for gain, color in zip(gains, colors)],
    }
    if not dry_run:
        stats_path.write_text(json.dumps(report, indent=2))

    residual = f" -> {after['cast']:.3f}" if after else ""
    print(f"[color] {scene_dir.name}: {len(frame_paths)} frames, cast spread "
          f"{before['cast']:.3f}{residual} stops (r {before['cast_r']:.3f}, "
          f"b {before['cast_b']:.3f}), brightness spread {before['brightness']:.3f}, "
          f"gain r {gain_array[:, 0].min():.2f}-{gain_array[:, 0].max():.2f} "
          f"b {gain_array[:, 2].min():.2f}-{gain_array[:, 2].max():.2f}"
          f"{', dry run: frames untouched' if dry_run else ''}")
    return report


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(
        description="Match the white balance of every frame of one scene.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--source_path", "-s", required=True, type=Path, help="scene root")
    parser.add_argument("--frames_dir", type=str, default="input",
                        help="frame directory to correct, relative to the scene root "
                             "(use 'images' for a scene whose SfM already ran)")
    parser.add_argument("--stats_json", type=Path, default=None,
                        help="report path (default <scene>/color_stats.json)")
    parser.add_argument("--strength", type=float, default=1.0,
                        help="chroma correction: 0 = off, 1 = match the reference exactly")
    parser.add_argument("--exposure", default="none", choices=("none", "global", "highpass"),
                        help="brightness handling: none leaves it alone (default, measured best), "
                             "global matches the sequence, highpass removes only fast changes")
    parser.add_argument("--exposure_strength", type=float, default=1.0,
                        help="strength of the brightness term")
    parser.add_argument("--exposure_window", type=int, default=31,
                        help="window of --exposure highpass, in frames")
    parser.add_argument("--max_gain", type=float, default=2.0,
                        help="gains are clamped to [1/max_gain, max_gain]")
    parser.add_argument("--smooth_window", type=int, default=5,
                        help="median filter length for the fitted gains, in frames (1 = off)")
    parser.add_argument("--reference_json", type=Path, default=None,
                        help="reuse the reference of another color_stats.json, so several scenes "
                             "(e.g. one plant's time series) get the same look")
    parser.add_argument("--workers", type=int, default=8, help="process pool size")
    parser.add_argument("--png_level", type=int, default=3, help="PNG compression level")
    parser.add_argument("--jpeg_quality", type=int, default=95, help="JPEG quality")
    parser.add_argument("--no_verify", action="store_true",
                        help="skip the re-measuring pass that reports the residual spread")
    parser.add_argument("--dry_run", action="store_true",
                        help="measure and fit only, do not touch the frames")
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    scene_dir = args.source_path.resolve()
    run_color_normalize(
        scene_dir=scene_dir,
        frames_dir=scene_dir / args.frames_dir,
        stats_path=args.stats_json or scene_dir / "color_stats.json",
        strength=args.strength,
        exposure=args.exposure,
        exposure_strength=args.exposure_strength,
        exposure_window=args.exposure_window,
        max_gain=args.max_gain,
        smooth_window=args.smooth_window,
        reference_json=args.reference_json,
        workers=args.workers,
        png_level=args.png_level,
        jpeg_quality=args.jpeg_quality,
        verify=not args.no_verify,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
