# Demeter video -> 2DGS reconstruction pipeline

Data-processing code for `Demeter_data`. The vendored 2DGS checkout
(`/mnt/task_runtime/Demeter/third_party/2d-gaussian-splatting`) is used only as
a library of entry points — `extract_frames.py`, `train.py`, `render.py` — and
its own `convert.py` / `batch.py` are not used at all (Windows-only: they shell
out to `COLMAP.bat` and hard-code `G:/`, `D:/` paths).

| file | role |
| --- | --- |
| `batch_demeter.py` | batch driver over all 199 videos, in `correspondence.csv` order |
| `filter_frames.py` | CPU frame quality control (`--mode pre`) + `train_views.txt` (`--mode post`) |
| `color_normalize.py` | matches every frame's white balance, killing the camera's AWB drift |
| `sfm_pycolmap.py` | frames -> camera poses through the `pycolmap` bindings, glomap-style global mapper |
| `x11_stubs/` | libX11/libXext loader stubs so `import open3d` works without a display |
| `readme.md` | copy-pasteable commands for every stage, plus the S3 upload |

## Stages

| # | stage | where | output |
| --- | --- | --- | --- |
| 1 | `extract` | `<gs_dir>/extract_frames.py` | `<scene>/input/*.png` |
| 2 | `filter` | `filter_frames.py --mode pre` | thinned `input/`, `input_rejected/`, `frame_quality.json` |
| 3 | `color` | `color_normalize.py` | `input/` rewritten in place, `color_stats.json` |
| 4 | `sfm` | `sfm_pycolmap.py` | `<scene>/images/`, `<scene>/sparse/0/`, `sfm_stats.json` |
| 5 | `views` | `filter_frames.py --mode post` | `train_views.txt`, `scene_qc.json` |
| 6 | `train` | `<gs_dir>/train.py` | `point_cloud/iteration_14500/point_cloud.ply` |
| 7 | `mesh` | `<gs_dir>/render.py` | `train/ours_14500/fuse_decimated.ply` |
| 8 | `upload` | `conductor s3 cp` (opt-in) | `<s3_dest>/recon/<date>/<video>/…`, `<scene>/.uploaded` |

Stages 1–5 are CPU bound and run in a CPU pool; 6–7 run in a GPU pool where each
worker pins one CUDA device; 8 runs right after `mesh` but outside the GPU slot,
so a transfer never idles a card. Videos flow from the CPU pool into the GPU pool
as they finish, so SfM of later videos overlaps training of earlier ones. Scenes
below `--min_registration_ratio` skip training but are still uploaded, so their
QC files end up archived too.

## Multi-node

`--shard I/N` keeps only this node's share of the job list; run the same command
everywhere with `I = 0 … N-1`. The split is derived from the job order alone, so
nodes need no coordination: distinct shard keys are numbered by first appearance
and dealt out round-robin. `--shard_unit plant` (default) keeps a plant's whole
time series on one node (4 nodes → 48/46/54/51 videos); `--shard_unit scene`
round-robins videos for an even split (50/50/50/49) at the cost of splitting a
plant across nodes.

Each node needs its own copy of `data/` (nothing is shared) and its own
`x11_stubs` build. S3 is the meeting point: scenes land under
`<s3_dest>/recon/<date>/<video>/`, which is collision-free by construction, and
each node writes `manifest_shard<I>of<N>.json` both locally and to
`<s3_dest>/manifest/`.

## Setup

```bash
# SfM without a COLMAP executable (apt / conda are blocked by the proxy here)
pip install pycolmap

# 2DGS CUDA extensions (nvcc 12.8 + torch cu128 + A100 = sm80, glm is vendored).
# --no-build-isolation is required: the isolated build env has no torch.
# simple_knn.cu needed `#include <float.h>` for FLT_MAX under CUDA 12.8 (patched).
cd /mnt/task_runtime/Demeter/third_party/2d-gaussian-splatting
TORCH_CUDA_ARCH_LIST=8.0 pip install --no-build-isolation submodules/diff-surfel-rasterization
TORCH_CUDA_ARCH_LIST=8.0 pip install --no-build-isolation submodules/simple-knn

# python deps of train.py / render.py
pip install open3d trimesh plyfile scikit-image lpips mediapy tqdm tensorboard opencv-python-headless

# open3d's pybind is linked against libX11/libXext even headless, and this
# container has neither -> build symbol-only stubs and register them
bash /mnt/task_runtime/Demeter_data/x11_stubs/build_stubs.sh
```

`extract_frames.py` decodes `.MOV` through OpenCV, so no `ffmpeg` binary is needed.

## Run

```bash
cd /mnt/task_runtime/Demeter_data

# see the plan, do nothing
python batch_demeter.py --dry_run

# smoke test: plant 1 on one date, one GPU
python batch_demeter.py --plants 1 --dates 03312026 --gpus 0

# plant 1 across all 10 dates (this is what "csv order" means)
python batch_demeter.py --plants 1 --gpus 0,1 --jobs_per_gpu 2

# everything, in correspondence.csv order (88 cores, 8x A100-80G here)
python batch_demeter.py --gpus 0,1,2,3,4,5,6,7 --jobs_per_gpu 2 --sfm_workers 10 --sfm_threads 8

# or split by stage: all the CPU work first, then all the GPU work
python batch_demeter.py --stages extract,filter,color,sfm,views --sfm_workers 10 --sfm_threads 8
python batch_demeter.py --stages train,mesh --gpus 0,1,2,3,4,5,6,7 --jobs_per_gpu 2
```

One video verified end to end (`IMG_7811`, 60 frames, `--mesh_res 512`, one GPU):
extract 83 s, filter 3 s, sfm 54 s, views 0.4 s, train 527 s, mesh 40 s; 60/60
frames registered at 0.26 px reprojection error, 1.5 M-triangle mesh.

`sfm` was also timed on its own at 141 frames with 16 threads: extract 25 s +
match 62 s + **global mapping 529 s** + undistort 8 s = 10.4 min, 141/141
registered, 56 k points. Nearly all of it is the CPU bundle adjustment /
retriangulation, and that part grows superlinearly with the frame count, so at
`--target_frames 500` and 8 threads per scene expect roughly 40–70 min of SfM per
video — 15–25 h for 199 videos at `--sfm_workers 10`. The GPU stages (~25–35 min
per video, 16 in flight) overlap with it, so single-node wall clock is CPU bound.
`--target_frames 300`, a smaller `--overlap`, or a CUDA build of COLMAP are the
levers if that is too slow. Disk is 2–3 GB per scene (`point_cloud.ply` dominates).

Per-video status lands in `recon/manifest.json`; each stage's stdout goes to
`<scene>/logs/<stage>.log`. Re-running skips finished stages, so an interrupted
batch continues where it stopped (`--force` redoes them).

Keep `sfm_workers * sfm_threads` at or below the core count (88 here).

## Resuming an interrupted run

Re-running the same command continues where it stopped: a stage is skipped when
its outputs are already on disk (`stage_is_done`, `--force` overrides).

| stage | "done" means |
| --- | --- |
| `extract` | `input/` holds ≥ `--min_extract_ratio` (0.9) of `duration x fps` frames |
| `filter` | `frame_quality.json` exists |
| `color` | `color_stats.json` exists |
| `sfm` | `sparse/0/points3D.bin` exists |
| `views` | `train_views.txt` exists |
| `train` | `point_cloud/iteration_14500/point_cloud.ply` exists |
| `mesh` | `train/ours_14500/fuse_decimated.ply` exists |
| `upload` | `.uploaded` marker exists (written after the `s3 cp` returns) |

The granularity is one stage: a `sfm` killed 40 minutes in starts over (the
mapper has no checkpoint of its own), and so does `train` (the only checkpoint is
at iteration 14500). What *is* safe to interrupt at any moment: `color`, which
rewrites each frame through a temporary file, so a frame is either untouched or
fully corrected, and `upload`, since a re-`cp` just overwrites.

`extract` gets a stricter test than "is `input/` non-empty", because an
extraction killed by Ctrl-C / OOM leaves a truncated `input/` whose missing
frames are the *tail* of the clip: the camera never completes its orbit, yet
every later stage still succeeds and only the mesh shows the hole. The frame
count is therefore compared against `duration x fps` from the container metadata
(no decoding), capped by `--max_frames`. Scenes that fail are reported as
`failed: incomplete extraction (N frames on disk, expected ~M)`;
`--reextract_incomplete` rebuilds them instead, which deletes the poses,
gaussians and mesh derived from the truncated frames (hence opt-in).

Two things resume cannot detect, both needing `--videos <stem> --force`:

* a stage killed *while writing* its output file, which then exists but is
  truncated (a corrupt `point_cloud.ply` shows up as a failing `mesh` stage);
* `filter_frames.py --restore` having put rejected frames back after `color`
  ran — `color_stats.json` still exists, so the colour stage is skipped and the
  restored frames keep their original cast. Delete `color_stats.json` (or use
  `--force`) after a `--restore`.

`recon/manifest.json` only covers the videos the current run selected, so a
subset run overwrites it with that subset; the per-scene files under
`<scene>/logs/` and the QC JSONs are the complete record.

Never point two processes at one scene directory: `--force` makes
`sfm_pycolmap.py` `rmtree` `distorted/`, `sparse/` and `images/`, which kills a
concurrent SfM on that scene with exit code 1.

## Progress display

The driver keeps one tqdm bar per pool (`cpu` = stages 1–5, `gpu` = stages 6–8),
prints one line per finished stage, and every `--heartbeat` seconds (60 by
default) a line listing what is running right now and for how long. The final
summary totals wall-clock per stage and prints the last `--tail_lines` (20) lines
of the log of any stage that failed.

| flag | effect |
| --- | --- |
| `--progress bar` (default) | bars + event lines; auto-downgrades to `plain` when stdout is not a tty or under `--dry_run` |
| `--progress plain` | event lines only — what you want in a `nohup` log |
| `--progress none` | failures only |
| `--heartbeat SECONDS` | interval of the "running right now" line (`0` disables) |
| `--tee` / `--no_tee` | forward each child's own output live, throttled to one line every 2 s per stage; on by default when the run has a single video |
| `--tail_lines N` | log lines shown after a failed stage |

Under `--tee` the useful signal is `sfm`'s pycolmap glog (`Processed file
[81/141]`, `Processing image [3/141]` — the glog timestamp/thread prefix is
stripped), 2DGS's own tqdm during `train`, and the two tqdm bars
`filter_frames.py` draws over frame scoring and neighbour differences. The full
output always reaches the log file either way, so `tail -f
recon/<date>/<video>/logs/sfm.log` works on a running stage.

## Processing order

`--order csv` (default) reads `data/correspondence.csv` and walks it row by row:
plant 1 on 03/31, 04/01, 04/06 …, then plant 2, and so on — so a plant's whole
time series lands together and can be inspected before the next plant starts.
Blank cells (plant not captured that day) are skipped; CSV rows whose video file
is missing are reported as a warning. Videos not listed in the CSV (e.g.
`IMG_1815`, `IMG_8683`) are appended after the listed ones — pass `--csv_only`
to skip them, `--order date` to ignore the CSV and walk the date folders.

Subsetting: `--plants 1,2,3`, `--dates 03312026`, `--videos IMG_7811`, `--limit N`.

## Frame count / fps

The clips are 60–145 s at 59.97 fps, so the readme's `--target_fps 10` yields
600–1450 frames — far more than 2DGS needs and a lot of SfM time. Rather than
just dropping the fps, the defaults **extract at 6 fps and let the filter stage
thin down to `--target_frames 500`**, keeping the *sharpest* frame in each time
bucket. Same cost downstream as extracting at ~2–3 fps, but no kept frame is a
motion-blurred one that happened to land on the sampling grid; the extra cost is
CPU-only decoding.

Knobs: `--fps`, `--target_frames`, `--sharpness_ratio` (blur threshold relative
to the scene median), `--min_diff` (drops static-camera duplicates).

## What the QC does

`--mode pre` (between `extract` and `sfm`) scores every frame — variance of the
Laplacian, brightness, highlight/shadow clipping, frame-to-frame difference —
then trims the leading/trailing runs of bad frames (walking into/out of the
shot), removes duplicates from static segments, and keeps a temporally even
subset of the sharpest frames. Rejects are **moved**, not deleted, to
`input_rejected/` (`filter_frames.py -s <scene> --restore` puts them back).

`--mode post` (after `sfm`) reads `sparse/0`, records the registration ratio the
mapper achieved plus mean track length and reprojection error in
`scene_qc.json`, and writes `train_views.txt`: registered views with at least
`--min_observations` triangulated points and sharpness above half the median.
Scenes below `--min_registration_ratio` (default 0.6) are flagged
`low_registration` and skipped by the batch driver before training.

Frames are only removed before SfM when they are clearly unusable — sequential
matching relies on temporal continuity, so thinning stays even and dense.
Anything more aggressive happens at the `views` stage, where a frame is excluded
from *training* while its neighbours still support the pose graph.

`train_views.txt` is consumed by a small hook added to the 2DGS checkout
(`scene/dataset_readers.py: filterExtrinsicsByTrainViews`) which filters the
COLMAP extrinsics by that list; without the file, behaviour is unchanged.

## Colour normalisation

The captures are hand-held phone videos, so the camera re-decides its auto white
balance while it orbits the plant: the same leaf is greenish in one frame and
bluish two seconds later. SIFT does not care, but 2DGS averages all views into one
radiance field, so the drift becomes washed-out gaussians and a mesh whose vertex
colours change with the viewing side.

`color_normalize.py` (stage `color`, between `filter` and `sfm`, so the corrected
frames reach `images/` through the undistortion) gives each frame one per-channel
gain in linear light, chosen so the frame's R/G and B/G ratios match a reference —
the per-channel median over the whole sequence, measured as a geometric mean over
unclipped, well-exposed pixels of a 512-px downscale. That is a von Kries diagonal
correction: monotone, so no detail is lost, and constant over the frame, so it
cannot introduce an inconsistency of its own. Frames are rewritten in place
through a temporary file; `color_stats.json` records the reference, every frame's
gain and the before/after spread. Re-running is a no-op in effect (a normalised
sequence fits gains of ~1.00).

Measured on the SfM tracks of `03312026/IMG_7811` — 20 k points seen from ≥ 3
views, spread of the same point's observed colour across those views, in stops:

| correction | luminance | R/G cast | B/G cast |
| --- | --- | --- | --- |
| none | 0.261 | 0.0785 | 0.153 |
| chroma only (the default) | 0.261 | **0.0584** | **0.122** |
| chroma + `--exposure global` | 0.266 | 0.0591 | 0.122 |
| chroma + `--exposure highpass` | 0.268 | 0.0590 | 0.122 |

Two things that table decides:

- Fixing the cast is worth 20–26 %, and the fitted blue gain spans 0.62–1.19 over
  that one clip, i.e. the drift is large and real.
- Normalising *brightness* on top makes consistency **worse**, so `--exposure` is
  `none` by default. A frame's brightness statistics move mostly with what is in
  frame — more dark soil, more lit foliage — not with the camera, so matching them
  corrects real content. The same reasoning is why the estimator is a geometric
  mean rather than a median or a percentile pair: on a bimodal frame (dark floor,
  lit plant) a small camera move flips which mode the median sits in and the
  estimate jumps a quarter of a stop with the camera unchanged. An earlier
  low/high percentile version of this pass measured a 0.24-stop "cast spread" that
  was almost entirely content, and gained only 8 % on the track metric.

Beyond that, no attempt is made to separate camera drift from content change:
statistics use unclipped, well-exposed pixels only, and the gains are
median-filtered over `--color_smooth_window` (5) frames, which drops single-frame
spikes while keeping the step of a genuine AWB switch. Gains are clamped to
[0.5, 2].

Each scene is normalised to its own median, so two dates of the same plant can
still differ. For a time series that has to be comparable, point every scene at
one reference: `--color_reference recon/03312026/IMG_7811/color_stats.json`
(the driver passes it through as `--reference_json`).

`--no_color` skips the stage; `color_normalize.py -s <scene> --dry_run` measures a
scene without touching it, and `--frames_dir images` fixes a scene whose SfM has
already run (`input/` is no longer what 2DGS reads at that point).

## SfM: what the glomap path actually does

`sfm_pycolmap.py` chains the glomap flow through the pycolmap bindings and lands
it in exactly the layout the vendored `convert.py` would produce
(`distorted/database.db` → `distorted/sparse/0` → undistorted `images/` +
`sparse/0`), so `train.py` needs no change:

1. `extract_features` — SIFT, long side capped by `--max_image_size` (2000), at
   most 8192 features per image.
2. `match_sequential` — the frames are a continuous take, so matching is
   sequential: frame *i* against *i+1 … i+overlap* (`--overlap 15`) plus
   `quadratic_overlap`, one to two orders of magnitude cheaper than exhaustive.
   Closing the loop where the orbit returns to its start needs loop detection,
   which needs a vocabulary tree (`--vocab_tree_path`, absent on this machine, so
   off by default); the sequential window has been enough in practice (60/60 and
   141/141 frames registered). Scenes that still fail can be re-run with
   `--matcher exhaustive`, realistic up to ~200 frames.
3. `global_mapping` — glomap's global mapper (rotation averaging → global
   translation → triangulation → BA). Faster than `--mapper incremental` and less
   prone to drift; the reconstruction with the most registered images wins, and
   `extract_colors_for_all_images` runs afterwards because the global mapper
   leaves point colours empty and 2DGS initialises gaussian colour from them.
4. `undistort_images` → `images/` + `sparse/0`, and `sfm_stats.json` records
   registered frames, point count and reprojection error.

## S3 upload

Write access to `s3://img-gen/experiments/tianhang/demeter_result/` is verified
(cp / ls / rm). Nothing is uploaded unless `--s3_dest` is given, and the layout
mirrors `recon/` so several nodes can share one destination:

```
<s3_dest>/
├── recon/<date>/<video>/                          e.g. 03312026/IMG_7811
│   ├── train/ours_14500/fuse_decimated.ply        final mesh, vertex colours, ≤1.5 M faces
│   ├── sparse/0/{cameras,images,points3D,rigs,frames}.bin + points3D.ply
│   ├── train_views.txt                            views that were trained on
│   ├── scene_qc.json / sfm_stats.json             registration, reprojection error
│   ├── frame_quality.json / color_stats.json      per-frame metrics and colour gains
│   ├── cameras.json / cfg_args                    2DGS camera export + training args
│   └── point_cloud/iteration_14500/point_cloud.ply    only with --upload_what mesh+gaussians
├── manifest/manifest.json | manifest_shard<I>of<N>.json
└── code/                                          these scripts (optional)
```

One scene at `--upload_what mesh` is 13 objects / 51.6 MiB (39 MB of that the
mesh), so ~10 GB for 199 videos; `mesh+gaussians` adds 0.4–1 GB per scene (~90 GB+
in total).

```bash
DST=s3://img-gen/experiments/tianhang/demeter_result

# upload as part of the batch (each scene goes up as soon as its mesh exists)
python batch_demeter.py --gpus 0,1,2,3,4,5,6,7 --jobs_per_gpu 2 --s3_dest $DST --upload_what mesh

# upload afterwards, or add the gaussians to what is already there
python batch_demeter.py --stages upload --s3_dest $DST --upload_what mesh
python batch_demeter.py --stages upload --s3_dest $DST --upload_what mesh+gaussians --force

# by hand, equivalent to --upload_what mesh
conductor s3 cp recon $DST/recon --recursive --only-show-errors \
    --exclude "*" --include "*fuse_decimated.ply" --include "*sparse/0/*" \
    --include "*scene_qc.json" --include "*sfm_stats.json" --include "*frame_quality.json" \
    --include "*color_stats.json" --include "*train_views.txt" \
    --include "*cameras.json" --include "*cfg_args" --exclude "*distorted*"

# keep a copy of the code next to the results
conductor s3 cp . $DST/code --recursive --only-show-errors --exclude "*" \
    --include "*.py" --include "*.md" --include "x11_stubs/*.c" --include "x11_stubs/*.sh"

conductor s3 ls --recursive --human-readable --summarize $DST/recon | tail -5
conductor s3 rm --recursive $DST/recon/03312026/IMG_7811     # drop one scene
```

`conductor s3` is a wrapper around `aws s3` (`--s3_cli aws` switches to the real
thing). `--include` / `--exclude` are applied in order with later rules winning,
and `*` matches across `/` — which is why `*sparse/0/*` also catches
`distorted/sparse/0` and needs the trailing `--exclude "*distorted*"`.

## Two hard-coded things in the vendored `train.py`

`train.py:243` sets `args.model_path = args.source_path.replace('_image', '_output')`
and `train.py:253` passes `saving_iterations = [14500]`:

- `-m` is ignored, so outputs always land in the scene directory; keep `_image`
  out of `--out_root` (the driver errors out if it sees it).
- a checkpoint exists only at iteration 14500, so `--iterations` must be
  > 14500 (default 15000) and the mesh always ends up in
  `train/ours_14500/fuse_decimated.ply`.

## GPU note on SfM

The PyPI `pycolmap` wheels are built without CUDA (`pycolmap.has_cuda == False`),
so SIFT extraction and matching run on CPU; `--use_gpu` warns and falls back.
Throughput comes from running many scenes at once. If SfM becomes the
bottleneck, build COLMAP from source (`/mnt/task_runtime/colmap`) with
`-DCUDA_ENABLED=ON` for GPU SIFT — the same `global_mapper` (glomap) path is
available there as `colmap global_mapper`.

## open3d in a container with no X11

`open3d/cpu/pybind*.so` has `libX11.so.6` and `libXext.so.6` in its `DT_NEEDED`
even though the headless API never touches a display, and NVIDIA's
`libGLX.so.0` pulls in a dozen Xlib internals on top. `x11_stubs/` builds two
symbol-only shared libraries covering exactly those references (each entry point
aborts with a message if it is ever really called) and registers them through
`/etc/ld.so.conf.d/open3d-x11-stub.conf` + `ldconfig`. TSDF integration, mesh
cleanup, quadric decimation and PLY IO were all smoke-tested through the stubs;
only the visualiser is out of reach.

`render.py --unbounded` uses `mesh.as_open3d`, which trimesh dropped in 4.x, so
that path is broken with the installed trimesh 5.0.0 — the bounded TSDF used
here is unaffected.
