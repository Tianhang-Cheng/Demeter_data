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
| `sfm_pycolmap.py` | frames -> camera poses through the `pycolmap` bindings, glomap-style global mapper |
| `x11_stubs/` | libX11/libXext loader stubs so `import open3d` works without a display |
| `readme.md` | copy-pasteable commands for every stage, plus the S3 upload |

## Stages

| # | stage | where | output |
| --- | --- | --- | --- |
| 1 | `extract` | `<gs_dir>/extract_frames.py` | `<scene>/input/*.png` |
| 2 | `filter` | `filter_frames.py --mode pre` | thinned `input/`, `input_rejected/`, `frame_quality.json` |
| 3 | `sfm` | `sfm_pycolmap.py` | `<scene>/images/`, `<scene>/sparse/0/`, `sfm_stats.json` |
| 4 | `views` | `filter_frames.py --mode post` | `train_views.txt`, `scene_qc.json` |
| 5 | `train` | `<gs_dir>/train.py` | `point_cloud/iteration_14500/point_cloud.ply` |
| 6 | `mesh` | `<gs_dir>/render.py` | `train/ours_14500/fuse_decimated.ply` |

Stages 1–4 are CPU bound and run in a CPU pool; 5–6 run in a GPU pool where each
worker pins one CUDA device. Videos flow from the CPU pool into the GPU pool as
they finish, so SfM of later videos overlaps training of earlier ones.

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
python batch_demeter.py --stages extract,filter,sfm,views --sfm_workers 10 --sfm_threads 8
python batch_demeter.py --stages train,mesh --gpus 0,1,2,3,4,5,6,7 --jobs_per_gpu 2
```

One video verified end to end (`IMG_7811`, 60 frames, `--mesh_res 512`, one GPU):
extract 83 s, filter 3 s, sfm 54 s, views 0.4 s, train 527 s, mesh 40 s; 60/60
frames registered at 0.26 px reprojection error, 1.5 M-triangle mesh. At 500
frames expect ~10-20 min of CPU work and ~25-35 min of GPU work per video, and
2-3 GB on disk per scene (`point_cloud.ply` dominates).

Per-video status lands in `recon/manifest.json`; each stage's stdout goes to
`<scene>/logs/<stage>.log`. Re-running skips finished stages, so an interrupted
batch continues where it stopped (`--force` redoes them).

Keep `sfm_workers * sfm_threads` at or below the core count (88 here).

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
