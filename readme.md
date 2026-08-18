# Demeter data → 2DGS 重建

199 个温室大豆 video → 每个 video 一份带位姿的稀疏重建 + 一份 mesh。
代码都在本目录（`/mnt/task_runtime/Demeter_data`），
`/mnt/task_runtime/Demeter/third_party/2d-gaussian-splatting` 只当库用
（`extract_frames.py` / `train.py` / `render.py`；它自带的 `convert.py`、`batch.py`
是 Windows 专用，不用）。

每个 video 8 个阶段，`batch_demeter.py` 串起来：

```
extract → filter → color → sfm → views │ train → mesh │ upload
└────────────── CPU 池 ─────────────┘ └─ GPU 池 ─┘ └ 网络（可选）
```

| 文件 | 作用 |
| --- | --- |
| `batch_demeter.py` | 批量驱动：断点续跑、CPU/GPU 池重叠、多 node 分片、进度显示 |
| `filter_frames.py` | 挑帧（`--mode pre`）/ 选训练视角（`--mode post`） |
| `color_normalize.py` | 统一全部帧的白平衡，消掉手机 AWB 漂移 |
| `sfm_pycolmap.py` | frames → 位姿（pycolmap bindings + glomap 全局 mapper） |
| `x11_stubs/` | 没有 X11 的容器里让 open3d 能 import（mesh 阶段要） |
| **`PIPELINE.md`** | **参数、实测数据、为什么这么做、踩过的坑 —— 细节都在这里** |

# 准备（一次性）

```bash
# 数据
hf download TianhangCheng7/GreenhouseSoybeanVideo2026 --repo-type dataset \
    --local-dir /mnt/task_runtime/Demeter_data/data --max-workers 8

# SfM。CPU 版就够用 —— 装 CUDA 版只有 GPU SIFT 的收益（33 s → 约 10 s），
#   mapper 一点没快（同一数据库实测 29.0 min vs 29.8 min，在噪声内），原因见下面。
pip install pycolmap
#   想要 CUDA 版（SIFT 快一点、少一条警告）：
#   conda install -y -c conda-forge 'pycolmap=*=*cuda*'
#     → colmap 4.1.1 (cuda130) + ceres-solver 2.2.0 (gpu build) + suitesparse
#     → cuda130 build 需要 NVIDIA driver ≥ 580（本机 580.82.07 可以）
#   或者 pip install pycolmap-cuda12（PyPI 上的 manylinux CUDA wheel，同样 4.1.1）
python -c "import pycolmap; print(pycolmap.__version__, pycolmap.has_cuda)"

# 2DGS 的 CUDA 扩展（nvcc 12.8 + torch cu128 + A100；--no-build-isolation 必须加）
cd /mnt/task_runtime/Demeter/third_party/2d-gaussian-splatting
TORCH_CUDA_ARCH_LIST=8.0 pip install --no-build-isolation submodules/diff-surfel-rasterization
TORCH_CUDA_ARCH_LIST=8.0 pip install --no-build-isolation submodules/simple-knn

pip install open3d trimesh plyfile scikit-image lpips mediapy tqdm tensorboard opencv-python-headless
bash /mnt/task_runtime/Demeter_data/x11_stubs/build_stubs.sh   # open3d 要的 libX11 stub

# 自检
python -c "import torch, simple_knn._C, diff_surfel_rasterization, open3d, pycolmap; \
print(torch.cuda.is_available(), pycolmap.__version__, pycolmap.has_cuda, open3d.__version__)"
```

## SfM 为什么慢，以及试过的死路

一个 500 帧场景的 mapper 是 30 min（`--sfm_threads 8`），98% 花在三段 Ceres 优化上：

| 阶段 | 耗时 |
| --- | --- |
| feature extraction | 33 s |
| sequential matching | 2.7 min |
| global positioning | 8.8 min |
| iterative bundle adjustment（3 轮） | 12.8 min |
| iterative retriangulation & refinement | 6.8 min |
| undistort | 21 s |

**装预编译的 CUDA 包解决不了**，三个变体全试过，都没有 GPU BA：

| 包 | has_cuda | GPU SIFT | Ceres+cuDSS | CASPAR |
| --- | --- | --- | --- | --- |
| PyPI `pycolmap` 4.1.1 | ✗ | ✗ | ✗ | ✗ |
| PyPI `pycolmap-cuda12` 4.1.1 | ✓ | ✓ | ✗ | ✗ |
| conda-forge `pycolmap` 4.1.1 `cuda130` | ✓ | ✓ | ✗ | ✗ |

两条 GPU BA 路径的报错原文（前者是运行时警告，后者直接抛 `ValueError`）：

```
W global_positioning.cc:393] Requested to use GPU for bundle adjustment, but Ceres
  was compiled without cuDSS support. Falling back to CPU-based sparse solvers.
E bundle_adjustment.cc:326] Caspar BA backend selected but COLMAP was built without
  CASPAR_ENABLED; rebuild with -DCASPAR_ENABLED=ON to use it
```

cuDSS 是 NVIDIA 闭源库，许可不允许打进 manylinux wheel / conda-forge；CASPAR 要 nvcc 编
kernel，也不是默认开关。所以想要 GPU BA 只能自己编 COLMAP（`-DCUDA_ENABLED=ON
-DCASPAR_ENABLED=ON`），**不需要 sudo**，conda-forge 能提供全部编译依赖。
5 秒验证某个 build 有没有 CASPAR，不用跑 30 分钟：

```python
import pycolmap
o = pycolmap.BundleAdjustmentOptions()
o.backend = pycolmap.BundleAdjustmentBackend.CASPAR
pycolmap.create_default_bundle_adjuster(o, pycolmap.BundleAdjustmentConfig(),
                                        pycolmap.Reconstruction())   # 抛错就是没编
```

**调 mapper 参数也别指望**。同一个 500 帧数据库、独占机器、8 线程实测：

| config | 总时间 | 点数 | 重投影误差 | 结论 |
| --- | --- | --- | --- | --- |
| 默认（CPU build） | 29.8 min | 203319 | 0.3344 px | 基线 |
| 默认（CUDA build） | 29.0 min | 203319 | 0.3344 px | 无差别 |
| `keep_max_num_tracks=150k` | 40.9 min | 203325 | 0.3340 px | 上限没生效（tracks 仍是 245618），纯噪声 |
| `ITERATIVE_SCHUR` + `ba_num_iterations=2` + 跳过 retriangulation + `tracks=100k` | 34.0 min | 98942 | 0.3779 px | **更慢且更差** |

两个具体教训：`ITERATIVE_SCHUR`/`SCHUR_JACOBI` 在这个规模上是灾难 —— BA 单轮 257 s → 753 s
（500 相机的直接稀疏 Schur 本来就便宜，迭代解法要跑很多 PCG）；`keep_max_num_tracks` 设 100k
会把点云砍半（203319 → 98942），而 2DGS 是用稀疏点初始化高斯的，等于变相降质。**保持默认。**

还有一件必须知道的事：**这个 mapper 的运行时间方差极大**。`random_seed=-1` 是不确定的，
上表里 `keep_max_num_tracks=150k` 那行做的是和基线完全一样的工作（点数一致），
retriangulation 却从 406 s 变成 1114 s，总时间差 41%。所以单次 A/B 分辨不出 40% 以内的差异，
要么跑多次取中位数，要么换个小场景测。

真正还没试、且值得试的一条：日志末尾 COLMAP 自己在提示

```
W global_pipeline.cc:57] Less than 50% of cameras have prior focal lengths. The global
  mapper depends on reasonably good focal length priors to perform well. Consider running
  'colmap view_graph_calibrator' before 'colmap global_mapper' or providing camera
  calibrations manually.
```

现在的焦距是 COLMAP 按 `1.2 × max_dim` 猜的（960×540 → 1152 px），不是真实先验。
把手机的真实焦距喂进去（或先跑 `view_graph_calibrator`）有可能同时改善收敛速度和质量。

两条不要走的弯路：

- **别去编 `glomap/`**。那个 checkout 是 `1.2.0`，它自己 README 第一行写着 `[DEPRECATED] ...
  has been fully migrated to COLMAP, where GLOMAP functionality is exposed as the "global"
  mapper` —— `sfm_pycolmap.py --mapper global` 调的就是它的后继者，而且是更新的版本。
  README 里 "1-2 orders of magnitude faster" 的对比对象是 COLMAP 的 **incremental** mapper，
  不是我们现在跑的东西。
- **别指望"升级 colmap"**。`pip index versions pycolmap` → `LATEST: 4.1.1`，已经是最新。
  慢是编译选项问题，见上面。
- **别把 `--sfm_workers` 开太大**。mapper 是内存带宽瓶颈，不是纯算力瓶颈：8 路并发
  （每路 8 线程，88 核）时，独占只要 6.4 min 的 global positioning 被拖到 28 min 还没结束。
  并发数往上加是次线性的，测过再定。

# 批量跑

```bash
cd /mnt/task_runtime/Demeter_data
DST=s3://img-gen/experiments/tianhang/demeter_result

python batch_demeter.py --dry_run                    # 只看计划，不动手
python batch_demeter.py --videos IMG_7811 --gpus 0   # 冒烟：单个 video 全流程
python batch_demeter.py --plants 1 --gpus 0,1 --jobs_per_gpu 2   # 一株植物的整个时间序列

# 全量（88 核 / 8×A100-80G），每个场景 mesh 一出来就传 S3
python batch_demeter.py --gpus 0,1,2,3,4,5,6,7 --jobs_per_gpu 2 \
    --sfm_workers 10 --sfm_threads 8 --target_frames 500 \
    --s3_dest $DST --upload_what mesh

# 或者分两趟：CPU 活先干完，再排 GPU + 上传
python batch_demeter.py --stages extract,filter,color,sfm,views --sfm_workers 10 --sfm_threads 8
python batch_demeter.py --stages train,mesh,upload --gpus 0,1,2,3,4,5,6,7 --jobs_per_gpu 2 --s3_dest $DST


cd /mnt/task_runtime/Demeter_data && OMP_NUM_THREADS=8 JOBS_PER_GPU=1 SFM_WORKERS=6 ./run.sh
```

# 断点续跑

中途断了直接重跑同一条命令：每个阶段按输出文件判断做完没有，做完的自动跳过
（`--force` 才重做）。判据：

| 阶段 | 做完的标志 |
| --- | --- |
| extract | `input/` + `input_rejected/` 帧数 ≥ 0.9 × 时长×fps |
| filter | `frame_quality.json` |
| color | `color_stats.json` |
| sfm | `sparse/0/points3D.bin` |
| views | `train_views.txt` |
| train | `point_cloud/iteration_14500/point_cloud.ply` |
| mesh | `train/ours_14500/fuse_decimated.ply` |
| upload | `.uploaded` 标记 |

粒度是**阶段级**：sfm 跑到 40 min 被杀就得从头再跑（mapper 内部不存 checkpoint），
train 同理（只有 14500 一个 checkpoint）。`color` 和 `upload` 随时打断都安全
（前者逐帧写临时文件再原子替换，后者重传即覆盖）。
extract 被打断最危险 —— 缺的是片尾的帧，相机绕不完一圈，可后面每个阶段都会照跑成功，
所以专门核对帧数，不够就报 `failed: incomplete extraction`，
`--reextract_incomplete` 才会重建（会删掉基于坏帧的位姿 / 高斯 / mesh）。
两种续跑查不出来、要 `--videos <stem> --force` 单独重做的情况：写输出文件时被杀
（文件在但是截断的）、以及 `filter_frames.py --restore` 之后（`color_stats.json`
还在，颜色阶段会被跳过）。细节见 `PIPELINE.md` 的 *Resuming an interrupted run*。

# 单个 video 手动跑一遍

以 `03312026/IMG_7811` 为例，`$SCENE` 就是 2DGS 的 `-s` 目录：

```bash
cd /mnt/task_runtime/Demeter_data
PY=/miniforge/envs/3.10.11/bin/python
GS=/mnt/task_runtime/Demeter/third_party/2d-gaussian-splatting
SCENE=/mnt/task_runtime/Demeter_data/recon/03312026/IMG_7811

# 1. 抽帧：6 fps + 半分辨率 → $SCENE/input/*.png
$PY $GS/extract_frames.py --video_path data/03312026/IMG_7811.MOV \
    --output_dir $SCENE/input --target_fps 6.0 --scale_ratio 0.5 --img_ext png

# 2. 质检挑帧：清晰度 / 亮度 / 高光暗部 / 帧差 → 留 500 帧，其余挪进 input_rejected/
$PY filter_frames.py -s $SCENE --mode pre --target_frames 500 --sharpness_ratio 0.35 --min_diff 1.0
#    反悔：$PY filter_frames.py -s $SCENE --restore（之后记得删 color_stats.json）

# 3. 统一白平衡：原地重写 input/，报告写到 $SCENE/color_stats.json
$PY color_normalize.py -s $SCENE
#    只想先看看漂移多大：加 --dry_run（不动帧）

# 4. SfM：顺序匹配 + glomap 全局 mapper → $SCENE/{images,sparse/0}
$PY sfm_pycolmap.py -s $SCENE --mapper global --matcher sequential --overlap 15 \
    --num_threads 16 --max_image_size 2000

# 5. 按配准结果挑训练视角 → $SCENE/train_views.txt + scene_qc.json
$PY filter_frames.py -s $SCENE --mode post --min_registration_ratio 0.6 --min_observations 30

# 6. 训 2DGS（checkpoint 只在 14500 存，所以 --iterations 必须 > 14500）
$PY $GS/train.py -s $SCENE --iterations 15000 --quiet

# 7. TSDF 融合出 mesh → $SCENE/train/ours_14500/fuse_decimated.ply
$PY $GS/render.py -s $SCENE -m $SCENE --iteration 14500 --skip_train --skip_test \
    --mesh_res 1024 --depth_trunc 5.0 --num_cluster 50 --quiet
```

# 检查结果

```bash
# 哪些 video 没训成
python -c "
import json
rows = json.load(open('recon/manifest.json'))
bad = [r for r in rows if r['status'].get('train') != 'done']
print(len(rows), 'scenes,', len(bad), 'not trained')
for r in bad: print(r['scene'], r['registration_ratio'], r['status'])
"

# 单场景的质检数字
cat recon/03312026/IMG_7811/scene_qc.json      # 配准率、重投影误差、结论
cat recon/03312026/IMG_7811/sfm_stats.json     # 配准帧数、点数
python -c "
import json; r = json.load(open('recon/03312026/IMG_7811/color_stats.json'))
print(r['spread_before'], r['gain_range'])     # 原本白平衡飘多少、每个通道修了多少
"
```

# 几个必须知道的坑

- `train.py` 忽略 `-m`（`model_path` 由 `source_path` 推），输出永远落在场景目录里；
  `--out_root` 路径不能出现 `_image`（脚本会报错拦住）。checkpoint 写死在 14500。
- `color` 阶段原地改 `input/`；重跑无害（已归一化的帧算出来的 gain ≈ 1.00），
  但 `--restore` 之后要删掉 `color_stats.json` 才会重算。
- pycolmap wheel 不带 CUDA，SIFT 全在 CPU 上；要 GPU SfM 得从
  `/mnt/task_runtime/colmap` 源码编 `-DCUDA_ENABLED=ON`。
- open3d 靠 `x11_stubs` 才能 import，只能用无窗口 API；`render.py --unbounded`
  依赖 trimesh 已经删掉的 `mesh.as_open3d`，用默认的有界 TSDF 就行。
- 同一个场景目录别同时开两个进程（`--force` 会 rmtree 掉 `sparse/`、`images/`）。

其余细节（S3 目录格式与手工上传命令、glomap 每一步在干什么、颜色矫正的实测对比、
进度显示的全部开关、fps / 帧数是怎么定的）都在 `PIPELINE.md`。
