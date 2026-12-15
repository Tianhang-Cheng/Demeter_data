# 2DGS 批量重建（旧流程）

MILo 流程见根目录 [README](../README.md)。本文档保留原 COLMAP / GLOMAP + 2DGS + TSDF 的批量流程，它的 mesh 也可以接 AprilTag 对齐（见 README「AprilTag 对齐」）。

```text
视频 → 抽帧 → 质量筛帧 → 色彩归一化 → COLMAP / GLOMAP SfM
     → 训练视角筛选 → 2DGS 训练 → TSDF mesh
```

批量驱动 `scripts/reconstruction/batch_demeter.py` 分八个阶段，支持断点续跑、CPU / GPU 池重叠、多节点分片：

```text
extract → filter → color → sfm → views │ train → mesh │ upload
└────────────── CPU 池 ─────────────┘ └─ GPU 池 ─┘ └ 网络（可选）
```

下文路径来自原 Linux 环境：项目在 `/mnt/task_runtime/Demeter_data`，2DGS 在 `/mnt/task_runtime/Demeter/third_party/2d-gaussian-splatting`，Python 是 `/miniforge/envs/3.10.11/bin/python`。换机器时按实际情况修改。2DGS 不在本仓库中，需要另外 clone。

## 准备（一次性）

```bash
# 数据
hf download TianhangCheng7/GreenhouseSoybeanVideo2026 --repo-type dataset \
    --local-dir /mnt/task_runtime/Demeter_data/data --max-workers 8

# SfM。CPU 版就够用 —— 装 CUDA 版只有 GPU SIFT 的收益（33 s → 约 10 s），
#   mapper 一点没快（同一数据库实测 29.0 min vs 29.8 min，在噪声内）。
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
cd /mnt/task_runtime/Demeter_data

pip install open3d trimesh plyfile scikit-image lpips mediapy tqdm tensorboard opencv-python-headless
bash /mnt/task_runtime/Demeter_data/x11_stubs/build_stubs.sh   # open3d 要的 libX11 stub

# 自检
python -c "import torch, simple_knn._C, diff_surfel_rasterization, open3d, pycolmap; \
print(torch.cuda.is_available(), pycolmap.__version__, pycolmap.has_cuda, open3d.__version__)"
```

## 批量跑

```bash
cd /mnt/task_runtime/Demeter_data
DST=s3://img-gen/experiments/tianhang/demeter_result

python scripts/reconstruction/batch_demeter.py --dry_run                    # 只看计划，不动手
python scripts/reconstruction/batch_demeter.py --videos IMG_7811 --gpus 0 --stages extract,filter,color,sfm,views,train,mesh   # 冒烟：单个 video 全流程
python scripts/reconstruction/batch_demeter.py --plants 1 --gpus 0,1 --jobs_per_gpu 2 --stages extract,filter,color,sfm,views,train,mesh   # 一株植物的整个时间序列

# 全量（88 核 / 8×A100-80G），每个场景 mesh 一出来就传 S3
python scripts/reconstruction/batch_demeter.py --gpus 0,1,2,3,4,5,6,7 --jobs_per_gpu 2 \
    --sfm_workers 10 --sfm_threads 8 --target_frames 500 \
    --s3_dest $DST --upload_what mesh

# 或者分两趟：CPU 活先干完，再排 GPU + 上传
python scripts/reconstruction/batch_demeter.py --stages extract,filter,color,sfm,views --sfm_workers 10 --sfm_threads 8
python scripts/reconstruction/batch_demeter.py --stages train,mesh,upload --gpus 0,1,2,3,4,5,6,7 --jobs_per_gpu 2 --s3_dest $DST


cd /mnt/task_runtime/Demeter_data && OMP_NUM_THREADS=8 JOBS_PER_GPU=1 SFM_WORKERS=6 scripts/reconstruction/run_batch.sh
```
Linux 推荐通过 `scripts/reconstruction/run_batch.sh` 启动，它会停止旧任务再断点续跑，并防止重复启动。默认配置包含 S3 上传；只需要本地结果时设置 `S3_DEST=`。`scripts/reconstruction/run_batch.sh --wipe` 会删除 `OUT_ROOT` 下的重建结果，正常续跑无需使用。

```bash
S3_DEST= GPUS=0 JOBS_PER_GPU=1 scripts/reconstruction/run_batch.sh -- --videos IMG_7811
scripts/reconstruction/run_batch.sh status
scripts/reconstruction/run_batch.sh stop
```
## 单个 video 手动跑一遍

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
$PY scripts/reconstruction/filter_frames.py -s $SCENE --mode pre --target_frames 500 --sharpness_ratio 0.35 --min_diff 1.0
#    反悔：$PY scripts/reconstruction/filter_frames.py -s $SCENE --restore（之后记得删 color_stats.json）

# 3. 统一白平衡：原地重写 input/，报告写到 $SCENE/color_stats.json
$PY scripts/reconstruction/color_normalize.py -s $SCENE
#    只想先看看漂移多大：加 --dry_run（不动帧）

# 4. SfM：顺序匹配 + glomap 全局 mapper → $SCENE/{images,sparse/0}
$PY scripts/reconstruction/sfm_pycolmap.py -s $SCENE --mapper global --matcher sequential --overlap 15 \
    --num_threads 16 --max_image_size 2000

# 5. 按配准结果挑训练视角 → $SCENE/train_views.txt + scene_qc.json
$PY scripts/reconstruction/filter_frames.py -s $SCENE --mode post --min_registration_ratio 0.6 --min_observations 30

# 6. 训 2DGS（checkpoint 只在 14500 存，所以 --iterations 必须 > 14500）
$PY $GS/train.py -s $SCENE --iterations 15000 --quiet

# 7. TSDF 融合出 mesh → $SCENE/train/ours_14500/fuse_decimated.ply
$PY $GS/render.py -s $SCENE -m $SCENE --iteration 14500 --skip_train --skip_test \
    --mesh_res 1024 --depth_trunc 5.0 --num_cluster 50 --quiet
```

## 检查结果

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

