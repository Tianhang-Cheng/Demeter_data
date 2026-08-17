# Demeter data → 2DGS 重建

199 个温室大豆 video → 每个 video 一份带位姿的稀疏重建 + 一份 mesh。
处理代码全部在本目录（`/mnt/task_runtime/Demeter_data`），
`/mnt/task_runtime/Demeter/third_party/2d-gaussian-splatting` 只当库用
（`extract_frames.py` / `train.py` / `render.py`），它自带的 `convert.py`、`batch.py`
是 Windows 专用（调 `COLMAP.bat`、硬编码 `G:/`），不用。

| 文件 | 作用 |
| --- | --- |
| `batch_demeter.py` | 批量驱动，按 `data/correspondence.csv` 顺序跑所有 video 的 6 个阶段 |
| `filter_frames.py` | CPU 质检：`--mode pre` 挑帧，`--mode post` 生成 `train_views.txt` |
| `sfm_pycolmap.py` | frames → 位姿（pycolmap bindings，glomap 全局 mapper） |
| `x11_stubs/` | 让 open3d 在没有 X11 的容器里能 import（mesh 阶段需要） |
| `PIPELINE.md` | 各阶段参数、质检策略、踩坑细节 |

流水线：`extract → filter(pre) → sfm(glomap) → views(post) → train → mesh`
前 4 步 CPU、后 2 步 GPU；批量脚本里 CPU 池的 video 一做完就丢给 GPU 池，两边重叠跑。

# download data

```bash
hf download TianhangCheng7/GreenhouseSoybeanVideo2026 \
    --repo-type dataset \
    --local-dir /mnt/task_runtime/Demeter_data/data \
    --max-workers 8
```

# 环境准备（一次性）

```bash
# 1. SfM：这台机器没有 colmap 可执行文件，apt / conda 都被代理挡了 → 用 pycolmap wheel
pip install pycolmap                      # 4.1.1，CPU-only（has_cuda == False）

# 2. 2DGS 的 CUDA 扩展（nvcc 12.8 + torch 2.7.0+cu128 + A100 = sm80）
#    必须加 --no-build-isolation，否则 build 环境里没有 torch，取 requirements 就失败
cd /mnt/task_runtime/Demeter/third_party/2d-gaussian-splatting
TORCH_CUDA_ARCH_LIST=8.0 pip install --no-build-isolation submodules/diff-surfel-rasterization
TORCH_CUDA_ARCH_LIST=8.0 pip install --no-build-isolation submodules/simple-knn

# 3. python 依赖
pip install open3d trimesh plyfile scikit-image lpips mediapy tqdm tensorboard opencv-python-headless

# 4. open3d 必须能 dlopen libX11 / libXext，容器里没有也装不了
#    → 编两个只带符号的 stub 注册给动态链接器（脚本末尾会自检 open3d 能否 import）
bash /mnt/task_runtime/Demeter_data/x11_stubs/build_stubs.sh

# 自检
python -c "import torch, simple_knn._C, diff_surfel_rasterization, open3d, pycolmap; \
print(torch.cuda.is_available(), pycolmap.__version__, open3d.__version__)"
```

`extract_frames.py` 用 OpenCV 解 `.MOV`，不需要 ffmpeg。
`simple_knn.cu` 已补 `#include <float.h>`（CUDA 12.8 不再间接带进 `FLT_MAX`）。

# 单个 video 手动跑一遍（含 glomap 匹配）

以 `03312026/IMG_7811` 为例，`$SCENE` 就是 2DGS 的 `-s` 目录：

```bash
cd /mnt/task_runtime/Demeter_data
PY=/miniforge/envs/3.10.11/bin/python
GS=/mnt/task_runtime/Demeter/third_party/2d-gaussian-splatting
SCENE=/mnt/task_runtime/Demeter_data/recon/03312026/IMG_7811

# 1. 抽帧：6 fps + 半分辨率 → $SCENE/input/*.png
$PY $GS/extract_frames.py \
    --video_path /mnt/task_runtime/Demeter_data/data/03312026/IMG_7811.MOV \
    --output_dir $SCENE/input --target_fps 6.0 --scale_ratio 0.5 --img_ext png

# 2. 质检挑帧：清晰度 / 亮度 / 高光暗部 / 相邻帧差 → 留 500 帧，删掉的挪进 input_rejected/
$PY filter_frames.py -s $SCENE --mode pre \
    --target_frames 500 --sharpness_ratio 0.35 --min_diff 1.0 --workers 8
# 反悔：$PY filter_frames.py -s $SCENE --restore

# 3. SfM：顺序匹配 + glomap 全局 mapper → $SCENE/{images,sparse/0}
$PY sfm_pycolmap.py -s $SCENE \
    --mapper global --matcher sequential --overlap 15 \
    --num_threads 16 --max_image_size 2000

# 4. 用配准结果生成训练视角白名单 → $SCENE/train_views.txt + scene_qc.json
$PY filter_frames.py -s $SCENE --mode post \
    --min_registration_ratio 0.6 --min_observations 30 --train_sharpness_ratio 0.5

# 5. 训练 2DGS（checkpoint 只在 14500 存，所以 --iterations 必须 > 14500）
$PY $GS/train.py -s $SCENE --iterations 15000 --quiet
#   → $SCENE/point_cloud/iteration_14500/point_cloud.ply

# 6. TSDF 融合出 mesh
$PY $GS/render.py -s $SCENE -m $SCENE --iteration 14500 \
    --skip_train --skip_test --mesh_res 1024 --depth_trunc 5.0 --num_cluster 50 --quiet
#   → $SCENE/train/ours_14500/fuse_decimated.ply
```

## glomap 匹配这步到底在做什么

`sfm_pycolmap.py` 把 glomap 的流程用 pycolmap bindings 串起来，落盘格式和 2DGS 自带
`convert.py` 完全一致（`distorted/database.db` → `distorted/sparse/0` → undistort 成
`images/` + `sparse/0`），所以 `train.py` 不用改：

1. `extract_features`：SIFT，最长边压到 `--max_image_size 2000`，每图最多 8192 个特征。
   PyPI 的 pycolmap 是 CPU build（`has_cuda == False`），给 `--use_gpu` 会警告并退回 CPU。
2. `match_sequential`：video 是连拍的，所以走**顺序匹配**，窗口 `--overlap 15`
   （第 i 帧和 i+1…i+15 匹配）+ `quadratic_overlap`，比 exhaustive 快一两个数量级。
   相机绕植物转回起点的闭环要靠 loop detection，需要 vocab tree：
   `--vocab_tree_path xxx.bin` 才会开（本机没有该文件，默认关；顺序窗口已经够用，
   实测 60/60 帧全配准）。个别配不上的场景再单独 `--matcher exhaustive`（慢，帧数 ≤ 200 才现实）。
3. `global_mapping`：glomap 的全局 mapper（旋转平均 → 全局平移 → 三角化 → BA），
   比 `--mapper incremental` 快且不易漂移；取 `num_reg_images()` 最大的 reconstruction，
   之后补一次 `extract_colors_for_all_images` —— 全局 mapper 不填点颜色，而 2DGS 用点云颜色初始化高斯。
4. `undistort_images` 出 `images/` + `sparse/0`，`sfm_stats.json` 记配准帧数 / 点数 / 重投影误差。

`--mode post` 再读 `sparse/0`，把配准率、平均 track 长度、重投影误差写进 `scene_qc.json`，
并把「已配准 + 观测数 ≥ 30 + 清晰度高于中位数一半」的帧写进 `train_views.txt`。
2DGS 侧只加了一个 hook（`scene/dataset_readers.py: filterExtrinsicsByTrainViews`）：
有这个文件就只训练列出的视角，没有就全用。配准率 < 0.6 的场景标 `low_registration`，
批量脚本会直接跳过它的训练。

# 批量跑 199 个 video

```bash
cd /mnt/task_runtime/Demeter_data

# 先看计划，不动手
python batch_demeter.py --dry_run

# 冒烟：单个 video 全流程
python batch_demeter.py --videos IMG_7811 --gpus 0 --sfm_workers 1 --sfm_threads 16

# 一株植物的整个时间序列（这就是 csv 顺序的意义）
python batch_demeter.py --plants 1 --gpus 0,1 --jobs_per_gpu 2

# 全量，CPU / GPU 重叠跑（这台机器 88 核 / 8×A100-80G）
python batch_demeter.py --gpus 0,1,2,3,4,5,6,7 --jobs_per_gpu 2 \
    --sfm_workers 10 --sfm_threads 8 --target_frames 500

# 或分两趟：CPU 活先干完，再排 GPU
python batch_demeter.py --stages extract,filter,sfm,views --sfm_workers 10 --sfm_threads 8
python batch_demeter.py --stages train,mesh --gpus 0,1,2,3,4,5,6,7 --jobs_per_gpu 2
```

- 顺序：默认 `--order csv`，按 `data/correspondence.csv` 一行行走（plant 1 的 03/31、04/01、
  04/06…，然后 plant 2），同一株的时间序列连着出结果。csv 里没列的 20 个 video 排在最后
  （`--csv_only` 跳过它们，`--order date` 则完全按日期目录走）。
- 子集：`--plants 1,2,3`、`--dates 03312026`、`--videos IMG_7811`、`--limit N`。
- 断点续跑：已完成的阶段自动跳过，`--force` 才重做。各阶段 stdout 在
  `<scene>/logs/<stage>.log`，总状态在 `recon/manifest.json`。
- 并发：保证 `sfm_workers * sfm_threads ≤ 88`；`--jobs_per_gpu 2` 时 80G 显存够。

实测（`IMG_7811`，60 帧 / mesh_res 512 / 单卡，全流程跑通）：
extract 83 s、filter 3 s、sfm 54 s、views 0.4 s、train 527 s、mesh 40 s；
配准 60/60，重投影误差 0.26 px，mesh 1.5 M 面 41 MB。
按 500 帧外推：CPU 段约 10–20 min/video（10 路并发 ≈ 4–7 h 走完 199 个），
GPU 段约 25–35 min/video（16 路并发 ≈ 6–7 h）。
磁盘 2–3 GB/video（`point_cloud.ply` 最占地，60 帧就 427 MB），全量约 400–600 GB，`/mnt` 还有 4.4 T。

# 检查结果

```bash
cd /mnt/task_runtime/Demeter_data

# 全局：哪些 video 没训成
python -c "
import json
rows = json.load(open('recon/manifest.json'))
bad = [r for r in rows if r['status'].get('train') != 'done']
print(len(rows), 'scenes,', len(bad), 'not trained')
for r in bad: print(r['scene'], r['registration_ratio'], r['status'])
"

# 单场景的质检数字
cat recon/03312026/IMG_7811/scene_qc.json
cat recon/03312026/IMG_7811/sfm_stats.json
head -3 recon/03312026/IMG_7811/train_views.txt
```

# 上传 S3

写权限已验证：`s3://img-gen/experiments/tianhang/demeter_result/` 可 cp / ls / rm。
`conductor s3` 就是 `aws s3` 的壳，`cp --recursive`、`sync`、`--include/--exclude` 都能用
（过滤规则按顺序生效，后面的覆盖前面的）。

```bash
cd /mnt/task_runtime/Demeter_data
DST=s3://img-gen/experiments/tianhang/demeter_result

# 推荐：只传 mesh + 位姿 + 质检（约 55 MB/video，全量 ~11 GB）
conductor s3 cp recon $DST/recon --recursive --only-show-errors \
    --exclude "*" \
    --include "*fuse_decimated.ply" \
    --include "*/sparse/0/*" \
    --include "*scene_qc.json" --include "*sfm_stats.json" \
    --include "*frame_quality.json" --include "manifest.json" \
    --exclude "*distorted*"

# 顺带存一份脚本，方便复现
conductor s3 cp . $DST/code --recursive --only-show-errors \
    --exclude "*" --include "*.py" --include "*.md" --include "x11_stubs/*"

# 需要高斯点云的话（+427 MB/video 起，全量 ~90 GB）
conductor s3 cp recon $DST/recon --recursive --only-show-errors \
    --exclude "*" --include "*point_cloud/iteration_14500/point_cloud.ply"

# 整个 recon（含 input/images/distorted，几百 GB，一般不必）
conductor s3 sync recon $DST/recon --only-show-errors

# 核对 / 清理
conductor s3 ls --recursive --human-readable --summarize $DST/recon | tail -5
conductor s3 rm --recursive $DST/recon/03312026/IMG_7811     # 删单个场景
```

边跑边传（跑完一个传一个，不用等全量结束）：

```bash
for scene in recon/*/*/; do
  [ -f "$scene/train/ours_14500/fuse_decimated.ply" ] || continue
  conductor s3 cp "$scene/train/ours_14500/fuse_decimated.ply" \
      "$DST/recon/${scene#recon/}train/ours_14500/fuse_decimated.ply" --only-show-errors
done
```

# 已知坑

- `train.py:243` 把 `args.model_path` 改成 `source_path.replace('_image','_output')`，
  所以 `-m` 无效、输出永远落在场景目录里；`--out_root` 路径里不能出现 `_image`（脚本会报错拦住）。
- `train.py:253` 的 `saving_iterations=[14500]` 写死：`--iterations` 必须 > 14500，
  mesh 也只能从 `iteration_14500` 出，路径固定 `train/ours_14500/`。
- open3d 靠 `x11_stubs` 才能 import，只能用无窗口 API（io / geometry / pipelines）；
  真去开可视化窗口会立刻 abort 并打印说明。
- `render.py --unbounded` 走 `mesh.as_open3d`，trimesh 5 删了这个属性 → 无界那条路当前不可用
  （温室场景用默认的有界 TSDF 就行）。
- pycolmap wheel 不带 CUDA，SIFT 全在 CPU；真要 GPU SfM 得从 `/mnt/task_runtime/colmap`
  源码编 `-DCUDA_ENABLED=ON`，全局 mapper 对应 `colmap global_mapper`。
- 帧数：原片 60–145 s @ 59.97 fps，原 readme 的 `--target_fps 10` 会出 600–1450 帧，远超需要。
  现在是**按 6 fps 抽帧 + 质检阶段在每个时间桶里挑最清晰的一帧、thin 到 500 帧**，
  下游代价约等于 2–3 fps，但不会把恰好落在采样点上的运动模糊帧留下。
