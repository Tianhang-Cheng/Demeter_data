# Demeter：温室植物视频三维重建

用手机或运动相机绕盆拍一段视频，用 [MILo](https://github.com/Anttwo/MILo) 重建植物 mesh。再借助固定在花盆上的 AprilTag 支架，把 mesh 对齐到统一的**花盆坐标系**（盆沿中心为原点，单位 mm，Z 向上）。这样同一盆在不同时间拍的视频可以直接比较。

```text
视频 ─► 抽候选帧 ─► 筛帧（清晰度 + 叶片运动）─► pycolmap SfM ─► MILo 训练 ─► SDF 提 mesh
                                                                                  │
          花盆坐标系 mesh（mm）◄─ 角点回投影精修 ◄─ AprilTag 初始 Sim(3) 对齐 ◄────┘
```

主流程按 **Linux** 写。Windows 的差异见 [docs/windows.md](docs/windows.md)，已完成的实验和结论见 [docs/experiments.md](docs/experiments.md)。

## 目录

| 路径 | 内容 |
| --- | --- |
| `MILo/` | MILo 官方仓库（git submodule，固定在 `0c38aa6`，未修改） |
| `scripts/milo/` | **MILo 流程**：环境安装、抽帧、筛帧、训练 / 提 mesh 包装、一键流程 |
| `scripts/reconstruction/` | `sfm_pycolmap.py`（MILo 也用它），以及旧的 2DGS 批量流程 |
| `scripts/alignment/` | AprilTag 初始对齐、角点投影精修、对齐 mesh 对比页面 |
| `scripts/sequences/`、`scripts/visualization/` | 已有点云序列的手动归一化、裁剪与查看器 |
| `configs/pot_rig_v4/` | v4 花盆支架的 tag 布局 `layout.json`，以及 2026-09-29 那盆的 `rig_map` |
| `patches/` | 仅 Windows 需要的 MILo 编译补丁 |
| `docs/` | 实验记录、2DGS 旧流程、Windows 附注 |
| `x11_stubs/` | 无 X11 的 Linux 容器里给 Open3D 用的 libX11 stub |
| `data/`、`work/`、`recon/` | 输入视频和结果（不纳入 Git） |

所有命令都在项目根目录下执行。

## 1. 安装（一次性）

```bash
git clone --recurse-submodules https://github.com/Tianhang-Cheng/Demeter_data.git
cd Demeter_data

# 新建 conda 环境 milo：torch 2.3.1 + CUDA 12.1、MILo 的全部 CUDA 扩展、pycolmap 等
# TORCH_CUDA_ARCH_LIST：A100 = 8.0，H100 = 9.0，4090 = 8.9
CUDA_VERSION=12.1 TORCH_CUDA_ARCH_LIST=8.0 bash scripts/milo/setup_env_linux.sh
conda activate milo

# 无显示器的容器里 Open3D 会缺 libX11，需要时执行：
bash x11_stubs/build_stubs.sh
```

- MILo 官方只支持 CUDA 11.8 / 12.1。系统 `nvcc` 版本不一致时，加 `INSTALL_CUDA_TOOLKIT=1`，在环境里装同版本的 nvcc。
- MILo 的子模块（nvdiffrast、Depth-Anything-V2）用的是 `git@github.com:` 地址。安装脚本会自动改用 https 拉取。
- tetra_triangulation 依赖 CGAL 和 GMP，脚本会从 conda-forge 安装。

## 2. 数据

```bash
hf download TianhangCheng7/GreenhouseSoybeanVideo2026 --repo-type dataset --local-dir data --max-workers 8
```

拍摄要求：围绕花盆转一到两圈，让植物和花盆上的 AprilTag 都清晰入镜，尽量少吹风（叶片晃动会降低重建质量）。

## 3. 单个视频：一键流程

```bash
scripts/milo/run_pipeline.sh data/VID_20260929_154359.mp4 work/milo/VID_20260929_154359
```

输出（`$WORK = work/milo/VID_20260929_154359`）：

| 文件 | 内容 |
| --- | --- |
| `$WORK/candidates/` | 候选帧（原分辨率，15 fps） |
| `$WORK/scene/input/`、`frame_quality.csv`、`frame_selection.json` | 筛出的帧和每帧的筛选依据 |
| `$WORK/scene/{images,sparse/0}`、`sfm_stats.json` | 去畸变图像和 COLMAP 模型 |
| `$WORK/model/mesh_learnable_sdf.ply` | MILo 原始 mesh（COLMAP 坐标，含背景） |
| `$WORK/model/{train,extract}.log` | MILo 日志 |
| `$WORK/aligned/aligned_full.ply` | 花盆坐标系下的完整 mesh |
| `$WORK/aligned/aligned_crop.ply` | 只保留花盆和植物的裁剪 mesh（**主要结果**） |
| `$WORK/aligned/alignment.json` | 变换矩阵 `transform_pot_from_colmap` 和对齐质量 |

中途失败可以从某一步重跑，步骤名依次为 `extract select sfm milo align`：

```bash
scripts/milo/run_pipeline.sh data/VID_20260929_154359.mp4 work/milo/VID_20260929_154359 milo
```

常用参数通过环境变量调整（完整列表见脚本开头）：

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `PY` | `python` | 解释器 |
| `CANDIDATE_FPS` / `TARGET_FPS` | 15 / 6 | 候选帧采样率；每 1/`TARGET_FPS` 秒最多保留一帧 |
| `SCALE` | 1.0 | 抽帧缩放，1.0 为原分辨率 |
| `SFM_MAPPER` | `incremental` | 几百帧用 incremental；上千帧可以改成 `global` |
| `DATA_DEVICE` | `cuda` | 图片放在显存里。24 GB 显卡跑 1080p 时改成 `cpu` |
| `LAYOUT` / `RIG_MAP` | `configs/pot_rig_v4/...` | tag 布局和 ID 映射，**每盆要用自己的映射** |
| `CROP_RADIUS_MM` / `BASE_RADIUS_MM` / `Z_MIN_MM` / `Z_MAX_MM` | 300 / 210 / -145 / 430 | 裁剪范围：盆沿以上半径、盆沿及以下半径、z 范围 |

批量处理：每个视频调用一次，多 GPU 时用 `CUDA_VISIBLE_DEVICES` 分开：

```bash
mkdir -p work/milo/03312026
for v in data/03312026/*.MOV; do
  name=$(basename "${v%.*}")
  CUDA_VISIBLE_DEVICES=0 scripts/milo/run_pipeline.sh "$v" "work/milo/03312026/$name" > "work/milo/03312026/$name.log" 2>&1
done
```

## 4. 分步说明

一键脚本依次执行下面的命令，调参或排查问题时可以单独运行。

```bash
VIDEO=data/VID_20260929_154359.mp4
WORK=work/milo/VID_20260929_154359
SCENE=$WORK/scene
MODEL=$WORK/model
```

### 4.1 抽帧与筛帧

```bash
python scripts/milo/extract_frames.py --video $VIDEO --out $WORK/candidates --fps 15
python scripts/milo/select_frames.py --candidates $WORK/candidates --selected $SCENE/input --fps 15 --target-fps 6
```

候选帧按时间分组，每组 1/6 秒，每组最多保留一帧。以下两类帧会被剔除：

- **模糊**：植物区域（HSV 绿色掩膜）的 Laplacian 方差低于全体候选的 P15。
- **叶片晃动**：先用背景特征点估计相机运动，扣除后叶片光流残差的 P75 高于全体的 P90。

剩下的帧里，取 `清晰度 - 0.3 × 运动` 最高的一帧。2026-09-29 那段视频从 794 帧候选中留下 266 帧。

### 4.2 SfM

```bash
python scripts/reconstruction/sfm_pycolmap.py -s $SCENE --mapper incremental --matcher sequential --overlap 15 --overwrite
```

读取 `$SCENE/input/`，写出 `$SCENE/images/`（去畸变后的图像）和 `$SCENE/sparse/0/`。这一步不需要安装 COLMAP 可执行文件。用 `$SCENE/sfm_stats.json` 检查配准帧数：配准率明显低于 100% 时，先检查筛帧和拍摄质量，再继续。

### 4.3 MILo 训练与提 mesh

```bash
python scripts/milo/run_milo.py -s $SCENE -m $MODEL
```

`run_milo.py` 会进入 `MILo/milo/` 依次运行下面两个命令：

```bash
python train.py -s $SCENE -m $MODEL --imp_metric indoor --rasterizer radegs --mesh_config default \
    --decoupled_appearance --data_device cuda --resolution 1 --quiet
python mesh_extract_sdf.py -s $SCENE -m $MODEL --iteration 18000 --rasterizer radegs --config default \
    --data_device cuda --resolution 1 --quiet
```

- 训练 18,000 iter，之后提取 SDF mesh（1,000 次迭代），得到 `$MODEL/mesh_learnable_sdf.ply`。
- 266 张 1080p 图片在 sm_89 显卡上训练约 1 小时。
- `--skip_train` 只重新提 mesh；`--data_device cpu` 省显存；`--extra_train_args "--dense_gaussians"` 等参数会透传给 `train.py`。

### 4.4 AprilTag 对齐到花盆坐标系

```bash
python scripts/alignment/align_apriltag_mesh.py --scene $SCENE --mesh $MODEL/mesh_learnable_sdf.ply \
    --layout configs/pot_rig_v4/layout.json --rig-map configs/pot_rig_v4/rig_map_20260929.json \
    --out $WORK/aligned_initial \
    --crop-radius-mm 300 --base-radius-mm 210 --z-min-mm -145 --z-max-mm 430
python scripts/alignment/refine_tag_projection.py --alignment $WORK/aligned_initial --out $WORK/aligned --write-meshes
```

**初始对齐。** 在每帧中检测 tag36h11，通过 PnP 求出相机在花盆坐标系中的位姿。再把 COLMAP 相机中心拟合到这些位姿上，得到 Sim(3)（缩放 + 旋转 + 平移，带 RANSAC），并按上面的范围裁剪 mesh。

**精修。** 固定 COLMAP 相机，优化 Sim(3)，使设计 tag 角点在所有有效帧中的回投影误差最小。不另外做 mesh ICP。

**检查。** 查看 `$WORK/aligned/alignment.json`：

- `optimization_success` 为 true；
- `frames` 和 `corners` 不能太少，精修至少要有 3 个多 tag 帧；
- `refined_reprojection` 的中位数以 1.5–2.5 px 为正常。

**输入配置。**

- `layout.json`：tag 槽位的真实 3D 角点，单位 mm。v4 支架是 4 块 tag36h11，黑框边长 96 mm。
- `rig_map.json`：
  - `id_to_slot`：实际 tag ID → 设计槽位；
  - `corner_indices`：检测到的角点顺序 → 设计角点顺序。

  同一盆在 tag 没有拆装过时可以一直复用；**换盆或重新安装后要重新确认**。不能把邻盆的 tag 当作本盆的参照。

**依赖。** OpenCV 需要提供 `cv2.aruco.ArucoDetector`（4.7 及以上）。

### 4.5 对比多段视频

同一盆的不同视频分别跑完上面的流程后，它们已经处在同一坐标系，可以直接叠加比较：

```bash
python scripts/alignment/viz_aligned_meshes.py \
    --mesh-a work/milo/VIDEO_A/aligned/aligned_crop.ply --label-a "Video A" \
    --mesh-b work/milo/VIDEO_B/aligned/aligned_crop.ply --label-b "Video B" \
    --out work/milo/compare.html --max-faces 250000 --title "MILo meshes - pot rim center (mm)"
```

生成的 HTML 可以切换视频、半透明叠加，并在纯色与原始 RGB 之间切换。网页会简化 mesh，但不改动 PLY。盆沿参考圆用的是 v4 支架的半径；其他尺寸的花盆需要修改脚本里的 `rim_radius`。

## 其他流程

- **2DGS 批量重建（旧）：** 见 [docs/2dgs_batch.md](docs/2dgs_batch.md)。它的 TSDF mesh 也可以用 4.4 的对齐脚本处理（`--mesh` 换成 2DGS 的 mesh）。
- **已有点云的序列处理：** 按顺序运行下面的命令。这套流程靠手动点击盆沿和根部来归一化，与 AprilTag 对齐无关。

  ```bash
  python scripts/sequences/organize_sequences.py
  python scripts/sequences/ply_to_float32.py
  python scripts/sequences/fit_pot_circle.py --all          # 盆中心到原点，盆沿到 XY 平面，归一到单位半径
  python scripts/sequences/align_pot_orientation.py --all   # 确定 +Z 朝上
  python scripts/sequences/annotate_plant_root_in_pot.py --all   # 点击根部，确定绕 Z 的方向
  python scripts/sequences/crop_sequences.py --radius 3
  python scripts/visualization/viz_sequence.py              # 生成各盆的 review.html
  python scripts/visualization/viz_all_sequences.py
  python scripts/visualization/viz_grid.py
  ```

## 致谢

MILo：Guédon et al., *MILo: Mesh-In-the-Loop Gaussian Splatting for Detailed and Efficient Surface Reconstruction*，代码见 <https://github.com/Anttwo/MILo>（许可证见 `MILo/LICENSE.md`）。
