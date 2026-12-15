# 已完成实验记录

结果文件都在本地 `work/` 下（不纳入 Git）。所有 mesh 对比用同一个花盆坐标系（盆沿中心为原点，单位 mm，Z 向上）和同一个裁剪范围：盆沿以上半径 300 mm，盆沿及以下半径 210 mm，z ∈ [-145, 430] mm。

## 2026-09-29 · 同一盆的两段视频

输入：`data/VID_20260929_154359.mp4`、`data/VID_20260929_154522.mp4`（1920×1080）。花盆装置为 v4 AprilTag 支架（`configs/pot_rig_v4/`）。

### 实验一览

| 实验 | 视频 | 输入帧 | 方法 | 对齐（tag 回投影中位误差） | 裁剪 mesh 面数 | 本地目录 |
| --- | --- | --- | --- | --- | ---: | --- |
| A. 2DGS 540p | 154359 | 318 帧，960×540 | COLMAP → 2DGS → TSDF | 1.56 px（120 帧 / 984 角点） | 2,101,550 | `work/20260929/aligned_refined/VID_20260929_154359/` |
| A'. 2DGS 540p | 154522 | 960×540 | 同上 | 1.52 px（82 帧 / 668 角点） | 约 3.4M | `work/20260929/aligned_refined/VID_20260929_154522/` |
| B. MILo 540p | 154359 | 与 A 相同的 318 帧和相机位姿 | MILo 18k iter + SDF 提取 | 沿用 A 的变换 | 1,577,084 | `work/20260929/milo_first/` |
| **C. MILo 1080p 筛帧** | 154359 | 794 候选 → 筛出 266 帧，1920×1080 | 筛帧 → pycolmap SfM → MILo（`--resolution 1`） | 2.31 px（112 帧） | 2,467,334 | `work/20260929/milo_fullres_filtered/` |

C 就是现在 `scripts/milo/run_pipeline.sh` 固化的流程。

### 实验细节

**A. 2DGS 540p。** 旧的 2DGS 流程（`docs/2dgs_batch.md`）跑完后接 AprilTag 对齐。两段视频分别重建、分别对齐，两次结果的双向最近顶点距离中位数为：盆身 1.47 mm，tag 板与支架 0.83 mm，植物上部 1.21 mm。这反映的是两次重建之间的一致性，不是相对实物的绝对精度。TSDF 体素约 0.7–0.8 mm。原始融合网格有十几万个碎片，裁剪后仍有几十个不连通块，主要来自 540p 分辨率、叶片运动和 TSDF 融合。

**B. MILo 540p。** 直接复用 A 的 COLMAP 场景训练 MILo：
`--imp_metric indoor --rasterizer radegs --mesh_config default --decoupled_appearance --data_device cpu`，18,000 iter，然后跑 `mesh_extract_sdf.py`（1,000 次 SDF 迭代）。原始 mesh 有 448 万面，含远处背景，需要裁剪。去掉小于 100 面的孤立块只删掉 0.62% 的面，所以碎片不是主要问题。

**C. MILo 1080p + 筛帧。**
1. 原分辨率按 15 fps 抽出 794 帧候选。
2. 按每 1/6 s 最多一帧筛帧：剔除植物区域 Laplacian 清晰度低于 P15 的帧，以及叶片运动残差（扣除背景相机运动后）高于 P90 的帧，最后留下 266 帧。
3. pycolmap 用 incremental mapper + sequential 匹配，266/266 帧全部配准，得到 126,774 个稀疏点，SfM 用时 870 s。
4. MILo 在原分辨率训练 18,000 iter，用时 3,446 s（sm_89 显卡，Windows，图片放在 CPU 内存）。
5. AprilTag 对齐：266 帧中 192 帧看到 tag，127 帧有多个 tag，112 帧被采用。精修后回投影中位误差 2.31 px，尺度为 175.6 mm / COLMAP 单位。

### 结论

- C 比 B 更密，整体形状一致。叶片边缘稍饱满一些，但改善有限。
- 2DGS（A）的表面看起来仍然更平滑。
- 薄叶的碎片、孔洞和双层表面主要受视频分辨率和叶片运动影响，与对齐无关。
- 下一步：在服务器（Linux）上用 C 的流程批量跑，再比较更多植物、更多时间点的结果。

### 本地文件对应

```text
work/20260929/
├── rig_map.json                  → 已复制到 configs/pot_rig_v4/rig_map_20260929.json
├── recon/                        A 的 COLMAP / 2DGS 场景（B 也用它）
├── aligned_refined/              A 的最终对齐 mesh、compare.html（两段视频对比）
├── milo_first/                   B：model/、comparison/（MILo vs 2DGS 对比页）、Windows 依赖构建缓存
└── milo_fullres_filtered/        C：candidates/、scene/、model/、alignment_*/、comparison/
```

`milo_first/pkgs`、`gof_windows`、`tetra_build_vs2019` 等是 Windows 上编译 MILo 依赖的中间产物，迁到 Linux 后不再需要。
