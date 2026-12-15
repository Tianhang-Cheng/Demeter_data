#!/usr/bin/env bash
#
# 单个视频的 MILo 全流程：抽帧 → 筛帧 → SfM → MILo 训练 + 提 mesh → AprilTag 对齐到花盆坐标系
#
#   scripts/milo/run_pipeline.sh <video> <work_dir> [起始步骤]
#
#   scripts/milo/run_pipeline.sh data/VID_20260929_154359.mp4 work/milo/VID_20260929_154359
#   scripts/milo/run_pipeline.sh data/VID_20260929_154359.mp4 work/milo/VID_20260929_154359 milo   # 从 MILo 训练开始重跑
#
# 步骤名：extract select sfm milo align
# 所有参数都可以用环境变量覆盖，见下方「可用环境变量覆盖」。
#
set -euo pipefail

if [[ $# -lt 2 ]]; then
    awk 'NR>1 && /^#/ {sub(/^# ?/, ""); print; next} NR>1 {exit}' "${BASH_SOURCE[0]}"
    exit 1
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VIDEO="$(realpath "$1")"
WORK="$(realpath -m "$2")"
FROM="${3:-extract}"
cd "$ROOT"

# ---- 可用环境变量覆盖 -------------------------------------------------------
PY="${PY:-python}"
CANDIDATE_FPS="${CANDIDATE_FPS:-15}"      # 候选帧采样率
TARGET_FPS="${TARGET_FPS:-6}"             # 每 1/TARGET_FPS 秒最多留一帧
SCALE="${SCALE:-1.0}"                     # 1.0 = 原视频分辨率
SFM_MAPPER="${SFM_MAPPER:-incremental}"   # 几百帧用 incremental 更稳；上千帧可用 global
SFM_THREADS="${SFM_THREADS:--1}"
DATA_DEVICE="${DATA_DEVICE:-cuda}"        # 显存不够（如 24 GB 卡跑 1080p）改 cpu
LAYOUT="${LAYOUT:-configs/pot_rig_v4/layout.json}"
RIG_MAP="${RIG_MAP:-configs/pot_rig_v4/rig_map_20260929.json}"   # 每盆要用自己的映射
CROP_RADIUS_MM="${CROP_RADIUS_MM:-300}"
BASE_RADIUS_MM="${BASE_RADIUS_MM:-210}"
Z_MIN_MM="${Z_MIN_MM:--145}"
Z_MAX_MM="${Z_MAX_MM:-430}"

STEPS=(extract select sfm milo align)
start_index=-1
for i in "${!STEPS[@]}"; do [[ "${STEPS[$i]}" == "$FROM" ]] && start_index=$i; done
((start_index >= 0)) || { echo "未知步骤: $FROM（可选: ${STEPS[*]}）" >&2; exit 1; }
want() { local i; for i in "${!STEPS[@]}"; do [[ "${STEPS[$i]}" == "$1" ]] && ((i >= start_index)) && return 0; done; return 1; }
step() { printf '\n[pipeline] ==== %s ====\n' "$*"; }

mkdir -p "$WORK/logs"
SCENE="$WORK/scene"
MODEL="$WORK/model"

if want extract; then
    step "1/5 抽候选帧 → $WORK/candidates"
    "$PY" scripts/milo/extract_frames.py --video "$VIDEO" --out "$WORK/candidates" \
        --fps "$CANDIDATE_FPS" --scale "$SCALE"
fi

if want select; then
    step "2/5 筛帧（清晰度 + 叶片运动）→ $SCENE/input"
    "$PY" scripts/milo/select_frames.py --candidates "$WORK/candidates" --selected "$SCENE/input" \
        --fps "$CANDIDATE_FPS" --target-fps "$TARGET_FPS"
fi

if want sfm; then
    step "3/5 SfM（pycolmap）→ $SCENE/{images,sparse/0}"
    "$PY" scripts/reconstruction/sfm_pycolmap.py -s "$SCENE" --mapper "$SFM_MAPPER" \
        --matcher sequential --overlap 15 --num_threads "$SFM_THREADS" --overwrite \
        2>&1 | tee "$WORK/logs/sfm.log"
fi

if want milo; then
    step "4/5 MILo 训练 + SDF 提 mesh → $MODEL/mesh_learnable_sdf.ply"
    "$PY" scripts/milo/run_milo.py -s "$SCENE" -m "$MODEL" --data_device "$DATA_DEVICE"
fi

if want align; then
    step "5/5 AprilTag 对齐 + 角点投影精修 → $WORK/aligned"
    "$PY" scripts/alignment/align_apriltag_mesh.py \
        --scene "$SCENE" --mesh "$MODEL/mesh_learnable_sdf.ply" \
        --layout "$LAYOUT" --rig-map "$RIG_MAP" --out "$WORK/aligned_initial" \
        --crop-radius-mm "$CROP_RADIUS_MM" --base-radius-mm "$BASE_RADIUS_MM" \
        --z-min-mm "$Z_MIN_MM" --z-max-mm "$Z_MAX_MM" \
        2>&1 | tee "$WORK/logs/align.log"
    "$PY" scripts/alignment/refine_tag_projection.py \
        --alignment "$WORK/aligned_initial" --out "$WORK/aligned" --write-meshes \
        2>&1 | tee "$WORK/logs/refine.log"
fi

step "完成"
echo "  原始 mesh（COLMAP 坐标）: $MODEL/mesh_learnable_sdf.ply"
echo "  花盆坐标 mesh（mm, Z 向上）: $WORK/aligned/aligned_full.ply, $WORK/aligned/aligned_crop.ply"
echo "  对齐质量: $WORK/aligned/alignment.json（refined_reprojection）"
