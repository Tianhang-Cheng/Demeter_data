#!/usr/bin/env bash
#
# Linux 上为 MILo 流程建 conda 环境（与 MILo/install.py 相同的依赖，但每一步失败即停止）。
#
#   bash scripts/milo/setup_env_linux.sh                  # 建 / 更新环境 milo
#   ENV_NAME=milo CUDA_VERSION=12.1 TORCH_CUDA_ARCH_LIST=8.0 bash scripts/milo/setup_env_linux.sh
#
# 前提：conda 可用；系统 nvcc 版本与 CUDA_VERSION 一致（不一致时设 INSTALL_CUDA_TOOLKIT=1，
# 在环境内装同版本 nvcc）。TORCH_CUDA_ARCH_LIST：A100 = 8.0，H100 = 9.0，4090 = 8.9。
#
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENV_NAME="${ENV_NAME:-milo}"
CUDA_VERSION="${CUDA_VERSION:-12.1}"          # MILo 官方支持 11.8 / 12.1
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0}"
export MAX_JOBS="${MAX_JOBS:-8}"
INSTALL_CUDA_TOOLKIT="${INSTALL_CUDA_TOOLKIT:-0}"

log() { printf '\n[setup] %s\n' "$*"; }

# ---- 子模块 -----------------------------------------------------------------
# MILo 的 .gitmodules 用 git@github.com: 地址，服务器没配 SSH key 时会拉不下来，改用 https。
log "拉取子模块"
cd "$ROOT"
git -c url."https://github.com/".insteadOf=git@github.com: submodule update --init --recursive

# ---- conda 环境 -------------------------------------------------------------
eval "$(conda shell.bash hook)"
if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    log "创建 conda 环境 $ENV_NAME (python 3.10)"
    conda create -y -n "$ENV_NAME" python=3.10
fi
conda activate "$ENV_NAME"

log "安装 PyTorch 2.3.1 + CUDA $CUDA_VERSION"
conda install -y pytorch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 \
    "pytorch-cuda=$CUDA_VERSION" mkl=2023.1.0 -c pytorch -c nvidia
if [[ "$INSTALL_CUDA_TOOLKIT" == "1" ]]; then
    log "在环境内安装 CUDA $CUDA_VERSION toolkit（nvcc）"
    conda install -y -c "nvidia/label/cuda-$CUDA_VERSION.0" cuda-toolkit
    export CUDA_HOME="$CONDA_PREFIX"
fi
export CUDA_HOME="${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}"
log "nvcc: $(command -v nvcc)  CUDA_HOME=$CUDA_HOME"

log "安装 Python 依赖"
pip install -r "$ROOT/MILo/requirements.txt"
pip install pycolmap scipy plotly

# ---- MILo CUDA 扩展 ---------------------------------------------------------
cd "$ROOT/MILo"
for ext in diff-gaussian-rasterization_ms diff-gaussian-rasterization \
           diff-gaussian-rasterization_gof simple-knn fused-ssim; do
    log "编译 submodules/$ext"
    pip install --no-build-isolation "submodules/$ext"
done

log "编译 tetra_triangulation（需要 CGAL / GMP）"
conda install -y cmake conda-forge::gmp conda-forge::cgal
cd submodules/tetra_triangulation
cmake . -DCMAKE_PREFIX_PATH="$CONDA_PREFIX"
make -j"$MAX_JOBS"
pip install -e .
cd ../..

log "安装 nvdiffrast"
pip install --no-build-isolation -e submodules/nvdiffrast

# ---- 自检 -------------------------------------------------------------------
log "自检"
python - <<'EOF'
import torch, pycolmap, open3d, cv2
import diff_gaussian_rasterization, diff_gaussian_rasterization_ms, diff_gaussian_rasterization_gof
import simple_knn._C, fused_ssim, nvdiffrast.torch, tetranerf.utils.extension
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu", torch.cuda.is_available())
print("pycolmap", pycolmap.__version__, "open3d", open3d.__version__, "opencv", cv2.__version__)
assert hasattr(cv2, "aruco") and hasattr(cv2.aruco, "ArucoDetector"), "OpenCV 缺少 aruco.ArucoDetector"
print("OK")
EOF
log "完成：conda activate $ENV_NAME"
