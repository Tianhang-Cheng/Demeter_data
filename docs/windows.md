# 在 Windows 上跑 MILo（附注）

主流程按 Linux 写。2026-09-29 的实验是在 Windows 上跑通的，这里记录与 Linux 不同的地方。

## 环境

- conda 环境：Python 3.10、torch 2.2.2 + CUDA 11.8
- CUDA Toolkit 11.8、Visual Studio 2019（MSVC 14.29）
- `TORCH_CUDA_ARCH_LIST` 按显卡设置，原机器是 8.9
- tetra_triangulation 需要的 CGAL、GMP、Boost 用 vcpkg（`x64-windows`）安装

## 必要改动

```powershell
cd MILo
git apply ..\patches\milo_windows.patch
```

补丁改了两处：

1. `diff-gaussian-rasterization_gof/cuda_rasterizer/forward.cu`：`u_int16_t`、`u_int32_t` 改成标准的 `uint16_t`、`uint32_t`。MSVC 没有前两种类型；改后 Linux 也能编译。
2. 新增 `milo/utils/__init__.py`：把 `utils` 变成普通包，避免与环境里其他同名模块冲突。

## 编译与运行

每个 CUDA 扩展都要在 VS 开发者环境里编译，并关掉 build isolation：

```bat
call "C:\Program Files (x86)\Microsoft Visual Studio\2019\Community\VC\Auxiliary\Build\vcvars64.bat" -vcvars_ver=14.29
set DISTUTILS_USE_SDK=1
set MSSdk=1
set CUDA_HOME=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8
set TORCH_CUDA_ARCH_LIST=8.9
set MAX_JOBS=4
pip install --no-build-isolation MILo\submodules\diff-gaussian-rasterization_gof
```

- tetra_triangulation 用 CMake 的 `Visual Studio 16 2019` 生成器编译。`CMAKE_PREFIX_PATH` 指向 torch，`CGAL_DIR` 指向 vcpkg。
- 运行时同样先调用 `vcvars64.bat`，因为 nvdiffrast 会在运行时 JIT 编译。
- 之后用 `python scripts\milo\run_milo.py ... --data_device cpu` 训练，其余 Python 脚本与 Linux 相同。
- `run_pipeline.sh` 是 bash 脚本。在 Windows 上要么在 Git Bash 里运行，要么按 README 逐步执行。
