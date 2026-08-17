#!/usr/bin/env bash
# Build the libX11 / libXext loader stubs that let `import open3d` succeed on this
# X11-less container, then register them with the dynamic loader.
#
#   bash /mnt/task_runtime/Demeter_data/x11_stubs/build_stubs.sh
#
# Undo with:
#   rm /etc/ld.so.conf.d/open3d-x11-stub.conf && ldconfig
set -euo pipefail

stub_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

gcc -shared -fPIC -o "${stub_dir}/libX11.so.6" \
    -Wl,-soname,libX11.so.6 "${stub_dir}/x11_stub.c"
gcc -shared -fPIC -o "${stub_dir}/libXext.so.6" \
    -Wl,-soname,libXext.so.6 "${stub_dir}/x11_stub.c"

# make them visible without LD_LIBRARY_PATH (needs root; we are root here)
echo "${stub_dir}" > /etc/ld.so.conf.d/open3d-x11-stub.conf
ldconfig

python - <<'PY'
import open3d as o3d
volume = o3d.pipelines.integration.ScalableTSDFVolume(
    voxel_length=0.01, sdf_trunc=0.04,
    color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
print("open3d", o3d.__version__, "ok, ScalableTSDFVolume =", type(volume).__name__)
PY
