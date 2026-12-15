"""Train MILo on a COLMAP scene and extract its mesh.

Thin wrapper around ``MILo/milo/train.py`` and ``MILo/milo/mesh_extract_sdf.py``
with the settings used for the Demeter plant videos. MILo has to be run from
its own ``milo/`` directory (it imports ``utils``, ``scene`` ... as top-level
modules), which this wrapper takes care of.

Output: ``<model>/mesh_learnable_sdf.ply`` in COLMAP coordinates.

Example
-------
    python scripts/milo/run_milo.py -s $WORK/scene -m $WORK/model
    python scripts/milo/run_milo.py -s $WORK/scene -m $WORK/model --skip_train   # only re-extract
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MILO = PROJECT_ROOT / "MILo" / "milo"


def run(cmd: list[str], cwd: Path, log: Path) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(cwd), env.get("PYTHONPATH")]))
    print("[run_milo] " + " ".join(cmd), flush=True)
    print(f"[run_milo] log: {log}", flush=True)
    start = time.perf_counter()
    with log.open("w", encoding="utf-8") as handle:
        code = subprocess.call(cmd, cwd=cwd, env=env, stdout=handle, stderr=subprocess.STDOUT)
    print(f"[run_milo] exit {code} after {time.perf_counter() - start:.0f} s", flush=True)
    if code:
        sys.exit(f"failed, see {log}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-s", "--source_path", type=Path, required=True,
                        help="scene with images/ and sparse/0 (output of sfm_pycolmap.py)")
    parser.add_argument("-m", "--model_path", type=Path, required=True)
    parser.add_argument("--milo_dir", type=Path, default=DEFAULT_MILO)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--resolution", type=int, default=1, help="1 = full resolution of images/")
    parser.add_argument("--iteration", type=int, default=18000, help="checkpoint used for extraction")
    parser.add_argument("--rasterizer", default="radegs", choices=("radegs", "gof"))
    parser.add_argument("--imp_metric", default="indoor", choices=("indoor", "outdoor"))
    parser.add_argument("--mesh_config", default="default")
    parser.add_argument("--data_device", default="cuda",
                        help="'cpu' keeps images in RAM (needed on 24 GB GPUs at 1080p)")
    parser.add_argument("--no_decoupled_appearance", action="store_true")
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_mesh", action="store_true")
    parser.add_argument("--extra_train_args", default="", help="appended to train.py, e.g. '--dense_gaussians'")
    args = parser.parse_args()

    scene = args.source_path.resolve()
    model = args.model_path.resolve()
    milo = args.milo_dir.resolve()
    if not (scene / "sparse" / "0").is_dir():
        sys.exit(f"{scene} has no sparse/0; run scripts/reconstruction/sfm_pycolmap.py first")
    if not (milo / "train.py").is_file():
        sys.exit(f"{milo}/train.py not found; run `git submodule update --init --recursive`")
    model.mkdir(parents=True, exist_ok=True)
    common = ["-s", str(scene), "-m", str(model), "--rasterizer", args.rasterizer,
              "--data_device", args.data_device, "--resolution", str(args.resolution)]

    if not args.skip_train:
        cmd = [args.python, "train.py", *common, "--imp_metric", args.imp_metric,
               "--mesh_config", args.mesh_config, "--quiet"]
        if not args.no_decoupled_appearance:
            cmd.append("--decoupled_appearance")
        cmd += args.extra_train_args.split()
        run(cmd, milo, model / "train.log")

    if not args.skip_mesh:
        cmd = [args.python, "mesh_extract_sdf.py", *common, "--iteration", str(args.iteration),
               "--config", args.mesh_config, "--quiet"]
        run(cmd, milo, model / "extract.log")
        mesh = model / "mesh_learnable_sdf.ply"
        if not mesh.is_file():
            sys.exit(f"extraction finished but {mesh} is missing")
        print(f"[run_milo] mesh: {mesh}")


if __name__ == "__main__":
    main()
