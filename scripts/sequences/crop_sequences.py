#!/usr/bin/env python3
"""Coarse-crop the aligned normalized meshes into per-date point clouds and render
a per-plant review sequence (pipeline step 4).

Input is the ``_normalized.ply`` output of ``fit_pot_circle.py`` after
``align_pot_orientation.py`` has settled the sign.  Every such mesh is already in
one common frame:

    pot centre  -> origin (0, 0, 0)
    pot rim     -> the unit circle (radius 1.0) in the XY plane at z = 0
    plant       -> +Z (up)

so "radius < 5" means "within 5x the pot radius of the pot axis", and every date
of the same plant is already aligned - "same view" is just one fixed camera.

For each ``<stem>_normalized.ply`` this script:

  1. keeps the vertices inside a cylinder of radius ``--radius`` around the +Z
     axis, full height (``--radius 0`` keeps everything);
  2. writes them as a coloured point cloud ``<stem>_crop.ply`` (triangles are
     dropped) into ``--out-root``, mirroring the ``plant_XX/`` layout;
  3. builds one ``review.html`` per plant: every valid date rendered from the
     same camera with a slider to scrub the growth sequence, plus a root
     ``index.html`` linking the plants.

Only files that have a ``_normalized.ply`` (i.e. valid, non-skipped samples) are
touched - the ``_skipped.json`` markers never enter the output.

Examples:
    python scripts/sequences/crop_sequences.py                       # radius 5, all plants
    python scripts/sequences/crop_sequences.py --radius 4            # tighter coarse crop
    python scripts/sequences/crop_sequences.py --plant plant_01      # just one plant
    python scripts/sequences/crop_sequences.py --no-review           # only write the cropped pcds
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d

SCRIPT_PATH = Path(__file__).resolve()


# ─────────────────────────────────────────────────────────────────────────────
#  Crop
# ─────────────────────────────────────────────────────────────────────────────
def crop_cylinder(verts: np.ndarray, colors: np.ndarray | None, radius: float):
    """Return ``(verts, colors)`` inside the cylinder ``sqrt(x^2 + y^2) < radius``.

    Full height is kept.  ``radius <= 0`` returns the input unchanged.
    """
    if radius <= 0:
        return verts, colors
    mask = np.hypot(verts[:, 0], verts[:, 1]) < radius
    return verts[mask], (colors[mask] if colors is not None else None)


def uniform_thin(verts: np.ndarray, colors: np.ndarray | None, max_points: int):
    """Deterministically thin to at most ``max_points`` points (every-k-th).

    Matches the ``uniform_down_sample`` convention used by the picking stages:
    kept points are exact original vertices, never averaged.
    """
    n = len(verts)
    if max_points <= 0 or n <= max_points:
        return verts, colors
    idx = np.linspace(0, n - 1, max_points, dtype=int)
    return verts[idx], (colors[idx] if colors is not None else None)


def write_point_cloud(path: Path, verts: np.ndarray, colors: np.ndarray | None) -> None:
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.ascontiguousarray(verts, dtype=np.float64))
    if colors is not None:
        pcd.colors = o3d.utility.Vector3dVector(np.ascontiguousarray(colors, dtype=np.float64))
    path.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(str(path), pcd)


# ─────────────────────────────────────────────────────────────────────────────
#  Review HTML (self-contained, no external assets)
# ─────────────────────────────────────────────────────────────────────────────
def pack_frame(name: str, verts: np.ndarray, colors: np.ndarray | None) -> dict:
    """Encode one date's points as two base64 buffers (float32 xyz, uint8 rgb)."""
    if colors is None:
        colors = np.tile([0.75, 0.75, 0.75], (len(verts), 1))
    xyz = np.ascontiguousarray(verts, dtype="<f4")
    rgb = np.ascontiguousarray((colors * 255.0).astype("uint8"))
    return {
        "name": name,
        "n": int(len(verts)),
        "xyz": base64.b64encode(xyz.tobytes()).decode("ascii"),
        "rgb": base64.b64encode(rgb.tobytes()).decode("ascii"),
    }


#  The JS is a raw template: ``@FRAMES@`` and ``@TITLE@`` are replaced with JSON
#  and text after the fact, so the braces inside the script stay literal.
_REVIEW_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>@TITLE@</title>
<style>
  :root { color-scheme: dark; }
  html, body { margin: 0; height: 100%; overflow: hidden; background: #0f1014;
               font: 13px/1.4 system-ui, sans-serif; color: #d8dae0; }
  #cv { display: block; width: 100vw; height: 100vh; cursor: grab; }
  #cv:active { cursor: grabbing; }
  #ui { position: fixed; left: 0; right: 0; bottom: 0; padding: 10px 14px 14px;
        display: flex; gap: 12px; align-items: center;
        background: linear-gradient(transparent, rgba(10,11,14,.85) 40%); }
  #label { min-width: 9em; font-variant-numeric: tabular-nums; }
  input[type=range] { flex: 1; accent-color: #6c8cff; }
  button { background: #23252e; color: #d8dae0; border: 1px solid #343848;
           border-radius: 6px; padding: 5px 12px; cursor: pointer; }
  button:hover { background: #2c2f3b; }
  #hint { position: fixed; top: 10px; right: 14px; color: #6b6f7c; font-size: 11px; }
</style>
</head>
<body>
<canvas id="cv"></canvas>
<div id="hint">drag = rotate &middot; wheel = zoom</div>
<div id="ui">
  <span id="label"></span>
  <input type="range" id="slider" min="0" value="0" step="1">
  <button id="play">&#9654; play</button>
</div>
<script>
const FRAMES = @FRAMES@;
const canvas = document.getElementById('cv');
const ctx = canvas.getContext('2d');
const slider = document.getElementById('slider');
const label = document.getElementById('label');
const playBtn = document.getElementById('play');

slider.max = FRAMES.length - 1;

let cur = 0;
let yaw = 0.7, pitch = 0.46, dist = 15, targetZ = 0.5;
let playing = false, timer = null;
let cache = new Map();

function decodeF32(b64) {
  const bin = atob(b64);
  const b = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) b[i] = bin.charCodeAt(i) & 255;
  return new Float32Array(b.buffer);
}
function decodeU8(b64) {
  const bin = atob(b64);
  const b = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) b[i] = bin.charCodeAt(i) & 255;
  return b;
}
function frame(i) {
  if (!cache.has(i)) {
    const f = FRAMES[i];
    cache.set(i, { xyz: decodeF32(f.xyz), rgb: decodeU8(f.rgb), n: f.n });
  }
  return cache.get(i);
}

function resize() {
  canvas.width = window.innerWidth;
  canvas.height = window.innerHeight;
  render();
}

function render() {
  const W = canvas.width, H = canvas.height;
  if (!W || !H) return;
  const f = frame(cur);
  const img = ctx.createImageData(W, H);
  const depth = new Float32Array(W * H).fill(-Infinity);
  const data = img.data;
  const cx = W / 2, cyc = H / 2, focal = H * 1.25;
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const xyz = f.xyz, rgb = f.rgb, n = f.n;

  for (let i = 0; i < n; i++) {
    const x = xyz[i * 3], y = xyz[i * 3 + 1], z = xyz[i * 3 + 2] - targetZ;
    const x1 = x * cy - y * sy;
    const y1 = x * sy + y * cy;
    const y2 = y1 * cp - z * sp;
    const z2 = y1 * sp + z * cp;          // camera at +dist, looking at -Z
    const d = dist - z2;
    if (d <= 0.1) continue;               // behind / at the camera
    const px = (cx + x1 * focal / d) | 0;
    const py = (cyc - y2 * focal / d) | 0;
    if (px < 0 || px >= W || py < 0 || py >= H) continue;
    const idx = py * W + px;
    if (z2 <= depth[idx]) continue;       // keep the nearer point
    depth[idx] = z2;
    const o = idx * 4;
    data[o] = rgb[i * 3]; data[o + 1] = rgb[i * 3 + 1]; data[o + 2] = rgb[i * 3 + 2];
    data[o + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  label.textContent = FRAMES[cur].name + "  (" + (cur + 1) + "/" + FRAMES.length + ")";
}

slider.addEventListener('input', () => { cur = +slider.value; render(); });

playBtn.addEventListener('click', () => {
  playing = !playing;
  playBtn.textContent = playing ? '&#10074;&#10074; pause' : '&#9654; play';
  if (playing) {
    timer = setInterval(() => {
      cur = (cur + 1) % FRAMES.length;
      slider.value = cur;
      render();
    }, 500);
  } else { clearInterval(timer); timer = null; }
});

let dragging = false, lx = 0, ly = 0;
canvas.addEventListener('mousedown', e => { dragging = true; lx = e.clientX; ly = e.clientY; });
window.addEventListener('mouseup', () => { dragging = false; });
window.addEventListener('mousemove', e => {
  if (!dragging) return;
  yaw += (e.clientX - lx) * 0.01;
  pitch = Math.max(-1.45, Math.min(1.45, pitch + (e.clientY - ly) * 0.008));
  lx = e.clientX; ly = e.clientY;
  render();
});
canvas.addEventListener('wheel', e => {
  e.preventDefault();
  dist = Math.max(4, Math.min(50, dist * Math.exp(e.deltaY * 0.001)));
  render();
}, { passive: false });

window.addEventListener('resize', resize);
resize();
</script>
</body>
</html>
"""


def render_html(title: str, frames: list[dict]) -> str:
    return _REVIEW_HTML.replace("@TITLE@", title).replace("@FRAMES@", json.dumps(frames))


def render_index(plants: list[str]) -> str:
    links = "\n".join(
        f'  <li><a href="{p}/review.html">{p}</a></li>' for p in plants
    )
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<title>sequence review</title></head><body style='background:#0f1014;"
        "color:#d8dae0;font:15px system-ui;padding:24px'>"
        "<h3>sequence review</h3><ul>" + links + "</ul></body></html>"
    )


# ─────────────────────────────────────────────────────────────────────────────
#  Discovery
# ─────────────────────────────────────────────────────────────────────────────
def discover(in_root: Path, plant: str | None) -> dict[str, list[Path]]:
    """Map ``plant_XX`` -> sorted list of ``YYYY-MM-DD_normalized.ply`` paths."""
    by_plant: dict[str, list[Path]] = {}
    for ply in sorted(in_root.rglob("*_normalized.ply")):
        p = ply.parent.name
        if plant and p != plant:
            continue
        by_plant.setdefault(p, []).append(ply)
    return {p: sorted(v) for p, v in sorted(by_plant.items())}


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Coarse-crop + sequence review (step 4).")
    parser.add_argument(
        "--in-root", type=Path,
        default=SCRIPT_PATH.parents[2] / "sequences_f32_normalized",
        help="Root holding the aligned _normalized.ply meshes (default: ./sequences_f32_normalized).",
    )
    parser.add_argument(
        "--out-root", type=Path, default=None,
        help="Root for cropped pcds + review.html; defaults to <in-root>_crop.",
    )
    parser.add_argument("--plant", default=None, help="Only this plant dir (e.g. plant_01).")
    parser.add_argument(
        "--radius", type=float, default=5.0,
        help="Cylinder radius in rim-radius units (5 = 5x the pot radius). 0 disables.",
    )
    parser.add_argument(
        "--viewer-points", type=int, default=40_000,
        help="Max points per date embedded in review.html (0 keeps all).",
    )
    parser.add_argument("--no-review", action="store_true", help="Write pcds only, no HTML.")
    args = parser.parse_args(argv)

    if not args.in_root.is_dir():
        print(f"error: input root not found: {args.in_root}\n"
              f"       run fit_pot_circle.py + align_pot_orientation.py first",
              file=sys.stderr)
        return 2

    args.in_root = args.in_root.resolve()
    args.out_root = (args.out_root.resolve() if args.out_root
                     else args.in_root.parent / (args.in_root.name + "_crop"))

    by_plant = discover(args.in_root, args.plant)
    if not by_plant:
        print(f"no _normalized.ply files matched under {args.in_root}")
        return 2

    print(f"Coarse crop: cylinder radius {args.radius} (0 = keep all)")
    print(f"in  : {args.in_root}")
    print(f"out : {args.out_root}")

    total_pcd = 0
    plant_names: list[str] = []

    for plant, plys in by_plant.items():
        frames: list[dict] = []
        for ply in plys:
            stem = ply.name[: -len("_normalized.ply")]
            mesh = o3d.io.read_triangle_mesh(str(ply))
            if not mesh.has_vertices():
                print(f"  {ply}  empty mesh - skipping")
                continue
            verts = np.asarray(mesh.vertices, dtype=np.float64)
            colors = (np.asarray(mesh.vertex_colors, dtype=np.float64)
                      if mesh.has_vertex_colors() else None)
            n_in = len(verts)
            cropped, colors = crop_cylinder(verts, colors, args.radius)

            out_ply = args.out_root / plant / f"{stem}_crop.ply"
            write_point_cloud(out_ply, cropped, colors)
            total_pcd += 1
            print(f"  {plant}/{stem}  {n_in} -> {len(cropped)} verts  -> {out_ply.name}")

            if not args.no_review:
                thin, tcol = uniform_thin(cropped, colors, args.viewer_points)
                frames.append(pack_frame(stem, thin, tcol))

        if not args.no_review and frames:
            args.out_root.joinpath(plant).mkdir(parents=True, exist_ok=True)
            (args.out_root / plant / "review.html").write_text(
                render_html(plant, frames), encoding="utf-8")
            plant_names.append(plant)

    if not args.no_review and plant_names:
        (args.out_root / "index.html").write_text(
            render_index(plant_names), encoding="utf-8")

    print(f"\nWrote {total_pcd} cropped point clouds into {args.out_root}")
    if not args.no_review:
        print(f"Review pages: {args.out_root / 'index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
