"""Fit a 3D circle to interactively-picked points on a flower pot and normalize the mesh.

For each ``*.ply`` mesh under ``--data-root`` (expected layout
``sequences_f32/plant_XX/YYYY-MM-DD.ply``), this script:

  1. loads the mesh and exposes its vertices as a colored point cloud;
  2. lets the user pick ``N`` points on the pot rim
     (Shift+Left-click to add, Shift+Right-click to undo, Q/Esc to finish);
  3. fits the best-fit plane through the picked points (SVD), projects them onto
     the plane, and fits a 2D algebraic circle  ->  centre, normal, radius;
  4. builds a rigid + uniform-scale transform that sends
       centre -> origin,  normal -> +Z,  radius -> 1;
  5. applies it to the whole mesh and writes, mirroring the source tree into
     ``--out-root``:
         <stem>_normalized.ply       transformed mesh
         <stem>_circle.json          plane/circle params + 4x4 transform
         <stem>_clicked_points.npy   raw 3D coordinates of the picked points

Files that already have both ``_normalized.ply`` and ``_circle.json`` are skipped
unless ``--force`` is given, so an interrupted run can simply be resumed.

If a mesh is too poor to fit (bad reconstruction, rim not visible), close the
picker without selecting anything: a ``<stem>_skipped.json`` marker is written
and the file is passed over on later runs unless ``--force`` is given.

Each mesh is picked and fitted in a **separate child process**.  Open3D leaks
GLFW/OpenGL resources across repeated ``create_window``/``destroy_window`` calls
and eventually dies inside native code, which no Python ``except`` can catch;
isolating each file keeps one such crash from taking down the whole run (the
same reasoning as ``batch_demeter.run_stage_command``).

Examples:
    python scripts/sequences/fit_pot_circle.py --all
    python scripts/sequences/fit_pot_circle.py --plant plant_01
    python scripts/sequences/fit_pot_circle.py --plant plant_01 --date 2026-03-31 --n-points 10
    python scripts/sequences/fit_pot_circle.py --plant plant_01 --date 2026-03-31 --in-process
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import open3d as o3d


#  Absolute path to this script: ``__file__`` may be relative depending on how
#  the interpreter was invoked, and children are spawned with it.
SCRIPT_PATH = Path(__file__).resolve()

#  Exit codes a child returns to the parent.  Anything not listed here - most
#  importantly negative codes such as -1073741819 (0xC0000005, a Windows access
#  violation) - is treated by the parent as a native crash.
STATUS_OK = 0            # outputs written
STATUS_USAGE = 2         # bad arguments
STATUS_SKIPPED_BAD = 3   # user judged the sample unusable; marker written
STATUS_FAILED = 4        # recoverable: empty mesh / <3 points / fit failed
INTERRUPT_EXIT = 130     # Ctrl+C


# ─────────────────────────────────────────────────────────────────────────────
#  1. Best-fit plane via SVD
# ─────────────────────────────────────────────────────────────────────────────
def fit_plane_svd(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit the best-fit plane to ``(N, 3)`` points using SVD on centred data.

    Returns ``(centroid, normal, u_ax, v_ax)`` where ``normal`` is the unit
    normal (smallest singular vector) and ``u_ax``/``v_ax`` are in-plane axes.
    """
    centroid = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - centroid)
    u_ax = vt[0]   # greatest variance  -> in-plane
    v_ax = vt[1]   # second variance    -> in-plane
    normal = vt[2]  # smallest variance -> normal
    return centroid, normal, u_ax, v_ax


# ─────────────────────────────────────────────────────────────────────────────
#  2. 2-D algebraic circle fit   x^2 + y^2 + Dx + Ey + F = 0
# ─────────────────────────────────────────────────────────────────────────────
def fit_circle_2d(pts2: np.ndarray) -> tuple[float, float, float, np.ndarray]:
    """Fit a circle to ``(N, 2)`` points with linear least squares.

    Returns ``(cx, cy, r, residuals)``; ``residuals`` is the signed distance from
    each point to the fitted circle.
    """
    if len(pts2) < 3:
        raise ValueError("need at least 3 points to fit a circle")
    x, y = pts2[:, 0], pts2[:, 1]
    a = np.column_stack([x, y, np.ones(len(x))])
    b = -(x**2 + y**2)
    d, e, f = np.linalg.lstsq(a, b, rcond=None)[0]
    cx = -d / 2
    cy = -e / 2
    r = float(np.sqrt(max(cx**2 + cy**2 - f, 0.0)))
    residuals = np.sqrt((x - cx) ** 2 + (y - cy) ** 2) - r
    return float(cx), float(cy), r, residuals


# ─────────────────────────────────────────────────────────────────────────────
#  3. Rotation: align plane normal -> +Z  (Rodrigues formula)
# ─────────────────────────────────────────────────────────────────────────────
def rotation_normal_to_z(normal: np.ndarray) -> np.ndarray:
    """3x3 rotation ``R`` such that ``R @ normal == [0, 0, 1]``."""
    n = normal / np.linalg.norm(normal)
    z = np.array([0.0, 0.0, 1.0])
    dot = float(np.clip(np.dot(n, z), -1.0, 1.0))

    if abs(dot - 1.0) < 1e-9:          # already +Z
        return np.eye(3)
    if abs(dot + 1.0) < 1e-9:          # exactly -Z: flip around X
        return np.diag([1.0, -1.0, -1.0])

    axis = np.cross(n, z)
    axis /= np.linalg.norm(axis)
    angle = np.arccos(dot)

    k = np.array([
        [0, -axis[2], axis[1]],
        [axis[2], 0, -axis[0]],
        [-axis[1], axis[0], 0],
    ])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


# ─────────────────────────────────────────────────────────────────────────────
#  4. Build full 4x4 transform:  scale . rotate . translate
# ─────────────────────────────────────────────────────────────────────────────
def build_transform_4x4(centre_3d: np.ndarray, normal: np.ndarray, radius: float) -> np.ndarray:
    """Return ``T`` (4x4) so ``T @ [p; 1]`` maps a point on the circle to the
    unit circle in the XY plane (translate -> rotate -> uniform scale)."""
    t_t = np.eye(4)
    t_t[:3, 3] = -centre_3d

    t_r = np.eye(4)
    t_r[:3, :3] = rotation_normal_to_z(normal)

    s = 1.0 / radius
    t_s = np.diag([s, s, s, 1.0])

    return t_s @ t_r @ t_t


# ─────────────────────────────────────────────────────────────────────────────
#  5. Apply a 4x4 transform to a TriangleMesh
# ─────────────────────────────────────────────────────────────────────────────
def apply_transform_to_mesh(mesh: o3d.geometry.TriangleMesh, t4: np.ndarray) -> o3d.geometry.TriangleMesh:
    """Return a new mesh with vertices (and normals, if present) transformed by ``t4``."""
    verts = np.asarray(mesh.vertices)
    ones = np.ones((len(verts), 1))
    verts_t = (t4 @ np.hstack([verts, ones]).T).T[:, :3]

    #  ascontiguousarray is not cosmetic: both arrays here are transposed views,
    #  and open3d 0.18 built against numpy 1.x segfaults (0xC0000005) rather than
    #  raising when Vector3dVector is handed a non-C-contiguous buffer under
    #  numpy 2.  It is a no-op when the array is already contiguous.
    out = o3d.geometry.TriangleMesh()
    out.vertices = o3d.utility.Vector3dVector(np.ascontiguousarray(verts_t))
    out.triangles = mesh.triangles

    if mesh.has_vertex_normals():
        r3 = t4[:3, :3]
        norms = np.asarray(mesh.vertex_normals)
        nt = (r3 @ norms.T).T
        lens = np.linalg.norm(nt, axis=1, keepdims=True)
        lens[lens == 0] = 1.0
        out.vertex_normals = o3d.utility.Vector3dVector(np.ascontiguousarray(nt / lens))

    if mesh.has_vertex_colors():
        out.vertex_colors = mesh.vertex_colors

    return out


# ─────────────────────────────────────────────────────────────────────────────
#  6. Interactive point picking
# ─────────────────────────────────────────────────────────────────────────────
def mesh_vertices_to_pcd(mesh: o3d.geometry.TriangleMesh) -> o3d.geometry.PointCloud:
    """Expose mesh vertices (with colors, if present) as a point cloud for picking."""
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(mesh.vertices, dtype=np.float64))
    if mesh.has_vertex_colors():
        pcd.colors = o3d.utility.Vector3dVector(np.asarray(mesh.vertex_colors, dtype=np.float64))
    else:
        pcd.paint_uniform_color([0.75, 0.75, 0.75])
    return pcd


def downsample_pcd(pcd: o3d.geometry.PointCloud, max_points: int) -> o3d.geometry.PointCloud:
    """Thin the picking cloud to at most ``max_points`` points (0 disables).

    Uses ``uniform_down_sample`` rather than ``voxel_down_sample`` on purpose:
    it keeps every k-th point verbatim, so a picked point is an exact original
    vertex coordinate.  Voxel downsampling averages positions within each voxel,
    which would smear the pot rim and bias the fitted centre and radius - and
    the radius is the normalization scale factor.

    Only the cloud shown in the picker is thinned; the full-resolution mesh is
    still what gets transformed and written out.
    """
    n = len(pcd.points)
    if max_points <= 0 or n <= max_points:
        return pcd
    every_k = int(np.ceil(n / max_points))
    out = pcd.uniform_down_sample(every_k)
    print(f"  Picker cloud   : {n} -> {len(out.points)} points (every {every_k}th)")
    return out


def pick_points(pcd: o3d.geometry.PointCloud, name: str, n_points: int) -> np.ndarray | None:
    """Open a ``VisualizerWithEditing`` window and return the picked 3D coords.

    Returns ``None`` if the user picked nothing.
    """
    print(f"\n{'─' * 60}")
    print(f"  File : {name}")
    print(f"  Pick {n_points} points on the pot rim.")
    print(f"  Shift + Left-click   -> add point")
    print(f"  Shift + Right-click  -> undo last point")
    print(f"  Q / Esc              -> confirm and close")
    print(f"{'─' * 60}\n")

    vis = o3d.visualization.VisualizerWithEditing()
    vis.create_window(
        window_name=(f"Pick {n_points} pts on pot | {name} | Shift+Click, Q=done"),
        width=1280, height=800,
    )
    vis.add_geometry(pcd)
    vis.run()
    vis.destroy_window()

    indices = vis.get_picked_points()
    if not indices:
        print("  Warning: no points picked - skipping this file.")
        return None
    if len(indices) != n_points:
        print(f"  Warning: expected {n_points}, got {len(indices)} - proceeding anyway.")

    pts = np.asarray(pcd.points)[indices]
    print(f"  Picked {len(pts)} point(s):")
    for i, p in enumerate(pts):
        print(f"    [{i}]  ({p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f})")
    return pts


# ─────────────────────────────────────────────────────────────────────────────
#  7. Unit-circle line set (preview overlay)
# ─────────────────────────────────────────────────────────────────────────────
def unit_circle_lineset(n: int = 128) -> o3d.geometry.LineSet:
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pts = np.column_stack([np.cos(theta), np.sin(theta), np.zeros(n)])
    lines = [[i, (i + 1) % n] for i in range(n)]
    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(pts)
    ls.lines = o3d.utility.Vector2iVector(lines)
    ls.paint_uniform_color([1.0, 0.15, 0.15])
    return ls


def preview_normalized_mesh(mesh: o3d.geometry.TriangleMesh, stem: str) -> None:
    geom = [
        mesh,
        unit_circle_lineset(),
        o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5),
    ]
    o3d.visualization.draw_geometries(
        geom,
        window_name=f"Normalized - {stem}  (red = unit circle, axes = XYZ)",
        width=1024, height=768,
    )


# ─────────────────────────────────────────────────────────────────────────────
#  8. Output bookkeeping (done / skipped markers)
# ─────────────────────────────────────────────────────────────────────────────
def skip_marker_path(out_dir: Path, stem: str) -> Path:
    return out_dir / f"{stem}_skipped.json"


def is_already_done(out_dir: Path, stem: str) -> bool:
    """True when both the normalized mesh and the circle params exist."""
    return (out_dir / f"{stem}_normalized.ply").exists() and \
           (out_dir / f"{stem}_circle.json").exists()


def is_skipped(out_dir: Path, stem: str) -> bool:
    """True when this mesh was previously marked unusable."""
    return skip_marker_path(out_dir, stem).exists()


def write_skip_marker(
    out_dir: Path,
    stem: str,
    ply_path: Path,
    reason: str,
    n_picked: int = 0,
) -> Path:
    """Record that ``ply_path`` was deliberately skipped.

    Creates ``out_dir`` itself: skipping happens before the fit, so the usual
    ``mkdir`` on the success path has not run yet.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    path = skip_marker_path(out_dir, stem)
    path.write_text(
        json.dumps({
            "reason": reason,
            "source_file": str(ply_path),
            "skipped_at": datetime.now().isoformat(timespec="seconds"),
            "n_points_picked": int(n_picked),
        }, indent=2),
        encoding="utf-8",
    )
    print(f"  Wrote skip marker   -> {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
#  9. Per-file pipeline
# ─────────────────────────────────────────────────────────────────────────────
def process_ply(
    ply_path: Path,
    out_dir: Path,
    n_points: int,
    force: bool,
    preview: bool,
    pick_max_points: int,
) -> int:
    """Pick, fit and normalize one mesh.  Returns one of the ``STATUS_*`` codes."""
    stem = ply_path.stem
    print(f"\n{'=' * 60}")
    print(f"  Processing : {ply_path}")

    normalized_path = out_dir / f"{stem}_normalized.ply"
    json_path = out_dir / f"{stem}_circle.json"
    clicked_path = out_dir / f"{stem}_clicked_points.npy"
    skip_path = skip_marker_path(out_dir, stem)

    if not force:
        if is_already_done(out_dir, stem):
            print("  Already done - skipping (use --force to redo).")
            return STATUS_OK
        if is_skipped(out_dir, stem):
            print("  Already marked bad quality - skipping (use --force to redo).")
            return STATUS_SKIPPED_BAD

    mesh = o3d.io.read_triangle_mesh(str(ply_path))
    if not mesh.has_vertices():
        print("  Error: empty or unreadable mesh - skipping.")
        return STATUS_FAILED

    pcd = downsample_pcd(mesh_vertices_to_pcd(mesh), pick_max_points)
    picked = pick_points(pcd, ply_path.name, n_points)
    if picked is None:
        write_skip_marker(out_dir, stem, ply_path, "user-skipped-bad-quality")
        return STATUS_SKIPPED_BAD
    if len(picked) < 3:
        print("  Error: need >= 3 points to fit a circle - skipping.")
        return STATUS_FAILED

    # Fit best-fit plane through the picked points
    centroid, normal, u_ax, v_ax = fit_plane_svd(picked)

    # Project picked points onto the local 2-D plane frame
    pts_c = picked - centroid
    pts_2d = np.column_stack([pts_c @ u_ax, pts_c @ v_ax])

    # Fit 2-D circle in the plane frame
    try:
        cx2, cy2, radius, residuals = fit_circle_2d(pts_2d)
    except ValueError as exc:
        print(f"  Error: circle fit failed: {exc}")
        return STATUS_FAILED

    rms = float(np.sqrt(np.mean(residuals**2)))
    mx = float(np.max(np.abs(residuals)))
    print(f"\n  Plane normal   : ({normal[0]:.4f}, {normal[1]:.4f}, {normal[2]:.4f})")
    print(f"  Circle centre  : 2D=({cx2:.4f}, {cy2:.4f})  radius={radius:.6f}")
    print(f"  Fit residuals  : RMS={rms:.6f}  max={mx:.6f}")

    # Circle centre back in world 3-D coordinates
    centre_3d = centroid + cx2 * u_ax + cy2 * v_ax

    # Build and apply the transform
    t4 = build_transform_4x4(centre_3d, normal, radius)
    new_mesh = apply_transform_to_mesh(mesh, t4)

    # Save outputs.  Clear any stale skip marker: this file is good now, and
    # leaving the marker would make a later non-force run skip it again.
    out_dir.mkdir(parents=True, exist_ok=True)
    skip_path.unlink(missing_ok=True)
    np.save(str(clicked_path), picked)
    o3d.io.write_triangle_mesh(str(normalized_path), new_mesh)

    meta = {
        "source_file": str(ply_path),
        "n_points_picked": int(len(picked)),
        "clicked_points_3d": picked.tolist(),
        "plane_centroid": centroid.tolist(),
        "plane_normal": normal.tolist(),
        "circle_centre_3d": centre_3d.tolist(),
        "circle_radius": float(radius),
        "scale_factor": float(1.0 / radius),
        "fit_residuals_rms": rms,
        "fit_residuals_max": mx,
        "transform_matrix_4x4": t4.tolist(),
    }
    json_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"  Saved clicked points -> {clicked_path}")
    print(f"  Saved circle params  -> {json_path}")
    print(f"  Saved normalized mesh-> {normalized_path}")

    if preview:
        preview_normalized_mesh(new_mesh, stem)

    return STATUS_OK


# ─────────────────────────────────────────────────────────────────────────────
#  10. File discovery
# ─────────────────────────────────────────────────────────────────────────────
def discover_plys(data_root: Path, plant: str | None, date: str | None) -> list[Path]:
    plys = sorted(data_root.rglob("*.ply"))
    if plant:
        plys = [f for f in plys if f.parent.name == plant]
    if date:
        plys = [f for f in plys if f.stem == date]
    return plys


# ─────────────────────────────────────────────────────────────────────────────
#  11. Child (one mesh) and parent (drive one child per mesh)
# ─────────────────────────────────────────────────────────────────────────────
def build_child_command(args: argparse.Namespace, ply_path: Path) -> list[str]:
    """argv for the child that handles exactly ``ply_path``.

    ``--plant`` and ``--date`` are both passed: a date alone matches the same
    stem under every plant directory, so only the pair is unique.
    """
    cmd = [
        sys.executable, str(SCRIPT_PATH),
        "--in-process",
        "--plant", ply_path.parent.name,
        "--date", ply_path.stem,
        "--data-root", str(args.data_root),
        "--out-root", str(args.out_root),
        "--n-points", str(args.n_points),
        "--pick-max-points", str(args.pick_max_points),
    ]
    if args.force:
        cmd.append("--force")
    if args.preview:
        cmd.append("--preview")
    return cmd


def run_single_file(plys: list[Path], args: argparse.Namespace) -> int:
    """Child path: process one mesh in this process and return its status."""
    if len(plys) != 1:
        print(
            f"error: --in-process needs exactly one .ply, matched {len(plys)}; "
            f"pass both --plant and --date",
            file=sys.stderr,
        )
        return STATUS_USAGE

    ply_path = plys[0]
    out_dir = args.out_root / ply_path.relative_to(args.data_root).parent
    try:
        return process_ply(
            ply_path, out_dir, args.n_points, args.force,
            args.preview, args.pick_max_points,
        )
    except KeyboardInterrupt:
        print("\n  Interrupted.")
        return INTERRUPT_EXIT


def run_parent(plys: list[Path], args: argparse.Namespace) -> int:
    """Parent path: one child process per mesh, surviving child crashes."""
    print(f"\n{'=' * 60}")
    print(f"  Pot Circle Fit + Normalize")
    print(f"  Data root : {args.data_root}")
    print(f"  Output    : {args.out_root}")
    print(f"  Files     : {len(plys)}")
    print(f"  N pts     : {args.n_points} per file")
    print(f"  Picker cap: {args.pick_max_points or 'disabled (full resolution)'}")
    print(f"{'=' * 60}")

    processed = already_done = bad_quality = failed = 0
    crashed: list[Path] = []
    interrupted = False

    for ply_path in plys:
        rel = ply_path.relative_to(args.data_root)
        out_dir = args.out_root / rel.parent
        stem = ply_path.stem

        # Cheap pre-checks, so finished work never pays for a child spawn
        # (~1-2s of open3d import each).
        if not args.force:
            if is_already_done(out_dir, stem):
                already_done += 1
                print(f"  {rel}  already done - skipping.")
                continue
            if is_skipped(out_dir, stem):
                bad_quality += 1
                print(f"  {rel}  marked bad quality - skipping (use --force to redo).")
                continue

        # stdout/stderr are deliberately inherited: the picking instructions and
        # fit residuals have to reach the terminal live.  Flush first, or our own
        # buffered output lands after the child's when the run is piped to a log.
        sys.stdout.flush()
        proc = subprocess.Popen(build_child_command(args, ply_path))
        try:
            code = proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
            proc.wait()
            interrupted = True
            break

        if code == STATUS_OK:
            processed += 1
        elif code == STATUS_SKIPPED_BAD:
            bad_quality += 1
        elif code == STATUS_FAILED:
            failed += 1
        elif code == INTERRUPT_EXIT:
            interrupted = True
            break
        else:
            crashed.append(ply_path)
            print(f"  {rel}  CRASHED (exit code {code}) - continuing to next file.")

    print(f"\n{'=' * 60}")
    print(f"  Summary")
    print(f"    processed              : {processed}")
    print(f"    skipped (already done) : {already_done}")
    print(f"    skipped (bad quality)  : {bad_quality}")
    print(f"    failed (recoverable)   : {failed}")
    print(f"    crashed                : {len(crashed)}")
    if crashed:
        print(f"\n  Crashed files - not marked done, just rerun to retry them:")
        for ply_path in crashed:
            print(f"    {ply_path.relative_to(args.data_root)}")
    if interrupted:
        print(f"\n  Interrupted - progress is saved; rerun the same command to resume.")
    print(f"\n  Results in: {args.out_root}")
    print(f"{'=' * 60}\n")
    return 0


# ─────────────────────────────────────────────────────────────────────────────
#  12. main
# ─────────────────────────────────────────────────────────────────────────────
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fit a circle to picked points on a pot rim and normalize the mesh.",
    )
    parser.add_argument(
        "--data-root", type=Path,
        default=Path(__file__).resolve().parents[2] / "sequences_f32",
        help="Root directory containing plant_XX/*.ply (default: ./sequences_f32).",
    )
    parser.add_argument(
        "--out-root", type=Path, default=None,
        help="Root for outputs; defaults to <data-root>_normalized next to --data-root.",
    )
    parser.add_argument("--plant", default=None, help="Only process this plant dir (e.g. plant_01).")
    parser.add_argument("--date", default=None, help="Only process this date stem (e.g. 2026-03-31).")
    parser.add_argument(
        "--all", action="store_true",
        help="Process every plant/date. This is already the behaviour when neither "
             "--plant nor --date is given, so the flag is purely explicit.",
    )
    parser.add_argument("--n-points", type=int, default=8, help="Points to pick per mesh (>= 3).")
    parser.add_argument("--force", action="store_true", help="Redo files that are already done or marked bad.")
    parser.add_argument("--preview", action="store_true", help="Show the normalized mesh after each fit.")
    parser.add_argument(
        "--pick-max-points", type=int, default=200_000,
        help="Thin the picking cloud to at most this many points (0 disables). "
             "Only affects the picker window, never the mesh that is written out.",
    )
    parser.add_argument(
        "--in-process", action="store_true",
        help="Process the single selected mesh in this process instead of spawning "
             "a child. Requires --plant and --date. Used internally when the parent "
             "drives one child per mesh; also handy for debugging one file.",
    )
    args = parser.parse_args(argv)

    if args.n_points < 3:
        print("error: --n-points must be >= 3", file=sys.stderr)
        return STATUS_USAGE

    if not args.data_root.is_dir():
        print(f"error: data root not found: {args.data_root}", file=sys.stderr)
        return STATUS_USAGE

    # Resolve up front: rglob then yields absolute paths so relative_to() is
    # safe, and children inherit absolute roots regardless of their cwd.
    args.data_root = args.data_root.resolve()
    args.out_root = (args.out_root.resolve() if args.out_root
                     else args.data_root.parent / (args.data_root.name + "_normalized"))

    plys = discover_plys(args.data_root, args.plant, args.date)
    if not plys:
        print(f"no .ply files matched under {args.data_root} "
              f"(plant={args.plant!r}, date={args.date!r})")
        return STATUS_USAGE

    return run_single_file(plys, args) if args.in_process else run_parent(plys, args)


if __name__ == "__main__":
    raise SystemExit(main())
