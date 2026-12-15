#!/usr/bin/env python3
"""Annotate the in-plane (spin) orientation of each plant so all dates line up.

``fit_pot_circle.py`` pins the rim to the unit circle and
``align_pot_orientation.py`` fixes the +Z sign, but neither constrains the
rotation *about* Z.  The plant's heading in the XY plane is therefore arbitrary
per date, so scrubbing the growth sequence looks like the plant is spinning.

This script fixes that heading.  For every normalized mesh it:

  1. loads ``<stem>_normalized.ply`` (already plant-up);
  2. lets the user pick ONE point that marks the root/stem position in the pot;
  3. takes that point's azimuth in the XY plane (``phi = atan2(y, x)``) and
     rotates the mesh about Z by ``-phi`` so the root lands on the +X axis - the
     same heading for every date of the plant;
  4. rewrites ``<stem>_normalized.ply`` and records the rotation in a new
     ``spin`` block of ``<stem>_circle.json``.

The rotation is ``Rz`` about the origin: it keeps the rim circle (z = 0, unit
circle) and the +Z axis exactly where they are, so it composes cleanly with the
earlier normalize + flip stages.  ``transform_matrix_4x4`` is updated so it
still describes the full original -> final transform.

If a reconstruction is too poor to locate the root/stem, close the picker
without picking and answer ``s`` at the follow-up prompt: the spin is marked
``skipped`` in ``<stem>_circle.json`` and the file is passed over on later runs
unless ``--force`` is given (answering ``u`` leaves it undecided and offers it
again next time).

Each mesh is handled in a **separate child process**, for the same reason
``fit_pot_circle.py`` does it: Open3D leaks GLFW/OpenGL resources across repeated
``create_window``/``destroy_window`` calls and eventually dies inside native code.

Run this only after ``align_pot_orientation.py`` has settled the +Z sign.

Examples:
    python scripts/sequences/annotate_plant_root_in_pot.py --all
    python scripts/sequences/annotate_plant_root_in_pot.py --plant plant_01
    python scripts/sequences/annotate_plant_root_in_pot.py --plant plant_01 --date 2026-03-31 --in-process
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

#  Shared on purpose with the earlier stages - see align_pot_orientation.py's
#  note about why the transform helpers must not drift between scripts.
from align_pot_orientation import (
    INTERRUPT_EXIT,
    STATUS_FAILED,
    STATUS_OK,
    STATUS_UNDECIDED,
    STATUS_USAGE,
    atomic_write_mesh,
    atomic_write_text,
    axes_lineset,
    read_circle_json,
    unit_circle_lineset,
)
from fit_pot_circle import apply_transform_to_mesh

#  A distinct exit code from STATUS_UNDECIDED (3) and STATUS_FAILED (4): the user
#  judged the reconstruction too poor to locate the root/stem, so the spin is
#  marked "skipped" in the circle json and never re-offered unless --force.
STATUS_SKIPPED_BAD = 5

SCRIPT_PATH = Path(__file__).resolve()


# ─────────────────────────────────────────────────────────────────────────────
#  1. The spin rotation: Rz so that (x, y) lands on +X
# ─────────────────────────────────────────────────────────────────────────────
def spin_rotation_to_x(point: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Return ``(Rz4, c, s)`` where ``Rz4`` rotates about Z so the XY projection
    of ``point`` lands on the +X axis.

    With ``phi = atan2(y, x)`` and ``r = hypot(x, y)`` the rotation angle is
    ``-phi``: ``c = x/r``, ``s = -y/r``.  ``Rz4 @ [x, y, z, 1] == [r, 0, z, 1]``.
    """
    x, y = float(point[0]), float(point[1])
    r = float(np.hypot(x, y))
    c = x / r
    s = -y / r
    rz = np.eye(4)
    rz[0, 0] = c
    rz[0, 1] = -s
    rz[1, 0] = s
    rz[1, 1] = c
    return rz, c, s


def _rot2x2_to_rz4(rot: list) -> np.ndarray:
    """Reconstruct the 4x4 ``Rz`` from the stored 2x2 ``[[c, -s], [s, c]]``."""
    m00, m01 = rot[0]
    m10, m11 = rot[1]
    rz = np.eye(4)
    rz[0, 0] = m00
    rz[0, 1] = m01
    rz[1, 0] = m10
    rz[1, 1] = m11
    return rz


def undo_spin(mesh: o3d.geometry.TriangleMesh, meta: dict, rot: list) -> o3d.geometry.TriangleMesh:
    """Undo a recorded spin so a ``--force`` redo re-picks on the canonical frame.

    The spin is a pure rotation about Z, so its inverse is the transpose.  The
    mesh is rotated back and the spin is backed out of ``transform_matrix_4x4``;
    the ``spin`` block is dropped so the record reads unspun.  The caller writes
    both back to disk so an interrupted re-pick leaves a consistent, re-runnable
    canonical state (this is what keeps ``rotation_2x2`` the NET rotation).
    """
    rz_inv = _rot2x2_to_rz4(rot).T
    mesh = apply_transform_to_mesh(mesh, rz_inv)
    meta["transform_matrix_4x4"] = (
        rz_inv @ np.asarray(meta["transform_matrix_4x4"], dtype=float)).tolist()
    meta.pop("spin", None)
    return mesh


# ─────────────────────────────────────────────────────────────────────────────
#  2. Picking cloud
# ─────────────────────────────────────────────────────────────────────────────
def mesh_to_picking_cloud(mesh: o3d.geometry.TriangleMesh) -> o3d.geometry.PointCloud:
    """Mesh vertices as a colored point cloud for the picker (grey fallback via
    a buffer, not ``paint_uniform_color`` which segfaults on this open3d/numpy)."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(verts)
    if mesh.has_vertex_colors():
        pcd.colors = o3d.utility.Vector3dVector(
            np.asarray(mesh.vertex_colors, dtype=np.float64))
    else:
        pcd.colors = o3d.utility.Vector3dVector(np.tile([0.75, 0.75, 0.75], (len(verts), 1)))
    return pcd


def uniform_thin_pcd(pcd: o3d.geometry.PointCloud, max_points: int) -> o3d.geometry.PointCloud:
    """Thin to at most ``max_points`` points, keeping exact vertices (every k-th)."""
    pts = np.asarray(pcd.points)
    cols = np.asarray(pcd.colors)
    n = len(pts)
    if max_points <= 0 or n <= max_points:
        return pcd
    idx = np.linspace(0, n - 1, max_points, dtype=int)
    out = o3d.geometry.PointCloud()
    out.points = o3d.utility.Vector3dVector(np.ascontiguousarray(pts[idx]))
    out.colors = o3d.utility.Vector3dVector(np.ascontiguousarray(cols[idx]))
    return out


def pick_root_point(pcd: o3d.geometry.PointCloud, name: str) -> np.ndarray | None:
    """Open a picker and return the one 3D point the user chose, or ``None``."""
    print(f"\n{'─' * 60}")
    print(f"  File : {name}")
    print(f"  Click ONE point on the plant root / stem, where it enters the pot.")
    print(f"  Only its (x, y) heading matters - the z height is ignored.")
    print(f"  Shift + Left-click   -> set point")
    print(f"  Shift + Right-click  -> undo last point")
    print(f"  Q / Esc              -> confirm and close")
    print(f"  Closing without picking asks: skip (bad recon) or leave undecided.")
    print(f"{'─' * 60}\n")

    vis = o3d.visualization.VisualizerWithEditing()
    vis.create_window(
        window_name=f"Click 1 pt on the ROOT | {name} | Shift+Click, Q=done",
        width=1280, height=800,
    )
    vis.add_geometry(pcd)
    vis.run()
    vis.destroy_window()

    indices = vis.get_picked_points()
    if not indices:
        print("  No point picked.")
        return None
    pt = np.asarray(pcd.points)[indices[-1]]
    print(f"  Root point: ({pt[0]:.4f}, {pt[1]:.4f}, {pt[2]:.4f})")
    return pt


# ─────────────────────────────────────────────────────────────────────────────
#  3. Spin bookkeeping
# ─────────────────────────────────────────────────────────────────────────────
def spin_block(meta: dict) -> dict:
    block = meta.get("spin")
    return block if isinstance(block, dict) else {}


def is_spun(meta: dict) -> bool:
    """True when a previous run finished recording a spin decision."""
    return spin_block(meta).get("state") == "done"


def is_skipped(meta: dict) -> bool:
    """True when a previous run marked this mesh's spin as bad reconstruction."""
    return spin_block(meta).get("state") == "skipped"


def write_skip_marker(json_path: Path, meta: dict, reason: str) -> None:
    """Record that the spin was deliberately skipped (bad reconstruction).

    Lives in the same ``spin`` block as a success, so the mesh's ``_circle.json``
    stays the single source of truth.  ``is_spun`` ignores it (it only counts
    ``state == "done"``), and ``--force`` clears it on a redo.
    """
    meta["spin"] = {
        "state": "skipped",
        "reason": reason,
        "skipped_at": datetime.now().isoformat(timespec="seconds"),
    }
    atomic_write_text(json_path, json.dumps(meta, indent=2))
    print(f"  Recorded skip       -> {json_path}")


def ask_skip_or_undecided(name: str) -> bool:
    """Terminal prompt after a spin could not be determined.

    Returns True to mark the file skipped (never re-offered unless --force),
    False to leave it undecided (re-offered on the next run).  Closing the picker
    without a point is ambiguous - it can mean "bad reconstruction, give up" or
    "can't decide right now" - so the answer is asked here rather than guessed.
    """
    while True:
        ans = input(f"  {name}: skip as bad reconstruction [s], or leave "
                    f"undecided [u]? [s/u]: ").strip().lower()
        if ans in ("s", "skip"):
            return True
        if ans in ("", "u", "undecided"):
            return False
        print("  Please answer s (skip) or u (undecided).")


def preview_spin(mesh: o3d.geometry.TriangleMesh, stem: str) -> None:
    o3d.visualization.draw_geometries(
        [mesh, unit_circle_lineset(), axes_lineset()],
        window_name=f"Spin-aligned - {stem}  (red = rim circle, +X = root heading)",
        width=1024, height=768,
    )


# ─────────────────────────────────────────────────────────────────────────────
#  4. Per-file pipeline
# ─────────────────────────────────────────────────────────────────────────────
def process_one(
    json_path: Path,
    force: bool,
    preview: bool,
    pick_max_points: int,
    min_radius: float,
) -> int:
    """Align one mesh's spin.  Returns a ``STATUS_*`` code."""
    out_dir = json_path.parent
    stem = json_path.name[: -len("_circle.json")]
    mesh_path = out_dir / f"{stem}_normalized.ply"

    print(f"\n{'=' * 60}")
    print(f"  Processing : {mesh_path}")

    meta = read_circle_json(json_path)
    if meta is None:
        return STATUS_FAILED

    if is_spun(meta) and not force:
        print("  Already spin-aligned - skipping (use --force to redo).")
        return STATUS_OK

    if is_skipped(meta) and not force:
        print("  Already marked bad reconstruction - skipping (use --force to redo).")
        return STATUS_SKIPPED_BAD

    if not mesh_path.exists():
        print(f"  Error: {mesh_path.name} is missing - rerun the earlier stages.")
        return STATUS_FAILED

    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    if not mesh.has_vertices():
        print("  Error: empty or unreadable mesh - skipping.")
        return STATUS_FAILED

    # A --force redo of an already-spun mesh must re-pick on the canonical
    # (unspun) frame, otherwise rotation_2x2 would record only the incremental
    # re-rotation instead of the NET (canonical -> +X) rotation.  Persist the
    # un-spin immediately so an interrupted re-pick leaves a consistent,
    # re-runnable unspun state.
    prev_rot = spin_block(meta).get("rotation_2x2")
    if is_spun(meta) and prev_rot:
        mesh = undo_spin(mesh, meta, prev_rot)
        atomic_write_mesh(mesh_path, mesh)
        atomic_write_text(json_path, json.dumps(meta, indent=2))
        print(f"  Undid previous spin -> canonical frame; re-pick the root.")

    pcd = uniform_thin_pcd(mesh_to_picking_cloud(mesh), pick_max_points)
    ref = pick_root_point(pcd, mesh_path.name)
    if ref is None:
        if ask_skip_or_undecided(mesh_path.name):
            write_skip_marker(json_path, meta, "bad-reconstruction")
            return STATUS_SKIPPED_BAD
        return STATUS_UNDECIDED

    # A root all but on the Z axis has no azimuth - the spin is undefined there.
    radial = float(np.hypot(ref[0], ref[1]))
    if radial < min_radius:
        print(f"  Root point is only {radial:.4f} from the Z axis "
              f"(need >= {min_radius}) - its azimuth is undefined.")
        if ask_skip_or_undecided(mesh_path.name):
            write_skip_marker(json_path, meta, "root-on-z-axis")
            return STATUS_SKIPPED_BAD
        return STATUS_UNDECIDED

    rz, c, s = spin_rotation_to_x(ref)
    azimuth_deg = float(np.degrees(np.arctan2(ref[1], ref[0])))

    oriented = apply_transform_to_mesh(mesh, rz)
    atomic_write_mesh(mesh_path, oriented)
    print(f"  Rotated about Z    -> {mesh_path}")

    # The spin happens in normalized space, after everything else, so it is
    # composed on the left of the stored transform.
    meta["transform_matrix_4x4"] = (
        rz @ np.asarray(meta["transform_matrix_4x4"], dtype=float)).tolist()

    meta["spin"] = {
        "state": "done",
        "method": "root-click",
        "reference_point_normalized": np.asarray(ref, dtype=float).tolist(),
        "reference_azimuth_deg": round(azimuth_deg, 4),
        "aligned_azimuth_deg": 0.0,
        "rotate_deg": round(-azimuth_deg, 4),
        "rotation_2x2": [[c, -s], [s, c]],
        "annotated_at": datetime.now().isoformat(timespec="seconds"),
    }
    atomic_write_text(json_path, json.dumps(meta, indent=2))
    print(f"  Recorded spin      -> {json_path}  (azimuth {azimuth_deg:+.2f} deg -> +X)")

    if preview:
        preview_spin(oriented, stem)

    return STATUS_OK


# ─────────────────────────────────────────────────────────────────────────────
#  5. File discovery
# ─────────────────────────────────────────────────────────────────────────────
def discover_fitted(out_root: Path, plant: str | None, date: str | None) -> list[Path]:
    found = sorted(out_root.rglob("*_circle.json"))
    if plant:
        found = [f for f in found if f.parent.name == plant]
    if date:
        found = [f for f in found if f.name == f"{date}_circle.json"]
    return found


# ─────────────────────────────────────────────────────────────────────────────
#  6. Child / parent
# ─────────────────────────────────────────────────────────────────────────────
def build_child_command(args: argparse.Namespace, json_path: Path) -> list[str]:
    cmd = [
        sys.executable, str(SCRIPT_PATH),
        "--in-process",
        "--plant", json_path.parent.name,
        "--date", json_path.name[: -len("_circle.json")],
        "--out-root", str(args.out_root),
        "--pick-max-points", str(args.pick_max_points),
        "--min-radius", str(args.min_radius),
    ]
    if args.force:
        cmd.append("--force")
    if args.preview:
        cmd.append("--preview")
    return cmd


def run_single_file(found: list[Path], args: argparse.Namespace) -> int:
    if len(found) != 1:
        print(f"error: --in-process needs exactly one _circle.json, matched {len(found)}; "
              f"pass both --plant and --date", file=sys.stderr)
        return STATUS_USAGE
    try:
        return process_one(
            found[0], args.force, args.preview,
            args.pick_max_points, args.min_radius,
        )
    except KeyboardInterrupt:
        print("\n  Interrupted.")
        return INTERRUPT_EXIT


def run_parent(found: list[Path], args: argparse.Namespace) -> int:
    print(f"\n{'=' * 60}")
    print(f"  Pot Spin Annotation (root -> +X)")
    print(f"  Output    : {args.out_root}")
    print(f"  Files     : {len(found)}")
    print(f"{'=' * 60}")

    annotated = already_done = bad_recon = undecided = failed = 0
    crashed: list[Path] = []
    interrupted = False

    for json_path in found:
        rel = json_path.relative_to(args.out_root)
        if not args.force:
            meta = read_circle_json(json_path)
            if meta is not None and is_spun(meta):
                already_done += 1
                print(f"  {rel}  already spin-aligned - skipping.")
                continue
            if meta is not None and is_skipped(meta):
                bad_recon += 1
                print(f"  {rel}  marked bad reconstruction - skipping (use --force to redo).")
                continue

        sys.stdout.flush()
        proc = subprocess.Popen(build_child_command(args, json_path))
        try:
            code = proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
            proc.wait()
            interrupted = True
            break

        if code == STATUS_OK:
            annotated += 1
        elif code == STATUS_SKIPPED_BAD:
            bad_recon += 1
        elif code == STATUS_UNDECIDED:
            undecided += 1
        elif code == STATUS_FAILED:
            failed += 1
        elif code == INTERRUPT_EXIT:
            interrupted = True
            break
        elif code == STATUS_USAGE:
            failed += 1
            print(f"  {rel}  vanished or no longer unique - skipping.")
        else:
            crashed.append(json_path)
            print(f"  {rel}  CRASHED (exit code {code}) - continuing to next file.")

    print(f"\n{'=' * 60}")
    print(f"  Summary")
    print(f"    annotated              : {annotated}")
    print(f"    skipped (already done) : {already_done}")
    print(f"    skipped (bad recon)    : {bad_recon}")
    print(f"    left undecided         : {undecided}")
    print(f"    failed                 : {failed}")
    print(f"    crashed                : {len(crashed)}")
    if crashed:
        print(f"\n  Crashed files - just rerun to retry them:")
        for json_path in crashed:
            print(f"    {json_path.relative_to(args.out_root)}")
    if interrupted:
        print(f"\n  Interrupted - progress is saved; rerun the same command to resume.")
    print(f"{'=' * 60}\n")
    return 0


# ─────────────────────────────────────────────────────────────────────────────
#  7. Self-test
# ─────────────────────────────────────────────────────────────────────────────
def self_test() -> int:
    import tempfile

    checks = 0

    # -- spin_rotation_to_x sends (x,y,z) to (r,0,z), fixes z and the rim ------
    for x, y in [(1.0, 0.0), (0.0, 1.0), (-1.0, 1.0), (0.6, 0.8), (0.0, -2.0)]:
        rz, c, s = spin_rotation_to_x(np.array([x, y, 3.0]))
        q = rz @ np.array([x, y, 1.5, 1.0])
        r = np.hypot(x, y)
        assert abs(q[0] - r) < 1e-9, f"x must become r for ({x},{y})"
        assert abs(q[1]) < 1e-9, f"y must become 0 for ({x},{y})"
        assert abs(q[2] - 1.5) < 1e-9, "z must not change"
        assert abs(np.linalg.det(rz[:3, :3]) - 1.0) < 1e-9, "must be a rotation"
        checks += 4

    # -- rim circle (unit circle, z=0) is invariant ---------------------------
    theta = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    circle = np.column_stack([np.cos(theta), np.sin(theta), np.zeros(64), np.ones(64)])
    rz, _, _ = spin_rotation_to_x(np.array([0.6, 0.8, 0.0]))
    moved = (rz @ circle.T).T
    assert np.allclose(np.hypot(moved[:, 0], moved[:, 1]), 1.0), "rim radius must stay 1"
    assert np.allclose(moved[:, 2], 0.0), "rim must stay in the XY plane"
    checks += 2

    # -- json helpers ---------------------------------------------------------
    assert is_spun({"spin": {"state": "done"}})
    assert not is_spun({})
    assert not is_spun({"spin": {"state": "x"}})
    assert spin_block({"spin": [1, 2]}) == {}
    assert is_skipped({"spin": {"state": "skipped"}})
    assert not is_skipped({"spin": {"state": "done"}})
    assert not is_skipped({})
    checks += 7

    # -- a real PLY round-trip keeps triangles/colors, rotates about Z only ----
    mesh = o3d.geometry.TriangleMesh.create_sphere(radius=1.0, resolution=10)
    mesh.compute_vertex_normals()
    verts = np.asarray(mesh.vertices)
    mesh.vertex_colors = o3d.utility.Vector3dVector(
        (verts - verts.min(axis=0)) / np.ptp(verts, axis=0))

    with tempfile.TemporaryDirectory() as td:
        ply = Path(td) / "probe_normalized.ply"
        atomic_write_mesh(ply, mesh)
        before = o3d.io.read_triangle_mesh(str(ply))
        rz, _, _ = spin_rotation_to_x(np.array([0.0, -1.0, 0.0]))  # 90 deg about Z
        spun = apply_transform_to_mesh(before, rz)
        atomic_write_mesh(ply, spun)
        after = o3d.io.read_triangle_mesh(str(ply))

        b = np.asarray(before.vertices)
        a = np.asarray(after.vertices)
        assert np.allclose(np.hypot(a[:, 0], a[:, 1]), np.hypot(b[:, 0], b[:, 1])), \
            "radial distance must be preserved"
        assert np.allclose(a[:, 2], b[:, 2]), "z must be preserved"
        assert len(after.triangles) == len(before.triangles), "triangles must survive"
        assert after.has_vertex_colors(), "colors must survive"
        checks += 4

    # -- undo_spin reverses a recorded spin back to the canonical frame ---------
    rz, c, s = spin_rotation_to_x(np.array([0.6, 0.8, 0.0]))
    sphere = o3d.geometry.TriangleMesh.create_sphere(radius=1.0, resolution=8)
    before_undo = np.asarray(sphere.vertices).copy()
    spun = apply_transform_to_mesh(sphere, rz)
    T = np.eye(4)
    T[:3, 3] = [1.0, -2.0, 0.5]
    meta = {
        "transform_matrix_4x4": (rz @ T).tolist(),
        "spin": {"state": "done", "rotation_2x2": [[c, -s], [s, c]]},
    }
    undone = undo_spin(spun, meta, [[c, -s], [s, c]])
    assert np.allclose(np.asarray(undone.vertices), before_undo, atol=1e-9), \
        "undo_spin must return vertices to the canonical frame"
    assert np.allclose(np.asarray(meta["transform_matrix_4x4"]), T, atol=1e-9), \
        "undo_spin must un-compose the spin from transform_matrix_4x4"
    assert "spin" not in meta, "undo_spin must drop the spin block"
    checks += 3

    print(f"  self-test: {checks} checks passed")
    return STATUS_OK


# ─────────────────────────────────────────────────────────────────────────────
#  8. main
# ─────────────────────────────────────────────────────────────────────────────
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Annotate the in-plane (spin) orientation so all dates line up.",
    )
    parser.add_argument(
        "--out-root", type=Path,
        default=Path(__file__).resolve().parents[2] / "sequences_f32_normalized",
        help="Root holding the aligned _normalized.ply meshes "
             "(default: ./sequences_f32_normalized). Edited in place.",
    )
    parser.add_argument("--plant", default=None, help="Only process this plant dir (e.g. plant_01).")
    parser.add_argument("--date", default=None, help="Only process this date stem (e.g. 2026-03-31).")
    parser.add_argument(
        "--all", action="store_true",
        help="Process every plant/date (the default). Disables picking-cloud "
             "downsampling (viz at full resolution).",
    )
    parser.add_argument("--force", action="store_true", help="Redo files that were already spin-aligned.")
    parser.add_argument("--preview", action="store_true", help="Show the spin-aligned mesh after each decision.")
    parser.add_argument(
        "--pick-max-points", type=int, default=50_000,
        help="Thin the picking cloud to at most this many points (0 disables).",
    )
    parser.add_argument(
        "--min-radius", type=float, default=0.05,
        help="Reject a root point closer than this to the Z axis (rim-radius units).",
    )
    parser.add_argument(
        "--in-process", action="store_true",
        help="Process the single selected mesh in this process (requires --plant and --date).",
    )
    parser.add_argument(
        "--self-test", action="store_true",
        help="Check the spin geometry on synthetic data, then exit.",
    )
    args = parser.parse_args(argv)

    if args.self_test:
        return self_test()

    if args.min_radius < 0:
        print("error: --min-radius must be >= 0", file=sys.stderr)
        return STATUS_USAGE

    if args.all:
        # --all batches every plant/date; show the picking cloud at full
        # resolution (no downsampling) so the root is easier to locate.
        args.pick_max_points = 0

    args.out_root = args.out_root.resolve()

    if not args.out_root.is_dir():
        print(f"error: output root not found: {args.out_root}\n"
              f"       run fit_pot_circle.py + align_pot_orientation.py first",
              file=sys.stderr)
        return STATUS_USAGE

    found = discover_fitted(args.out_root, args.plant, args.date)
    if not found:
        print(f"no _circle.json files matched under {args.out_root} "
              f"(plant={args.plant!r}, date={args.date!r})")
        return STATUS_USAGE

    return run_single_file(found, args) if args.in_process else run_parent(found, args)


if __name__ == "__main__":
    raise SystemExit(main())
