"""Fix the sign of the fitted pot-circle normal with a yes/no per mesh.

``fit_pot_circle.py`` takes the rim plane normal straight from SVD (``vt[2]``),
and the smallest singular vector is defined only up to negation - SVD has no way
to know which side of the rim the plant is on.  The normalization therefore
lands the rim on the unit circle in the XY plane, but leaves each mesh either
plant-up (+Z) or plant-down (-Z) essentially at random from file to file.

This script settles that sign.  For every mesh ``fit_pot_circle.py`` normalized
it:

  1. loads ``<stem>_normalized.ply`` from ``--out-root``;
  2. prints a *hint* about which side looks like the plant (see
     ``suggest_plant_side`` - advisory only, it never decides anything);
  3. shows the mesh with a green arrow along +Z (the guessed "up") and the red
     unit rim circle, and asks in the terminal whether to flip
     (``y`` = the plant is on the arrow's *opposite* side, ``n`` = it is already
     on the arrow side);
  4. if the answer is yes, rotates the mesh 180 deg about X, rewriting
     ``<stem>_normalized.ply`` in place and updating ``<stem>_circle.json``.

The flip is ``F = diag(1, -1, -1)``, a *rotation*: ``det(F) = +1``, so triangle
winding and mesh chirality survive.  ``diag(1, 1, -1)`` would send +Z to -Z just
as well but is a reflection, and would hand back a mirror-image plant.

Idempotent by construction.  The decision is read off the mesh as it currently
sits on disk, so a file that is already plant-up is left untouched (its ``.ply``
is not even rewritten), and rerunning with ``--force`` merely asks again and
confirms.  ``F`` is its own inverse, so the pre-alignment transform is always
recoverable from ``transform_matrix_4x4`` and the ``orientation.flipped`` flag.

A flip touches two files that have to agree - the mesh and its ``_circle.json``
- so it is journalled.  The JSON is first written with ``orientation.state ==
"flipping"`` while ``transform_matrix_4x4`` still describes the mesh as it stood
before this flip; only after the mesh lands is the transform composed and the
state set to ``"done"``.  Both writes go through a temporary plus ``os.replace``.  Writing
the mesh first instead would desync the pair with no way to tell afterwards
which side of the crash the mesh was on.

Recovery does not ask the user which happened, because the answer is exactly the
thing that might be wrong.  The journal also records a census of how many
vertices sit either side of ``z = 0`` *for the mesh the stored transform
describes*; the flip negates every z and so swaps the two counts, and comparing
the mesh on disk against that census says outright whether it has drifted a flip
away from the transform recorded beside it.  All the bookkeeping is then phrased in
terms of "is the flip present relative to the fit output", which keeps the mesh
and the transform in agreement whatever is answered: a wrong answer can leave a
pot upside down, correctable with ``--force``, but cannot leave
``transform_matrix_4x4`` describing a mesh that is not the one on disk.

A resume whose census cannot be read is refused, and there the honest fix is to
rebuild the file with ``fit_pot_circle.py --force``.  A wrong flip (one that
leaves the pot upside down) is visible and correctable with ``--force``.

Each mesh is handled in a **separate child process**, for the same reason
``fit_pot_circle.py`` does it: Open3D leaks GLFW/OpenGL resources across repeated
``create_window``/``destroy_window`` calls and eventually dies inside native code,
where no Python ``except`` can reach it.

Run this only after ``fit_pot_circle.py`` has produced ``_circle.json`` files.

Examples:
    python scripts/sequences/align_pot_orientation.py --all
    python scripts/sequences/align_pot_orientation.py --plant plant_01
    python scripts/sequences/align_pot_orientation.py --plant plant_01 --date 2026-03-31 --preview
    python scripts/sequences/align_pot_orientation.py --plant plant_01 --date 2026-03-31 --in-process
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import open3d as o3d

#  Shared with the fitting stage on purpose.  A second copy of
#  apply_transform_to_mesh() that drifted from the original - on vertex normals,
#  say - would corrupt meshes silently, and the two stages have to agree on the
#  transform convention exactly.
#
#  The display helpers are *not* imported, though fit_pot_circle has them: see
#  the "Open3D 0.18 + numpy 2" note below.
from fit_pot_circle import (
    INTERRUPT_EXIT,
    STATUS_FAILED,
    STATUS_OK,
    STATUS_USAGE,
    apply_transform_to_mesh,
)

SCRIPT_PATH = Path(__file__).resolve()

#  Same numeric slot as fit_pot_circle.STATUS_SKIPPED_BAD, different meaning
#  here: nothing is wrong with the mesh, the user just has not called the sign
#  yet.  No marker is written, so the next run offers it again.
STATUS_UNDECIDED = 3


# ─────────────────────────────────────────────────────────────────────────────
#  1. The flip: 180 deg about X
# ─────────────────────────────────────────────────────────────────────────────
def flip_matrix_4x4() -> np.ndarray:
    """4x4 rotation by 180 deg about X:  (x, y, z) -> (x, -y, -z).

    Sends +Z to -Z while keeping ``det = +1``, and maps the unit circle in the
    XY plane onto itself, so the rim stays exactly where the fit put it.
    """
    f = np.eye(4)
    f[:3, :3] = np.diag([1.0, -1.0, -1.0])
    return f


def z_sign_census(mesh: o3d.geometry.TriangleMesh) -> list[int]:
    """``[vertices with z > 0, vertices with z < 0]``.  The flip swaps the pair.

    Recorded in the journal so an interrupted flip can be resolved from the mesh
    itself.  Integer counts rather than, say, a sum of z: exact, so the
    comparison needs no tolerance.
    """
    z = np.asarray(mesh.vertices)[:, 2]
    return [int((z > 0).sum()), int((z < 0).sum())]


def mesh_differs_from_stored(mesh: o3d.geometry.TriangleMesh, census: object) -> bool | None:
    """Does the mesh on disk carry a flip the stored transform does not?

    ``census`` is the journalled z census of the mesh that
    ``transform_matrix_4x4`` describes.  The flip swaps the two counts, so
    comparing the mesh on disk against that census settles the question from the
    data alone - crucially *without* trusting the user's click, which is the very
    thing that might be wrong.

    Note this is deliberately phrased against the *stored transform* rather than
    as "did the write land".  The two coincide everywhere except when a run is
    itself recovering a landed flip, where the mesh is already one flip ahead of
    the transform; answering the wrong question there would misread the disk
    after a second crash.

    ``None`` when undecidable: census missing, malformed, symmetric (equal
    counts, so a swap is invisible), or matching neither possibility.
    """
    if not (isinstance(census, list) and len(census) == 2):
        return None
    try:
        pre = [int(census[0]), int(census[1])]
    except (TypeError, ValueError):
        return None
    if pre[0] == pre[1]:
        return None                      # symmetric: the census cannot tell them apart

    now = z_sign_census(mesh)
    if now == pre:
        return False
    if now == [pre[1], pre[0]]:
        return True
    return None                          # mesh changed by something other than us


def resolve_flip_state(
    prev_flipped: bool,
    mesh_carries_flip: bool,
    flip_now: bool,
) -> tuple[bool, bool]:
    """Return ``(final_flipped, compose_flip)`` for one decision.

    Everything is expressed as "is the flip present, relative to what
    ``fit_pot_circle.py`` wrote".  ``prev_flipped`` is what the stored transform
    describes, and ``prev_flipped XOR mesh_carries_flip`` is what the mesh on
    disk actually is - the two differ only while recovering an interrupted flip.

    Deriving ``compose_flip`` this way rather than straight from the click is
    what keeps the mesh and the transform in agreement no matter what the user
    clicks: a mis-click can leave the pot upside down, but never leaves
    ``transform_matrix_4x4`` describing a mesh that is not the one on disk.  A
    plain ``--force`` re-click then fixes the orientation.

    Kept separate from ``process_one`` so the invariant can be exercised without
    a picker window; see ``--self-test``.
    """
    started_flipped = prev_flipped != mesh_carries_flip
    final_flipped = started_flipped != flip_now
    compose_flip = final_flipped != prev_flipped
    return final_flipped, compose_flip


# ─────────────────────────────────────────────────────────────────────────────
#  2. Advisory hint: which side looks like the plant?
# ─────────────────────────────────────────────────────────────────────────────
def suggest_plant_side(
    mesh: o3d.geometry.TriangleMesh,
    rim_margin: float = 1.15,
    min_votes: int = 200,
) -> tuple[int, int, float]:
    """Guess which Z side holds the plant.  Returns ``(vote, n_votes, median_z)``.

    ``vote`` is ``+1`` (plant looks like it is already on +Z), ``-1`` (looks
    flipped) or ``0`` (not enough evidence).

    In normalized coordinates the rim is the unit circle at ``z = 0`` and the pot
    tapers *inward* below it, so vertices further out than ``rim_margin``
    overhang the rim - on a potted plant that is overwhelmingly foliage.  The
    median z of those vertices is a cheap vote for where the plant sits; the
    median rather than the mean so a handful of stray points cannot swing it.

    Printed as a hint and never acted on, because it has a plausible failure
    mode: a reconstruction that also captured the table around the pot puts a
    broad, low surface outside the rim too, and that votes the wrong way.
    """
    verts = np.asarray(mesh.vertices)
    if len(verts) == 0:
        return 0, 0, float("nan")

    radial = np.hypot(verts[:, 0], verts[:, 1])
    outside_z = verts[radial > rim_margin, 2]
    if len(outside_z) < min_votes:
        return 0, len(outside_z), float("nan")

    median_z = float(np.median(outside_z))
    return (1 if median_z > 0 else -1), len(outside_z), median_z


def format_hint(vote: int, n_votes: int, median_z: float) -> str:
    if vote == 0:
        return f"too little overhang to guess ({n_votes} pts outside the rim)"
    side = "+Z (looks correct)" if vote > 0 else "-Z (looks flipped)"
    return f"plant probably on {side}  [median z={median_z:+.3f} over {n_votes} pts]"


# ─────────────────────────────────────────────────────────────────────────────
#  3. Show the arrow and ask yes/no
# ─────────────────────────────────────────────────────────────────────────────
def confirm_flip_with_arrow(mesh: o3d.geometry.TriangleMesh, name: str, hint: str) -> bool:
    """Show the mesh with a +Z arrow and ask (terminal) whether to flip.

    Returns ``True`` to flip (the plant is on the opposite side of the arrow),
    ``False`` to keep.  The arrow always points along the *current* +Z, i.e.
    the "up" the alignment is guessing; the red circle is the rim plane.
    """
    print(f"\n{'─' * 60}")
    print(f"  File : {name}")
    print(f"  Hint : {hint}")
    print(f"  Green arrow = +Z (up).  Red circle = pot rim (z = 0).")
    print(f"  Plant on the arrow side      -> answer n (keep)")
    print(f"  Plant on the opposite side   -> answer y (flip)")
    print(f"{'─' * 60}")

    o3d.visualization.draw_geometries(
        [mesh, unit_circle_lineset(), arrow_plus_z_lineset()],
        window_name=f"Orientation - {name}  (green arrow = +Z, red = rim circle)",
        width=1024, height=768,
    )

    while True:
        ans = input("  Flip 180 deg so the plant sits on +Z? [y/N]: ").strip().lower()
        if ans in ("y", "yes"):
            return True
        if ans in ("", "n", "no"):
            return False
        print("  Please answer y or n.")


# ─────────────────────────────────────────────────────────────────────────────
#  4. Preview overlay
# ─────────────────────────────────────────────────────────────────────────────
#  Open3D 0.18 + numpy 2 note.  This build segfaults (0xC0000005) on any pybind
#  call that converts a scalar Eigen vector - ``translate``,
#  ``paint_uniform_color``, ``create_coordinate_frame`` - and on
#  ``Vector2iVector`` fed anything but an explicitly int32 array.  So the
#  geometry below is built by assigning typed numpy buffers directly, and the
#  helpers in fit_pot_circle that use the broken calls are deliberately not
#  imported.  Drop the workaround once open3d is rebuilt against numpy 2.
_LINE_DTYPE = np.int32


def _lineset(points: np.ndarray, lines: np.ndarray, colors: np.ndarray) -> o3d.geometry.LineSet:
    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(np.ascontiguousarray(points, dtype=np.float64))
    ls.lines = o3d.utility.Vector2iVector(np.ascontiguousarray(lines, dtype=_LINE_DTYPE))
    ls.colors = o3d.utility.Vector3dVector(np.ascontiguousarray(colors, dtype=np.float64))
    return ls


def unit_circle_lineset(n: int = 128) -> o3d.geometry.LineSet:
    """Red unit circle in the XY plane - where the pot rim should sit."""
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pts = np.column_stack([np.cos(theta), np.sin(theta), np.zeros(n)])
    lines = np.column_stack([np.arange(n), (np.arange(n) + 1) % n])
    return _lineset(pts, lines, np.tile([1.0, 0.15, 0.15], (n, 1)))


def arrow_plus_z_lineset(length: float = 1.0, head: float = 0.18, head_r: float = 0.12) -> o3d.geometry.LineSet:
    """Green arrow along +Z - the guessed "up" direction.

    A shaft from the origin to the tip plus a 3-strut cone head, so it reads as
    an arrow rather than just an axis.  Built with typed buffers only (no
    ``translate``/``create_coordinate_frame``), see the Open3D-0.18 note above.
    """
    tip = np.array([0.0, 0.0, length], dtype=np.float64)
    skirt = []
    for a in (0.0, 2.0943951023931953, 4.1887902047863905):  # 0, 120, 240 deg
        skirt.append([head_r * np.cos(a), head_r * np.sin(a), length - head])
    pts = np.vstack([[0.0, 0.0, 0.0], tip] + skirt)
    lines = np.array([[0, 1], [1, 2], [1, 3], [1, 4], [2, 3], [3, 4], [4, 2]], dtype=_LINE_DTYPE)
    green = np.tile([0.20, 0.90, 0.35], (len(pts), 1))
    return _lineset(pts, lines, green)


def axes_lineset(size: float = 0.5) -> o3d.geometry.LineSet:
    """RGB = XYZ axes, standing in for the broken ``create_coordinate_frame``."""
    pts = np.array([
        [0, 0, 0], [size, 0, 0],
        [0, 0, 0], [0, size, 0],
        [0, 0, 0], [0, 0, size],
    ], dtype=np.float64)
    lines = np.array([[0, 1], [2, 3], [4, 5]])
    return _lineset(pts, lines, np.eye(3))


def preview_oriented_mesh(mesh: o3d.geometry.TriangleMesh, stem: str) -> None:
    o3d.visualization.draw_geometries(
        [mesh, unit_circle_lineset(), axes_lineset()],
        window_name=f"Oriented - {stem}  (red = unit circle, plant should be +Z)",
        width=1024, height=768,
    )


# ─────────────────────────────────────────────────────────────────────────────
#  5. Output bookkeeping
# ─────────────────────────────────────────────────────────────────────────────
def orientation_block(meta: dict) -> dict:
    """The ``orientation`` block, or an empty dict if absent or malformed."""
    block = meta.get("orientation")
    return block if isinstance(block, dict) else {}


def is_oriented(meta: dict) -> bool:
    """True when a previous run *finished* recording a decision for this mesh.

    A block left in the ``flipping`` state does not count: that run died partway
    and the file has to be revisited (see ``process_one``).
    """
    return orientation_block(meta).get("state") == "done"


def is_resuming(meta: dict) -> bool:
    """True when a previous run died between writing the mesh and the JSON."""
    return orientation_block(meta).get("state") == "flipping"


def atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` through a temporary file and one ``os.replace``.

    ``os.replace`` is atomic for a same-directory rename on both POSIX and
    Windows, so a crash mid-write leaves the previous contents intact instead of
    a truncated file.
    """
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_mesh(path: Path, mesh: o3d.geometry.TriangleMesh) -> None:
    """Same idea for a mesh.  The temporary keeps a ``.ply`` suffix so Open3D
    still picks the PLY writer from the extension."""
    tmp = path.with_suffix(".tmp.ply")
    if not o3d.io.write_triangle_mesh(str(tmp), mesh):
        tmp.unlink(missing_ok=True)
        raise OSError(f"open3d failed to write {tmp}")
    os.replace(tmp, path)


def read_circle_json(json_path: Path) -> dict | None:
    try:
        return json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"  Error: cannot read {json_path.name}: {exc}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
#  6. Per-file pipeline
# ─────────────────────────────────────────────────────────────────────────────
def process_one(
    json_path: Path,
    force: bool,
    preview: bool,
) -> int:
    """Orient one already-normalized mesh.  Returns a ``STATUS_*`` code."""
    out_dir = json_path.parent
    stem = json_path.name[: -len("_circle.json")]
    mesh_path = out_dir / f"{stem}_normalized.ply"

    print(f"\n{'=' * 60}")
    print(f"  Processing : {mesh_path}")

    meta = read_circle_json(json_path)
    if meta is None:
        return STATUS_FAILED

    if is_oriented(meta) and not force:
        print("  Already oriented - skipping (use --force to redo).")
        return STATUS_OK

    # A previous run journalled a flip and died before recording the result, so
    # the mesh on disk may or may not carry it.  The journalled z census settles
    # that below, once the mesh is loaded - not the click, which is itself
    # fallible.
    resuming = is_resuming(meta)
    if resuming:
        print("  Previous run was interrupted mid-flip - re-deciding from the "
              "mesh currently on disk.")

    if not mesh_path.exists():
        print(f"  Error: {mesh_path.name} is missing - rerun fit_pot_circle.py for it.")
        return STATUS_FAILED

    # Drop any temporary a crashed write left behind, so it cannot be mistaken
    # for real output later.
    mesh_path.with_suffix(".tmp.ply").unlink(missing_ok=True)

    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    if not mesh.has_vertices():
        print("  Error: empty or unreadable mesh - skipping.")
        return STATUS_FAILED

    # Settle what the mesh on disk actually is before asking anything, so the
    # bookkeeping never has to lean on the click to reconstruct disk state.
    mesh_carries_flip = False
    if resuming:
        differs = mesh_differs_from_stored(
            mesh, orientation_block(meta).get("z_census_for_stored_transform"))
        if differs is None:
            print("  Error: cannot tell whether the interrupted flip landed "
                  "(census missing, symmetric, or the mesh changed).")
            print(f"  Rebuild this file from source instead:\n"
                  f"    python scripts/sequences/fit_pot_circle.py --plant {out_dir.name} "
                  f"--date {stem} --force")
            return STATUS_UNDECIDED
        mesh_carries_flip = differs
        print(f"  Interrupted flip {'did' if differs else 'did not'} land "
              f"(from the recorded z census).")

    vote, n_votes, median_z = suggest_plant_side(mesh)
    hint = format_hint(vote, n_votes, median_z)

    flip_now = confirm_flip_with_arrow(mesh, mesh_path.name, hint)
    if vote != 0 and (vote < 0) != flip_now:
        print("  Note: your answer disagrees with the hint - going with your answer.")

    prev_flipped = bool(orientation_block(meta).get("flipped", False))
    final_flipped, compose_flip = resolve_flip_state(
        prev_flipped, mesh_carries_flip, flip_now)

    if flip_now:
        # Journal the intent *before* touching the mesh, deliberately leaving
        # transform_matrix_4x4 still describing the unflipped mesh.  Dying after
        # this point is recoverable: the next run sees state="flipping" and takes
        # the branch above.  Writing the mesh first is what makes the pair go out
        # of sync unrecoverably.
        # The census has to describe the mesh the *stored transform* describes,
        # which is not always the mesh in hand: when this run is itself
        # recovering a landed flip, the mesh is already one flip ahead of the
        # transform, so the reference is the swapped census.  Recording the mesh
        # in hand unconditionally would misread the disk after a second crash in
        # this same window.
        ref_census = z_sign_census(mesh)
        if mesh_carries_flip:
            ref_census = [ref_census[1], ref_census[0]]

        meta["orientation"] = {
            "state": "flipping",
            "flipped": prev_flipped,
            "z_census_for_stored_transform": ref_census,
            "started_at": datetime.now().isoformat(timespec="seconds"),
        }
        atomic_write_text(json_path, json.dumps(meta, indent=2))

        print("  Answered y -> flipping 180 deg about X.")
        oriented = apply_transform_to_mesh(mesh, flip_matrix_4x4())
        atomic_write_mesh(mesh_path, oriented)
        print(f"  Rewrote mesh        -> {mesh_path}")
    else:
        if compose_flip:
            print("  Mesh on disk already carries the interrupted flip - "
                  "recording it, vertices untouched.")
        else:
            print("  Answered n -> already correct, mesh untouched.")
        oriented = mesh

    if compose_flip:
        # scale . rotate . translate composed on the left: the flip happens in
        # normalized space, after everything the fit stage did.
        t4 = flip_matrix_4x4() @ np.asarray(meta["transform_matrix_4x4"], dtype=float)
        meta["transform_matrix_4x4"] = t4.tolist()

        # The stored normal is the one the transform sends to +Z.  Composing
        # with F sends the old normal to -Z, so the new one is its negation.
        meta["plane_normal"] = (-np.asarray(meta["plane_normal"], dtype=float)).tolist()

    # ``flipped`` is cumulative - it describes how the mesh on disk, and the
    # transform that now matches it, relate to what fit_pot_circle.py originally
    # wrote.  Not what this run happened to do: a --force rerun that merely
    # confirms an already-flipped mesh must not record flipped=false and lose the
    # provenance.
    meta["orientation"] = {
        "state": "done",
        "method": "arrow-yes-no",
        "aligned_at": datetime.now().isoformat(timespec="seconds"),
        "flipped": final_flipped,
        "flip_composed": compose_flip,
        "mesh_rewritten": flip_now,
        "resumed_interrupted_flip": resuming,
        "user_flip": flip_now,
        "hint_vote": int(vote),
        "hint_median_z_outside_rim": None if np.isnan(median_z) else median_z,
        "hint_n_votes": int(n_votes),
    }
    atomic_write_text(json_path, json.dumps(meta, indent=2))
    print(f"  Updated circle json -> {json_path}")

    if preview:
        preview_oriented_mesh(oriented, stem)

    return STATUS_OK


# ─────────────────────────────────────────────────────────────────────────────
#  7. File discovery
# ─────────────────────────────────────────────────────────────────────────────
def discover_fitted(out_root: Path, plant: str | None, date: str | None) -> list[Path]:
    """Find ``*_circle.json`` under ``out_root``  - i.e. the meshes that fitted.

    Driven off the fit stage's output rather than the source tree: meshes the
    user marked unusable have only a ``_skipped.json`` and nothing to orient.
    """
    found = sorted(out_root.rglob("*_circle.json"))
    if plant:
        found = [f for f in found if f.parent.name == plant]
    if date:
        found = [f for f in found if f.name == f"{date}_circle.json"]
    return found


# ─────────────────────────────────────────────────────────────────────────────
#  8. Child (one mesh) and parent (drive one child per mesh)
# ─────────────────────────────────────────────────────────────────────────────
def build_child_command(args: argparse.Namespace, json_path: Path) -> list[str]:
    """argv for the child that handles exactly ``json_path``.

    ``--plant`` and ``--date`` are both passed: a date alone matches the same
    stem under every plant directory, so only the pair is unique.
    """
    cmd = [
        sys.executable, str(SCRIPT_PATH),
        "--in-process",
        "--plant", json_path.parent.name,
        "--date", json_path.name[: -len("_circle.json")],
        "--out-root", str(args.out_root),
    ]
    if args.force:
        cmd.append("--force")
    if args.preview:
        cmd.append("--preview")
    return cmd


def run_single_file(found: list[Path], args: argparse.Namespace) -> int:
    """Child path: orient one mesh in this process and return its status."""
    if len(found) != 1:
        print(
            f"error: --in-process needs exactly one _circle.json, matched {len(found)}; "
            f"pass both --plant and --date",
            file=sys.stderr,
        )
        return STATUS_USAGE

    try:
        return process_one(found[0], args.force, args.preview)
    except KeyboardInterrupt:
        print("\n  Interrupted.")
        return INTERRUPT_EXIT


def run_parent(found: list[Path], args: argparse.Namespace) -> int:
    """Parent path: one child process per mesh, surviving child crashes."""
    print(f"\n{'=' * 60}")
    print(f"  Pot Orientation Alignment")
    print(f"  Output    : {args.out_root}")
    print(f"  Files     : {len(found)}")
    print(f"{'=' * 60}")

    oriented = already_done = undecided = failed = 0
    crashed: list[Path] = []
    interrupted = False

    for json_path in found:
        rel = json_path.relative_to(args.out_root)

        # Cheap pre-check, so finished work never pays for a child spawn
        # (~1-2s of open3d import each).
        if not args.force:
            meta = read_circle_json(json_path)
            if meta is not None and is_oriented(meta):
                already_done += 1
                print(f"  {rel}  already oriented - skipping.")
                continue

        # stdout/stderr are deliberately inherited: the picking instructions and
        # the hint have to reach the terminal live.  Flush first, or our own
        # buffered output lands after the child's when the run is piped to a log.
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
            oriented += 1
        elif code == STATUS_UNDECIDED:
            undecided += 1
        elif code == STATUS_FAILED:
            failed += 1
        elif code == INTERRUPT_EXIT:
            interrupted = True
            break
        elif code == STATUS_USAGE:
            # Reachable only as a race: the _circle.json went away between our
            # discovery pass and the child's.  Not a native crash, so say so.
            failed += 1
            print(f"  {rel}  vanished or no longer unique - skipping.")
        else:
            crashed.append(json_path)
            print(f"  {rel}  CRASHED (exit code {code}) - continuing to next file.")

    print(f"\n{'=' * 60}")
    print(f"  Summary")
    print(f"    oriented               : {oriented}")
    print(f"    skipped (already done) : {already_done}")
    print(f"    left undecided         : {undecided}")
    print(f"    failed                 : {failed}")
    print(f"    crashed                : {len(crashed)}")
    if crashed:
        print(f"\n  Crashed files - not marked done, just rerun to retry them:")
        for json_path in crashed:
            print(f"    {json_path.relative_to(args.out_root)}")
    if undecided:
        print(f"\n  Undecided files keep their current orientation; rerun to revisit them.")
    if interrupted:
        print(f"\n  Interrupted - progress is saved; rerun the same command to resume.")
    print(f"\n  Results in: {args.out_root}")
    print(f"{'=' * 60}\n")
    return 0


# ─────────────────────────────────────────────────────────────────────────────
#  9. Self-test
# ─────────────────────────────────────────────────────────────────────────────
def self_test() -> int:
    """Exercise the geometry and the crash bookkeeping.  Returns a status code.

    Everything here is hermetic - a synthetic mesh in a temporary directory - so
    it can be run anywhere without a display, a picker or the dataset.
    """
    import tempfile

    from fit_pot_circle import build_transform_4x4

    checks = 0

    # -- the flip is a rotation that fixes the unit circle ---------------------
    f4 = flip_matrix_4x4()
    assert abs(np.linalg.det(f4[:3, :3]) - 1.0) < 1e-12, "flip must be a rotation"
    assert np.allclose(f4 @ f4, np.eye(4)), "flip must be its own inverse"
    theta = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    circle = np.column_stack([np.cos(theta), np.sin(theta), np.zeros(64), np.ones(64)])
    moved = (f4 @ circle.T).T
    assert np.allclose(np.hypot(moved[:, 0], moved[:, 1]), 1.0), "rim must stay on the unit circle"
    assert np.allclose(moved[:, 2], 0.0), "rim must stay in the XY plane"
    checks += 4

    # -- negating the stored normal really does track the composed transform ---
    normal = np.array([0.3, -0.6, -0.74])
    normal /= np.linalg.norm(normal)
    radius = 0.75
    t4 = build_transform_4x4(np.array([1.0, 2.0, 3.0]), normal, radius)
    assert np.allclose((t4[:3, :3] * radius) @ normal, [0, 0, 1], atol=1e-9)
    composed = f4 @ t4
    assert np.allclose((composed[:3, :3] * radius) @ (-normal), [0, 0, 1], atol=1e-9), \
        "after composing F, the negated normal must be the one sent to +Z"
    assert np.allclose(f4 @ composed, t4), "composing F twice must be a no-op"
    checks += 3

    # -- the crash bookkeeping keeps mesh and transform in agreement -----------
    #    Exhaustive over prev_flipped x mesh_carries_flip x flip_now.  The mesh
    #    is rewritten exactly when flip_now, so its parity afterwards is
    #    (prev ^ carries) ^ flip_now; the transform's is prev ^ compose.  The two
    #    must match in every case - that is the whole invariant, and it has to
    #    hold for wrong clicks too.
    for prev in (False, True):
        for carries in (False, True):
            for clicked in (False, True):
                final, compose = resolve_flip_state(prev, carries, clicked)
                mesh_parity = (prev != carries) != clicked
                transform_parity = prev != compose
                assert mesh_parity == transform_parity, \
                    f"desync at prev={prev} carries={carries} click={clicked}"
                assert final == mesh_parity, \
                    f"recorded flag wrong at prev={prev} carries={carries} click={clicked}"
                checks += 2

    # -- json state helpers ----------------------------------------------------
    assert is_oriented({"orientation": {"state": "done"}})
    assert not is_oriented({"orientation": {"state": "flipping"}})
    assert not is_oriented({})
    assert not is_oriented({"orientation": None})
    assert is_resuming({"orientation": {"state": "flipping"}})
    assert orientation_block({"orientation": [1, 2]}) == {}
    checks += 6

    # -- census survives a real PLY round-trip, and reads the flip correctly ---
    mesh = o3d.geometry.TriangleMesh.create_sphere(radius=1.0, resolution=12)
    #  Offset by assigning a buffer rather than mesh.translate(): see the
    #  Open3D-0.18-plus-numpy-2 note above.
    verts = np.asarray(mesh.vertices) + np.array([0.0, 0.0, 0.35])   # break z symmetry
    mesh.vertices = o3d.utility.Vector3dVector(verts)
    mesh.compute_vertex_normals()
    mesh.vertex_colors = o3d.utility.Vector3dVector(
        (verts - verts.min(axis=0)) / np.ptp(verts, axis=0))

    # -- display helpers must survive this open3d/numpy pairing ----------------
    assert len(unit_circle_lineset(32).lines) == 32
    assert len(axes_lineset().lines) == 3
    ring = np.asarray(unit_circle_lineset(64).points)
    assert np.allclose(np.hypot(ring[:, 0], ring[:, 1]), 1.0)
    arrow = arrow_plus_z_lineset()
    assert len(arrow.lines) == 7
    arrow_pts = np.asarray(arrow.points)
    assert arrow_pts[1, 2] > arrow_pts[0, 2], "arrow must point +Z"
    checks += 5

    with tempfile.TemporaryDirectory() as td:
        ply = Path(td) / "probe_normalized.ply"
        atomic_write_mesh(ply, mesh)
        assert not ply.with_suffix(".tmp.ply").exists(), "temp must not survive the write"

        before = o3d.io.read_triangle_mesh(str(ply))
        ref = z_sign_census(before)
        assert ref[0] != ref[1], "test mesh must be asymmetric in z"

        flipped = apply_transform_to_mesh(before, f4)
        atomic_write_mesh(ply, flipped)
        after = o3d.io.read_triangle_mesh(str(ply))

        assert z_sign_census(after) == [ref[1], ref[0]], \
            "a PLY round-trip must swap the census exactly"
        assert np.allclose(np.asarray(after.vertices)[:, 2],
                           -np.asarray(before.vertices)[:, 2]), "z must negate exactly"
        assert len(after.triangles) == len(before.triangles), "triangles must survive"
        assert after.has_vertex_colors(), "colors must survive"
        checks += 5

        assert mesh_differs_from_stored(after, ref) is True
        assert mesh_differs_from_stored(before, ref) is False
        assert mesh_differs_from_stored(before, None) is None
        assert mesh_differs_from_stored(before, [7, 7]) is None
        assert mesh_differs_from_stored(before, [ref[0] + 7, ref[1] - 3]) is None
        checks += 5

        meta_path = Path(td) / "probe_circle.json"
        atomic_write_text(meta_path, json.dumps({"a": 1}))
        assert json.loads(meta_path.read_text(encoding="utf-8")) == {"a": 1}
        assert not meta_path.with_name(meta_path.name + ".tmp").exists()
        checks += 2

    print(f"  self-test: {checks} checks passed")
    return STATUS_OK


# ─────────────────────────────────────────────────────────────────────────────
#  10. main
# ─────────────────────────────────────────────────────────────────────────────
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Align the +/- sign of the fitted pot circle with a yes/no "
                    "per mesh.",
    )
    parser.add_argument(
        "--out-root", type=Path,
        default=Path(__file__).resolve().parents[2] / "sequences_f32_normalized",
        help="Root holding fit_pot_circle.py's output "
             "(default: ./sequences_f32_normalized). Edited in place.",
    )
    parser.add_argument("--plant", default=None, help="Only process this plant dir (e.g. plant_01).")
    parser.add_argument("--date", default=None, help="Only process this date stem (e.g. 2026-03-31).")
    parser.add_argument(
        "--all", action="store_true",
        help="Process every plant/date. This is already the behaviour when neither "
             "--plant nor --date is given, so the flag is purely explicit.",
    )
    parser.add_argument("--force", action="store_true", help="Redo files that were already oriented.")
    parser.add_argument("--preview", action="store_true", help="Show the oriented mesh after each decision.")
    parser.add_argument(
        "--in-process", action="store_true",
        help="Process the single selected mesh in this process instead of spawning "
             "a child. Requires --plant and --date. Used internally when the parent "
             "drives one child per mesh; also handy for debugging one file.",
    )
    parser.add_argument(
        "--self-test", action="store_true",
        help="Check the flip geometry and the crash bookkeeping on a synthetic "
             "mesh, then exit. Touches no data and needs no display.",
    )
    args = parser.parse_args(argv)

    if args.self_test:
        return self_test()

    if not args.out_root.is_dir():
        print(f"error: output root not found: {args.out_root}\n"
              f"       run fit_pot_circle.py first", file=sys.stderr)
        return STATUS_USAGE

    # Resolve up front: rglob then yields absolute paths so relative_to() is
    # safe, and children inherit an absolute root regardless of their cwd.
    args.out_root = args.out_root.resolve()

    found = discover_fitted(args.out_root, args.plant, args.date)
    if not found:
        print(f"no _circle.json files matched under {args.out_root} "
              f"(plant={args.plant!r}, date={args.date!r})")
        return STATUS_USAGE

    return run_single_file(found, args) if args.in_process else run_parent(found, args)


if __name__ == "__main__":
    raise SystemExit(main())
