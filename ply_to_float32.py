"""Convert Open3D binary PLY meshes from float64 to float32 vertex coordinates.

The source meshes (written by Open3D) store vertices as `double x/y/z` plus
`uchar red/green/blue` (27 bytes per vertex) and faces as a
`list uchar uint vertex_indices` (13 bytes per triangle). Rewriting the vertex
coordinates as `float` shrinks each vertex record to 15 bytes, which cuts total
file size by roughly 25%. Face data is copied through byte-for-byte.
"""

from __future__ import annotations

import concurrent.futures
import pathlib
import sys
from typing import NamedTuple

import numpy as np

VERTEX_DTYPE_F64 = np.dtype(
    [("x", "<f8"), ("y", "<f8"), ("z", "<f8"), ("red", "u1"), ("green", "u1"), ("blue", "u1")]
)
VERTEX_DTYPE_F32 = np.dtype(
    [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")]
)
FACE_DTYPE = np.dtype([("n", "u1"), ("v", "<u4", (3,))])


class ConversionStats(NamedTuple):
    """Per-file result of a float64 -> float32 conversion.

    Attributes:
        path: Path of the source file, relative to the source root.
        src_bytes: Size of the source file in bytes.
        dst_bytes: Size of the converted file in bytes.
        num_vertices: Number of vertices in the mesh.
        num_faces: Number of triangles in the mesh.
        max_abs_coord: Largest absolute coordinate value seen in the mesh.
        max_abs_error: Largest absolute coordinate error introduced by the cast.
    """

    path: str
    src_bytes: int
    dst_bytes: int
    num_vertices: int
    num_faces: int
    max_abs_coord: float
    max_abs_error: float


def parse_header(raw: bytes) -> tuple[str, int, int, int]:
    """Parse a binary-little-endian PLY header.

    Args:
        raw: Full file contents (or at least the leading header bytes).

    Returns:
        A tuple of (header text, byte offset of the payload, vertex count,
        face count).

    Raises:
        ValueError: If the header is truncated, not binary little endian, or
            does not declare both a vertex and a face element.
    """
    marker = b"end_header\n"
    end = raw.find(marker)
    if end < 0:
        raise ValueError("no end_header found")
    header = raw[:end].decode("ascii")
    if "format binary_little_endian 1.0" not in header:
        raise ValueError(f"unsupported format in header: {header.splitlines()[1:2]}")

    counts: dict[str, int] = {}
    for line in header.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[0] == "element":
            counts[parts[1]] = int(parts[2])
    if "vertex" not in counts or "face" not in counts:
        raise ValueError(f"expected vertex and face elements, got {sorted(counts)}")

    return header, end + len(marker), counts["vertex"], counts["face"]


def build_header(src_header: str) -> bytes:
    """Rewrite a PLY header, downgrading double coordinates to float.

    Args:
        src_header: Header text of the source file, without `end_header`.

    Returns:
        The new header as bytes, terminated by `end_header\\n`.

    Raises:
        ValueError: If the header does not contain exactly three
            `property double` lines (x, y and z).
    """
    lines = src_header.splitlines()
    converted = [
        line.replace("property double ", "property float ")
        if line.startswith("property double ")
        else line
        for line in lines
    ]
    num_changed = sum(1 for a, b in zip(lines, converted) if a != b)
    if num_changed != 3:
        raise ValueError(f"expected 3 double properties, rewrote {num_changed}")
    return ("\n".join(converted) + "\nend_header\n").encode("ascii")


def convert_file(src: pathlib.Path, dst: pathlib.Path, rel: str) -> ConversionStats:
    """Convert one PLY file to float32 coordinates.

    Args:
        src: Source PLY path.
        dst: Destination PLY path; parent directories are created as needed.
        rel: Label for the file, used in the returned stats and error messages.

    Returns:
        Statistics describing the conversion, including the worst-case
        coordinate error introduced by the cast.

    Raises:
        ValueError: If the payload size does not match the header counts, or if
            any face is not a triangle.
    """
    raw = src.read_bytes()
    header, offset, num_vertices, num_faces = parse_header(raw)

    vertex_end = offset + num_vertices * VERTEX_DTYPE_F64.itemsize
    face_end = vertex_end + num_faces * FACE_DTYPE.itemsize
    if face_end != len(raw):
        raise ValueError(f"{rel}: payload is {len(raw) - offset} bytes, expected {face_end - offset}")

    vertices = np.frombuffer(raw, dtype=VERTEX_DTYPE_F64, count=num_vertices, offset=offset)
    faces = np.frombuffer(raw, dtype=FACE_DTYPE, count=num_faces, offset=vertex_end)
    bad = int(np.count_nonzero(faces["n"] != 3))
    if bad:
        raise ValueError(f"{rel}: {bad} non-triangular faces, cannot copy face block verbatim")

    out = np.empty(num_vertices, dtype=VERTEX_DTYPE_F32)
    max_abs_coord = 0.0
    max_abs_error = 0.0
    for axis in ("x", "y", "z"):
        src_axis = vertices[axis]
        out[axis] = src_axis.astype(np.float32)
        max_abs_coord = max(max_abs_coord, float(np.abs(src_axis).max(initial=0.0)))
        error = np.abs(out[axis].astype(np.float64) - src_axis)
        max_abs_error = max(max_abs_error, float(error.max(initial=0.0)))
    for channel in ("red", "green", "blue"):
        out[channel] = vertices[channel]

    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "wb") as handle:
        handle.write(build_header(header))
        handle.write(out.tobytes())
        handle.write(raw[vertex_end:face_end])

    return ConversionStats(
        path=rel,
        src_bytes=len(raw),
        dst_bytes=dst.stat().st_size,
        num_vertices=num_vertices,
        num_faces=num_faces,
        max_abs_coord=max_abs_coord,
        max_abs_error=max_abs_error,
    )


def _worker(job: tuple[pathlib.Path, pathlib.Path, str]) -> ConversionStats:
    """Unpack a job tuple for use with a process pool.

    Args:
        job: A (source, destination, label) tuple.

    Returns:
        The conversion statistics for that file.
    """
    return convert_file(*job)


def main(src_root: pathlib.Path, dst_root: pathlib.Path, num_workers: int) -> int:
    """Convert every PLY under `src_root` into `dst_root`, mirroring the tree.

    Args:
        src_root: Directory to scan recursively for `*.ply` files.
        dst_root: Directory that receives the converted files.
        num_workers: Number of worker processes to use.

    Returns:
        Process exit code: 0 on success, 1 if any file failed to convert.
    """
    sources = sorted(src_root.rglob("*.ply"))
    if not sources:
        print(f"no .ply files under {src_root}", file=sys.stderr)
        return 1
    jobs = [
        (src, dst_root / src.relative_to(src_root), str(src.relative_to(src_root)))
        for src in sources
    ]

    results: list[ConversionStats] = []
    failures = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as pool:
        futures = {pool.submit(_worker, job): job for job in jobs}
        for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
            label = futures[future][2]
            try:
                stats = future.result()
            except Exception as exc:  # noqa: BLE001 - report and keep going
                failures += 1
                print(f"[{i}/{len(jobs)}] FAILED {label}: {exc}", file=sys.stderr, flush=True)
                continue
            results.append(stats)
            print(
                f"[{i}/{len(jobs)}] {stats.path}  "
                f"{stats.src_bytes / 1e6:.1f}MB -> {stats.dst_bytes / 1e6:.1f}MB  "
                f"(v={stats.num_vertices} f={stats.num_faces} err<={stats.max_abs_error:.3e})",
                flush=True,
            )

    if results:
        total_src = sum(r.src_bytes for r in results)
        total_dst = sum(r.dst_bytes for r in results)
        print(
            f"\n{len(results)} files: {total_src / 1e9:.2f} GB -> {total_dst / 1e9:.2f} GB "
            f"({100 * (1 - total_dst / total_src):.1f}% smaller)"
        )
        print(f"max |coord|      : {max(r.max_abs_coord for r in results):.6f}")
        print(f"max |cast error| : {max(r.max_abs_error for r in results):.3e}")
    return 1 if failures else 0


if __name__ == "__main__":
    root = pathlib.Path("/mnt/task_runtime/Demeter_data")
    sys.exit(main(root / "sequences", root / "sequences_f32", num_workers=16))
