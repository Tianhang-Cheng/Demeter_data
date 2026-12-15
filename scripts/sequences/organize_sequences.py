#!/usr/bin/env python3
"""按 correspondence.csv 把每株植物的 mesh 时间序列整理成 sequence/{date}.ply。

correspondence.csv 的行是一株植物（sequence），列是拍摄日期，格子里是 IMG 编号；
mesh 在 recon/{MMDDYYYY}/IMG_{num}/train/ours_14500/fuse_decimated.ply。
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from datetime import datetime
from pathlib import Path

MESH_RELPATH = Path("train/ours_14500/fuse_decimated.ply")


def parse_correspondence(csv_path: Path) -> tuple[list[str], list[tuple[str, dict[str, str]]]]:
    """读 correspondence.csv。

    Args:
        csv_path: correspondence.csv 的路径。第一列是 sequence 序号，其余列头是
            `MM/DD/YYYY` 形式的日期。

    Returns:
        `(dates, rows)`：`dates` 是原始日期列头（保持 CSV 里的顺序）；`rows` 是
        `(sequence_id, {date: img_number})` 列表，空格子已被剔除。
    """
    with csv_path.open(newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        dates = [h.strip() for h in header[1:]]
        rows: list[tuple[str, dict[str, str]]] = []
        for record in reader:
            if not record or not record[0].strip():
                continue
            seq_id = record[0].strip()
            cells = {
                date: record[i + 1].strip()
                for i, date in enumerate(dates)
                if i + 1 < len(record) and record[i + 1].strip()
            }
            rows.append((seq_id, cells))
    return dates, rows


def date_to_dirname(date: str) -> str:
    """把 CSV 列头的日期转成 recon/ 下的目录名。

    Args:
        date: `MM/DD/YYYY`，例如 `03/31/2026`。

    Returns:
        `MMDDYYYY`，例如 `03312026`。
    """
    return datetime.strptime(date, "%m/%d/%Y").strftime("%m%d%Y")


def date_to_stem(date: str, fmt: str) -> str:
    """把 CSV 列头的日期转成输出文件名（不含扩展名）。

    Args:
        date: `MM/DD/YYYY`，例如 `03/31/2026`。
        fmt: `iso` → `2026-03-31`（按字典序即时间序，推荐）；
            `recon` → `03312026`（和 recon/ 的目录名一致）。

    Returns:
        输出文件的 stem。

    Raises:
        ValueError: fmt 不是 `iso` 或 `recon`。
    """
    parsed = datetime.strptime(date, "%m/%d/%Y")
    if fmt == "iso":
        return parsed.strftime("%Y-%m-%d")
    if fmt == "recon":
        return parsed.strftime("%m%d%Y")
    raise ValueError(f"unknown date format: {fmt}")


def place_mesh(src: Path, dst: Path, mode: str, dry_run: bool) -> None:
    """把一个 mesh 放到目标位置。

    Args:
        src: 源 mesh 文件。
        dst: 目标路径，父目录会自动建好。
        mode: `copy` 复制、`symlink` 建绝对软链、`hardlink` 建硬链接。
        dry_run: True 时只打印不动手。

    Raises:
        ValueError: mode 不认识。
    """
    if dry_run:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if mode == "copy":
        shutil.copy2(src, dst)
    elif mode == "symlink":
        dst.symlink_to(src.resolve())
    elif mode == "hardlink":
        dst.hardlink_to(src.resolve())
    else:
        raise ValueError(f"unknown mode: {mode}")


def main() -> int:
    """整理 mesh 并打印缺失清单。

    Returns:
        进程退出码，0 表示脚本本身跑完了（缺 mesh 不算失败）。
    """
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=root / "data/correspondence.csv")
    parser.add_argument("--recon", type=Path, default=root / "recon")
    parser.add_argument("--out", type=Path, default=root / "sequences")
    parser.add_argument("--prefix", default="plant_", help="sequence 目录名前缀")
    parser.add_argument("--date_format", choices=["iso", "recon"], default="iso")
    parser.add_argument("--mode", choices=["copy", "symlink", "hardlink"], default="copy")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    dates, rows = parse_correspondence(args.csv)
    dir_of_date = {d: date_to_dirname(d) for d in dates}

    n_done = 0
    missing: list[str] = []
    used: set[Path] = set()

    for seq_id, cells in rows:
        seq_dir = args.out / f"{args.prefix}{int(seq_id):02d}"
        for date in dates:
            img = cells.get(date)
            if img is None:
                continue
            src = args.recon / dir_of_date[date] / f"IMG_{img}" / MESH_RELPATH
            if not src.is_file():
                missing.append(f"{seq_dir.name}/{date_to_stem(date, args.date_format)}  <- {src}")
                continue
            place_mesh(src, seq_dir / f"{date_to_stem(date, args.date_format)}.ply", args.mode, args.dry_run)
            used.add(src)
            n_done += 1

    all_meshes = set(args.recon.glob(f"*/*/{MESH_RELPATH}"))
    orphans = sorted(all_meshes - used)

    verb = "would place" if args.dry_run else "placed"
    print(f"{verb} {n_done} meshes ({args.mode}) into {args.out}")
    print(f"{len(rows)} sequences x {len(dates)} dates, {len(missing)} missing, {len(orphans)} meshes not in csv")
    if missing:
        print("\n-- missing (csv 有编号但没 mesh) --")
        for m in missing:
            print(f"   {m}")
    if orphans:
        print("\n-- not in csv (有 mesh 但 csv 里没这个编号) --")
        for o in orphans:
            print(f"   {o.relative_to(args.recon).parts[0]}/{o.relative_to(args.recon).parts[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
