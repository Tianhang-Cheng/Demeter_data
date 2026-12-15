"""Align a COLMAP/2DGS scene to one pot's AprilTag rig.

The rig layout supplies millimetre coordinates; the slot map records the actual
assembly order of the numbered arms. Only tag IDs in that map are used. Run once
per video, always with the same layout and slot map for the same physical pot.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pycolmap


def fit_similarity(source: np.ndarray, target: np.ndarray):
    """Return scale, rotation, translation mapping source points to target."""
    src_mean = source.mean(axis=0)
    dst_mean = target.mean(axis=0)
    src = source - src_mean
    dst = target - dst_mean
    u, values, vt = np.linalg.svd(dst.T @ src / len(source))
    sign = np.eye(3)
    sign[2, 2] = np.linalg.det(u @ vt)
    rotation = u @ sign @ vt
    variance = np.mean(np.sum(src * src, axis=1))
    if variance < 1e-10:
        raise ValueError("camera centers have insufficient spread")
    scale = np.sum(values * np.diag(sign)) / variance
    translation = dst_mean - scale * rotation @ src_mean
    return float(scale), rotation, translation


def robust_similarity(source: np.ndarray, target: np.ndarray, threshold_mm: float):
    if len(source) < 3:
        raise ValueError("at least three frames with multiple detected tags are required")
    rng = np.random.default_rng(20260929)
    best = np.zeros(len(source), dtype=bool)
    best_median = float("inf")
    for _ in range(2000):
        sample = rng.choice(len(source), size=3, replace=False)
        try:
            scale, rotation, translation = fit_similarity(source[sample], target[sample])
        except ValueError:
            continue
        if scale <= 0:
            continue
        residual = np.linalg.norm(scale * (source @ rotation.T) + translation - target, axis=1)
        inliers = residual < threshold_mm
        count = int(inliers.sum())
        median = float(np.median(residual[inliers])) if count else float("inf")
        if count > best.sum() or (count == best.sum() and median < best_median):
            best, best_median = inliers, median
    if best.sum() < 3:
        raise ValueError("no consistent COLMAP-to-tag transform found")
    for _ in range(3):
        scale, rotation, translation = fit_similarity(source[best], target[best])
        residual = np.linalg.norm(scale * (source @ rotation.T) + translation - target, axis=1)
        refined = residual < threshold_mm
        if np.array_equal(refined, best) or refined.sum() < 3:
            break
        best = refined
    scale, rotation, translation = fit_similarity(source[best], target[best])
    residual = np.linalg.norm(scale * (source @ rotation.T) + translation - target, axis=1)
    return scale, rotation, translation, best, residual


def collect_poses(scene: Path, layout: dict, id_to_slot: dict[int, int],
                  corner_indices: list[int], max_reprojection_px: float):
    reconstruction = pycolmap.Reconstruction(str(scene / "sparse" / "0"))
    cameras = reconstruction.cameras
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11),
        cv2.aruco.DetectorParameters(),
    )
    slot_corners = {
        tag["id"]: np.asarray(tag["corners_mm_local_BL_BR_TR_TL"], np.float64)[corner_indices]
        for tag in layout["tags"]
    }
    object_corners = {tag_id: slot_corners[slot] for tag_id, slot in id_to_slot.items()}
    records = []
    counts = {"registered": len(reconstruction.images), "tag_visible": 0,
              "multi_tag": 0, "accepted": 0}
    for image in sorted(reconstruction.images.values(), key=lambda im: im.name):
        frame = cv2.imread(str(scene / "images" / image.name), cv2.IMREAD_GRAYSCALE)
        if frame is None:
            continue
        detected_corners, detected_ids, _ = detector.detectMarkers(frame)
        if detected_ids is None:
            continue
        tags = [(int(tag_id), corners.reshape(4, 2).astype(np.float64))
                for tag_id, corners in zip(detected_ids.flatten(), detected_corners)
                if int(tag_id) in object_corners]
        if not tags:
            continue
        counts["tag_visible"] += 1
        if len(tags) < 2:
            continue
        counts["multi_tag"] += 1
        object_points = np.vstack([object_corners[tag_id] for tag_id, _ in tags])
        image_points = np.vstack([corners for _, corners in tags])
        camera = cameras[image.camera_id]
        k = camera.calibration_matrix()
        success, rvec, tvec = cv2.solvePnP(
            object_points, image_points, k, None, flags=cv2.SOLVEPNP_ITERATIVE)
        if not success or float(tvec[2, 0]) <= 0:
            continue
        projected = cv2.projectPoints(object_points, rvec, tvec, k, None)[0].reshape(-1, 2)
        errors = np.linalg.norm(projected - image_points, axis=1)
        median_error = float(np.median(errors))
        if median_error > max_reprojection_px:
            continue
        rotation, _ = cv2.Rodrigues(rvec)
        tag_center = -rotation.T @ tvec.reshape(3)
        colmap_center = np.asarray(image.projection_center(), dtype=np.float64)
        colmap_rotation = np.asarray(image.cam_from_world().rotation.matrix(), dtype=np.float64)
        records.append({
            "image": image.name,
            "ids": [tag_id for tag_id, _ in tags],
            "reprojection_median_px": median_error,
            "reprojection_max_px": float(np.max(errors)),
            "camera_center_colmap": colmap_center.tolist(),
            "camera_center_pot_mm": tag_center.tolist(),
            "rotation_camera_from_colmap": colmap_rotation.tolist(),
            "rotation_camera_from_pot": rotation.tolist(),
        })
        counts["accepted"] += 1
    return reconstruction, records, counts


def write_mesh(mesh_path: Path, output_root: Path, transform: np.ndarray,
               radius_mm: float, base_radius_mm: float,
               z_min_mm: float, z_max_mm: float):
    import open3d as o3d

    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    if mesh.is_empty():
        raise ValueError(f"mesh is empty: {mesh_path}")
    mesh.transform(transform)
    aligned = output_root / "aligned_full.ply"
    o3d.io.write_triangle_mesh(str(aligned), mesh)
    vertices = np.asarray(mesh.vertices)
    radius_limit = np.where(vertices[:, 2] <= 0, base_radius_mm, radius_mm)
    keep = ((vertices[:, 0] ** 2 + vertices[:, 1] ** 2 <= radius_limit ** 2)
            & (vertices[:, 2] >= z_min_mm) & (vertices[:, 2] <= z_max_mm))
    mesh.remove_vertices_by_mask(~keep)
    cropped = output_root / "aligned_crop.ply"
    o3d.io.write_triangle_mesh(str(cropped), mesh)
    return {"full_mesh": str(aligned), "crop_mesh": str(cropped),
            "crop_vertices": len(mesh.vertices), "crop_triangles": len(mesh.triangles)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--layout", type=Path, required=True)
    parser.add_argument("--rig-map", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mesh", type=Path, default=None)
    parser.add_argument("--max-reprojection-px", type=float, default=3.0)
    parser.add_argument("--max-center-residual-mm", type=float, default=40.0)
    parser.add_argument("--crop-radius-mm", type=float, default=450.0)
    parser.add_argument("--base-radius-mm", type=float, default=None,
                        help="Radius at and below the rim (defaults to crop radius)")
    parser.add_argument("--z-min-mm", type=float, default=-300.0)
    parser.add_argument("--z-max-mm", type=float, default=900.0)
    args = parser.parse_args()

    layout = json.loads(args.layout.read_text(encoding="utf-8"))
    rig_map = json.loads(args.rig_map.read_text(encoding="utf-8"))
    id_to_slot = {int(key): int(value) for key, value in rig_map["id_to_slot"].items()}
    corner_indices = [int(value) for value in rig_map["corner_indices"]]
    if len(set(id_to_slot.values())) != len(id_to_slot) or len(set(corner_indices)) != 4:
        raise ValueError("rig map must use unique slots and four distinct corners")
    args.out.mkdir(parents=True, exist_ok=True)
    reconstruction, records, counts = collect_poses(
        args.scene, layout, id_to_slot, corner_indices, args.max_reprojection_px)
    source = np.asarray([record["camera_center_colmap"] for record in records])
    target = np.asarray([record["camera_center_pot_mm"] for record in records])
    scale, rotation, translation, inliers, residual = robust_similarity(
        source, target, args.max_center_residual_mm)
    for record, is_inlier, error in zip(records, inliers, residual):
        record["alignment_inlier"] = bool(is_inlier)
        record["camera_center_residual_mm"] = float(error)
        if is_inlier:
            predicted = np.asarray(record["rotation_camera_from_colmap"]) @ rotation.T
            observed = np.asarray(record["rotation_camera_from_pot"])
            cosine = np.clip((np.trace(observed @ predicted.T) - 1) / 2, -1, 1)
            record["camera_rotation_residual_deg"] = float(np.degrees(np.arccos(cosine)))
    transform = np.eye(4)
    transform[:3, :3] = scale * rotation
    transform[:3, 3] = translation
    inlier_records = [record for record in records if record["alignment_inlier"]]
    result = {
        "scene": str(args.scene.resolve()),
        "coordinate_frame": layout["coordinate_frame"],
        "layout": str(args.layout.resolve()),
        "rig_map": rig_map,
        "counts": counts,
        "alignment_inliers": len(inlier_records),
        "scale_mm_per_colmap_unit": scale,
        "transform_pot_from_colmap": transform.tolist(),
        "center_residual_median_mm": float(np.median(residual[inliers])),
        "center_residual_p90_mm": float(np.percentile(residual[inliers], 90)),
        "rotation_residual_median_deg": float(np.median(
            [record["camera_rotation_residual_deg"] for record in inlier_records])),
        "reprojection_median_px": float(np.median(
            [record["reprojection_median_px"] for record in inlier_records])),
    }
    if args.mesh:
        result.update(write_mesh(args.mesh, args.out, transform,
                                 args.crop_radius_mm,
                                 args.base_radius_mm or args.crop_radius_mm,
                                 args.z_min_mm, args.z_max_mm))
    (args.out / "alignment.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (args.out / "tag_poses.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items()
                      if key not in ("transform_pot_from_colmap", "rig_map")}, indent=2))


if __name__ == "__main__":
    main()
