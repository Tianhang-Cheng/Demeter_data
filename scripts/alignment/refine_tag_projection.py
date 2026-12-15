"""Refine a pot alignment by projecting the CAD tag corners into COLMAP frames.

The initial alignment fits camera centers recovered independently by PnP. This
step uses the measured 2D corners directly, with the COLMAP camera poses fixed.
Only frames accepted by the initial alignment contribute to the optimization.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pycolmap
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def observations(scene: Path, layout: dict, rig_map: dict, accepted_names: set[str]):
    reconstruction = pycolmap.Reconstruction(str(scene / "sparse" / "0"))
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11),
        cv2.aruco.DetectorParameters(),
    )
    corner_order = rig_map["corner_indices"]
    slots = {
        tag["id"]: np.asarray(tag["corners_mm_local_BL_BR_TR_TL"], np.float64)[corner_order]
        for tag in layout["tags"]
    }
    world_corners = {int(tag_id): slots[slot]
                     for tag_id, slot in rig_map["id_to_slot"].items()}
    frames = []
    for image in sorted(reconstruction.images.values(), key=lambda item: item.name):
        if image.name not in accepted_names:
            continue
        grayscale = cv2.imread(str(scene / "images" / image.name), cv2.IMREAD_GRAYSCALE)
        if grayscale is None:
            continue
        corners, ids, _ = detector.detectMarkers(grayscale)
        if ids is None:
            continue
        found = [(int(tag_id), pixels.reshape(4, 2))
                 for tag_id, pixels in zip(ids.flatten(), corners)
                 if int(tag_id) in world_corners]
        if len(found) < 2:
            continue
        camera = reconstruction.cameras[image.camera_id]
        pose = image.cam_from_world()
        frames.append({
            "name": image.name,
            "object": np.vstack([world_corners[tag_id] for tag_id, _ in found]),
            "pixels": np.vstack([pixels for _, pixels in found]).astype(np.float64),
            "rotation": np.asarray(pose.rotation.matrix(), np.float64),
            "translation": np.asarray(pose.translation, np.float64),
            "intrinsics": np.asarray(camera.calibration_matrix(), np.float64),
        })
    if len(frames) < 3:
        raise ValueError("fewer than three accepted multitag frames were found")
    return frames


def pack_frames(frames: list[dict]):
    # Each observed corner carries its own COLMAP camera pose and intrinsics.
    return tuple(np.concatenate([np.repeat(frame[key][None], len(frame["object"]), axis=0)
                                 if key in ("rotation", "translation", "intrinsics")
                                 else frame[key] for frame in frames])
                 for key in ("object", "pixels", "rotation", "translation", "intrinsics"))


def project(params: np.ndarray, packed: tuple[np.ndarray, ...]):
    points, _, rotations, translations, intrinsics = packed
    q = Rotation.from_rotvec(params[:3]).as_matrix()
    scale = np.exp(params[3])
    world_colmap = (points - params[4:7]) @ q / scale
    camera = np.einsum("nij,nj->ni", rotations, world_colmap) + translations
    depth = np.maximum(camera[:, 2], 1e-6)
    xy = camera[:, :2] / depth[:, None]
    return np.column_stack((intrinsics[:, 0, 0] * xy[:, 0] + intrinsics[:, 0, 2],
                            intrinsics[:, 1, 1] * xy[:, 1] + intrinsics[:, 1, 2]))


def stats(params: np.ndarray, packed: tuple[np.ndarray, ...]):
    errors = np.linalg.norm(project(params, packed) - packed[1], axis=1)
    return {"median_px": float(np.median(errors)),
            "p90_px": float(np.percentile(errors, 90)),
            "rmse_px": float(np.sqrt(np.mean(errors ** 2)))}


def matrix(params: np.ndarray):
    transform = np.eye(4)
    transform[:3, :3] = np.exp(params[3]) * Rotation.from_rotvec(params[:3]).as_matrix()
    transform[:3, 3] = params[4:7]
    return transform


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alignment", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--write-meshes", action="store_true")
    args = parser.parse_args()
    previous = json.loads((args.alignment / "alignment.json").read_text(encoding="utf-8"))
    records = json.loads((args.alignment / "tag_poses.json").read_text(encoding="utf-8"))
    names = {record["image"] for record in records if record["alignment_inlier"]}
    scene = Path(previous["scene"])
    layout = json.loads(Path(previous["layout"]).read_text(encoding="utf-8"))
    frames = observations(scene, layout, previous["rig_map"], names)
    packed = pack_frames(frames)
    old = np.asarray(previous["transform_pot_from_colmap"], np.float64)
    scale = np.cbrt(np.linalg.det(old[:3, :3]))
    initial = np.r_[Rotation.from_matrix(old[:3, :3] / scale).as_rotvec(),
                    np.log(scale), old[:3, 3]]

    def residual(params):
        return (project(params, packed) - packed[1]).ravel()

    optimized = least_squares(residual, initial, loss="soft_l1", f_scale=2.0,
                              max_nfev=200, x_scale="jac")
    new = matrix(optimized.x)
    correction = new @ np.linalg.inv(old)
    args.out.mkdir(parents=True, exist_ok=True)
    result = {
        "scene": str(scene),
        "layout": previous["layout"],
        "rig_map": previous["rig_map"],
        "coordinate_frame": previous["coordinate_frame"],
        "counts": previous["counts"],
        "frames": len(frames), "corners": len(packed[0]),
        "initial_reprojection": stats(initial, packed),
        "refined_reprojection": stats(optimized.x, packed),
        "scale_mm_per_colmap_unit": float(np.exp(optimized.x[3])),
        "initial_transform_pot_from_colmap": old.tolist(),
        "transform_pot_from_colmap": new.tolist(),
        "correction_pot_from_initial_pot": correction.tolist(),
        "optimization_success": bool(optimized.success),
        "optimization_message": optimized.message,
    }
    if args.write_meshes:
        import open3d as o3d
        for name in ("aligned_full.ply", "aligned_crop.ply"):
            mesh = o3d.io.read_triangle_mesh(str(args.alignment / name))
            mesh.transform(correction)
            o3d.io.write_triangle_mesh(str(args.out / name), mesh)
    (args.out / "alignment.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (args.out / "tag_poses.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
