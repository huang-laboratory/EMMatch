import json
import os

import numpy as np
from scipy.ndimage import affine_transform

from emmatch.io.mrc_io import parse_mrc, write_mrc
from emmatch.io.structure_io import parse_ldps, read_structure, write_points_as_pdb
from emmatch.tools.transforms import cal_rot_mat_zyx


_POINT_KINDS = {"auto", "ldp", "ldps", "points", "structure"}


def bbox_centroid(coords: np.ndarray) -> np.ndarray:
    coords = np.asarray(coords, dtype=np.float32)
    if coords.ndim != 2 or coords.shape[0] != 3:
        raise ValueError(f"# [RigidUtils] coords must be (3, N), got {coords.shape}")
    return ((np.min(coords, axis=1) + np.max(coords, axis=1)) / 2.0).astype(np.float32)


def normalize_point_kind(kind: str) -> str:
    text = str(kind or "auto").strip().lower()
    if text not in _POINT_KINDS:
        raise ValueError(f"# [RigidUtils] Unsupported point kind: {kind}")
    if text in {"ldp", "ldps", "points"}:
        return "ldps"
    if text == "auto":
        return "ldps"
    return text


def load_point_cloud(path: str, kind: str = "auto") -> dict:
    path = os.path.abspath(path)
    point_kind = normalize_point_kind(kind)
    if point_kind == "ldps":
        coords, dens = parse_ldps(path)
    else:
        chains, _ = read_structure(path)
        if len(chains) == 0:
            raise ValueError(f"# [RigidUtils] No chains found in structure: {path}")
        coords = np.concatenate([np.asarray(c.coords, dtype=np.float32) for c in chains], axis=1)
        dens = np.concatenate([np.asarray(c.weights, dtype=np.float32).reshape(-1) for c in chains], axis=0)

    if coords.shape[1] == 0:
        raise ValueError(f"# [RigidUtils] Empty point cloud: {path}")

    return {
        "path": path,
        "kind": point_kind,
        "coords": np.asarray(coords, dtype=np.float32),
        "dens": np.asarray(dens, dtype=np.float32).reshape(-1),
        "centroid": bbox_centroid(coords),
        "n_points": int(coords.shape[1]),
    }


def normalize_solution6(solution) -> np.ndarray:
    arr = np.asarray(solution, dtype=np.float32)
    if arr.ndim == 1 and arr.size >= 6:
        return arr[:6].astype(np.float32, copy=False)
    if arr.ndim == 2:
        if arr.shape[0] >= 6:
            return arr[:6, 0].astype(np.float32, copy=False)
        if arr.shape[1] >= 6:
            return arr[0, :6].astype(np.float32, copy=False)
    raise ValueError(f"# [RigidUtils] Unsupported solution shape: {arr.shape}")


def solution6_to_absolute(solution6, moving_centroid) -> tuple[np.ndarray, np.ndarray]:
    solution6 = normalize_solution6(solution6)
    moving_centroid = np.asarray(moving_centroid, dtype=np.float32).reshape(3)
    rot = cal_rot_mat_zyx(solution6[:3]).astype(np.float32, copy=False)
    trans_abs = (solution6[3:6] + moving_centroid - rot @ moving_centroid).astype(np.float32, copy=False)
    return rot, trans_abs


def solution6_to_record(
    solution6,
    moving_centroid,
    fixed_centroid,
    *,
    rank: int | None = None,
    score: float | None = None,
    score_z: float | None = None,
    score_mean: float | None = None,
    score_std: float | None = None,
):
    solution6 = normalize_solution6(solution6)
    moving_centroid = np.asarray(moving_centroid, dtype=np.float32).reshape(3)
    fixed_centroid = np.asarray(fixed_centroid, dtype=np.float32).reshape(3)
    rot, trans_abs = solution6_to_absolute(solution6, moving_centroid)
    record = {
        "angles_zyx_rad": [float(x) for x in solution6[:3]],
        "translation_centered": [float(x) for x in solution6[3:6]],
        "translation_absolute": [float(x) for x in trans_abs],
        "moving_centroid": [float(x) for x in moving_centroid],
        "fixed_centroid": [float(x) for x in fixed_centroid],
        "rotation_matrix": [[float(x) for x in row] for row in rot],
    }
    if rank is not None:
        record["rank"] = int(rank)
    if score is not None:
        record["score"] = float(score)
    if score_z is not None:
        record["score_z"] = float(score_z)
    if score_mean is not None:
        record["score_mean"] = float(score_mean)
    if score_std is not None:
        record["score_std"] = float(score_std)
    return record


def save_solution_record(path: str, record: dict) -> str:
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(record, f, indent=2)
        f.write("\n")
    return path


def load_solution_record(path: str) -> dict:
    path = os.path.abspath(path)
    with open(path, "r") as f:
        record = json.load(f)
    if "angles_zyx_rad" not in record or "translation_centered" not in record:
        raise ValueError(f"# [RigidUtils] Invalid solution file: {path}")
    record["path"] = path
    record["solution6"] = np.asarray(
        list(record["angles_zyx_rad"]) + list(record["translation_centered"]),
        dtype=np.float32,
    )
    if "moving_centroid" in record:
        record["moving_centroid"] = np.asarray(record["moving_centroid"], dtype=np.float32).reshape(3)
    if "fixed_centroid" in record:
        record["fixed_centroid"] = np.asarray(record["fixed_centroid"], dtype=np.float32).reshape(3)
    return record


def transform_points(coords, solution6, moving_centroid) -> np.ndarray:
    coords = np.asarray(coords, dtype=np.float32)
    if coords.ndim != 2 or coords.shape[0] != 3:
        raise ValueError(f"# [RigidUtils] coords must be (3, N), got {coords.shape}")
    solution6 = normalize_solution6(solution6)
    moving_centroid = np.asarray(moving_centroid, dtype=np.float32).reshape(3)
    rot = cal_rot_mat_zyx(solution6[:3]).astype(np.float32, copy=False)
    return (
        rot @ (coords - moving_centroid[:, None])
        + solution6[3:6, None]
        + moving_centroid[:, None]
    ).astype(np.float32, copy=False)


def write_transformed_points(output_path: str, coords, densities) -> str:
    output_path = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    write_points_as_pdb(
        output_path,
        atom_pos=np.asarray(coords, dtype=np.float32).T,
        bfactor=np.asarray(densities, dtype=np.float32).reshape(-1),
    )
    return output_path


def transform_map_to_reference(
    moving_map_path: str,
    reference_map_path: str,
    solution6,
    moving_centroid,
    output_path: str,
    *,
    interp_order: int = 1,
    cval: float = 0.0,
) -> dict:
    moving_map, moving_origin, _moving_nxyz, moving_voxel_size, _ = parse_mrc(
        moving_map_path,
        ignore_nxyzstart=False,
        apix=None,
        use_gpu=False,
    )
    ref_map, ref_origin, _ref_nxyz, ref_voxel_size, _ = parse_mrc(
        reference_map_path,
        ignore_nxyzstart=False,
        apix=None,
        use_gpu=False,
    )

    moving_origin = np.asarray(moving_origin, dtype=np.float64).reshape(3)
    ref_origin = np.asarray(ref_origin, dtype=np.float64).reshape(3)
    moving_voxel_size = np.asarray(moving_voxel_size, dtype=np.float64).reshape(3)
    ref_voxel_size = np.asarray(ref_voxel_size, dtype=np.float64).reshape(3)

    rot, trans_abs = solution6_to_absolute(solution6, moving_centroid)
    rot_inv = rot.T.astype(np.float64, copy=False)

    permute = np.asarray(
        [
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    dinv = np.diag(1.0 / moving_voxel_size)
    dout = np.diag(ref_voxel_size)

    matrix = permute @ dinv @ rot_inv @ dout @ permute
    offset_xyz = dinv @ (rot_inv @ (ref_origin - trans_abs.astype(np.float64)) - moving_origin)
    offset = permute @ offset_xyz

    transformed = affine_transform(
        np.asarray(moving_map, dtype=np.float32),
        matrix=matrix,
        offset=offset,
        output_shape=ref_map.shape,
        order=int(interp_order),
        mode="constant",
        cval=float(cval),
        prefilter=bool(int(interp_order) > 1),
    ).astype(np.float32, copy=False)

    output_path = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    write_mrc(
        output_path,
        transformed,
        voxel_size=ref_voxel_size.astype(np.float32),
        origin=tuple(float(x) for x in ref_origin),
        nxyzstart=(0, 0, 0),
    )
    return {
        "output_path": output_path,
        "shape": [int(x) for x in transformed.shape],
        "origin": [float(x) for x in ref_origin],
        "voxel_size": [float(x) for x in ref_voxel_size],
    }
