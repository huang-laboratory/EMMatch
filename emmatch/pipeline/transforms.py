from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from emmatch.tools.transforms import cal_rot_mat_zyx


@dataclass
class RigidTransform:
    rotation: np.ndarray  # (3, 3)
    translation: np.ndarray  # (3,)

    def as_matrix4(self) -> np.ndarray:
        out = np.eye(4, dtype=np.float64)
        out[:3, :3] = self.rotation
        out[:3, 3] = self.translation
        return out

    def inverse(self) -> "RigidTransform":
        rinv = self.rotation.T
        tinv = -rinv @ self.translation
        return RigidTransform(rotation=rinv, translation=tinv)

    def apply(self, coords: np.ndarray) -> np.ndarray:
        coords = np.asarray(coords, dtype=np.float64)
        if coords.ndim != 2 or coords.shape[1] != 3:
            raise ValueError(f"coords must be (N,3), got {coords.shape}")
        return (coords @ self.rotation.T) + self.translation[None, :]


def euler_zyx_to_matrix(euler_zyx_rad: np.ndarray) -> np.ndarray:
    euler_zyx_rad = np.asarray(euler_zyx_rad, dtype=np.float64).reshape(3)
    return cal_rot_mat_zyx(euler_zyx_rad.astype(np.float32)).astype(np.float64)


def matrix_to_euler_zyx(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64).reshape(3, 3)
    r11, r12, r13 = float(matrix[0, 0]), float(matrix[0, 1]), float(matrix[0, 2])
    r23 = float(matrix[1, 2])
    r31, r32, r33 = float(matrix[2, 0]), float(matrix[2, 1]), float(matrix[2, 2])

    sin_the = np.sqrt(max(0.0, r13 * r13 + r23 * r23))
    eps = 1e-8
    if sin_the > eps:
        the = float(np.arctan2(sin_the, r33))
        psi = float(np.arctan2(r13, r23))
        phi = float(np.arctan2(r31, -r32))
        return np.asarray([phi, the, psi], dtype=np.float64)

    if r33 >= 0.0:
        the = 0.0
        phi = 0.0
        psi = float(np.arctan2(r12, r11))
    else:
        the = float(np.pi)
        phi = 0.0
        psi = float(np.arctan2(-r12, r11))
    return np.asarray([phi, the, psi], dtype=np.float64)


def from_solution6(solution6: np.ndarray) -> RigidTransform:
    solution6 = np.asarray(solution6, dtype=np.float64).reshape(6)
    r = euler_zyx_to_matrix(solution6[:3])
    t = solution6[3:6]
    return RigidTransform(rotation=r, translation=t)


def from_solution6_centered(solution6: np.ndarray, moving_centroid: np.ndarray) -> RigidTransform:
    solution6 = np.asarray(solution6, dtype=np.float64).reshape(6)
    cm = np.asarray(moving_centroid, dtype=np.float64).reshape(3)
    r = euler_zyx_to_matrix(solution6[:3])
    t = solution6[3:6] + cm - r @ cm
    return RigidTransform(rotation=r, translation=t)


def transform_to_dict(tf: RigidTransform) -> dict:
    euler_rad = matrix_to_euler_zyx(tf.rotation)
    euler_deg = np.rad2deg(euler_rad)
    return {
        "matrix4x4": [[float(v) for v in row] for row in tf.as_matrix4()],
        "rotation_matrix": [[float(v) for v in row] for row in tf.rotation],
        "translation": [float(v) for v in tf.translation],
        "euler_zyx_rad": [float(v) for v in euler_rad],
        "euler_zyx_deg": [float(v) for v in euler_deg],
    }


def save_transform_bundle(
    path: str | Path,
    moving_to_fixed: RigidTransform,
    *,
    pivot_centre: np.ndarray | None = None,
    pivot_rule: str | None = None,
) -> str:
    path = str(Path(path).resolve())
    inv = moving_to_fixed.inverse()
    convention: dict = {
        "euler_order": "zyx",
        "euler_unit": "radian",
        "point_rule": "x_fixed = R * x_moving + t",
    }
    if pivot_centre is not None:
        convention["pivot_centre"] = [float(v) for v in np.asarray(pivot_centre, dtype=np.float64).reshape(3)]
        convention["pivot_rule"] = pivot_rule or "x_fixed = R * (x_moving - c) + t_raw + c"
        convention["point_rule"] = "x_fixed = R * x_moving + t (t includes moving LDPS bbox-centroid pivot)"
    payload = {
        "convention": convention,
        "moving_to_fixed": transform_to_dict(moving_to_fixed),
        "fixed_to_moving": transform_to_dict(inv),
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    return path
