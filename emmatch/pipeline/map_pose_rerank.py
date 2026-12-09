"""Map overlap scoring utilities shared by global/local enhance stages."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from emmatch.io.mrc_io import parse_and_shift_mrc
from emmatch.pipeline.ftmatch_align import AlignmentCandidate, AlignmentResult
from emmatch.pipeline.transforms import RigidTransform, matrix_to_euler_zyx


# Internal defaults (no CLI exposure): keep rerank automatic and low-friction.
_MAX_CANDIDATES = 8
_SAMPLE_STRIDE = 2
_DENSITY_PERCENTILE = 25.0
_MIN_VALID_SAMPLES = 100


def _discrete_symmetry_matrices() -> list[tuple[str, np.ndarray]]:
    """Common assembly symmetries in the fixed frame: C2 (180 deg) and C3 (120/240 deg)."""
    mats: list[tuple[str, np.ndarray]] = [("identity", np.eye(3, dtype=np.float64))]
    for axis, tag in ((0, "x"), (1, "y"), (2, "z")):
        for deg in (120.0, 240.0, 180.0):
            name = f"rot{int(deg)}_{tag}"
            mats.append((name, _rotation_matrix_axis(axis, deg)))
    return mats


def _rotation_matrix_axis(axis_index: int, degrees: float) -> np.ndarray:
    axis = np.zeros(3, dtype=np.float64)
    axis[axis_index] = 1.0
    theta = np.deg2rad(float(degrees))
    k = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + np.sin(theta) * k + (1.0 - np.cos(theta)) * (k @ k)


def _common_c2_symmetry_matrices() -> list[tuple[str, np.ndarray]]:
    return _discrete_symmetry_matrices()


@dataclass
class _MapGrid:
    data: np.ndarray  # (nz, ny, nx)
    origin: np.ndarray  # (3,) Angstrom
    nstart: np.ndarray  # (3,) voxel start indices
    vsize: float


def _load_map_grid(path: str, apix: float) -> _MapGrid:
    data, vsize_arr, nstart = parse_and_shift_mrc(path, apix=float(apix), verbose=False)
    vsize = float(vsize_arr[0])
    origin = np.asarray(nstart, dtype=np.float64) * vsize
    return _MapGrid(
        data=np.asarray(data, dtype=np.float32),
        origin=origin,
        nstart=np.asarray(nstart, dtype=np.int64),
        vsize=vsize,
    )


def _map_centroid_angstrom(grid: _MapGrid) -> np.ndarray:
    nz, ny, nx = grid.data.shape
    weights = np.maximum(grid.data, 0.0)
    total = float(weights.sum())
    if total <= 0.0:
        return grid.origin + 0.5 * np.asarray([nx, ny, nz], dtype=np.float64) * grid.vsize
    ix = np.arange(nx, dtype=np.float64)
    iy = np.arange(ny, dtype=np.float64)
    iz = np.arange(nz, dtype=np.float64)
    cx = float((weights.sum(axis=(0, 1)) * ix).sum())
    cy = float((weights.sum(axis=(0, 2)) * iy).sum())
    cz = float((weights.sum(axis=(1, 2)) * iz).sum())
    frac = np.asarray([cx, cy, cz], dtype=np.float64) / total
    return grid.origin + (grid.nstart + frac) * grid.vsize


def _apply_symmetry_fixed_frame(
    transform: RigidTransform,
    sym_rot: np.ndarray,
    center: np.ndarray,
) -> RigidTransform:
    c = np.asarray(center, dtype=np.float64).reshape(3)
    r_sym = np.asarray(sym_rot, dtype=np.float64).reshape(3, 3)
    r_new = r_sym @ transform.rotation
    t_new = r_sym @ transform.translation + c - r_sym @ c
    return RigidTransform(rotation=r_new, translation=t_new)


def _trilinear_sample(grid: _MapGrid, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sample grid at physical coordinates. Returns (values, valid_mask)."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    frac = (points - grid.origin[None, :]) / grid.vsize - grid.nstart[None, :]
    fx, fy, fz = frac[:, 0], frac[:, 1], frac[:, 2]

    nx = grid.data.shape[2]
    ny = grid.data.shape[1]
    nz = grid.data.shape[0]

    x0 = np.floor(fx).astype(np.int64)
    y0 = np.floor(fy).astype(np.int64)
    z0 = np.floor(fz).astype(np.int64)
    valid = (
        (x0 >= 0)
        & (x0 + 1 < nx)
        & (y0 >= 0)
        & (y0 + 1 < ny)
        & (z0 >= 0)
        & (z0 + 1 < nz)
    )

    out = np.zeros(points.shape[0], dtype=np.float64)
    if not np.any(valid):
        return out, valid

    dx = fx[valid] - x0[valid]
    dy = fy[valid] - y0[valid]
    dz = fz[valid] - z0[valid]
    xv = x0[valid]
    yv = y0[valid]
    zv = z0[valid]

    c000 = grid.data[zv, yv, xv]
    c100 = grid.data[zv, yv, xv + 1]
    c010 = grid.data[zv, yv + 1, xv]
    c110 = grid.data[zv, yv + 1, xv + 1]
    c001 = grid.data[zv + 1, yv, xv]
    c101 = grid.data[zv + 1, yv, xv + 1]
    c011 = grid.data[zv + 1, yv + 1, xv]
    c111 = grid.data[zv + 1, yv + 1, xv + 1]

    c00 = c000 * (1.0 - dx) + c100 * dx
    c01 = c001 * (1.0 - dx) + c101 * dx
    c10 = c010 * (1.0 - dx) + c110 * dx
    c11 = c011 * (1.0 - dx) + c111 * dx
    c0 = c00 * (1.0 - dy) + c10 * dy
    c1 = c01 * (1.0 - dy) + c11 * dy
    out[valid] = c0 * (1.0 - dz) + c1 * dz
    return out, valid


def _map_cross_correlation(
    fixed: _MapGrid,
    moving: _MapGrid,
    transform: RigidTransform,
    *,
    sample_stride: int = _SAMPLE_STRIDE,
    density_percentile: float = _DENSITY_PERCENTILE,
) -> float:
    stride = max(1, int(sample_stride))
    nz, ny, nx = fixed.data.shape
    iz_idx = np.arange(0, nz, stride, dtype=np.int64)
    iy_idx = np.arange(0, ny, stride, dtype=np.int64)
    ix_idx = np.arange(0, nx, stride, dtype=np.int64)
    zz, yy, xx = np.meshgrid(iz_idx, iy_idx, ix_idx, indexing="ij")
    fixed_vals = fixed.data[zz, yy, xx].astype(np.float64)

    pos = fixed.origin[None, None, None, :] + (fixed.nstart[None, None, None, :] + np.stack([xx, yy, zz], axis=-1)) * fixed.vsize
    pos_flat = pos.reshape(-1, 3)
    fixed_flat = fixed_vals.reshape(-1)

    pos_threshold = float(np.percentile(fixed_flat[fixed_flat > 0.0], density_percentile)) if np.any(fixed_flat > 0.0) else 0.0
    use = fixed_flat >= pos_threshold
    if not np.any(use):
        return -1.0

    pos_use = pos_flat[use]
    fixed_use = fixed_flat[use]

    r = transform.rotation
    t = transform.translation
    moving_pos = (pos_use - t[None, :]) @ r
    moving_vals, valid = _trilinear_sample(moving, moving_pos)
    if not np.any(valid):
        return -1.0

    f = fixed_use[valid]
    m = moving_vals[valid]
    f = f - f.mean()
    m = m - m.mean()
    denom = float(np.linalg.norm(f) * np.linalg.norm(m))
    if denom <= 1e-12:
        return -1.0
    return float(np.dot(f, m) / denom)


def _translation_from_map_centroids(
    rotation: np.ndarray,
    fixed_centroid: np.ndarray,
    moving_centroid: np.ndarray,
) -> np.ndarray:
    r = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    cf = np.asarray(fixed_centroid, dtype=np.float64).reshape(3)
    cm = np.asarray(moving_centroid, dtype=np.float64).reshape(3)
    return cf - r @ cm


def _map_overlap_score(
    fixed: _MapGrid,
    moving: _MapGrid,
    transform: RigidTransform,
    *,
    sample_stride: int = _SAMPLE_STRIDE,
    density_percentile: float = _DENSITY_PERCENTILE,
    outside_penalty: float = 1.0,
) -> float:
    stride = max(1, int(sample_stride))
    nz, ny, nx = fixed.data.shape
    iz_idx = np.arange(0, nz, stride, dtype=np.int64)
    iy_idx = np.arange(0, ny, stride, dtype=np.int64)
    ix_idx = np.arange(0, nx, stride, dtype=np.int64)
    zz, yy, xx = np.meshgrid(iz_idx, iy_idx, ix_idx, indexing="ij")
    fixed_vals = fixed.data[zz, yy, xx].astype(np.float64)

    pos = fixed.origin[None, None, None, :] + (fixed.nstart[None, None, None, :] + np.stack([xx, yy, zz], axis=-1)) * fixed.vsize
    pos_flat = pos.reshape(-1, 3)
    fixed_flat = fixed_vals.reshape(-1)

    pos_threshold = float(np.percentile(fixed_flat[fixed_flat > 0.0], density_percentile)) if np.any(fixed_flat > 0.0) else 0.0
    use = fixed_flat >= pos_threshold
    if not np.any(use):
        return -1.0

    pos_use = pos_flat[use]
    fixed_use = fixed_flat[use]
    moving_pos = (pos_use - transform.translation[None, :]) @ transform.rotation
    moving_vals, valid = _trilinear_sample(moving, moving_pos)
    if not np.any(valid):
        return -1.0

    fixed_in = fixed_use[valid]
    moving_in = moving_vals[valid]
    if int(fixed_in.shape[0]) < _MIN_VALID_SAMPLES:
        return -1.0

    pos_out = pos_flat[~use]
    moving_out, valid_out = _trilinear_sample(moving, (pos_out - transform.translation[None, :]) @ transform.rotation)
    outside_mass = float(np.maximum(moving_out[valid_out], 0.0).sum()) if np.any(valid_out) else 0.0
    inside_mass = float(np.maximum(moving_in, 0.0).sum()) + 1e-8

    f = fixed_in - fixed_in.mean()
    m = moving_in - moving_in.mean()
    denom = float(np.linalg.norm(f) * np.linalg.norm(m))
    if denom <= 1e-12:
        cc = -1.0
    else:
        cc = float(np.dot(f, m) / denom)
    return float(cc - float(outside_penalty) * (outside_mass / inside_mass))


def _score_pose_from_maps(
    transform: RigidTransform,
    *,
    mc_fixed: _MapGrid,
    mc_moving: _MapGrid,
    class_fixed: _MapGrid | None,
    class_moving: _MapGrid | None,
    exp_fixed: _MapGrid | None,
    exp_moving: _MapGrid | None,
) -> tuple[float, str]:
    if exp_fixed is not None and exp_moving is not None:
        score = _map_overlap_score(exp_fixed, exp_moving, transform, sample_stride=4)
        return float(score), "exp_overlap"
    if class_fixed is not None and class_moving is not None:
        score = _map_overlap_score(class_fixed, class_moving, transform, sample_stride=2)
        return float(score), "class_overlap"
    score = _map_overlap_score(mc_fixed, mc_moving, transform, sample_stride=2)
    return float(score), "mc_overlap"


def _candidate_with_transform(
    candidate: AlignmentCandidate,
    transform: RigidTransform,
    moving_coords: np.ndarray,
) -> AlignmentCandidate:
    moved = transform.apply(moving_coords).astype(np.float32)
    return replace(
        candidate,
        transformed_moving=moved,
        transform=transform,
    )
