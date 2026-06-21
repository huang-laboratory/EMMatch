"""Fortran-identical mean-shift helpers (map2gp order + O(n^2) merge)."""

from __future__ import annotations

import math

import numpy as np
from numba import njit


def map2gp_fortran_order(data: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray, int]:
    """Collect seed grid points in Fortran i,j,k loop order (1-based gp indices)."""
    return map2gp_fortran_order_np(data, threshold)


def map2gp_fortran_order_np(data: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray, int]:
    """Vectorized map2gp; C-order (i,j,k) matches Fortran i-outer k-inner loops."""
    data = np.asarray(data, dtype=np.float64)
    thr = float(threshold)
    idx = np.argwhere(data > thr)
    if idx.size == 0:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 3), dtype=np.int32),
            0,
        )
    origrid = idx.astype(np.int32, copy=False)
    gp = origrid.astype(np.float64) + 1.0
    return gp, origrid, int(idx.shape[0])


@njit
def mean_shift_merge_fortran(
    grid_pos: np.ndarray,
    grid_prob: np.ndarray,
    apix: float,
    merge_cut: float,
    density_cut: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, float, float]:
    """Exact port of meanshift.f90 merge + coordinate export."""
    ngrids = int(grid_prob.shape[0])
    if ngrids <= 0:
        return (
            np.zeros((0,), dtype=np.int32),
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
            0,
            0.0,
            0.0,
        )

    merge2 = (float(merge_cut) / float(apix)) ** 2
    min_dens = grid_prob[0]
    max_dens = grid_prob[0]
    for i in range(1, ngrids):
        val = grid_prob[i]
        if val < min_dens:
            min_dens = val
        if val > max_dens:
            max_dens = val
    range_dens = max_dens - min_dens

    stock = np.ones(ngrids, dtype=np.bool_)
    member = np.arange(ngrids, dtype=np.int32)
    member_tmp = np.empty(ngrids, dtype=np.int32)

    for i in range(ngrids - 1):
        if not stock[i]:
            continue
        if range_dens > 0.0:
            if (grid_prob[i] - min_dens) / range_dens < density_cut:
                stock[i] = False
        if not stock[i]:
            continue
        for j in range(i + 1, ngrids):
            if not stock[j]:
                continue
            if range_dens > 0.0:
                if (grid_prob[j] - min_dens) / range_dens < density_cut:
                    stock[j] = False
            if not stock[j]:
                continue
            dx = grid_pos[i, 0] - grid_pos[j, 0]
            dy = grid_pos[i, 1] - grid_pos[j, 1]
            dz = grid_pos[i, 2] - grid_pos[j, 2]
            d2 = dx * dx + dy * dy + dz * dz
            if d2 < merge2:
                if grid_prob[i] > grid_prob[j]:
                    stock[j] = False
                    member[j] = i
                else:
                    stock[i] = False
                    member[i] = j
                    break

    for i in range(ngrids):
        k = member[i]
        while k != member[k]:
            k = member[k]
        member[i] = k

    n_ldp = 0
    for i in range(ngrids):
        if stock[i]:
            n_ldp += 1

    coords = np.empty((n_ldp, 3), dtype=np.float64)
    densities = np.empty(n_ldp, dtype=np.float64)
    n_ldp = 0
    for i in range(ngrids):
        if stock[i]:
            n_ldp += 1
            member_tmp[i] = n_ldp - 1
            coords[n_ldp - 1, 0] = (grid_pos[i, 0] - 1.0) * apix
            coords[n_ldp - 1, 1] = (grid_pos[i, 1] - 1.0) * apix
            coords[n_ldp - 1, 2] = (grid_pos[i, 2] - 1.0) * apix
            densities[n_ldp - 1] = grid_prob[i]

    for i in range(ngrids):
        member[i] = member_tmp[member[i]]

    return member, coords, densities, n_ldp, max_dens, min_dens


def mean_shift_merge_fortran_ckdtree(
    grid_pos: np.ndarray,
    grid_prob: np.ndarray,
    apix: float,
    merge_cut: float,
    density_cut: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, float, float]:
    """Fortran-identical merge; cKDTree ball query replaces the inner j loop."""
    from scipy.spatial import cKDTree

    ngrids = int(grid_prob.shape[0])
    if ngrids <= 0:
        return mean_shift_merge_fortran(grid_pos, grid_prob, apix, merge_cut, density_cut)

    grid_pos = np.asarray(grid_pos, dtype=np.float64)
    grid_prob = np.asarray(grid_prob, dtype=np.float64)

    merge_r = float(merge_cut) / float(apix)
    min_dens = float(np.min(grid_prob))
    max_dens = float(np.max(grid_prob))
    range_dens = max_dens - min_dens

    stock = np.ones(ngrids, dtype=np.bool_)
    member = np.arange(ngrids, dtype=np.int32)
    member_tmp = np.empty(ngrids, dtype=np.int32)
    tree = cKDTree(grid_pos)

    for i in range(ngrids - 1):
        if not stock[i]:
            continue
        if range_dens > 0.0:
            if (grid_prob[i] - min_dens) / range_dens < density_cut:
                stock[i] = False
        if not stock[i]:
            continue

        neighbors = tree.query_ball_point(grid_pos[i], r=merge_r)
        for j in sorted(neighbors):
            if j <= i:
                continue
            if not stock[j]:
                continue
            if range_dens > 0.0:
                if (grid_prob[j] - min_dens) / range_dens < density_cut:
                    stock[j] = False
            if not stock[j]:
                continue
            dx = grid_pos[i, 0] - grid_pos[j, 0]
            dy = grid_pos[i, 1] - grid_pos[j, 1]
            dz = grid_pos[i, 2] - grid_pos[j, 2]
            d2 = dx * dx + dy * dy + dz * dz
            if d2 < merge_r * merge_r:
                if grid_prob[i] > grid_prob[j]:
                    stock[j] = False
                    member[j] = i
                else:
                    stock[i] = False
                    member[i] = j
                    break

    for i in range(ngrids):
        k = member[i]
        while k != member[k]:
            k = member[k]
        member[i] = k

    n_ldp = 0
    for i in range(ngrids):
        if stock[i]:
            n_ldp += 1

    coords = np.empty((n_ldp, 3), dtype=np.float64)
    densities = np.empty(n_ldp, dtype=np.float64)
    n_ldp = 0
    for i in range(ngrids):
        if stock[i]:
            n_ldp += 1
            member_tmp[i] = n_ldp - 1
            coords[n_ldp - 1, 0] = (grid_pos[i, 0] - 1.0) * apix
            coords[n_ldp - 1, 1] = (grid_pos[i, 1] - 1.0) * apix
            coords[n_ldp - 1, 2] = (grid_pos[i, 2] - 1.0) * apix
            densities[n_ldp - 1] = grid_prob[i]

    for i in range(ngrids):
        member[i] = member_tmp[member[i]]

    return member, coords, densities, n_ldp, max_dens, min_dens


def grid_to_shift_coords(gp: np.ndarray) -> np.ndarray:
    """Convert Fortran 1-based grid positions to 0-based float indices for array access."""
    return np.asarray(gp, dtype=np.float64) - 1.0


def shift_coords_to_grid(cd: np.ndarray) -> np.ndarray:
    """Convert 0-based shifted coordinates back to Fortran 1-based grid positions."""
    return np.asarray(cd, dtype=np.float64) + 1.0


def apply_origin_to_coords(coords_grid_units: np.ndarray, origin: np.ndarray) -> np.ndarray:
    """Add physical origin to grid-unit coordinates (Fortran ldps export)."""
    origin = np.asarray(origin, dtype=np.float64).reshape(3)
    out = np.asarray(coords_grid_units, dtype=np.float64).copy()
    out[:, 0] += origin[0]
    out[:, 1] += origin[1]
    out[:, 2] += origin[2]
    return out
