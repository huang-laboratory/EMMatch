import numpy as np

from emalign.tools.transforms import cal_rot_mat_zyx


def simplex_score_cpu(
    grid: np.ndarray,
    solution: np.ndarray,
    crd: np.ndarray,
    dens: np.ndarray,
    slowera: np.ndarray,
    sgrid: float,
    class_grid: np.ndarray = None,
    class_dens: np.ndarray = None,
    class_weight: float = 0.0,
    atom_scores: np.ndarray = None,
) -> float:
    """
    CPU counterpart for sscore.f90 / simplex_score_numba_cuda.simplex_score.
    Args:
        grid: (nx, ny, nz), simplex score grid
        solution: (6,), [rot(3), trans(3)]
        crd: (3, n), centered coordinates
        dens: (n,), densities
        slowera: (3,), lower bound for simplex grid in centered-A frame
        sgrid: scalar spacing
        atom_scores: optional (n,), output per-atom score
    Returns:
        score: scalar total score
    """
    grid = np.asarray(grid, dtype=np.float32)
    solution = np.asarray(solution, dtype=np.float32).reshape(6)
    crd = np.asarray(crd, dtype=np.float32)
    dens = np.asarray(dens, dtype=np.float32).reshape(-1)
    slowera = np.asarray(slowera, dtype=np.float32).reshape(3)

    rot = cal_rot_mat_zyx(solution[:3])
    xyz = rot @ crd + solution[3:6, None]
    fxyz = (xyz - slowera[:, None]) / float(sgrid)

    nx, ny, nz = grid.shape
    valid = (
        (fxyz[0] > 0.0) & (fxyz[0] < (nx - 1)) &
        (fxyz[1] > 0.0) & (fxyz[1] < (ny - 1)) &
        (fxyz[2] > 0.0) & (fxyz[2] < (nz - 1))
    )
    if atom_scores is not None:
        atom_scores[:] = 0.0
    if not np.any(valid):
        return 0.0

    fx = fxyz[0, valid]
    fy = fxyz[1, valid]
    fz = fxyz[2, valid]
    dens_v = dens[valid]

    kx0 = np.floor(fx).astype(np.int32)
    ky0 = np.floor(fy).astype(np.int32)
    kz0 = np.floor(fz).astype(np.int32)
    kx1, ky1, kz1 = kx0 + 1, ky0 + 1, kz0 + 1

    x = fx - kx0
    y = fy - ky0
    z = fz - kz0
    xy = x * y
    yz = y * z
    xz = x * z
    xyz = x * y * z

    v000 = grid[kx0, ky0, kz0] * (1.0 - x - y - z + xy + yz + xz - xyz)
    v100 = grid[kx1, ky0, kz0] * (x - xy - xz + xyz)
    v010 = grid[kx0, ky1, kz0] * (y - xy - yz + xyz)
    v001 = grid[kx0, ky0, kz1] * (z - xz - yz + xyz)
    v101 = grid[kx1, ky0, kz1] * (xz - xyz)
    v011 = grid[kx0, ky1, kz1] * (yz - xyz)
    v110 = grid[kx1, ky1, kz0] * (xy - xyz)
    v111 = grid[kx1, ky1, kz1] * xyz

    score_v = (v000 + v100 + v010 + v001 + v101 + v011 + v110 + v111) * dens_v
    if class_grid is not None and class_dens is not None and float(class_weight) > 0.0:
        class_grid = np.asarray(class_grid, dtype=np.float32)
        class_dens = np.asarray(class_dens, dtype=np.float32).reshape(-1)
        class_dens_v = class_dens[valid]
        if np.any(class_dens_v != 0.0):
            c000 = class_grid[kx0, ky0, kz0] * (1.0 - x - y - z + xy + yz + xz - xyz)
            c100 = class_grid[kx1, ky0, kz0] * (x - xy - xz + xyz)
            c010 = class_grid[kx0, ky1, kz0] * (y - xy - yz + xyz)
            c001 = class_grid[kx0, ky0, kz1] * (z - xz - yz + xyz)
            c101 = class_grid[kx1, ky0, kz1] * (xz - xyz)
            c011 = class_grid[kx0, ky1, kz1] * (yz - xyz)
            c110 = class_grid[kx1, ky1, kz0] * (xy - xyz)
            c111 = class_grid[kx1, ky1, kz1] * xyz
            class_score_v = (c000 + c100 + c010 + c001 + c101 + c011 + c110 + c111) * class_dens_v
            score_v = score_v + float(class_weight) * class_score_v
    if atom_scores is not None:
        atom_scores[valid] = score_v.astype(np.float32, copy=False)
    return float(np.sum(score_v, dtype=np.float64))
