import numpy as np


def cal_rot_mat_zyx(angle: np.ndarray) -> np.ndarray:
    """
    Fortran mapping:
    - cal_rot_mat(angle, rot_mat) in transf.f90
    Args:
        angle: (3,) = [phi, the, psi]
    Returns:
        rot_mat: (3, 3), float32
    """
    angle = np.asarray(angle, dtype=np.float32).reshape(3)
    phi, the, psi = float(angle[0]), float(angle[1]), float(angle[2])

    cpsi, spsi = np.cos(psi), np.sin(psi)
    cthe, sthe = np.cos(the), np.sin(the)
    cphi, sphi = np.cos(phi), np.sin(phi)

    rot_mat = np.empty((3, 3), dtype=np.float32)
    rot_mat[0, 0] = cpsi * cphi - cthe * sphi * spsi
    rot_mat[0, 1] = cpsi * sphi + cthe * cphi * spsi
    rot_mat[0, 2] = spsi * sthe

    rot_mat[1, 0] = -spsi * cphi - cthe * sphi * cpsi
    rot_mat[1, 1] = -spsi * sphi + cthe * cphi * cpsi
    rot_mat[1, 2] = cpsi * sthe

    rot_mat[2, 0] = sthe * sphi
    rot_mat[2, 1] = -sthe * cphi
    rot_mat[2, 2] = cthe
    return rot_mat


def rotate_coords_by_solution(
    coords_centered: np.ndarray,
    solution6: np.ndarray,
) -> np.ndarray:
    """
    Rotate/translate centered coordinates by one rigid solution.
    Args:
        coords_centered: (3, n)
        solution6: (6,), [rot(3), trans(3)]
    Returns:
        coords_out: (3, n), still in centered frame
    """
    coords_centered = np.asarray(coords_centered, dtype=np.float32)
    solution6 = np.asarray(solution6, dtype=np.float32).reshape(6)
    rot = cal_rot_mat_zyx(solution6[:3])
    return (rot @ coords_centered + solution6[3:6, None]).astype(np.float32, copy=False)


def rotate_chain_segmentwise(
    coords: np.ndarray,
    segment_numbers: np.ndarray,
    solution: np.ndarray,
    centroid: np.ndarray,
) -> np.ndarray:
    """
    Fortran mapping:
    - rotateb(crdb, subsegment_numbers, nb, solution, n_subsegments, crdbx)
    Args:
        coords: (3, n_atoms), original frame
        segment_numbers: (n_atoms,), 1-based segment ids
        solution: (8, n_segments) or (6, n_segments), per-segment poses
        centroid: (3,), chain centroid
    Returns:
        coords_out: (3, n_atoms), transformed in original frame
    """
    coords = np.asarray(coords, dtype=np.float32)
    segment_numbers = np.asarray(segment_numbers, dtype=np.int32).reshape(-1)
    centroid = np.asarray(centroid, dtype=np.float32).reshape(3)
    sol = np.asarray(solution, dtype=np.float32)
    if sol.ndim != 2:
        raise ValueError(f"# [Transforms] solution must be 2D, got {sol.shape}")
    if sol.shape[0] >= 6:
        sol6 = sol[:6]
    elif sol.shape[1] >= 6:
        sol6 = sol[:, :6].T
    else:
        raise ValueError(f"# [Transforms] unsupported solution shape: {sol.shape}")

    n_segments = sol6.shape[1]
    coords_c = coords - centroid[:, None]
    coords_out = np.zeros_like(coords, dtype=np.float32)
    for k in range(n_segments):
        sid = k + 1
        idx = np.where(segment_numbers == sid)[0]
        if idx.size == 0:
            continue
        rot = cal_rot_mat_zyx(sol6[:3, k])
        coords_out[:, idx] = rot @ coords_c[:, idx] + sol6[3:6, k:k + 1] + centroid[:, None]
    return coords_out


def rotate_chain_segmentwise_sym(
    coords: np.ndarray,
    segment_numbers: np.ndarray,
    solution: np.ndarray,
    centroid: np.ndarray,
    sym_mats: np.ndarray,
    n_syms: int,
    origin: np.ndarray,
) -> np.ndarray:
    """
    Fortran mapping:
    - rotateb_sym(...)
    Args:
        sym_mats: (4, 3, n_syms)
    Returns:
        coords_out: (3, n_atoms * n_syms)
    """
    coords0 = rotate_chain_segmentwise(coords, segment_numbers, solution, centroid)
    mats = np.asarray(sym_mats, dtype=np.float32)
    if mats.shape[0] != 4 or mats.shape[1] != 3 or mats.shape[2] != int(n_syms):
        raise ValueError(f"# [Transforms] sym_mats shape must be (4,3,{n_syms}), got {mats.shape}")
    origin = np.asarray(origin, dtype=np.float32).reshape(3)
    n_atoms = coords0.shape[1]
    out = np.zeros((3, n_atoms * int(n_syms)), dtype=np.float32)
    for k in range(int(n_syms)):
        rot = mats[0:3, :, k]
        trans = mats[3, :, k]
        out[:, k * n_atoms:(k + 1) * n_atoms] = rot @ (coords0 - origin[:, None]) + trans[:, None] + origin[:, None]
    return out
