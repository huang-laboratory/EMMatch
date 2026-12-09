import math

from numba import cuda
from numba.cuda.dispatcher import NumbaPerformanceWarning
from warnings import filterwarnings

filterwarnings("ignore", category=NumbaPerformanceWarning)


@cuda.jit(device=True)
def simplex_score(
    grid,
    solution,
    crd,
    dens,
    n_crd,
    slowera,
    sgrid,
    snums,
    sscores=None,
    class_grid=None,
    class_dens=None,
    class_weight=0.0,
):
    """
    Calculate the score of a simplex solution.
    Args:
        grid: np.ndarray; (nx, ny, nz); 3D grid array
        solution: np.ndarray; (6,); Solution vector with 6 elements (phi, the, psi, x, y, z)
        crd: np.ndarray; (3, nb); Coordinates of structure B
        dens: np.ndarray; (nb,); Density of structure B
        n_crd: int32; Number of coordinates for structure B; n_crd = nb
        slowera: np.ndarray; (3,); Lower bound of the grid A
        sgrid: float32; Grid spacing of simplex
        snums: np.ndarray; (nb,); domain ids for structure B
        sscores: np.ndarray; (ns); simplex score for current solution calculated by domain
    Returns:
        total_score: float; The score of the simplex solution.
    """
    # calculate rotation matrix components
    phi, the, psi = solution[0], solution[1], solution[2]
    cphi, sphi = math.cos(phi), math.sin(phi)
    cthe, sthe = math.cos(the), math.sin(the)
    cpsi, spsi = math.cos(psi), math.sin(psi)

    # rotation matrix components
    r11 =  cpsi * cphi - cthe * sphi * spsi
    r12 =  cpsi * sphi + cthe * cphi * spsi
    r13 =  spsi * sthe
    r21 = -spsi * cphi - cthe * sphi * cpsi
    r22 = -spsi * sphi + cthe * cphi * cpsi
    r23 =  cpsi * sthe
    r31 =  sthe * sphi
    r32 = -sthe * cphi
    r33 =  cthe

    nx, ny, nz = grid.shape
    total_score = 0.0

    for i in range(n_crd):
        # get original coordinates
        cx_i = crd[0, i]
        cy_i = crd[1, i]
        cz_i = crd[2, i]

        # transform coordinates (solution[3:6])
        tx = r11*cx_i + r12*cy_i + r13*cz_i + solution[3]
        ty = r21*cx_i + r22*cy_i + r23*cz_i + solution[4]
        tz = r31*cx_i + r32*cy_i + r33*cz_i + solution[5]

        # Python uses 0-based indexing; this maps Fortran's ((x-slowera)/sgrid + 1)
        # to 0-based grid coordinates.
        fx = (tx - slowera[0]) / sgrid
        fy = (ty - slowera[1]) / sgrid
        fz = (tz - slowera[2]) / sgrid

        # Equivalent to Fortran: minval(ftmp) <= 1 or maxval(ftmp-nxyz0) >= 0
        # after 1-based -> 0-based conversion.
        if fx <= 0.0 or fx >= nx - 1 or fy <= 0.0 or fy >= ny - 1 or fz <= 0.0 or fz >= nz - 1:
            continue

        # trilinear interpolation
        kx0, ky0, kz0 = int(fx), int(fy), int(fz)
        kx1, ky1, kz1 = kx0 + 1, ky0 + 1, kz0 + 1
        x, y, z = fx - kx0, fy - ky0, fz - kz0

        # calculate interpolation weights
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

        score_atom = (v000+v100+v010+v001+v110+v101+v011+v111) * dens[i]
        if class_weight > 0.0:
            c000 = class_grid[kx0, ky0, kz0] * (1.0 - x - y - z + xy + yz + xz - xyz)
            c100 = class_grid[kx1, ky0, kz0] * (x - xy - xz + xyz)
            c010 = class_grid[kx0, ky1, kz0] * (y - xy - yz + xyz)
            c001 = class_grid[kx0, ky0, kz1] * (z - xz - yz + xyz)
            c101 = class_grid[kx1, ky0, kz1] * (xz - xyz)
            c011 = class_grid[kx0, ky1, kz1] * (yz - xyz)
            c110 = class_grid[kx1, ky1, kz0] * (xy - xyz)
            c111 = class_grid[kx1, ky1, kz1] * xyz
            score_atom += (
                (c000 + c100 + c010 + c001 + c110 + c101 + c011 + c111)
                * class_dens[i]
                * class_weight
            )
        total_score += score_atom

        if sscores is not None:
            s_id = snums[i]  # domain id for current atom
            cuda.atomic.add(sscores, s_id, score_atom)

    return total_score


if __name__ == "__main__":
    import numpy as np

    grid = np.ones((5, 5, 5), dtype=np.float32)
    solution = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    crd = np.array([[1.0], [1.0], [1.0]], dtype=np.float32)
    dens = np.array([1.0], dtype=np.float32)
    slowera = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    sgrid = 1.0
    n_crd = 1

    print(f"grid.shape: {grid.shape}")
    print(f"solution.shape: {solution.shape}")
    print(f"crd.shape: {crd.shape}")
    print(f"dens.shape: {dens.shape}")
    print(f"slowera.shape: {slowera.shape}")
    print(f"sgrid: {sgrid}")
    
    @cuda.jit
    def test_kernel(grid, solution, crd, dens, n_crd, slowera, sgrid, result):
        if cuda.grid(1) == 0:
            result[0] = simplex_score(grid, solution, crd, dens, n_crd, slowera, sgrid)
    
    thread_per_block = 1
    block_per_grid = 1
    result = np.zeros(1, dtype=np.float32)
    test_kernel[block_per_grid, thread_per_block](grid, solution, crd, dens, 1, slowera, sgrid, result)
    cuda.synchronize()
    
    print(f"test simplex_score_numba_cuda: {result[0]}")
