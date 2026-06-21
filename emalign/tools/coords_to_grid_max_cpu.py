import math

import numpy as np
from numba import njit


@njit(fastmath=True)
def _coords_to_grid_max_cpu_impl(coords, densities, grid, flowera, grid_size, k, C, bw):
    for atom_idx in range(coords.shape[1]):
        dens = densities[atom_idx]
        cx = (coords[0, atom_idx] - flowera[0]) / grid_size
        cy = (coords[1, atom_idx] - flowera[1]) / grid_size
        cz = (coords[2, atom_idx] - flowera[2]) / grid_size

        x_start = max(int(math.floor(cx - bw)), 0)
        x_end = min(int(math.ceil(cx + bw)), grid.shape[0] - 1)
        y_start = max(int(math.floor(cy - bw)), 0)
        y_end = min(int(math.ceil(cy + bw)), grid.shape[1] - 1)
        z_start = max(int(math.floor(cz - bw)), 0)
        z_end = min(int(math.ceil(cz + bw)), grid.shape[2] - 1)

        for x in range(x_start, x_end + 1):
            dx = x - cx
            for y in range(y_start, y_end + 1):
                dy = y - cy
                for z in range(z_start, z_end + 1):
                    dz = z - cz
                    distance2 = dx * dx + dy * dy + dz * dz
                    prob = C * dens * math.exp(-k * distance2)
                    if prob > grid[x, y, z]:
                        grid[x, y, z] = np.float32(prob)


def coords_to_grid_max_cpu(coords, densities, grid_shape, flowera, grid_size, resolution, resolution_sigma_scale=1.5):
    """
    CPU counterpart of coords_to_grid_max_numba_cuda.
    """
    effective_resolution = float(resolution) * float(resolution_sigma_scale)
    k = (np.pi * grid_size / (2.4 + 0.8 * effective_resolution)) ** 2
    C = 10.0 * (k / np.pi) ** 1.5
    bw = math.sqrt(6.0 / k)
    grid = np.zeros(grid_shape, dtype=np.float32)
    _coords_to_grid_max_cpu_impl(
        np.asarray(coords, dtype=np.float32),
        np.asarray(densities, dtype=np.float32),
        grid,
        np.asarray(flowera, dtype=np.float32),
        float(grid_size),
        float(k),
        float(C),
        float(bw),
    )
    return grid
