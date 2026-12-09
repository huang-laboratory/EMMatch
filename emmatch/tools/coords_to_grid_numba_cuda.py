import math
import numpy as np

from warnings import filterwarnings
from numba import cuda, float32, NumbaPerformanceWarning

filterwarnings("ignore", category=NumbaPerformanceWarning)

PI = math.pi


@cuda.jit
def _coords_to_grid_max_kernel(coords, densities, grid, flowera, grid_size, k, C, bw):
    # cuda.grid(1) = blockIdx.x * blockDim.x + threadIdx.x
    atom_idx = cuda.grid(1)  # get the index of the current thread
    if atom_idx >= coords.shape[1]:
        return

    dens = densities[atom_idx]
    coord_x = (coords[0, atom_idx] - flowera[0]) / grid_size
    coord_y = (coords[1, atom_idx] - flowera[1]) / grid_size
    coord_z = (coords[2, atom_idx] - flowera[2]) / grid_size

    x_start = max(int(math.floor(coord_x - bw)), 0)
    x_end = min(int(math.ceil(coord_x + bw)), grid.shape[0] - 1)
    y_start = max(int(math.floor(coord_y - bw)), 0)
    y_end = min(int(math.ceil(coord_y + bw)), grid.shape[1] - 1)
    z_start = max(int(math.floor(coord_z - bw)), 0)
    z_end = min(int(math.ceil(coord_z + bw)), grid.shape[2] - 1)

    for x in range(x_start, x_end + 1):
        dx = x - coord_x
        for y in range(y_start, y_end + 1):
            dy = y - coord_y
            for z in range(z_start, z_end + 1):
                dz = z - coord_z
                distance2 = dx*dx + dy*dy + dz*dz
                prob = C * dens * math.exp(-k * distance2)
                cuda.atomic.max(grid, (x, y, z), float32(prob))


def coords_to_grid_max_numba_cuda(coords, densities, grid_shape, flowera, grid_size, resolution, resolution_sigma_scale=1.5):
    """
    Calculate the grid for coords input using max deposition.
    Args:
        coords: np.ndarray; (3, n_atoms); atomic coordinates of structure A
        densities: np.ndarray; (n_atoms,); atomic densities of structure A
        grid_shape: np.ndarray; (nx, ny, nz); grid shape
        flowera: np.ndarray; (3,); lower bound of the coordinates of structure A
        grid_size: float; grid size
        resolution: float; resolution
    Return:
        grid_gpu: np.ndarray; (nx, ny, nz); grid for coords input
    """
    effective_resolution = float(resolution) * float(resolution_sigma_scale)
    k = (PI * grid_size / (2.4 + 0.8 * effective_resolution)) ** 2
    C = 10.0 * (k / PI) ** 1.5
    bw = math.sqrt(6.0 / k)

    grid = np.zeros(grid_shape, dtype=np.float32)

    coords_gpu = cuda.to_device(coords.astype(np.float32))
    densities_gpu = cuda.to_device(densities.astype(np.float32))
    grid_gpu = cuda.to_device(grid)
    flowera_gpu = cuda.to_device(flowera.astype(np.float32))

    # gpu memory allocation: grid -> block -> thread
    num_threads = coords.shape[1]  # total number of threads
    threads_per_block = 128  # number of threads per block
    blocks_per_grid = (num_threads + threads_per_block - 1) // threads_per_block  # number of blocks per grid

    _coords_to_grid_max_kernel[blocks_per_grid, threads_per_block](
        coords_gpu, densities_gpu, grid_gpu, flowera_gpu, grid_size, k, C, bw
    )

    return grid_gpu.copy_to_host()


@cuda.jit
def _coords_to_grid_rotated_max_kernel_batch(coords, densities, grid_batch, flowera, grid_spacing, k, C, bw, rot_mats):
    """
    Calculate the grid for coords input with rotation matrices using max deposition.
    Args:
        coords: np.ndarray; (3, n_atoms); atomic coordinates of structure A
        densities: np.ndarray; (n_atoms,); atomic densities of structure A
        grid_batch: np.ndarray; (n_batch, nx, ny, nz); grid batch for coords input
        flowera: np.ndarray; (3,); lower bound of the coordinates of structure A
        grid_spacing: float; grid spacing
        k: float; k for exponential function
        C: float; C for exponential function
        bw: float; bandwidth for Gaussian function
        rot_mats: np.ndarray; (n_batch, 3, 3); rotation matrices
    """
    atom_idx = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    batch_idx = cuda.blockIdx.y
    
    if atom_idx >= coords.shape[1] or batch_idx >= rot_mats.shape[0]:
        return
    
    r00 = rot_mats[batch_idx, 0, 0]
    r01 = rot_mats[batch_idx, 0, 1]
    r02 = rot_mats[batch_idx, 0, 2]
    r10 = rot_mats[batch_idx, 1, 0]
    r11 = rot_mats[batch_idx, 1, 1]
    r12 = rot_mats[batch_idx, 1, 2]
    r20 = rot_mats[batch_idx, 2, 0]
    r21 = rot_mats[batch_idx, 2, 1]
    r22 = rot_mats[batch_idx, 2, 2]

    ox, oy, oz = coords[0, atom_idx], coords[1, atom_idx], coords[2, atom_idx]
    
    coord_x = (r00*ox + r01*oy + r02*oz - flowera[0]) / grid_spacing
    coord_y = (r10*ox + r11*oy + r12*oz - flowera[1]) / grid_spacing
    coord_z = (r20*ox + r21*oy + r22*oz - flowera[2]) / grid_spacing
    
    nx, ny, nz = grid_batch.shape[1], grid_batch.shape[2], grid_batch.shape[3]
    
    x_start = max(int(math.floor(coord_x - bw)), 0)
    x_end = min(int(math.ceil(coord_x + bw)), nx - 1)
    y_start = max(int(math.floor(coord_y - bw)), 0)
    y_end = min(int(math.ceil(coord_y + bw)), ny - 1)
    z_start = max(int(math.floor(coord_z - bw)), 0)
    z_end = min(int(math.ceil(coord_z + bw)), nz - 1)
    
    density = densities[atom_idx]
    
    for x in range(x_start, x_end + 1):
        dx = x - coord_x
        for y in range(y_start, y_end + 1):
            dy = y - coord_y
            for z in range(z_start, z_end + 1):
                dz = z - coord_z
                dist2 = dx*dx + dy*dy + dz*dz
                prob = C * density * math.exp(-k * dist2)
                cuda.atomic.max(grid_batch, (batch_idx, x, y, z), float32(prob))


if __name__ == "__main__":
    from time import time
    time0 = time()

    #from numba import set_num_threads
    #set_num_threads(4)

    coords = np.random.rand(3, 1000) * 100.0
    densities = np.random.rand(1000)
    grid_shape = (100, 100, 100)
    flowera = np.array([0.0, 0.0, 0.0])
    grid_size = 1.0
    resolution = 0.5

    grid = coords_to_grid_max_numba_cuda(coords, densities, grid_shape, flowera, grid_size, resolution)

    print(f"Time cost: {time() - time0:.6f} s")
