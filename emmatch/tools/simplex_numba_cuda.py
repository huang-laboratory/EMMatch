import math
import numpy as np

from numba import cuda, float32, int32

from emmatch.tools.simplex_score_numba_cuda import simplex_score


# constants
ALPHA = float32(1.0)
BETA = float32(0.5)
SCORE_CONVERGE = float32(0.1)
SSIZE = int32(6)  # 6D (3 rot + 3 trans)
ITER_MAX = int32(100)
CYCLE_MAX = int32(3)
STEP = float32(0.05 * math.pi)


@cuda.jit
def _simplex_kernel_batch(
    grid,
    solutions,
    crd,
    dens,
    n_crd,
    slowera,
    sgrid,
    rand_nums,
    best_scores,
    snums,
    sscores,
    class_grid,
    class_dens,
    class_weight,
):
    """
    Run simplex algorithm for a batch of solutions.
    Args:
        grid: np.ndarray; (nx, ny, nz); gird of structure A
        solutions: np.ndarray; (n_solutions, 6); initial solutions
        crd: np.ndarray; (n_coords, 3); coordinates of structure B
        dens: np.ndarray; (n_coords,); densities of structure B
        n_crd: int32; number of coordinates of structure B
        slowera: float32; lower bound of structure A
        sgrid: np.ndarray; (3,); grid size for simplex
        rand_nums: np.ndarray; (CYCLE_MAX, 6, 6); random numbers for each cycle
        best_scores: np.ndarray; (n_solutions,); best scores of each solution
        snums: np.ndarray; (nb,); domain ids for structure B
        sscores: np.ndarray; (n_solutions, ns); simplex scores of each solution calculated by domain
    """
    # each thread process one solution
    idx = cuda.grid(1)  # = threadIdx.x + blockIdx.x * blockDim.x
    if idx >= solutions.shape[0]:
        return
    
    p = cuda.local.array((7, 6), dtype=float32)
    y = cuda.local.array(7, dtype=float32)
    pbar = cuda.local.array(6, dtype=float32)
    pr = cuda.local.array(6, dtype=float32)
    prr = cuda.local.array(6, dtype=float32)
    solution = cuda.local.array(6, dtype=float32)

    # copy initial solution
    for j in range(6):
        solution[j] = solutions[idx, j]

    ilo, ihi, inhi = 0, 0, 0

    # main loop
    for cycle in range(CYCLE_MAX): 
        # init simplex points
        for i in range(7):
            for j in range(6):
                # init first point
                if i == 0:
                    p[i, j] = solution[j]
                # generate 6 random points around initial solution
                else:
                    step = STEP if j < 3 else float32(1.0)
                    p[i, j] = solution[j] + 2.0 * (rand_nums[cycle, i-1, j] - 0.5) * step
            y[i] = simplex_score(
                grid,
                p[i],
                crd,
                dens,
                n_crd,
                slowera,
                sgrid,
                None,
                None,
                class_grid,
                class_dens,
                class_weight,
            )

        # Simplex iteration loop
        for iteration in range(ITER_MAX):
            # init indices
            if y[0] > y[1]:
                ihi, inhi = 0, 1
            else:
                ihi, inhi = 1, 0
            ilo = 0 if y[0] < y[1] else 1
            for i in range(2, 7):
                if y[i] < y[ilo]:
                    ilo = i
                if y[i] > y[ihi]:
                    inhi = ihi
                    ihi = i
                elif y[i] > y[inhi] and i != ihi:
                    inhi = i

            # Check convergence
            if abs(y[ihi] - y[ilo]) <= SCORE_CONVERGE:
                break

            # Calculate centroid (exclude worst point)
            for j in range(6):
                pbar[j] = float32(0.0)
                for i in range(7):
                    if i != ihi:
                        pbar[j] += p[i, j]
                pbar[j] /= float32(SSIZE)  # SSIZE = 6

            # Reflection
            for j in range(6):
                pr[j] = (1.0 + ALPHA) * pbar[j] - ALPHA * p[ihi, j]
            ypr = simplex_score(
                grid,
                pr,
                crd,
                dens,
                n_crd,
                slowera,
                sgrid,
                None,
                None,
                class_grid,
                class_dens,
                class_weight,
            )

            if ypr <= y[ilo]:
                # Expansion
                for j in range(6):
                    prr[j] = (1.0 + ALPHA) * pr[j] - ALPHA * pbar[j]
                yprr = simplex_score(
                    grid,
                    prr,
                    crd,
                    dens,
                    n_crd,
                    slowera,
                    sgrid,
                    None,
                    None,
                    class_grid,
                    class_dens,
                    class_weight,
                )
                
                if yprr < y[ilo]:
                    for j in range(6):
                        p[ihi, j] = prr[j]
                    y[ihi] = yprr
                else:
                    for j in range(6):
                        p[ihi, j] = pr[j]
                    y[ihi] = ypr

            elif ypr >= y[inhi]:
                replace_flag = False
                if ypr < y[ihi]:
                    # Replace worst with reflected point
                    for j in range(6):
                        p[ihi, j] = pr[j]
                    y[ihi] = ypr
                    replace_flag = True
                
                # Contraction
                for j in range(6):
                    prr[j] = BETA * p[ihi, j] + (1.0 - BETA) * pbar[j]
                yprr = simplex_score(
                    grid,
                    prr,
                    crd,
                    dens,
                    n_crd,
                    slowera,
                    sgrid,
                    None,
                    None,
                    class_grid,
                    class_dens,
                    class_weight,
                )
                
                if yprr < y[ihi]:
                    for j in range(6):
                        p[ihi, j] = prr[j]
                    y[ihi] = yprr
                    replace_flag = True
                
                if not replace_flag:
                    # Reduction: move all points toward best point
                    for i in range(7):
                        if i != ilo:
                            for j in range(6):
                                p[i, j] = 0.5 * (p[i, j] + p[ilo, j])
                            y[i] = simplex_score(
                                grid,
                                p[i],
                                crd,
                                dens,
                                n_crd,
                                slowera,
                                sgrid,
                                None,
                                None,
                                class_grid,
                                class_dens,
                                class_weight,
                            )

            else:
                # Replace worst with reflected point
                for j in range(6):
                    p[ihi, j] = pr[j]
                y[ihi] = ypr

        for j in range(6):
            solution[j] = p[ilo, j]
        
    for j in range(6):
        solutions[idx, j] = solution[j]
    best_scores[idx] = simplex_score(
        grid,
        solution,
        crd,
        dens,
        n_crd,
        slowera,
        sgrid,
        snums,
        sscores[idx],
        class_grid,
        class_dens,
        class_weight,
    )


def simplex_numba_cuda(
    grid,
    solutions,
    coords,
    dens,
    slowera,
    sgrid,
    snums,
    num_s,
    random_seed=None,
    rand_table=None,
    class_grid=None,
    class_dens=None,
    class_weight=0.0,
):
    """
    Perform simplex optimization on a grid for multiple solutions.
    Args:
        grid: np.ndarray; (nx, ny, nz); grid(-prob) for structure A
        solutions: np.ndarray; (n_rotations, 7); initial solutions for simplex optimization(after FFT alignment)
        coords: np.ndarray; (3, nb); coordinates for structure B
        dens: np.ndarray; (nb,); densities for structure B
        slowera: np.ndarray; (3,); lower bound of the grid A
        sgrid: float; grid spacing
        snums: np.ndarray; (nb,); domain ids for structure B
        num_s: int; number of domains for structure B
    Return:
        best_solutions: np.ndarray; (n_solutions, 7); best solutions for simplex optimization
        sscores: np.ndarray; (n_solutions, ns); simplex score for current solution calculated by domain
    """
    n_solutions = solutions.shape[0]
    n_coords = coords.shape[1]

    sols = solutions[..., :6]
    scores = solutions[..., 6]

    grid_gpu = cuda.to_device(grid.astype(np.float32))  # (nx, ny, nz)
    coords_gpu = cuda.to_device(coords.astype(np.float32))  # (3, nb)
    dens_gpu = cuda.to_device(dens.astype(np.float32))  # (nb,)
    slowera_gpu = cuda.to_device(np.array(slowera, dtype=np.float32))  # (3)
    class_grid_arr = np.zeros((1, 1, 1), dtype=np.float32)
    class_dens_arr = np.zeros((n_coords,), dtype=np.float32)
    if class_grid is not None and class_dens is not None and float(class_weight) > 0.0:
        class_grid_arr = np.asarray(class_grid, dtype=np.float32)
        class_dens_arr = np.asarray(class_dens, dtype=np.float32).reshape(-1)
        if class_dens_arr.shape[0] != n_coords:
            raise ValueError(f"# [Simplex] class_dens length mismatch: {class_dens_arr.shape[0]} vs {n_coords}")
    else:
        class_weight = 0.0
    class_grid_gpu = cuda.to_device(class_grid_arr)
    class_dens_gpu = cuda.to_device(class_dens_arr)
    snums_arr = snums.astype(np.int32)
    if snums_arr.size > 0 and snums_arr.min() >= 1:
        # if domain ids are 1..ns; device array uses 0..ns-1.
        snums_arr = snums_arr - 1
    if snums_arr.size > 0 and (snums_arr.min() < 0 or snums_arr.max() >= num_s):
        raise ValueError(f"# [Simplex] snums out of range for num_s={num_s}: min={snums_arr.min()}, max={snums_arr.max()}")
    snums_gpu = cuda.to_device(snums_arr)  # (nb,)
    sscores_gpu = cuda.to_device(np.zeros((n_solutions, num_s), dtype=np.float32))  # (n_solutions, ns)
    
    # Keep one perturbation table shared by all solutions.
    if rand_table is not None:
        rand_nums = np.asarray(rand_table, dtype=np.float32)
        if rand_nums.shape != (CYCLE_MAX, SSIZE, 6):
            raise ValueError(f"# [Simplex] rand_table shape mismatch: {rand_nums.shape} vs {(CYCLE_MAX, SSIZE, 6)}")
    else:
        if random_seed is None:
            rand_nums = np.random.random((CYCLE_MAX, SSIZE, 6)).astype(np.float32)
        else:
            rng = np.random.default_rng(int(random_seed))
            rand_nums = rng.random((CYCLE_MAX, SSIZE, 6), dtype=np.float32)
    rand_nums_gpu = cuda.to_device(rand_nums)

    best_sols_gpu = cuda.to_device(sols.astype(np.float32))
    best_scores_gpu = cuda.to_device(scores.astype(np.float32))
 
    num_threads = n_solutions
    threads_per_block = 128
    blocks_per_grid = (num_threads + (threads_per_block - 1)) // threads_per_block

    _simplex_kernel_batch[blocks_per_grid, threads_per_block](
        grid_gpu,
        best_sols_gpu,
        coords_gpu,
        dens_gpu,
        n_coords,
        slowera_gpu,
        sgrid,
        rand_nums_gpu,
        best_scores_gpu,
        snums_gpu,
        sscores_gpu,
        class_grid_gpu,
        class_dens_gpu,
        np.float32(class_weight),
    )

    best_sols = best_sols_gpu.copy_to_host()  # (n_solutions, 6)
    best_scores = best_scores_gpu.copy_to_host()  # (n_solutions,)
    sscores = sscores_gpu.copy_to_host()  # (n_solutions, ns)

    best_solutions = np.zeros_like(solutions)
    best_solutions[..., :6] = best_sols
    best_solutions[..., 6] = best_scores
    
    return best_solutions, sscores


if __name__ == "__main__":
    from time import time
    time0 = time()

    n_rot = 25600
    grid = np.ones((192, 159, 109)).astype(np.float32) * -0.1
    solutions = np.random.random((n_rot, 8)).astype(np.float32)

    n_crd = 1000
    crd = np.random.random((3, n_crd)).astype(np.float32) * 50.0 + 50.0
    dens = np.ones(n_crd).astype(np.float32)
    slowera = np.zeros(3, dtype=np.float32)
    sgrid = 0.5
    num_s = 10
    snums = np.random.randint(0, num_s, size=(n_crd,)).astype(np.int32)

    new_solutions, sscores = simplex_numba_cuda(grid, solutions, crd, dens, slowera, sgrid, snums, num_s)
    print(f"new_solutions shape: {new_solutions.shape}")
    print(f"sscores shape: {sscores.shape}")

    time1 = time()
    print(f"Time cost: {time1 - time0:.6f} s")
    print(f"new_solutions - solutions:\n{new_solutions - solutions}")
