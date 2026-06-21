import math
from warnings import filterwarnings

import numpy as np
from numba import cuda
from numba.cuda.dispatcher import NumbaPerformanceWarning

filterwarnings("ignore", category=NumbaPerformanceWarning)


@cuda.jit
def mean_shift_cuda_kernel(data, cd, rsigma2, bw2, bw, shift2, dens_out, ncd, max_iter):
    i = cuda.grid(1)
    if i >= ncd:
        return

    nx, ny, nz = data.shape
    start0 = cd[i, 0]
    start1 = cd[i, 1]
    start2 = cd[i, 2]
    before0 = start0
    before1 = start1
    before2 = start2
    nshift = 0

    while nshift < max_iter:
        lo0 = max(int(math.floor(before0 - bw)), 0)
        lo1 = max(int(math.floor(before1 - bw)), 0)
        lo2 = max(int(math.floor(before2 - bw)), 0)
        hi0 = min(int(math.ceil(before0 + bw)), nx - 1)
        hi1 = min(int(math.ceil(before1 + bw)), ny - 1)
        hi2 = min(int(math.ceil(before2 + bw)), nz - 1)

        after0 = 0.0
        after1 = 0.0
        after2 = 0.0
        ptotal = 0.0

        for xp in range(lo0, hi0 + 1):
            dx = before0 - xp
            dx2 = dx * dx
            for yp in range(lo1, hi1 + 1):
                dy = before1 - yp
                dy2 = dy * dy
                for zp in range(lo2, hi2 + 1):
                    dz = before2 - zp
                    dz2 = dz * dz
                    d2 = dx2 + dy2 + dz2
                    if d2 < bw2:
                        val = float(data[xp, yp, zp])
                        if val < 0.0:
                            val = 0.0
                        p = math.exp(-rsigma2 * d2) * val
                        after0 += p * xp
                        after1 += p * yp
                        after2 += p * zp
                        ptotal += p

        after0 /= ptotal
        after1 /= ptotal
        after2 /= ptotal

        v0 = after0 - before0
        v1 = after1 - before1
        v2 = after2 - before2
        if (v0 * v0 + v1 * v1 + v2 * v2) < 1e-3:
            before0, before1, before2 = after0, after1, after2
            break

        s0 = after0 - start0
        s1 = after1 - start1
        s2 = after2 - start2
        if (s0 * s0 + s1 * s1 + s2 * s2) > shift2:
            before0, before1, before2 = after0, after1, after2
            break

        before0, before1, before2 = after0, after1, after2
        nshift += 1

    cd[i, 0], cd[i, 1], cd[i, 2] = before0, before1, before2
    dens_out[i] = np.float32(ptotal)


def mean_shift_numba_cuda(data, cd, vsize, resol, max_shift=10.0, ncd=0, max_iter=10000):
    ncd = int(ncd if int(ncd) > 0 else cd.shape[0])
    if ncd <= 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0,), dtype=np.float64)

    apix = float(vsize[0])
    rsigma2 = (math.pi * apix / (2.4 + 0.8 * float(resol))) ** 2
    bw2 = 6.0 / rsigma2
    bw = math.sqrt(bw2)
    shift2 = (float(max_shift) / apix) ** 2

    d_data = cuda.to_device(np.asarray(data, dtype=np.float32))
    d_cd = cuda.to_device(np.asarray(cd[:ncd], dtype=np.float64))
    d_dens_out = cuda.device_array(ncd, dtype=np.float32)

    threads_per_block = 256
    blocks_per_grid = (ncd + (threads_per_block - 1)) // threads_per_block
    mean_shift_cuda_kernel[blocks_per_grid, threads_per_block](
        d_data,
        d_cd,
        np.float64(rsigma2),
        np.float64(bw2),
        np.float64(bw),
        np.float64(shift2),
        d_dens_out,
        int(ncd),
        int(max(1, int(max_iter))),
    )

    res_cd = d_cd.copy_to_host().astype(np.float64, copy=False)
    res_dens = d_dens_out.copy_to_host().astype(np.float64, copy=False)
    return res_cd, res_dens
