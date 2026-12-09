import math

import numpy as np
from numba import njit, prange

from emmatch.tools.meanshift_fortran_parity import map2gp_fortran_order
from emmatch.utils.class_utils import MRC, Points


@njit(parallel=True, fastmath=False)
def mean_shift_numba(data, cd, vsize, resol, max_shift=10.0, ncd=0, max_iter=10000):
    dens = np.empty(ncd, dtype=np.float64)
    gstep = float(vsize[0])

    rsigma2 = (math.pi * gstep / (2.4 + 0.8 * float(resol))) ** 2
    bw2 = 6.0 / rsigma2
    bw = math.sqrt(bw2)
    shift2 = (float(max_shift) / gstep) ** 2

    data_shape = data.shape

    for i in prange(ncd):
        start0 = cd[i, 0]
        start1 = cd[i, 1]
        start2 = cd[i, 2]
        before0 = start0
        before1 = start1
        before2 = start2
        nshift = 0

        while nshift < max_iter:
            lo0 = int(math.floor(before0 - bw))
            lo1 = int(math.floor(before1 - bw))
            lo2 = int(math.floor(before2 - bw))
            hi0 = int(math.ceil(before0 + bw))
            hi1 = int(math.ceil(before1 + bw))
            hi2 = int(math.ceil(before2 + bw))

            if lo0 < 0:
                lo0 = 0
            if lo1 < 0:
                lo1 = 0
            if lo2 < 0:
                lo2 = 0
            if hi0 >= data_shape[0]:
                hi0 = data_shape[0] - 1
            if hi1 >= data_shape[1]:
                hi1 = data_shape[1] - 1
            if hi2 >= data_shape[2]:
                hi2 = data_shape[2] - 1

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
        dens[i] = np.float32(ptotal)

    return cd, dens


def mean_shift(
    m: MRC,
    p: Points,
    ncd: int,
    resol: float,
    max_shift: float,
    *,
    threshold: float | None = None,
    use_gpu: bool = False,
    max_iter: int = 10000,
    ms_mode: str = "numba_cuda",
    gp: np.ndarray | None = None,
    origrid: np.ndarray | None = None,
) -> bool:
    if gp is None or origrid is None:
        thr = float(threshold) if threshold is not None else 0.0
        gp, origrid, ncd = map2gp_fortran_order(np.asarray(m.data, dtype=np.float32), thr)
    else:
        ncd = int(ncd if int(ncd) > 0 else len(gp))
    if int(ncd) <= 0:
        p.cd = np.zeros((0, 3), dtype=np.float64)
        p.origrid = np.zeros((0, 3), dtype=np.int32)
        p.dens = np.zeros((0,), dtype=np.float64)
        p.backend = "empty"
        return False

    cd = np.subtract(gp, 1.0, dtype=np.float64)

    mode = "numba_cuda" if ms_mode is None else str(ms_mode).strip().lower()
    if mode in {"", "none"}:
        mode = "numba_cuda"
    valid_modes = {"numba", "numba_cuda"}
    if mode not in valid_modes:
        raise ValueError(f"Unsupported ms_mode={ms_mode!r}; expected one of numba|numba_cuda")

    def _run_numba_cpu():
        return mean_shift_numba(
            data=np.asarray(m.data, dtype=np.float32),
            cd=cd.copy(),
            vsize=np.asarray(m.vsize, dtype=np.float64),
            resol=float(resol),
            max_shift=float(max_shift),
            ncd=ncd,
            max_iter=int(max_iter),
        )

    if mode == "numba":
        cd, dens = _run_numba_cpu()
        backend = "cpu_numba"
    else:
        if bool(use_gpu):
            try:
                from emmatch.tools.mean_shift_numba_cuda import mean_shift_numba_cuda

                cd, dens = mean_shift_numba_cuda(
                    data=np.asarray(m.data, dtype=np.float32),
                    cd=cd.astype(np.float64),
                    vsize=np.asarray(m.vsize, dtype=np.float64),
                    resol=float(resol),
                    max_shift=float(max_shift),
                    ncd=ncd,
                    max_iter=int(max_iter),
                )
                backend = "numba_cuda"
            except Exception as exc:
                print(f"# [MeanShift] numba_cuda path failed, fallback to CPU numba: {exc}")
                cd, dens = _run_numba_cpu()
                backend = "cpu_numba_fallback"
        else:
            cd, dens = _run_numba_cpu()
            backend = "cpu_numba"

    p.cd = np.asarray(cd, dtype=np.float32).astype(np.float64)
    p.origrid = origrid
    p.dens = dens
    p.backend = backend
    return False
