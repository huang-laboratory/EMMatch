import numpy as np

from emalign.tools.meanshift_fortran_parity import (
    apply_origin_to_coords,
    mean_shift_merge_fortran,
    mean_shift_merge_fortran_ckdtree,
)
from emalign.utils.class_utils import MRC, Points


def mean_shift_merge(
    m: MRC,
    p: Points,
    density_cut: float,
    merge_cut: float,
    *,
    merge_backend: str = "ckdtree",
) -> bool:
    if getattr(p, "cd", None) is None or len(p.cd) == 0 or getattr(p, "dens", None) is None or len(p.dens) == 0:
        p.member = np.zeros((0,), dtype=np.int32)
        p.coords = np.zeros((0, 3), dtype=np.float64)
        p.densities = np.zeros((0,), dtype=np.float64)
        p.dmax = 0.0
        p.dmin = 0.0
        return False

    apix = float(m.vsize[0])
    cd_f32 = np.asarray(p.cd, dtype=np.float32)
    grid_pos = np.add(cd_f32, np.float32(1.0))
    grid_prob = np.asarray(p.dens, dtype=np.float32)

    backend = str(merge_backend or "ckdtree").strip().lower()
    if backend in {"ckdtree", "kdtree", "scipy"}:
        merge_fn = mean_shift_merge_fortran_ckdtree
    elif backend in {"fortran", "numba", "loop", "o2"}:
        merge_fn = mean_shift_merge_fortran
    else:
        raise ValueError(f"Unsupported merge_backend={merge_backend!r}; expected ckdtree|fortran")

    member, coords_grid, densities, _n_ldp, dmax, dmin = merge_fn(
        grid_pos=grid_pos,
        grid_prob=grid_prob,
        apix=apix,
        merge_cut=float(merge_cut),
        density_cut=float(density_cut),
    )

    origin = getattr(m, "origin", None)
    if origin is None:
        origin = np.asarray(m.nxyzstart, dtype=np.float64) * np.asarray(m.vsize, dtype=np.float64)
    coords = apply_origin_to_coords(coords_grid, origin)

    p.member = member
    p.coords = coords
    p.densities = densities
    p.dmax = float(dmax)
    p.dmin = float(dmin)
    return False
