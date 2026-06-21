from typing import Optional

import numpy as np

from emalign.utils.misc_utils import get_timestamp
from emalign.utils.class_utils import Params
from emalign.tools.calculate_angle_set import calculate_angle_set
from emalign.tools.coords_to_grid_max_cpu import coords_to_grid_max_cpu
from emalign.tools.fft_alignment import _cupy_fft_available, _numba_cuda_available, fft_alignment
from emalign.tools.simplex_cpu import simplex_cpu
from emalign.tools.simplex_score_cpu import simplex_score_cpu
from emalign.tools.rmsd_cluster import rmsd_cluster


def _normalize_coords(coords: np.ndarray, name: str) -> np.ndarray:
    """
    Normalize coordinates to (3, N) format.
    """
    if coords.ndim != 2:
        raise ValueError(f"# [FTMatch] {name} must be 2D, got shape={coords.shape}")
    if coords.shape[0] == 3:
        return coords.astype(np.float32, copy=False)
    if coords.shape[1] == 3:
        return coords.T.astype(np.float32, copy=False)
    raise ValueError(f"# [FTMatch] {name} must be (3, N) or (N, 3), got shape={coords.shape}")


def _next_factor_2357(n: int) -> int:
    n = max(1, int(n))
    best = None
    for a in range(0, 16):
        v2 = 2**a
        if best is not None and v2 > best:
            break
        for b in range(0, 12):
            v23 = v2 * (3**b)
            if best is not None and v23 > best:
                break
            for c in range(0, 10):
                v235 = v23 * (5**c)
                if best is not None and v235 > best:
                    break
                for d in range(0, 8):
                    value = v235 * (7**d)
                    if value >= n:
                        if best is None or value < best:
                            best = value
                        break
    if best is None:
        return int(n)
    return int(best)


def _resolve_resolutions(params: Params) -> tuple[float, float, float]:
    res = float(getattr(params, "resolution", 5.0))
    res1 = float(getattr(params, "resolution1", res))
    res2 = float(getattr(params, "resolution2", res1))
    sigma_scale = float(getattr(params, "resolution_sigma_scale", 1.5))
    return res1, res2, sigma_scale


def _load_numba_ftmatch_ops():
    try:
        from emalign.tools.coords_to_grid_numba_cuda import coords_to_grid_max_numba_cuda
        from emalign.tools.simplex_numba_cuda import simplex_numba_cuda
    except Exception:
        return None, None
    return coords_to_grid_max_numba_cuda, simplex_numba_cuda


def _select_diverse_simplex_seeds(
    solutions_sorted: np.ndarray,
    coords_bc: np.ndarray,
    *,
    n_simplex: int,
    simplex_seed_pool_factor: float,
    simplex_seed_pool_cap: int,
    rmsd_cut: float,
) -> tuple[np.ndarray, dict[str, object]]:
    n_simplex = max(1, int(n_simplex))
    simplex_seed_pool_factor = max(1.0, float(simplex_seed_pool_factor))
    if solutions_sorted.shape[0] <= n_simplex or simplex_seed_pool_factor <= 1.0:
        return solutions_sorted[:n_simplex].astype(np.float32, copy=True), {
            "used": False,
            "seed_pool": int(min(solutions_sorted.shape[0], n_simplex)),
            "selected": int(min(solutions_sorted.shape[0], n_simplex)),
            "selection_mode": "score_only",
        }

    seed_pool = min(int(solutions_sorted.shape[0]), max(n_simplex, int(round(n_simplex * simplex_seed_pool_factor))))
    if int(simplex_seed_pool_cap) > 0:
        seed_pool = min(seed_pool, int(simplex_seed_pool_cap))
    picked, meta = rmsd_cluster(
        solutions_sorted=solutions_sorted[:seed_pool],
        coords_bc=coords_bc,
        rmsd_cut=float(rmsd_cut),
        n_top=int(n_simplex),
        n_least=max(1, min(int(n_simplex), int(round(n_simplex * 0.25)))),
        diversity_fraction=0.35,
        diversity_pool_factor=min(4.0, float(simplex_seed_pool_factor)),
        max_input_solutions=int(seed_pool),
        return_metadata=True,
    )
    return picked.astype(np.float32, copy=True), {
        "used": True,
        "seed_pool": int(seed_pool),
        "selected": int(picked.shape[0]),
        "selection_mode": str(meta.get("selection_mode", "unknown")),
        "cluster_total": int(meta.get("n_clusters_total", picked.shape[0])),
    }


def _build_signed_grid_cpu(
    coords: np.ndarray,
    signed_dens: np.ndarray,
    grid_shape: tuple[int, int, int],
    flowera: np.ndarray,
    grid_size: float,
    resolution: float,
    *,
    resolution_sigma_scale: float,
) -> np.ndarray:
    signed_dens = np.asarray(signed_dens, dtype=np.float32).reshape(-1)
    if signed_dens.shape[0] != coords.shape[1]:
        raise ValueError(f"# [FTMatch] signed density length mismatch: {signed_dens.shape[0]} vs {coords.shape[1]}")

    pos_mask = signed_dens > 0.0
    neg_mask = signed_dens < 0.0
    grid = np.zeros(grid_shape, dtype=np.float32)
    if np.any(pos_mask):
        grid += coords_to_grid_max_cpu(
            coords[:, pos_mask],
            signed_dens[pos_mask],
            grid_shape,
            flowera,
            grid_size,
            resolution,
            resolution_sigma_scale=resolution_sigma_scale,
        )
    if np.any(neg_mask):
        grid -= coords_to_grid_max_cpu(
            coords[:, neg_mask],
            -signed_dens[neg_mask],
            grid_shape,
            flowera,
            grid_size,
            resolution,
            resolution_sigma_scale=resolution_sigma_scale,
        )
    return grid


def _run_simplex_cpu_batch(
    grid_simplex: np.ndarray,
    top_solution0: np.ndarray,
    coords_bc: np.ndarray,
    dens_b: np.ndarray,
    slowera: np.ndarray,
    sgrid: float,
    snums: np.ndarray,
    num_s: int,
    random_seed: int,
    class_grid_simplex: np.ndarray | None = None,
    class_dens_b: np.ndarray | None = None,
    class_guidance_weight: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    snums0 = snums.astype(np.int32, copy=True)
    if snums0.size > 0 and snums0.min() >= 1:
        snums0 -= 1

    sscores = np.zeros((top_solution0.shape[0], int(num_s)), dtype=np.float32)
    solutions1 = top_solution0.copy()
    rng = np.random.default_rng(int(random_seed))
    atom_scores = np.zeros((coords_bc.shape[1],), dtype=np.float32)

    for i in range(top_solution0.shape[0]):
        best_sol, best_score = simplex_cpu(
            grid=grid_simplex,
            init_solution=top_solution0[i, :6],
            crd=coords_bc,
            dens=dens_b,
            slowera=slowera,
            sgrid=float(sgrid),
            class_grid=class_grid_simplex,
            class_dens=class_dens_b,
            class_weight=float(class_guidance_weight),
            random_state=rng,
        )
        solutions1[i, :6] = best_sol
        solutions1[i, 6] = np.float32(best_score)

        simplex_score_cpu(
            grid=grid_simplex,
            solution=best_sol,
            crd=coords_bc,
            dens=dens_b,
            slowera=slowera,
            sgrid=float(sgrid),
            class_grid=class_grid_simplex,
            class_dens=class_dens_b,
            class_weight=float(class_guidance_weight),
            atom_scores=atom_scores,
        )
        valid = (snums0 >= 0) & (snums0 < int(num_s))
        if np.any(valid):
            sscores[i, :] = np.bincount(
                snums0[valid],
                weights=atom_scores[valid],
                minlength=int(num_s),
            )[: int(num_s)].astype(np.float32, copy=False)

    return solutions1, sscores


def ftmatch(
    coords_a: np.ndarray,
    dens_a: np.ndarray,
    coords_b: np.ndarray,
    dens_b: np.ndarray,
    class_dens_a: np.ndarray | None,
    class_dens_b: np.ndarray | None,
    snums: np.ndarray,
    num_s: int,
    params: Params,
    cutoff_score: float,
    class_guidance_weight: float = 0.0,
    use_gpu: Optional[bool] = None,
    verbose: bool = False,
):
    """
    FFT alignment + simplex refinement.

    Returns:
        clusters_output (n_clusters, 8), mean_score, std_score
    """
    if use_gpu is None:
        use_gpu = bool(getattr(params, "use_gpu", True))
    deterministic = bool(getattr(params, "deterministic", False))
    random_seed = int(getattr(params, "random_seed", 1024))
    simplex_seed_pool_factor = float(getattr(params, "simplex_seed_pool_factor", 1.0))
    simplex_seed_pool_cap = int(getattr(params, "simplex_seed_pool_cap", 768))
    cluster_diversity_fraction = float(getattr(params, "cluster_diversity_fraction", 1.0))
    cluster_diversity_pool_factor = float(getattr(params, "cluster_diversity_pool_factor", 1.0))
    cluster_input_cap = int(getattr(params, "cluster_input_cap", 600))

    # Resolve kernel set once at function start: numba_cuda -> numba(cpu)
    use_numba_cuda = bool(use_gpu) and _numba_cuda_available()
    coords_to_grid_numba_cuda = None
    simplex_numba_cuda = None
    if use_numba_cuda:
        coords_to_grid_numba_cuda, simplex_numba_cuda = _load_numba_ftmatch_ops()
        if coords_to_grid_numba_cuda is None or simplex_numba_cuda is None:
            use_numba_cuda = False

    if use_numba_cuda:
        fft_backend = "numba_cuda+cupy_fft" if _cupy_fft_available() else "numba_cuda+numpy_fft_cpu"
    else:
        fft_backend = "numba_cpu"
    grid_backend = "numba_cuda" if use_numba_cuda else "numba_cpu"
    simplex_backend = "numba_cuda" if use_numba_cuda else "numba_cpu"

    coords_a = _normalize_coords(coords_a, "coords_a")
    coords_b = _normalize_coords(coords_b, "coords_b")
    dens_a = np.asarray(dens_a, dtype=np.float32).reshape(-1)
    dens_b = np.asarray(dens_b, dtype=np.float32).reshape(-1)
    snums = np.asarray(snums, dtype=np.int32).reshape(-1)
    if class_dens_a is not None:
        class_dens_a = np.asarray(class_dens_a, dtype=np.float32).reshape(-1)
    if class_dens_b is not None:
        class_dens_b = np.asarray(class_dens_b, dtype=np.float32).reshape(-1)

    if coords_a.shape[1] != dens_a.shape[0]:
        raise ValueError(f"# [FTMatch] coords_a/dens_a mismatch: {coords_a.shape} vs {dens_a.shape}")
    if coords_b.shape[1] != dens_b.shape[0]:
        raise ValueError(f"# [FTMatch] coords_b/dens_b mismatch: {coords_b.shape} vs {dens_b.shape}")
    if coords_b.shape[1] != snums.shape[0]:
        raise ValueError(f"# [FTMatch] coords_b/snums mismatch: {coords_b.shape} vs {snums.shape}")
    if num_s <= 0:
        raise ValueError(f"# [FTMatch] num_s must be > 0, got {num_s}")
    if class_dens_a is not None and coords_a.shape[1] != class_dens_a.shape[0]:
        raise ValueError(f"# [FTMatch] coords_a/class_dens_a mismatch: {coords_a.shape} vs {class_dens_a.shape}")
    if class_dens_b is not None and coords_b.shape[1] != class_dens_b.shape[0]:
        raise ValueError(f"# [FTMatch] coords_b/class_dens_b mismatch: {coords_b.shape} vs {class_dens_b.shape}")

    class_guidance_active = (
        float(class_guidance_weight) > 0.0
        and class_dens_a is not None
        and class_dens_b is not None
        and np.any(np.abs(class_dens_a) > 0.0)
        and np.any(np.abs(class_dens_b) > 0.0)
    )

    lowera = np.min(coords_a, axis=1)
    uppera = np.max(coords_a, axis=1)
    lowerb = np.min(coords_b, axis=1)
    upperb = np.max(coords_b, axis=1)

    centroid_a = (lowera + uppera) / 2.0
    centroid_b = (lowerb + upperb) / 2.0

    coords_ac = coords_a - centroid_a[:, None]
    coords_bc = coords_b - centroid_b[:, None]

    res1, _res2, sigma_scale = _resolve_resolutions(params)
    effective_res1 = float(res1) * float(sigma_scale)

    # FFT grid boundary (Fortran strategy uses resol1 here).
    rsigma2 = (params.PI * params.fgrid / (2.4 + 0.8 * effective_res1)) ** 2
    bw = np.sqrt(6.0 / rsigma2)
    rg = np.sqrt(np.max(np.sum(coords_bc * coords_bc, axis=0))) + bw * params.fgrid

    flowera = np.minimum(lowera - centroid_a - bw * params.fgrid, -rg).astype(np.float32)
    fuppera = np.maximum(uppera - centroid_a + bw * params.fgrid, rg).astype(np.float32)

    nxyz = np.rint((fuppera - flowera) / params.fgrid + 2.0).astype(np.int32)
    nxyz = [_next_factor_2357(int(d)) for d in nxyz]
    grid_shape = (int(nxyz[0]), int(nxyz[1]), int(nxyz[2]))

    timestamp, time0 = get_timestamp()
    if verbose:
        print(f"# [FTMatch] FFT alignment started at {timestamp}")
        print(f"# [FTMatch] Backends | fft={fft_backend} grid={grid_backend} simplex={simplex_backend}")
        print(
            "# [FTMatch] Class guidance | "
            f"active={class_guidance_active} weight={float(class_guidance_weight):.3f}"
        )

    angle_set, n_rotations = calculate_angle_set(params.angle_step)
    fft_batch_size = int(getattr(params, "fft_batch_size", 32))
    solutions0 = fft_alignment(
        coords_ac=coords_ac,
        dens_a=dens_a,
        coords_bc=coords_bc,
        dens_b=dens_b,
        class_dens_a=class_dens_a if class_guidance_active else None,
        class_dens_b=class_dens_b if class_guidance_active else None,
        angle_set=angle_set,
        grid_shape=grid_shape,
        flowera=flowera,
        params=params,
        class_guidance_weight=float(class_guidance_weight) if class_guidance_active else 0.0,
        use_gpu=bool(use_numba_cuda),
        batch_size=fft_batch_size,
    )
    if solutions0.size == 0:
        return np.zeros((0, 8), dtype=np.float32), 0.0, 1.0

    solutions0 = solutions0[np.argsort(solutions0[:, 6])].astype(np.float32, copy=False)

    timestamp, time1 = get_timestamp()
    if verbose:
        print(f"# [FTMatch] FFT alignment finished at {timestamp}")
        print(f"# [FTMatch] FFT alignment time consumption: {time1 - time0:.6f} s")

    # Simplex grid uses resol1.
    rsigma2_s = (params.PI * params.sgrid / (2.4 + 0.8 * effective_res1)) ** 2
    bw_s = np.sqrt(6.0 / rsigma2_s)

    slowera = (lowera - centroid_a - bw_s * params.sgrid).astype(np.float32)
    suppera = (uppera - centroid_a + bw_s * params.sgrid).astype(np.float32)
    nxyz_s = np.rint((suppera - slowera) / params.sgrid + 2.0).astype(np.int32)

    if use_numba_cuda and coords_to_grid_numba_cuda is not None:
        try:
            grid_simplex_pos = coords_to_grid_numba_cuda(
                coords_ac,
                dens_a,
                tuple(int(x) for x in nxyz_s),
                slowera,
                params.sgrid,
                res1,
                resolution_sigma_scale=sigma_scale,
            )
        except Exception as exc:
            if verbose:
                print(f"# [FTMatch] Numba CUDA simplex grid failed, fallback to CPU numba: {exc}")
            grid_backend = "numba_cpu"
            simplex_backend = "numba_cpu"
            use_numba_cuda = False
            grid_simplex_pos = coords_to_grid_max_cpu(
                coords_ac,
                dens_a,
                tuple(int(x) for x in nxyz_s),
                slowera,
                params.sgrid,
                res1,
                resolution_sigma_scale=sigma_scale,
            )
    else:
        grid_simplex_pos = coords_to_grid_max_cpu(
            coords_ac,
            dens_a,
            tuple(int(x) for x in nxyz_s),
            slowera,
            params.sgrid,
            res1,
            resolution_sigma_scale=sigma_scale,
        )

    grid_simplex = -grid_simplex_pos
    del grid_simplex_pos
    class_grid_simplex = None
    if class_guidance_active:
        class_grid_simplex = -_build_signed_grid_cpu(
            coords_ac,
            class_dens_a,
            tuple(int(x) for x in nxyz_s),
            slowera,
            params.sgrid,
            res1,
            resolution_sigma_scale=sigma_scale,
        )

    timestamp, time0 = get_timestamp()
    if verbose:
        print(f"# [FTMatch] Simplex refinement started at {timestamp}")
        print(f"# [Simplex] started at {timestamp}")

    simplex_topn_cfg = int(getattr(params, "simplex_topn", 0))
    if simplex_topn_cfg > 0:
        n_simplex = min(simplex_topn_cfg, int(n_rotations), int(solutions0.shape[0]))
    else:
        n_simplex = min(int(n_rotations), int(solutions0.shape[0]))
    simplex_seed_rmsd_cut = max(float(params.rmsdcut1), 2.0 * float(params.sgrid))
    top_solution0, simplex_seed_info = _select_diverse_simplex_seeds(
        solutions_sorted=solutions0,
        coords_bc=coords_bc,
        n_simplex=int(n_simplex),
        simplex_seed_pool_factor=float(simplex_seed_pool_factor),
        simplex_seed_pool_cap=int(simplex_seed_pool_cap),
        rmsd_cut=float(simplex_seed_rmsd_cut),
    )
    if verbose:
        print(
            "# [FTMatch] Simplex seed selection | "
            f"used={bool(simplex_seed_info['used'])} "
            f"seed_pool={int(simplex_seed_info['seed_pool'])} "
            f"selected={int(simplex_seed_info['selected'])} "
            f"mode={simplex_seed_info['selection_mode']}"
        )

    use_cuda_simplex = bool(use_numba_cuda) and (simplex_numba_cuda is not None)

    if use_cuda_simplex:
        try:
            solutions1, sscores = simplex_numba_cuda(
                grid_simplex,
                top_solution0,
                coords_bc,
                dens_b,
                slowera,
                np.float32(params.sgrid),
                snums,
                int(num_s),
                random_seed=int(random_seed),
                class_grid=class_grid_simplex,
                class_dens=class_dens_b if class_guidance_active else None,
                class_weight=float(class_guidance_weight) if class_guidance_active else 0.0,
            )
        except Exception as exc:
            if verbose:
                print(f"# [FTMatch] Numba CUDA simplex failed, fallback to CPU numba: {exc}")
            simplex_backend = "numba_cpu"
            solutions1, sscores = _run_simplex_cpu_batch(
                grid_simplex=grid_simplex,
                top_solution0=top_solution0,
                coords_bc=coords_bc,
                dens_b=dens_b,
                slowera=slowera,
                sgrid=float(params.sgrid),
                snums=snums,
                num_s=int(num_s),
                random_seed=random_seed,
                class_grid_simplex=class_grid_simplex,
                class_dens_b=class_dens_b if class_guidance_active else None,
                class_guidance_weight=float(class_guidance_weight) if class_guidance_active else 0.0,
            )
    else:
        solutions1, sscores = _run_simplex_cpu_batch(
            grid_simplex=grid_simplex,
            top_solution0=top_solution0,
            coords_bc=coords_bc,
            dens_b=dens_b,
            slowera=slowera,
            sgrid=float(params.sgrid),
            snums=snums,
            num_s=int(num_s),
            random_seed=random_seed,
            class_grid_simplex=class_grid_simplex,
            class_dens_b=class_dens_b if class_guidance_active else None,
            class_guidance_weight=float(class_guidance_weight) if class_guidance_active else 0.0,
        )

    solutions = np.zeros((solutions1.shape[0], 8), dtype=np.float32)
    solutions[:, :7] = solutions1[:, :7]
    solutions[:, 7] = 0.0

    # transform back to structure A coordinate frame
    solutions[:, 3:6] = solutions[:, 3:6] - centroid_b + centroid_a

    means = np.mean(sscores, axis=0).astype(np.float32)
    if sscores.shape[0] > 1:
        stds = np.std(sscores, axis=0, ddof=1).astype(np.float32)
    else:
        stds = np.zeros((sscores.shape[1],), dtype=np.float32)

    mean_score = float(np.mean(solutions[:, 6]))
    if solutions.shape[0] > 1:
        std_score = float(np.std(solutions[:, 6], ddof=1))
    else:
        std_score = 1.0
    if std_score <= 1e-8:
        std_score = 1e-8
    solutions[:, 6] = solutions[:, 6] - mean_score
    solutions = solutions[np.argsort(solutions[:, 6])]

    timestamp, time1 = get_timestamp()
    if verbose:
        print(f"# [FTMatch] Simplex refinement finished at {timestamp}")
        print(f"# [FTMatch] Simplex refinement time consumption: {time1 - time0:.6f} s")
        print(f"# [Simplex] finished at {timestamp}")
        print(f"# [Simplex] time consumption: {time1 - time0:.6f} s")

    params.mean = mean_score
    params.std = std_score
    params.means = means
    params.stds = stds
    params.slowera = slowera
    params.suppera = suppera
    params.nxyz0 = nxyz_s

    timestamp, time0 = get_timestamp()
    if verbose:
        print(f"# [FTMatch] RMSD clustering started at {timestamp}")

    clusters_output, cluster_meta = rmsd_cluster(
        solutions_sorted=solutions,
        coords_bc=coords_bc,
        rmsd_cut=float(params.rmsdcut1),
        n_top=int(params.n_top),
        n_least=int(params.n_least),
        diversity_fraction=float(cluster_diversity_fraction),
        diversity_pool_factor=float(cluster_diversity_pool_factor),
        max_input_solutions=int(cluster_input_cap) if int(cluster_input_cap) > 0 else None,
        return_metadata=True,
    )

    timestamp, time1 = get_timestamp()
    if verbose:
        print(f"# [FTMatch] RMSD clustering finished at {timestamp}")
        print(f"# [FTMatch] RMSD clustering time consumption: {time1 - time0:.6f} s")
        print(
            "# [FTMatch] Candidate diversity | "
            f"input_solutions={int(cluster_meta.get('input_solutions', solutions.shape[0]))} "
            f"clusters_total={int(cluster_meta.get('n_clusters_total', clusters_output.shape[0]))} "
            f"mode={cluster_meta.get('selection_mode', 'unknown')} "
            f"primary_keep={cluster_meta.get('primary_keep', clusters_output.shape[0])} "
            f"pool_limit={cluster_meta.get('pool_limit', clusters_output.shape[0])}"
        )

    if clusters_output.shape[0] > 0:
        j = 0
        for i in range(clusters_output.shape[0]):
            if (clusters_output[i, 6] / std_score) < cutoff_score:
                j = i + 1
            else:
                break
        if clusters_output.shape[0] > int(params.n_least):
            n_keep = max(j, int(params.n_least))
            clusters_output = clusters_output[:n_keep]

    return clusters_output, mean_score, std_score


if __name__ == "__main__":
    rng = np.random.default_rng(20260311)

    coords_a = rng.random((3, 1000), dtype=np.float32) * 50.0 + 50.0
    dens_a = np.ones(1000, dtype=np.float32)
    coords_b = rng.random((3, 1000), dtype=np.float32) * 50.0 + 50.0
    dens_b = np.ones(1000, dtype=np.float32)

    num_s = 10
    snums = rng.integers(1, num_s + 1, size=(1000,), dtype=np.int32)

    params = Params()
    params.resolution1 = 4.5
    params.resolution2 = 6.8
    params.fgrid = 3.0
    params.sgrid = 1.5
    params.angle_step = 15.0
    params.n_trans = 8
    params.n_top = 30
    params.n_least = 5
    params.rmsdcut1 = 0.5
    params.cutoff_score1 = -0.5

    clusters_output, mean_score, std_score = ftmatch(
        coords_a,
        dens_a,
        coords_b,
        dens_b,
        None,
        None,
        snums,
        num_s,
        params,
        cutoff_score=params.cutoff_score1,
    )
    print(clusters_output.shape, mean_score, std_score)
