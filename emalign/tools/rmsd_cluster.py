import numpy as np

from emalign.tools.transforms import cal_rot_mat_zyx


def _transform_solution_coords(solution: np.ndarray, coords_bc: np.ndarray) -> np.ndarray:
    rot = cal_rot_mat_zyx(solution[:3])
    return rot @ coords_bc + solution[3:6, None]


def _coords_rmsd(coords_a: np.ndarray, coords_b: np.ndarray) -> float:
    nb = coords_a.shape[1]
    if nb <= 0:
        return float("inf")
    diff = coords_a - coords_b
    return float(np.sqrt(np.sum(diff * diff) / nb))


def _greedy_cluster_solutions(
    solutions_sorted: np.ndarray,
    coords_bc: np.ndarray,
    rmsd_cut: float,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    if solutions_sorted.shape[0] == 0:
        return np.zeros((0, 8), dtype=np.float32), [], np.zeros((0,), dtype=np.int32)

    selected = [solutions_sorted[0]]
    selected_coords = [_transform_solution_coords(solutions_sorted[0], coords_bc)]
    selected_source_idx = [0]

    for i in range(1, solutions_sorted.shape[0]):
        curr = solutions_sorted[i]
        coords_curr = _transform_solution_coords(curr, coords_bc)

        redundant = False
        for coords_exist in selected_coords:
            if _coords_rmsd(coords_exist, coords_curr) < float(rmsd_cut):
                redundant = True
                break

        if not redundant:
            selected.append(curr)
            selected_coords.append(coords_curr)
            selected_source_idx.append(i)

    return (
        np.asarray(selected, dtype=np.float32),
        selected_coords,
        np.asarray(selected_source_idx, dtype=np.int32),
    )


def _diversity_select_cluster_representatives(
    cluster_solutions: np.ndarray,
    cluster_coords: list[np.ndarray],
    cluster_source_idx: np.ndarray,
    *,
    n_top: int,
    n_least: int,
    diversity_fraction: float,
    diversity_pool_factor: float,
) -> tuple[np.ndarray, dict[str, object]]:
    n_clusters = int(cluster_solutions.shape[0])
    if n_clusters == 0:
        return np.zeros((0, 8), dtype=np.float32), {
            "n_clusters_total": 0,
            "selection_mode": "empty",
            "selected_cluster_source_idx": [],
        }

    keep_n = max(1, min(int(n_top), n_clusters))
    diversity_fraction = float(np.clip(diversity_fraction, 0.0, 1.0))
    diversity_pool_factor = max(1.0, float(diversity_pool_factor))
    if keep_n >= n_clusters or diversity_fraction >= 0.999 or diversity_pool_factor <= 1.0:
        return np.asarray(cluster_solutions[:keep_n], dtype=np.float32), {
            "n_clusters_total": n_clusters,
            "selection_mode": "score_only",
            "primary_keep": keep_n,
            "pool_limit": keep_n,
            "selected_cluster_source_idx": cluster_source_idx[:keep_n].astype(int).tolist(),
        }

    primary_keep = int(round(float(keep_n) * diversity_fraction))
    primary_keep = max(1, min(primary_keep, keep_n))
    pool_limit = max(keep_n, int(round(float(keep_n) * diversity_pool_factor)))
    pool_limit = min(pool_limit, n_clusters)

    selected_idx = list(range(primary_keep))
    candidate_idx = list(range(primary_keep, pool_limit))
    while len(selected_idx) < keep_n and candidate_idx:
        best_idx = None
        best_key = None
        for idx in candidate_idx:
            min_rmsd = min(_coords_rmsd(cluster_coords[idx], cluster_coords[j]) for j in selected_idx)
            key = (min_rmsd, -idx)
            if best_key is None or key > best_key:
                best_key = key
                best_idx = idx
        if best_idx is None:
            break
        selected_idx.append(best_idx)
        candidate_idx.remove(best_idx)

    selected_idx = sorted(selected_idx, key=lambda idx: cluster_source_idx[idx])
    picked = np.asarray(cluster_solutions[selected_idx], dtype=np.float32)
    return picked, {
        "n_clusters_total": n_clusters,
        "selection_mode": "score_plus_diversity",
        "primary_keep": int(primary_keep),
        "pool_limit": int(pool_limit),
        "selected_cluster_source_idx": cluster_source_idx[selected_idx].astype(int).tolist(),
    }


def rmsd_cluster(
    solutions_sorted,
    coords_bc,
    rmsd_cut,
    n_top,
    n_least,
    *,
    diversity_fraction: float = 1.0,
    diversity_pool_factor: float = 1.0,
    max_input_solutions: int | None = None,
    return_metadata: bool = False,
):
    """
    RMSD clustering based on greedy algorithm with z-score threshold.
    Args:
        solutions_sorted: np.ndarray; (n_rotations, 8); solutions sorted by score, smallest first
        coords_bc: np.ndarray; (3, nb); coordinates of structure B
        rmsd_cut: float; RMSD threshold for clustering
        n_top: int; maximum number of clusters to return
    Returns:
        cluster_result: np.ndarray; (n_clusters, 8); selected solutions
    """
    solutions_sorted = np.asarray(solutions_sorted, dtype=np.float32)
    if max_input_solutions is not None and int(max_input_solutions) > 0:
        solutions_sorted = solutions_sorted[: int(max_input_solutions)]

    if solutions_sorted.shape[0] == 0:
        empty = np.zeros((n_least, 8), dtype=np.float32)
        if return_metadata:
            return empty, {
                "n_clusters_total": 0,
                "selection_mode": "empty",
                "selected_cluster_source_idx": [],
                "input_solutions": 0,
            }
        return empty

    cluster_solutions, cluster_coords, cluster_source_idx = _greedy_cluster_solutions(
        solutions_sorted,
        np.asarray(coords_bc, dtype=np.float32),
        float(rmsd_cut),
    )
    picked, metadata = _diversity_select_cluster_representatives(
        cluster_solutions=cluster_solutions,
        cluster_coords=cluster_coords,
        cluster_source_idx=cluster_source_idx,
        n_top=int(n_top),
        n_least=int(n_least),
        diversity_fraction=float(diversity_fraction),
        diversity_pool_factor=float(diversity_pool_factor),
    )
    if return_metadata:
        metadata = dict(metadata)
        metadata["rmsd_cut"] = float(rmsd_cut)
        metadata["input_solutions"] = int(solutions_sorted.shape[0])
        return picked, metadata
    return picked


if __name__ == "__main__":

    np.random.seed(0)

    # ---------------------------
    # Generate a fake structure B
    # ---------------------------
    nb = 500
    coords_bc = np.random.randn(3, nb).astype(np.float32)

    # ---------------------------
    # Generate fake solutions
    # Format: [rot_z, rot_y, rot_x, tx, ty, tz, score, dummy]
    # ---------------------------
    n_solutions = 20000
    solutions = []

    for i in range(n_solutions):

        # random rotation
        angles = np.random.uniform(-np.pi, np.pi, size=3)

        # random translation
        trans = np.random.uniform(-5, 5, size=3)

        # random score (smaller is better)
        score = np.random.uniform(-1, 0)

        sol = np.zeros(8, dtype=np.float32)
        sol[:3] = angles
        sol[3:6] = trans
        sol[6] = score
        sol[7] = i  # optional ID for debugging

        solutions.append(sol)

    solutions = np.array(solutions, dtype=np.float32)

    # ---------------------------
    # Create a few nearly identical solutions
    # to test RMSD clustering
    # ---------------------------
    for i in range(3):
        noisy = solutions[0].copy()
        noisy[:3] += np.random.normal(0, 0.02, 3)  # small rotation noise
        noisy[3:6] += np.random.normal(0, 0.1, 3)  # small translation noise
        noisy[6] += np.random.normal(0, 0.01)
        solutions = np.vstack([solutions, noisy])

    # ---------------------------
    # Sort solutions by score
    # (smallest score first)
    # ---------------------------
    order = np.argsort(solutions[:, 6])
    solutions_sorted = solutions[order]

    # ---------------------------
    # Run clustering
    # ---------------------------
    import time
    time0 = time.time()
    rmsd_cut = 2.0
    n_top = 10
    n_least = 5

    clustered = rmsd_cluster(
        solutions_sorted,
        coords_bc,
        rmsd_cut=rmsd_cut,
        n_top=n_top,
        n_least=n_least,
    )

    # ---------------------------
    # Print results
    # ---------------------------
    print("Total input solutions:", solutions_sorted.shape[0])
    print("Clustered solutions:", clustered.shape[0])
    print(f"Clustering time: {time.time() - time0:.4f} s")
