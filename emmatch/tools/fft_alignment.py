import numpy as np

from emmatch.tools.coords_to_grid_max_cpu import coords_to_grid_max_cpu
from emmatch.tools.transforms import cal_rot_mat_zyx
from emmatch.utils.class_utils import Params


def _rotation_matrices_zyx(angles: np.ndarray) -> np.ndarray:
    """Fortran-compatible ZYX rotation matrices for one or many euler triplets."""
    angles = np.asarray(angles, dtype=np.float32)
    if angles.ndim == 1:
        return cal_rot_mat_zyx(angles)[None, ...]
    out = np.empty((angles.shape[0], 3, 3), dtype=np.float32)
    for i in range(angles.shape[0]):
        out[i] = cal_rot_mat_zyx(angles[i])
    return out


def _load_numba_fft_ops():
    try:
        from numba import cuda
        from emmatch.tools.coords_to_grid_numba_cuda import (
            _coords_to_grid_rotated_max_kernel_batch,
            coords_to_grid_max_numba_cuda,
        )
    except Exception:
        return None, None, None
    return cuda, _coords_to_grid_rotated_max_kernel_batch, coords_to_grid_max_numba_cuda


def _load_cupy():
    try:
        import cupy as cp

        return cp
    except Exception:
        return None


def _numba_cuda_available() -> bool:
    cuda, kernel_batch, grid_fn = _load_numba_fft_ops()
    if cuda is None or grid_fn is None or kernel_batch is None:
        return False
    try:
        return bool(cuda.is_available())
    except Exception:
        return False


def _cupy_fft_available() -> bool:
    cp = _load_cupy()
    if cp is None:
        return False
    try:
        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:
        return False


def _looks_like_cuda_oom(exc: Exception) -> bool:
    msg = str(exc).lower()
    needles = (
        "out of memory",
        "cuda_error_out_of_memory",
        "memory allocation",
        "cuda memory",
        "cuda driver error: out of memory",
        "cuda runtime error",
        "failed to allocate memory",
    )
    return any(token in msg for token in needles)


def _release_gpu_caches(cp_module=None) -> None:
    if cp_module is not None:
        try:
            cp_module.cuda.Stream.null.synchronize()
        except Exception:
            pass
        try:
            cp_module.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass
        try:
            cp_module.get_default_pinned_memory_pool().free_all_blocks()
        except Exception:
            pass

    try:
        from numba import cuda as _numba_cuda

        _numba_cuda.synchronize()
    except Exception:
        pass


def _top_n_from_flat(flat_scores: np.ndarray, n_trans: int):
    n = flat_scores.shape[0]
    n_trans = int(max(1, min(n_trans, n)))
    kth = n_trans - 1
    idx = np.argpartition(flat_scores, kth)[:n_trans]
    order = np.argsort(flat_scores[idx], kind="mergesort")
    return idx[order], flat_scores[idx][order]


def _resolve_resolutions(params: Params) -> tuple[float, float, float]:
    res = float(getattr(params, "resolution", 5.0))
    res1 = float(getattr(params, "resolution1", res))
    res2 = float(getattr(params, "resolution2", res1))
    sigma_scale = float(getattr(params, "resolution_sigma_scale", 1.5))
    return res1, res2, sigma_scale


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


def _prepare_cuda_subset(cuda_module, coords: np.ndarray, dens: np.ndarray):
    dens = np.asarray(dens, dtype=np.float32).reshape(-1)
    if dens.size == 0:
        return None, None, 0
    return (
        cuda_module.to_device(np.asarray(coords, dtype=np.float32)),
        cuda_module.to_device(dens),
        int(dens.shape[0]),
    )


def _launch_rotated_grid_batch(
    kernel_batch,
    *,
    coords_gpu,
    dens_gpu,
    n_atoms: int,
    grid_gpu,
    flowera_gpu,
    grid_spacing: float,
    k: float,
    c: float,
    bw: float,
    rot_mat_gpu,
):
    if coords_gpu is None or dens_gpu is None or int(n_atoms) <= 0:
        return
    threads_per_block = 128
    blocks_x = (int(n_atoms) + threads_per_block - 1) // threads_per_block
    blocks_per_grid = (blocks_x, grid_gpu.shape[0])
    kernel_batch[blocks_per_grid, threads_per_block](
        coords_gpu,
        dens_gpu,
        grid_gpu,
        flowera_gpu,
        grid_spacing,
        k,
        c,
        bw,
        rot_mat_gpu,
    )


def _append_batch_solutions(
    solutions0: list[np.ndarray],
    current_angle: np.ndarray,
    best_indices: np.ndarray,
    best_scores: np.ndarray,
    grid_shape: tuple[int, int, int],
    fgrid: float,
    n_voxel: int,
):
    current_batch_size = int(current_angle.shape[0])
    n_keep = int(best_indices.shape[1])
    for b in range(current_batch_size):
        angle = current_angle[b]
        for j in range(n_keep):
            idx = int(best_indices[b, j])
            score = float(best_scores[b, j])
            trans = np.unravel_index(idx, grid_shape)
            actual_trans = np.array(
                [t - dim if t > dim // 2 else t for t, dim in zip(trans, grid_shape)],
                dtype=np.float32,
            )
            sol = np.zeros((7,), dtype=np.float32)
            sol[:3] = angle
            sol[3:6] = -actual_trans * float(fgrid)
            sol[6] = score / float(n_voxel)
            solutions0.append(sol)


def fft_alignment_numpy(
    coords_ac: np.ndarray,
    dens_a: np.ndarray,
    coords_bc: np.ndarray,
    dens_b: np.ndarray,
    class_dens_a: np.ndarray | None,
    class_dens_b: np.ndarray | None,
    angle_set: np.ndarray,
    grid_shape: tuple,
    flowera: np.ndarray,
    params: Params,
    class_guidance_weight: float = 0.0,
):
    n_voxel = int(np.prod(grid_shape))
    res1, res2, sigma_scale = _resolve_resolutions(params)

    grid_a = coords_to_grid_max_cpu(
        coords_ac,
        dens_a,
        grid_shape,
        flowera,
        params.fgrid,
        res1,
        resolution_sigma_scale=sigma_scale,
    )
    grid_a_fft_conj = np.fft.rfftn(grid_a).conj()
    class_guidance_active = (
        float(class_guidance_weight) > 0.0
        and class_dens_a is not None
        and class_dens_b is not None
    )
    grid_a_class_fft_conj = None
    if class_guidance_active:
        grid_a_class = _build_signed_grid_cpu(
            coords_ac,
            class_dens_a,
            grid_shape,
            flowera,
            params.fgrid,
            res1,
            resolution_sigma_scale=sigma_scale,
        )
        grid_a_class_fft_conj = np.fft.rfftn(grid_a_class).conj()

    solutions0 = []
    for angle in np.asarray(angle_set, dtype=np.float32):
        rot_mat = cal_rot_mat_zyx(angle)
        coords_rot = rot_mat @ coords_bc
        grid_b = -coords_to_grid_max_cpu(
            coords_rot,
            dens_b,
            grid_shape,
            flowera,
            params.fgrid,
            res2,
            resolution_sigma_scale=sigma_scale,
        )

        grid_b_fft = np.fft.rfftn(grid_b)
        grid_c = np.fft.irfftn(grid_a_fft_conj * grid_b_fft, s=grid_shape)
        if grid_a_class_fft_conj is not None:
            class_grid_b = _build_signed_grid_cpu(
                coords_rot,
                class_dens_b,
                grid_shape,
                flowera,
                params.fgrid,
                res2,
                resolution_sigma_scale=sigma_scale,
            )
            class_grid_b_fft = np.fft.rfftn(-class_grid_b)
            grid_c += float(class_guidance_weight) * np.fft.irfftn(
                grid_a_class_fft_conj * class_grid_b_fft,
                s=grid_shape,
            )
        idxs, vals = _top_n_from_flat(grid_c.reshape(-1), int(params.n_trans))
        best_indices = idxs.reshape(1, -1)
        best_scores = vals.reshape(1, -1)
        _append_batch_solutions(
            solutions0=solutions0,
            current_angle=np.asarray(angle, dtype=np.float32).reshape(1, 3),
            best_indices=best_indices,
            best_scores=best_scores,
            grid_shape=grid_shape,
            fgrid=float(params.fgrid),
            n_voxel=n_voxel,
        )

    if len(solutions0) == 0:
        return np.zeros((0, 7), dtype=np.float32)
    return np.asarray(solutions0, dtype=np.float32)


def fft_alignment_numba(
    coords_ac: np.ndarray,
    dens_a: np.ndarray,
    coords_bc: np.ndarray,
    dens_b: np.ndarray,
    class_dens_a: np.ndarray | None,
    class_dens_b: np.ndarray | None,
    angle_set: np.ndarray,
    grid_shape: tuple,
    flowera: np.ndarray,
    params: Params,
    class_guidance_weight: float = 0.0,
    batch_size: int = 32,
):
    if not _numba_cuda_available():
        return fft_alignment_numpy(coords_ac, dens_a, coords_bc, dens_b, angle_set, grid_shape, flowera, params)
    cuda, kernel_batch, grid_fn = _load_numba_fft_ops()
    if cuda is None or grid_fn is None or kernel_batch is None:
        return fft_alignment_numpy(coords_ac, dens_a, coords_bc, dens_b, angle_set, grid_shape, flowera, params)

    cp = _load_cupy()
    cupy_ok = cp is not None and _cupy_fft_available()

    res1, res2, sigma_scale = _resolve_resolutions(params)
    effective_resolution_b = float(res2) * float(sigma_scale)
    k_b = (np.pi * params.fgrid / (2.4 + 0.8 * effective_resolution_b)) ** 2
    c_b = 10.0 * (k_b / np.pi) ** 1.5
    bw_b = np.sqrt(6.0 / k_b)
    n_voxel = int(np.prod(grid_shape))
    class_guidance_active = (
        float(class_guidance_weight) > 0.0
        and class_dens_a is not None
        and class_dens_b is not None
    )

    grid_a = grid_fn(
        coords_ac,
        dens_a,
        grid_shape,
        flowera,
        params.fgrid,
        res1,
        resolution_sigma_scale=sigma_scale,
    )
    grid_a_class = None
    if class_guidance_active:
        grid_a_class = _build_signed_grid_cpu(
            coords_ac,
            class_dens_a,
            grid_shape,
            flowera,
            params.fgrid,
            res1,
            resolution_sigma_scale=sigma_scale,
        )

    if cupy_ok:
        grid_a_cp = cp.asarray(grid_a)
        grid_a_fft_conj_cp = cp.fft.rfftn(grid_a_cp).conj()
        del grid_a_cp
        if grid_a_class is not None:
            grid_a_class_cp = cp.asarray(grid_a_class)
            grid_a_class_fft_conj_cp = cp.fft.rfftn(grid_a_class_cp).conj()
            del grid_a_class_cp
        else:
            grid_a_class_fft_conj_cp = None
        grid_a_fft_conj_np = None
        grid_a_class_fft_conj_np = None
    else:
        # fallback when cupy is unavailable: keep old behavior (CPU FFT)
        grid_a_fft_conj_np = np.fft.rfftn(grid_a).conj()
        grid_a_class_fft_conj_np = np.fft.rfftn(grid_a_class).conj() if grid_a_class is not None else None
        grid_a_fft_conj_cp = None
        grid_a_class_fft_conj_cp = None
    del grid_a
    if grid_a_class is not None:
        del grid_a_class

    solutions0: list[np.ndarray] = []
    coords_bc_gpu = cuda.to_device(coords_bc.astype(np.float32))
    dens_b_gpu = cuda.to_device(dens_b.astype(np.float32))
    flowera_gpu = cuda.to_device(flowera.astype(np.float32))
    class_pos_coords_gpu = None
    class_pos_dens_gpu = None
    class_pos_n_atoms = 0
    class_neg_coords_gpu = None
    class_neg_dens_gpu = None
    class_neg_n_atoms = 0
    if class_guidance_active:
        pos_mask = np.asarray(class_dens_b, dtype=np.float32) > 0.0
        neg_mask = np.asarray(class_dens_b, dtype=np.float32) < 0.0
        class_pos_coords_gpu, class_pos_dens_gpu, class_pos_n_atoms = _prepare_cuda_subset(
            cuda,
            coords_bc[:, pos_mask] if np.any(pos_mask) else np.zeros((3, 0), dtype=np.float32),
            np.asarray(class_dens_b, dtype=np.float32)[pos_mask] if np.any(pos_mask) else np.zeros((0,), dtype=np.float32),
        )
        class_neg_coords_gpu, class_neg_dens_gpu, class_neg_n_atoms = _prepare_cuda_subset(
            cuda,
            coords_bc[:, neg_mask] if np.any(neg_mask) else np.zeros((3, 0), dtype=np.float32),
            -np.asarray(class_dens_b, dtype=np.float32)[neg_mask] if np.any(neg_mask) else np.zeros((0,), dtype=np.float32),
        )

    num_angle = int(len(angle_set))
    max_batch_size = max(1, min(int(batch_size), num_angle))
    n_keep = int(max(1, min(int(params.n_trans), n_voxel)))
    kth = max(n_keep - 1, 0)
    topk_mode = str(getattr(params, "fft_topk_mode", "per_rotation")).strip().lower()
    if topk_mode not in {"batch", "per_rotation"}:
        topk_mode = "per_rotation"

    n = 0
    while n < num_angle:
        current_batch_size = min(max_batch_size, num_angle - n)
        current_topk_mode = topk_mode

        while True:
            current_angle = angle_set[n:n + current_batch_size].astype(np.float32, copy=False)
            rot_mat_gpu = None
            grid_b_batch_pos_gpu = None
            grid_b_class_pos_gpu = None
            grid_b_class_neg_gpu = None
            grid_b_batch_pos_cp = None
            grid_b_class_cp = None
            grid_b_fft_cp = None
            grid_b_class_fft_cp = None
            grid_c_batch_cp = None
            flat_cp = None

            try:
                rot_mat = _rotation_matrices_zyx(current_angle)
                rot_mat_gpu = cuda.to_device(rot_mat)

                grid_b_batch_pos_gpu = cuda.to_device(np.zeros((current_batch_size, *grid_shape), dtype=np.float32))
                _launch_rotated_grid_batch(
                    kernel_batch,
                    coords_gpu=coords_bc_gpu,
                    dens_gpu=dens_b_gpu,
                    n_atoms=coords_bc.shape[1],
                    grid_gpu=grid_b_batch_pos_gpu,
                    flowera_gpu=flowera_gpu,
                    grid_spacing=params.fgrid,
                    k=k_b,
                    c=c_b,
                    bw=bw_b,
                    rot_mat_gpu=rot_mat_gpu,
                )
                if class_guidance_active:
                    if class_pos_n_atoms > 0:
                        grid_b_class_pos_gpu = cuda.to_device(np.zeros((current_batch_size, *grid_shape), dtype=np.float32))
                        _launch_rotated_grid_batch(
                            kernel_batch,
                            coords_gpu=class_pos_coords_gpu,
                            dens_gpu=class_pos_dens_gpu,
                            n_atoms=class_pos_n_atoms,
                            grid_gpu=grid_b_class_pos_gpu,
                            flowera_gpu=flowera_gpu,
                            grid_spacing=params.fgrid,
                            k=k_b,
                            c=c_b,
                            bw=bw_b,
                            rot_mat_gpu=rot_mat_gpu,
                        )
                    if class_neg_n_atoms > 0:
                        grid_b_class_neg_gpu = cuda.to_device(np.zeros((current_batch_size, *grid_shape), dtype=np.float32))
                        _launch_rotated_grid_batch(
                            kernel_batch,
                            coords_gpu=class_neg_coords_gpu,
                            dens_gpu=class_neg_dens_gpu,
                            n_atoms=class_neg_n_atoms,
                            grid_gpu=grid_b_class_neg_gpu,
                            flowera_gpu=flowera_gpu,
                            grid_spacing=params.fgrid,
                            k=k_b,
                            c=c_b,
                            bw=bw_b,
                            rot_mat_gpu=rot_mat_gpu,
                        )

                if cupy_ok:
                    # Keep FFT/correlation/top-k on GPU via cupy, avoid host round trips.
                    grid_b_batch_pos_cp = -cp.asarray(grid_b_batch_pos_gpu)
                    grid_b_fft_cp = cp.fft.rfftn(grid_b_batch_pos_cp, axes=(1, 2, 3))
                    del grid_b_batch_pos_cp
                    grid_b_batch_pos_cp = None
                    grid_c_batch_cp = cp.fft.irfftn(
                        grid_a_fft_conj_cp[None, ...] * grid_b_fft_cp,
                        s=grid_shape,
                        axes=(1, 2, 3),
                    )
                    del grid_b_fft_cp
                    grid_b_fft_cp = None
                    if grid_a_class_fft_conj_cp is not None:
                        grid_b_class_cp = cp.zeros((current_batch_size, *grid_shape), dtype=cp.float32)
                        if grid_b_class_pos_gpu is not None:
                            grid_b_class_cp += cp.asarray(grid_b_class_pos_gpu)
                        if grid_b_class_neg_gpu is not None:
                            grid_b_class_cp -= cp.asarray(grid_b_class_neg_gpu)
                        grid_b_class_fft_cp = cp.fft.rfftn(-grid_b_class_cp, axes=(1, 2, 3))
                        grid_c_batch_cp = grid_c_batch_cp + float(class_guidance_weight) * cp.fft.irfftn(
                            grid_a_class_fft_conj_cp[None, ...] * grid_b_class_fft_cp,
                            s=grid_shape,
                            axes=(1, 2, 3),
                        )
                        del grid_b_class_fft_cp
                        grid_b_class_fft_cp = None
                        del grid_b_class_cp
                        grid_b_class_cp = None

                    flat_cp = grid_c_batch_cp.reshape(current_batch_size, -1)
                    del grid_c_batch_cp
                    grid_c_batch_cp = None

                    if current_topk_mode == "batch":
                        best_indices_cp = cp.argpartition(flat_cp, kth, axis=1)[:, :n_keep]
                        best_scores_cp = cp.take_along_axis(flat_cp, best_indices_cp, axis=1)
                        order_cp = cp.argsort(best_scores_cp, axis=1)
                        best_indices_cp = cp.take_along_axis(best_indices_cp, order_cp, axis=1)
                        best_scores_cp = cp.take_along_axis(best_scores_cp, order_cp, axis=1)
                        best_indices = cp.asnumpy(best_indices_cp)
                        best_scores = cp.asnumpy(best_scores_cp)
                        del best_indices_cp, best_scores_cp, order_cp
                    else:
                        best_indices = np.empty((current_batch_size, n_keep), dtype=np.int64)
                        best_scores = np.empty((current_batch_size, n_keep), dtype=np.float32)
                        for b in range(current_batch_size):
                            row_cp = flat_cp[b]
                            row_idx_cp = cp.argpartition(row_cp, kth)[:n_keep]
                            row_scores_cp = row_cp[row_idx_cp]
                            row_order_cp = cp.argsort(row_scores_cp)
                            row_idx_cp = row_idx_cp[row_order_cp]
                            row_scores_cp = row_scores_cp[row_order_cp]
                            best_indices[b] = cp.asnumpy(row_idx_cp)
                            best_scores[b] = cp.asnumpy(row_scores_cp).astype(np.float32, copy=False)
                    del flat_cp
                    flat_cp = None
                else:
                    # Fallback path: GPU deposition + CPU FFT
                    grid_b_batch_pos = -grid_b_batch_pos_gpu.copy_to_host()
                    grid_b_fft = np.fft.rfftn(grid_b_batch_pos, axes=(1, 2, 3))
                    del grid_b_batch_pos

                    grid_c_batch = np.fft.irfftn(
                        grid_a_fft_conj_np[None, ...] * grid_b_fft,
                        s=grid_shape,
                        axes=(1, 2, 3),
                    )
                    del grid_b_fft
                    if grid_a_class_fft_conj_np is not None:
                        grid_b_class = np.zeros((current_batch_size, *grid_shape), dtype=np.float32)
                        if grid_b_class_pos_gpu is not None:
                            grid_b_class += grid_b_class_pos_gpu.copy_to_host()
                        if grid_b_class_neg_gpu is not None:
                            grid_b_class -= grid_b_class_neg_gpu.copy_to_host()
                        grid_b_class_fft = np.fft.rfftn(-grid_b_class, axes=(1, 2, 3))
                        grid_c_batch += float(class_guidance_weight) * np.fft.irfftn(
                            grid_a_class_fft_conj_np[None, ...] * grid_b_class_fft,
                            s=grid_shape,
                            axes=(1, 2, 3),
                        )
                        del grid_b_class_fft, grid_b_class

                    if current_topk_mode == "batch":
                        flat_gridc_batch = grid_c_batch.reshape(current_batch_size, -1)
                        best_indices = np.argpartition(flat_gridc_batch, kth, axis=1)[:, :n_keep]
                        best_scores = np.take_along_axis(flat_gridc_batch, best_indices, axis=1)
                        order = np.argsort(best_scores, axis=1, kind="mergesort")
                        best_indices = np.take_along_axis(best_indices, order, axis=1)
                        best_scores = np.take_along_axis(best_scores, order, axis=1)
                    else:
                        best_indices = np.empty((current_batch_size, n_keep), dtype=np.int64)
                        best_scores = np.empty((current_batch_size, n_keep), dtype=np.float32)
                        for b in range(current_batch_size):
                            flat_gridc = grid_c_batch[b].reshape(-1)
                            row_idx, row_scores = _top_n_from_flat(flat_gridc, n_keep)
                            best_indices[b] = row_idx
                            best_scores[b] = row_scores.astype(np.float32, copy=False)
                    del grid_c_batch

                _append_batch_solutions(
                    solutions0=solutions0,
                    current_angle=current_angle,
                    best_indices=best_indices,
                    best_scores=best_scores,
                    grid_shape=grid_shape,
                    fgrid=float(params.fgrid),
                    n_voxel=n_voxel,
                )

                del grid_b_batch_pos_gpu, rot_mat_gpu
                if grid_b_class_pos_gpu is not None:
                    del grid_b_class_pos_gpu
                if grid_b_class_neg_gpu is not None:
                    del grid_b_class_neg_gpu
                n += current_batch_size
                max_batch_size = min(max_batch_size, current_batch_size)
                topk_mode = current_topk_mode
                break
            except Exception as exc:
                try:
                    if flat_cp is not None:
                        del flat_cp
                    if grid_c_batch_cp is not None:
                        del grid_c_batch_cp
                    if grid_b_fft_cp is not None:
                        del grid_b_fft_cp
                    if grid_b_class_fft_cp is not None:
                        del grid_b_class_fft_cp
                    if grid_b_class_cp is not None:
                        del grid_b_class_cp
                    if grid_b_batch_pos_cp is not None:
                        del grid_b_batch_pos_cp
                    if grid_b_batch_pos_gpu is not None:
                        del grid_b_batch_pos_gpu
                    if grid_b_class_pos_gpu is not None:
                        del grid_b_class_pos_gpu
                    if grid_b_class_neg_gpu is not None:
                        del grid_b_class_neg_gpu
                    if rot_mat_gpu is not None:
                        del rot_mat_gpu
                except Exception:
                    pass
                _release_gpu_caches(cp if cupy_ok else None)

                if _looks_like_cuda_oom(exc):
                    if cupy_ok and current_topk_mode == "batch":
                        print(
                            "# [FTMatch] CUDA OOM in GPU FFT top-k batch mode; "
                            "retry with per_rotation top-k on GPU."
                        )
                        current_topk_mode = "per_rotation"
                        continue
                    if current_batch_size > 1:
                        new_batch_size = max(1, current_batch_size // 2)
                        if new_batch_size == current_batch_size:
                            new_batch_size = current_batch_size - 1
                        print(
                            "# [FTMatch] CUDA OOM in FFT alignment; "
                            f"retry current chunk with smaller fft_batch_size={new_batch_size}."
                        )
                        current_batch_size = new_batch_size
                        max_batch_size = min(max_batch_size, current_batch_size)
                        continue

                raise

    if len(solutions0) == 0:
        return np.zeros((0, 7), dtype=np.float32)
    return np.asarray(solutions0, dtype=np.float32)


def fft_alignment(
    coords_ac: np.ndarray,
    dens_a: np.ndarray,
    coords_bc: np.ndarray,
    dens_b: np.ndarray,
    class_dens_a: np.ndarray | None,
    class_dens_b: np.ndarray | None,
    angle_set: np.ndarray,
    grid_shape: tuple,
    flowera: np.ndarray,
    params: Params,
    class_guidance_weight: float = 0.0,
    use_gpu: bool = True,
    batch_size: int = 32,
):
    if bool(use_gpu) and _numba_cuda_available():
        try:
            return fft_alignment_numba(
                coords_ac=coords_ac,
                dens_a=dens_a,
                coords_bc=coords_bc,
                dens_b=dens_b,
                class_dens_a=class_dens_a,
                class_dens_b=class_dens_b,
                angle_set=angle_set,
                grid_shape=grid_shape,
                flowera=flowera,
                params=params,
                class_guidance_weight=class_guidance_weight,
                batch_size=batch_size,
            )
        except Exception as exc:
            print(f"# [FTMatch] Numba CUDA FFT path failed, fallback to NumPy CPU: {exc}")

    return fft_alignment_numpy(
        coords_ac=coords_ac,
        dens_a=dens_a,
        coords_bc=coords_bc,
        dens_b=dens_b,
        class_dens_a=class_dens_a,
        class_dens_b=class_dens_b,
        angle_set=angle_set,
        grid_shape=grid_shape,
        flowera=flowera,
        params=params,
        class_guidance_weight=class_guidance_weight,
    )
