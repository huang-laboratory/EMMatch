"""Map-only global pose search (euler grid + centroid translation + overlap scoring).

All pose scoring uses only density maps (exp > class > mc). Input structures are
never loaded. ``moving_coords`` (LDPS) is used only to write the final transform
into alignment candidates; FTMatch rotation may seed the euler refine grid but
does not enter the overlap score.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from emmatch.pipeline.ftmatch_align import AlignmentCandidate, AlignmentResult
from emmatch.pipeline.map_overlap_batch import (
    MapOverlapBatchScorer,
    batch_euler_centroid_transforms,
    cuda_available,
)
from emmatch.pipeline.map_pose_rerank import (
    _candidate_with_transform,
    _discrete_symmetry_matrices,
    _load_map_grid,
    _map_centroid_angstrom,
    _score_pose_from_maps,
    _translation_from_map_centroids,
)
from emmatch.pipeline.transforms import RigidTransform, matrix_to_euler_zyx


_COARSE_ANGLE_STEP = 30.0
_REFINE_ANGLE_STEP = 5.0
_REFINE_WINDOW = 20.0
_REFINE_TOPN = 5
_TRANSLATION_REFINE_STEP = 4.0
_TRANSLATION_REFINE_WINDOW = 12.0
_LARGE_TRANSLATION_STEP = 6.0
_LARGE_TRANSLATION_WINDOW = 48.0
_TOP_EULER_FOR_LARGE_T = 8
_FINE_TRANSLATION_TOPN = 128
_FINE_REFINE_TOPN = 16
_FINE_REFINE_WINDOW = 8.0
_FINE_REFINE_STEP = 1.0
_COARSE_SAMPLE_STRIDE = 4
_FINAL_SAMPLE_STRIDE = 4
_CUDA_BATCH_SIZE = 256
_SPREAD_T_MIN = 50.0
_SCORE_TIE_MARGIN = 0.05
_COARSE_SPREAD_TOPN = 48
_LARGE_MAP_VOXELS = 80_000_000


def _map_voxel_count(grid) -> int:
    nz, ny, nx = grid.data.shape
    return int(nz * ny * nx)


def _translation_norm(translation: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(translation, dtype=np.float64).reshape(3)))


def _maybe_update_spread(
    score: float,
    tf: RigidTransform,
    euler: np.ndarray,
    source: str,
    *,
    spread_score: float,
    spread_tf: RigidTransform,
    spread_euler: np.ndarray,
    spread_source: str,
) -> tuple[float, RigidTransform, np.ndarray, str]:
    if _translation_norm(tf.translation) >= _SPREAD_T_MIN and score > spread_score + 1e-6:
        spread_score = float(score)
        spread_tf = tf
        spread_euler = euler
        spread_source = source
    return spread_score, spread_tf, spread_euler, spread_source


def _maybe_update_best(
    score: float,
    tf: RigidTransform,
    euler: np.ndarray,
    source: str,
    *,
    best_score: float,
    best_tf: RigidTransform,
    best_euler: np.ndarray,
    chosen_source: str,
    spread_score: float,
    spread_tf: RigidTransform,
    spread_euler: np.ndarray,
    spread_source: str,
) -> tuple[float, RigidTransform, np.ndarray, str, float, RigidTransform, np.ndarray, str]:
    if score > best_score + 1e-6:
        best_score = float(score)
        best_tf = tf
        best_euler = euler
        chosen_source = source
    if _translation_norm(tf.translation) >= _SPREAD_T_MIN and score > spread_score + 1e-6:
        spread_score = float(score)
        spread_tf = tf
        spread_euler = euler
        spread_source = source
    return (
        best_score,
        best_tf,
        best_euler,
        chosen_source,
        spread_score,
        spread_tf,
        spread_euler,
        spread_source,
    )


def _prefer_spread_branch(
    best_score: float,
    best_tf: RigidTransform,
    best_euler: np.ndarray,
    chosen_source: str,
    spread_score: float,
    spread_tf: RigidTransform,
    spread_euler: np.ndarray,
    spread_source: str,
) -> tuple[float, RigidTransform, np.ndarray, str]:
    if (
        _translation_norm(best_tf.translation) < _SPREAD_T_MIN
        and spread_score >= best_score - _SCORE_TIE_MARGIN
        and _translation_norm(spread_tf.translation) >= _SPREAD_T_MIN
    ):
        print(
            "# [MapGlobalSearch] spread branch selected "
            f"compact={best_score:.6f}|T|={_translation_norm(best_tf.translation):.1f} "
            f"spread={spread_score:.6f}|T|={_translation_norm(spread_tf.translation):.1f}"
        )
        return spread_score, spread_tf, spread_euler, spread_source
    return best_score, best_tf, best_euler, chosen_source


@dataclass
class MapGlobalSearchResult:
    alignment: AlignmentResult
    applied: bool
    baseline_score: float
    best_score: float
    score_source: str
    chosen_source: str
    report_path: str | None


def _euler_grid_array(step_deg: float) -> np.ndarray:
    step = float(step_deg)
    vals = np.arange(0.0, 360.0, step, dtype=np.float64)
    phi, the, psi = np.meshgrid(vals, vals, vals, indexing="ij")
    return np.stack([phi.ravel(), the.ravel(), psi.ravel()], axis=1)


def _refine_eulers_array(seed_euler_deg: np.ndarray, *, window: float, step: float) -> np.ndarray:
    seed = np.asarray(seed_euler_deg, dtype=np.float64).reshape(3)
    win = float(window)
    st = float(step)
    offsets = np.arange(-win, win + st, st, dtype=np.float64)
    out: list[np.ndarray] = []
    seen: set[tuple[int, int, int]] = set()
    for d1 in offsets:
        for d2 in offsets:
            for d3 in offsets:
                euler = (seed + np.array([d1, d2, d3], dtype=np.float64)) % 360.0
                key = tuple(int(round(v)) % 360 for v in euler)
                if key in seen:
                    continue
                seen.add(key)
                out.append(euler)
    if not out:
        return np.empty((0, 3), dtype=np.float64)
    return np.stack(out, axis=0)


def _transform_with_centroid_translation(
    rotation: np.ndarray,
    *,
    fixed_centroid: np.ndarray,
    moving_centroid: np.ndarray,
) -> RigidTransform:
    return RigidTransform(
        rotation=np.asarray(rotation, dtype=np.float64).reshape(3, 3),
        translation=_translation_from_map_centroids(rotation, fixed_centroid, moving_centroid),
    )


def _euler_seed_from_rotation(rotation: np.ndarray) -> np.ndarray:
    return np.rad2deg(matrix_to_euler_zyx(np.asarray(rotation, dtype=np.float64).reshape(3, 3))) % 360.0


def _rotation_angle_deg(rotation_a: np.ndarray, rotation_b: np.ndarray) -> float:
    ra = np.asarray(rotation_a, dtype=np.float64).reshape(3, 3)
    rb = np.asarray(rotation_b, dtype=np.float64).reshape(3, 3)
    rel = ra.T @ rb
    cos_angle = float(np.clip((np.trace(rel) - 1.0) * 0.5, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_angle)))


def _axis_aligned_seeds(step_deg: float) -> np.ndarray:
    step = float(step_deg)
    vals = np.arange(0.0, 360.0, step, dtype=np.float64)
    seeds: list[np.ndarray] = []
    for v in vals:
        seeds.append(np.array([v, 0.0, 0.0], dtype=np.float64))
        seeds.append(np.array([0.0, v, 0.0], dtype=np.float64))
        seeds.append(np.array([0.0, 0.0, v], dtype=np.float64))
    return np.stack(seeds, axis=0)


def _collect_refine_seed_eulers(
    coarse_eulers: np.ndarray,
    coarse_scores: np.ndarray,
    baseline_rotation: np.ndarray,
) -> np.ndarray:
    order = np.argsort(coarse_scores)[::-1]
    top = coarse_eulers[order[: max(_REFINE_TOPN, 1)]]
    seeds: list[np.ndarray] = [row for row in top]
    seeds.extend([row for row in _axis_aligned_seeds(_COARSE_ANGLE_STEP)])
    seeds.append(_euler_seed_from_rotation(baseline_rotation))
    for _, sym_rot in _discrete_symmetry_matrices():
        r_new = sym_rot @ np.asarray(baseline_rotation, dtype=np.float64).reshape(3, 3)
        seeds.append(_euler_seed_from_rotation(r_new))

    out: list[np.ndarray] = []
    seen: set[tuple[int, int, int]] = set()
    for seed in seeds:
        key = tuple(int(round(float(v))) % 360 for v in seed)
        if key in seen:
            continue
        seen.add(key)
        refine = _refine_eulers_array(seed, window=_REFINE_WINDOW, step=_REFINE_ANGLE_STEP)
        for row in refine:
            rkey = tuple(int(round(float(v))) % 360 for v in row)
            if rkey in seen:
                continue
            seen.add(rkey)
            out.append(row)
    if not out:
        return np.empty((0, 3), dtype=np.float64)
    return np.stack(out, axis=0)


def _pick_scoring_maps(
    *,
    mc_fixed,
    mc_moving,
    class_fixed,
    class_moving,
    exp_fixed,
    exp_moving,
    final: bool,
):
    """Score priority: exp > class > mc (same at coarse and fine stages)."""
    stride = _FINAL_SAMPLE_STRIDE if final else _COARSE_SAMPLE_STRIDE
    if exp_fixed is not None and exp_moving is not None:
        return exp_fixed, exp_moving, "exp_overlap", stride
    if class_fixed is not None and class_moving is not None:
        return class_fixed, class_moving, "class_overlap", _COARSE_SAMPLE_STRIDE
    return mc_fixed, mc_moving, "mc_overlap", _COARSE_SAMPLE_STRIDE


def _batch_score_eulers(
    eulers: np.ndarray,
    *,
    fixed_centroid: np.ndarray,
    moving_centroid: np.ndarray,
    scorer: MapOverlapBatchScorer,
) -> np.ndarray:
    if eulers.shape[0] == 0:
        return np.empty((0,), dtype=np.float64)
    rotations, translations = batch_euler_centroid_transforms(
        eulers,
        fixed_centroid=fixed_centroid,
        moving_centroid=moving_centroid,
    )
    n = int(eulers.shape[0])
    scores = np.empty((n,), dtype=np.float64)
    for start in range(0, n, _CUDA_BATCH_SIZE):
        end = min(n, start + _CUDA_BATCH_SIZE)
        scores[start:end] = scorer.score_batch(rotations[start:end], translations[start:end])
    return scores


def _refine_translation_batch(
    rotation: np.ndarray,
    initial_translation: np.ndarray,
    *,
    scorer: MapOverlapBatchScorer,
    step: float | None = None,
    window: float | None = None,
) -> tuple[RigidTransform, float]:
    r = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    t0 = np.asarray(initial_translation, dtype=np.float64).reshape(3)
    step = float(_TRANSLATION_REFINE_STEP if step is None else step)
    win = float(_TRANSLATION_REFINE_WINDOW if window is None else window)
    offsets = np.arange(-win, win + step, step, dtype=np.float64)
    grid = np.stack(np.meshgrid(offsets, offsets, offsets, indexing="ij"), axis=-1).reshape(-1, 3)
    grid = grid[np.any(grid != 0.0, axis=1)]
    translations = t0[None, :] + grid
    rotations = np.broadcast_to(r[None, :, :], (translations.shape[0], 3, 3)).copy()
    scores = scorer.score_batch(rotations, translations)

    best_idx = int(np.argmax(scores))
    best_score = float(scores[best_idx])
    best_tf = RigidTransform(rotation=r, translation=translations[best_idx])
    base_score = float(
        scorer.score_batch(r[None, :, :], t0[None, :])[0]
    )
    if best_score <= base_score + 1e-6:
        return RigidTransform(rotation=r, translation=t0.copy()), base_score
    return best_tf, best_score


def global_map_pose_search(
    *,
    alignment: AlignmentResult,
    moving_mc_map: str | None,
    fixed_mc_map: str | None,
    apix: float,
    moving_coords: np.ndarray,
    match_dir: str | None = None,
    moving_class_map: str | None = None,
    fixed_class_map: str | None = None,
    moving_exp_map: str | None = None,
    fixed_exp_map: str | None = None,
) -> MapGlobalSearchResult | None:
    if moving_mc_map is None or fixed_mc_map is None:
        print("# [MapGlobalSearch] skipped: mc maps unavailable")
        return None

    if moving_exp_map is None or fixed_exp_map is None:
        print(
            "# [MapGlobalSearch] WARNING: exp maps unavailable; "
            "global search needs exp maps for pseudo-symmetric cases (use -i1e/-i2e)"
        )

    mc_fixed = _load_map_grid(str(fixed_mc_map), apix=float(apix))
    mc_moving = _load_map_grid(str(moving_mc_map), apix=float(apix))
    class_fixed = _load_map_grid(str(fixed_class_map), apix=float(apix)) if fixed_class_map else None
    class_moving = _load_map_grid(str(moving_class_map), apix=float(apix)) if moving_class_map else None
    exp_fixed = _load_map_grid(str(fixed_exp_map), apix=float(apix)) if fixed_exp_map else None
    exp_moving = _load_map_grid(str(moving_exp_map), apix=float(apix)) if moving_exp_map else None

    ref_grid = exp_fixed or class_fixed or mc_fixed
    map_voxels = _map_voxel_count(ref_grid)
    large_map_mode = map_voxels >= _LARGE_MAP_VOXELS
    coarse_spread_topn = _COARSE_SPREAD_TOPN
    fine_translation_topn = _FINE_TRANSLATION_TOPN
    large_t_step = _LARGE_TRANSLATION_STEP
    large_t_window = _LARGE_TRANSLATION_WINDOW
    axis_branch_refine = True
    if large_map_mode:
        fine_translation_topn = 8
        large_t_step = 12.0
        large_t_window = 36.0
        axis_branch_refine = False
        print(f"# [MapGlobalSearch] large_map_mode voxels={map_voxels} axis_branch=False")

    if exp_fixed is not None and exp_moving is not None:
        fixed_centroid = _map_centroid_angstrom(exp_fixed)
        moving_centroid = _map_centroid_angstrom(exp_moving)
    else:
        fixed_centroid = _map_centroid_angstrom(mc_fixed)
        moving_centroid = _map_centroid_angstrom(mc_moving)

    use_cuda = cuda_available()
    coarse_fixed, coarse_moving, coarse_source, coarse_stride = _pick_scoring_maps(
        mc_fixed=mc_fixed,
        mc_moving=mc_moving,
        class_fixed=class_fixed,
        class_moving=class_moving,
        exp_fixed=exp_fixed,
        exp_moving=exp_moving,
        final=False,
    )
    final_fixed, final_moving, final_source, final_stride = _pick_scoring_maps(
        mc_fixed=mc_fixed,
        mc_moving=mc_moving,
        class_fixed=class_fixed,
        class_moving=class_moving,
        exp_fixed=exp_fixed,
        exp_moving=exp_moving,
        final=True,
    )
    if large_map_mode:
        final_stride = max(final_stride, 8)
    coarse_scorer = MapOverlapBatchScorer(
        coarse_fixed,
        coarse_moving,
        sample_stride=coarse_stride,
        use_cuda=use_cuda,
    )
    final_scorer = MapOverlapBatchScorer(
        final_fixed,
        final_moving,
        sample_stride=final_stride,
        use_cuda=use_cuda,
    )
    print(
        "# [MapGlobalSearch] "
        f"map_only=True cuda={use_cuda} coarse_backend={coarse_scorer.backend} "
        f"final_backend={final_scorer.backend}"
    )

    baseline = alignment.best
    baseline_tf = _transform_with_centroid_translation(
        baseline.transform.rotation,
        fixed_centroid=fixed_centroid,
        moving_centroid=moving_centroid,
    )
    baseline_score, baseline_source = _score_pose_from_maps(
        baseline_tf,
        mc_fixed=mc_fixed,
        mc_moving=mc_moving,
        class_fixed=class_fixed,
        class_moving=class_moving,
        exp_fixed=exp_fixed,
        exp_moving=exp_moving,
    )

    coarse_eulers = _euler_grid_array(_COARSE_ANGLE_STEP)
    print(f"# [MapGlobalSearch] coarse grid n={coarse_eulers.shape[0]} step={_COARSE_ANGLE_STEP}")
    coarse_scores = _batch_score_eulers(
        coarse_eulers,
        fixed_centroid=fixed_centroid,
        moving_centroid=moving_centroid,
        scorer=coarse_scorer,
    )

    refine_eulers = _collect_refine_seed_eulers(
        coarse_eulers,
        coarse_scores,
        baseline.transform.rotation,
    )
    print(f"# [MapGlobalSearch] refine grid n={refine_eulers.shape[0]}")

    best_score = float(baseline_score)
    best_source = str(baseline_source)
    best_tf = baseline_tf
    best_euler = _euler_seed_from_rotation(baseline_tf.rotation)
    chosen_source = "ftmatch_centroid"
    spread_score = float(baseline_score)
    spread_tf = baseline_tf
    spread_euler = best_euler.copy()
    spread_source = "ftmatch_centroid"

    coarse_rots, coarse_trans = batch_euler_centroid_transforms(
        coarse_eulers,
        fixed_centroid=fixed_centroid,
        moving_centroid=moving_centroid,
    )
    large_mask = np.linalg.norm(coarse_trans, axis=1) >= _SPREAD_T_MIN
    if np.any(large_mask):
        large_idx = np.where(large_mask)[0]
        top_large = large_idx[np.argsort(coarse_scores[large_idx])[-max(coarse_spread_topn, 1) :]]
        print(
            f"# [MapGlobalSearch] coarse spread sweep n={top_large.shape[0]} "
            f"|T|>={_SPREAD_T_MIN}"
        )
        for idx in top_large:
            tf_i, score_i = _refine_translation_batch(
                coarse_rots[int(idx)],
                coarse_trans[int(idx)],
                scorer=final_scorer,
            )
            spread_score, spread_tf, spread_euler, spread_source = _maybe_update_spread(
                score_i,
                tf_i,
                coarse_eulers[int(idx)],
                "coarse_spread_translation",
                spread_score=spread_score,
                spread_tf=spread_tf,
                spread_euler=spread_euler,
                spread_source=spread_source,
            )

    final_pool = np.vstack([coarse_eulers, refine_eulers])
    print(f"# [MapGlobalSearch] final exp pool n={final_pool.shape[0]}")
    final_rots, final_trans = batch_euler_centroid_transforms(
        final_pool,
        fixed_centroid=fixed_centroid,
        moving_centroid=moving_centroid,
    )
    n_pool = int(final_pool.shape[0])
    final_scores = np.empty((n_pool,), dtype=np.float64)
    for start in range(0, n_pool, _CUDA_BATCH_SIZE):
        end = min(n_pool, start + _CUDA_BATCH_SIZE)
        final_scores[start:end] = final_scorer.score_batch(final_rots[start:end], final_trans[start:end])

    best_idx = int(np.argmax(final_scores))
    if float(final_scores[best_idx]) > best_score + 1e-6:
        best_score = float(final_scores[best_idx])
        best_source = final_source
        best_euler = final_pool[best_idx]
        best_tf = RigidTransform(rotation=final_rots[best_idx], translation=final_trans[best_idx])
        chosen_source = "global_refined" if best_idx >= coarse_eulers.shape[0] else "global_coarse"

    # Large-window translation search for top euler poses (centroid T often misses FTMatch-like offset).
    if int(final_pool.shape[0]) > 0:
        top_t_idx = np.argsort(final_scores)[::-1][: max(_TOP_EULER_FOR_LARGE_T, 1)]
        print(
            f"# [MapGlobalSearch] large-T search topn={top_t_idx.shape[0]} "
            f"window={large_t_window} step={large_t_step}"
        )
        for idx in top_t_idx:
            r_i = final_rots[int(idx)]
            t_seed = final_trans[int(idx)]
            for t_center in (t_seed, baseline.transform.translation):
                tf_i, score_i = _refine_translation_batch(
                    r_i,
                    t_center,
                    scorer=final_scorer,
                    step=large_t_step,
                    window=large_t_window,
                )
                if score_i > best_score + 1e-6:
                    best_score = float(score_i)
                    best_source = final_source
                    best_tf = tf_i
                    best_euler = final_pool[int(idx)]
                    chosen_source = "global_large_translation"

    fine_order = np.argsort(final_scores)[::-1][: max(_FINE_REFINE_TOPN, 1)]
    fine_seed_eulers: list[np.ndarray] = [row for row in final_pool[fine_order]]
    fine_eulers: list[np.ndarray] = []
    fine_seen: set[tuple[int, int, int]] = set()
    for seed in fine_seed_eulers:
        for cand in _refine_eulers_array(seed, window=_FINE_REFINE_WINDOW, step=_FINE_REFINE_STEP):
            key = tuple(int(round(float(v))) % 360 for v in cand)
            if key in fine_seen:
                continue
            fine_seen.add(key)
            fine_eulers.append(cand)
    if fine_eulers:
        fine_eulers_arr = np.stack(fine_eulers, axis=0)
        fine_scorer = final_scorer
        if large_map_mode:
            fine_scorer = MapOverlapBatchScorer(
                final_fixed,
                final_moving,
                sample_stride=4,
                use_cuda=use_cuda,
            )
            print("# [MapGlobalSearch] large_map fine grid uses stride=4 scorer")
        print(f"# [MapGlobalSearch] fine refine grid n={fine_eulers_arr.shape[0]}")
        fine_rots, fine_trans = batch_euler_centroid_transforms(
            fine_eulers_arr,
            fixed_centroid=fixed_centroid,
            moving_centroid=moving_centroid,
        )
        n_fine = int(fine_eulers_arr.shape[0])
        fine_scores = np.empty((n_fine,), dtype=np.float64)
        for start in range(0, n_fine, _CUDA_BATCH_SIZE):
            end = min(n_fine, start + _CUDA_BATCH_SIZE)
            fine_scores[start:end] = fine_scorer.score_batch(fine_rots[start:end], fine_trans[start:end])
        fine_idx = int(np.argmax(fine_scores))
        if float(fine_scores[fine_idx]) > best_score + 1e-6:
            best_score = float(fine_scores[fine_idx])
            best_source = final_source
            best_euler = fine_eulers_arr[fine_idx]
            best_tf = RigidTransform(rotation=fine_rots[fine_idx], translation=fine_trans[fine_idx])
            chosen_source = "global_fine_refined"
        top_fine = np.argsort(fine_scores)[::-1][: max(fine_translation_topn, 1)]
        for idx in top_fine:
            tf_i, score_i = _refine_translation_batch(
                fine_rots[int(idx)],
                fine_trans[int(idx)],
                scorer=fine_scorer,
                step=large_t_step,
                window=large_t_window,
            )
            if score_i > best_score + 1e-6:
                best_score = float(score_i)
                best_source = final_source
                best_tf = tf_i
                best_euler = fine_eulers_arr[int(idx)]
                chosen_source = "global_fine_large_translation"

        # Per axis-aligned branch (skipped on very large maps for runtime).
        if axis_branch_refine:
            for axis_seed in _axis_aligned_seeds(_COARSE_ANGLE_STEP):
                branch_fine = _refine_eulers_array(
                    axis_seed,
                    window=_FINE_REFINE_WINDOW,
                    step=_FINE_REFINE_STEP,
                )
                if branch_fine.shape[0] == 0:
                    continue
                branch_rots, branch_trans = batch_euler_centroid_transforms(
                    branch_fine,
                    fixed_centroid=fixed_centroid,
                    moving_centroid=moving_centroid,
                )
                branch_scores = final_scorer.score_batch(branch_rots, branch_trans)
                branch_idx = int(np.argmax(branch_scores))
                tf_i, score_i = _refine_translation_batch(
                    branch_rots[branch_idx],
                    branch_trans[branch_idx],
                    scorer=final_scorer,
                )
                (
                    best_score,
                    best_tf,
                    best_euler,
                    chosen_source,
                    spread_score,
                    spread_tf,
                    spread_euler,
                    spread_source,
                ) = _maybe_update_best(
                    score_i,
                    tf_i,
                    branch_fine[branch_idx],
                    "global_axis_fine_translation",
                    best_score=best_score,
                    best_tf=best_tf,
                    best_euler=best_euler,
                    chosen_source=chosen_source,
                    spread_score=spread_score,
                    spread_tf=spread_tf,
                    spread_euler=spread_euler,
                    spread_source=spread_source,
                )
                best_source = final_source

    best_tf, trans_score = _refine_translation_batch(
        best_tf.rotation,
        best_tf.translation,
        scorer=final_scorer,
    )
    if trans_score > best_score + 1e-6:
        best_score = trans_score
        best_source = final_source
        chosen_source = "translation_refined"
        if _translation_norm(best_tf.translation) >= _SPREAD_T_MIN:
            spread_score = float(best_score)
            spread_tf = best_tf
            best_euler = _euler_seed_from_rotation(best_tf.rotation)
            spread_euler = best_euler.copy()
            spread_source = chosen_source

    best_score, best_tf, best_euler, chosen_source = _prefer_spread_branch(
        best_score,
        best_tf,
        best_euler,
        chosen_source,
        spread_score,
        spread_tf,
        spread_euler,
        spread_source,
    )

    applied = (
        best_score > baseline_score + 1e-6
        or not np.allclose(best_tf.rotation, baseline_tf.rotation, atol=1e-5)
        or not np.allclose(best_tf.translation, baseline_tf.translation, atol=1e-3)
    )

    new_candidates = list(alignment.candidates)
    if applied:
        updated = _candidate_with_transform(baseline, best_tf, moving_coords)
        updated = AlignmentCandidate(
            rank=1,
            solution6=updated.solution6,
            base_score=updated.base_score,
            base_score_z=updated.base_score_z,
            label_penalty=updated.label_penalty,
            mismatch_ratio=updated.mismatch_ratio,
            ranking_score=updated.ranking_score,
            transformed_moving=updated.transformed_moving,
            transform=updated.transform,
        )
        rest = [c for c in new_candidates if c.rank != 1]
        new_candidates = [updated] + rest
        for i, cand in enumerate(new_candidates):
            new_candidates[i] = AlignmentCandidate(
                rank=i + 1,
                solution6=cand.solution6,
                base_score=cand.base_score,
                base_score_z=cand.base_score_z,
                label_penalty=cand.label_penalty,
                mismatch_ratio=cand.mismatch_ratio,
                ranking_score=cand.ranking_score,
                transformed_moving=cand.transformed_moving,
                transform=cand.transform,
            )

    new_alignment = AlignmentResult(
        candidates=new_candidates,
        moving_centroid=alignment.moving_centroid,
        fixed_centroid=alignment.fixed_centroid,
        mean_score=alignment.mean_score,
        std_score=alignment.std_score,
        class_guidance_active=alignment.class_guidance_active,
    )

    report_path = None
    if match_dir is not None:
        report_path = str(Path(match_dir) / "map_global_search.json")
        euler_out = matrix_to_euler_zyx(new_alignment.best.transform.rotation)
        payload = {
            "map_only": True,
            "applied": applied,
            "baseline_score": float(baseline_score),
            "baseline_score_source": baseline_source,
            "baseline_translation_rule": "t = fixed_centroid - R @ moving_centroid",
            "best_score": float(best_score),
            "best_score_source": best_source,
            "coarse_backend": coarse_scorer.backend,
            "final_backend": final_scorer.backend,
            "coarse_angle_step_deg": _COARSE_ANGLE_STEP,
            "refine_angle_step_deg": _REFINE_ANGLE_STEP,
            "refine_window_deg": _REFINE_WINDOW,
            "fine_refine_topn": _FINE_REFINE_TOPN,
            "fine_refine_window_deg": _FINE_REFINE_WINDOW,
            "fine_refine_step_deg": _FINE_REFINE_STEP,
            "translation_refine_step_angstrom": _TRANSLATION_REFINE_STEP,
            "translation_refine_window_angstrom": _TRANSLATION_REFINE_WINDOW,
            "moving_mc_map": moving_mc_map,
            "fixed_mc_map": fixed_mc_map,
            "moving_class_map": moving_class_map,
            "fixed_class_map": fixed_class_map,
            "moving_exp_map": moving_exp_map,
            "fixed_exp_map": fixed_exp_map,
            "fixed_map_centroid_angstrom": [float(v) for v in fixed_centroid],
            "moving_map_centroid_angstrom": [float(v) for v in moving_centroid],
            "translation_rule": "t = fixed_centroid - R @ moving_centroid",
            "chosen_source": chosen_source,
            "chosen_euler_deg": [float(v) for v in best_euler],
            "best_euler_zyx_deg": [float(v) for v in np.rad2deg(euler_out)],
            "best_translation": [float(v) for v in new_alignment.best.transform.translation],
        }
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")

    print(
        "# [MapGlobalSearch] "
        f"baseline={baseline_score:.6f}({baseline_source}) "
        f"best={best_score:.6f}({best_source}) applied={applied}"
    )
    return MapGlobalSearchResult(
        alignment=new_alignment,
        applied=applied,
        baseline_score=float(baseline_score),
        best_score=float(best_score),
        score_source=best_source,
        chosen_source=chosen_source,
        report_path=report_path,
    )
