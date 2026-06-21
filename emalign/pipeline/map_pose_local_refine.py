"""Local map-pose refinement (dense translation + euler grid) with CUDA batch scoring.

Scoring uses only density maps (exp > class > mc). Input structures are not read.
``moving_coords`` (LDPS) is used only to materialize the refined transform for output.
No SciPy optimizers are used in this stage.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from emalign.pipeline.ftmatch_align import AlignmentCandidate, AlignmentResult
from emalign.pipeline.map_overlap_batch import MapOverlapBatchScorer, batch_euler_deg_to_rotations, cuda_available
from emalign.pipeline.map_pose_rerank import (
    _candidate_with_transform,
    _load_map_grid,
    _score_pose_from_maps,
)
from emalign.pipeline.transforms import RigidTransform, matrix_to_euler_zyx


_TRANSLATION_GRID_STEP = 1.0
_TRANSLATION_GRID_WINDOW = 8.0
_EULER_GRID_STEP = 0.5
_EULER_GRID_WINDOW = 2.0
_FINAL_SAMPLE_STRIDE = 4
_POWELL_XTOL = 0.25
_POWELL_MAX_EVAL = 800


@dataclass
class MapPoseLocalRefineResult:
    alignment: AlignmentResult
    applied: bool
    baseline_score: float
    best_score: float
    score_source: str
    chosen_source: str
    report_path: str | None


def _pick_final_maps(
    *,
    mc_fixed,
    mc_moving,
    class_fixed,
    class_moving,
    exp_fixed,
    exp_moving,
):
    if exp_fixed is not None and exp_moving is not None:
        return exp_fixed, exp_moving, "exp_overlap"
    if class_fixed is not None and class_moving is not None:
        return class_fixed, class_moving, "class_overlap"
    return mc_fixed, mc_moving, "mc_overlap"


def _score_transform(scorer: MapOverlapBatchScorer, transform: RigidTransform) -> float:
    return float(
        scorer.score_batch(
            transform.rotation[None, :, :],
            transform.translation[None, :],
        )[0]
    )


def _refine_translation_dense(
    transform: RigidTransform,
    *,
    scorer: MapOverlapBatchScorer,
) -> tuple[RigidTransform, float]:
    r = np.asarray(transform.rotation, dtype=np.float64).reshape(3, 3)
    t0 = np.asarray(transform.translation, dtype=np.float64).reshape(3)
    step = float(_TRANSLATION_GRID_STEP)
    win = float(_TRANSLATION_GRID_WINDOW)
    offsets = np.arange(-win, win + step, step, dtype=np.float64)
    grid = np.stack(np.meshgrid(offsets, offsets, offsets, indexing="ij"), axis=-1).reshape(-1, 3)
    translations = t0[None, :] + grid
    rotations = np.broadcast_to(r[None, :, :], (translations.shape[0], 3, 3)).copy()
    scores = scorer.score_batch(rotations, translations)
    best_idx = int(np.argmax(scores))
    best_score = float(scores[best_idx])
    base_score = _score_transform(scorer, transform)
    if best_score <= base_score + 1e-6:
        return transform, base_score
    return RigidTransform(rotation=r, translation=translations[best_idx]), best_score


def _refine_euler_dense(
    transform: RigidTransform,
    *,
    scorer: MapOverlapBatchScorer,
    euler_window: float | None = None,
) -> tuple[RigidTransform, float]:
    euler_deg = np.rad2deg(matrix_to_euler_zyx(transform.rotation)) % 360.0
    t = np.asarray(transform.translation, dtype=np.float64).reshape(3)
    step = float(_EULER_GRID_STEP)
    win = float(_EULER_GRID_WINDOW if euler_window is None else euler_window)
    offsets = np.arange(-win, win + step, step, dtype=np.float64)
    grid = np.stack(np.meshgrid(offsets, offsets, offsets, indexing="ij"), axis=-1).reshape(-1, 3)
    eulers = (euler_deg[None, :] + grid) % 360.0
    rotations = batch_euler_deg_to_rotations(eulers)
    translations = np.broadcast_to(t[None, :], (rotations.shape[0], 3)).copy()
    scores = scorer.score_batch(rotations, translations)
    best_idx = int(np.argmax(scores))
    best_score = float(scores[best_idx])
    base_score = _score_transform(scorer, transform)
    if best_score <= base_score + 1e-6:
        return transform, base_score
    return RigidTransform(rotation=rotations[best_idx], translation=t.copy()), best_score


def _refine_powell(
    transform: RigidTransform,
    *,
    scorer: MapOverlapBatchScorer,
    euler_window: float = 20.0,
    translation_window: float = 12.0,
) -> tuple[RigidTransform, float, int]:
    from scipy.optimize import minimize

    euler_deg = np.rad2deg(matrix_to_euler_zyx(transform.rotation)) % 360.0
    t0 = np.asarray(transform.translation, dtype=np.float64).reshape(3)
    eval_count = 0

    def objective(delta: np.ndarray) -> float:
        nonlocal eval_count
        eval_count += 1
        euler = np.mod(euler_deg + delta[:3], 360.0)
        t = t0 + delta[3:6]
        rot = batch_euler_deg_to_rotations(euler[None, :])[0]
        return -float(scorer.score_batch(rot[None, :, :], t[None, :])[0])

    x0 = np.zeros(6, dtype=np.float64)
    result = minimize(
        objective,
        x0,
        method="Powell",
        options={"xtol": _POWELL_XTOL, "ftol": 1e-4, "maxfev": _POWELL_MAX_EVAL},
    )
    euler_best = np.mod(euler_deg + result.x[:3], 360.0)
    t_best = t0 + result.x[3:6]
    rot_best = batch_euler_deg_to_rotations(euler_best[None, :])[0]
    best_score = -float(result.fun)
    base_score = _score_transform(scorer, transform)
    if best_score <= base_score + 1e-6:
        return transform, base_score, eval_count
    return RigidTransform(rotation=rot_best, translation=t_best), best_score, eval_count


def local_refine_map_pose(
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
) -> MapPoseLocalRefineResult | None:
    if moving_mc_map is None or fixed_mc_map is None:
        print("# [MapPoseLocalRefine] skipped: mc maps unavailable")
        return None

    mc_fixed = _load_map_grid(str(fixed_mc_map), apix=float(apix))
    mc_moving = _load_map_grid(str(moving_mc_map), apix=float(apix))
    class_fixed = _load_map_grid(str(fixed_class_map), apix=float(apix)) if fixed_class_map else None
    class_moving = _load_map_grid(str(moving_class_map), apix=float(apix)) if moving_class_map else None
    exp_fixed = _load_map_grid(str(fixed_exp_map), apix=float(apix)) if fixed_exp_map else None
    exp_moving = _load_map_grid(str(moving_exp_map), apix=float(apix)) if moving_exp_map else None

    final_fixed, final_moving, final_source = _pick_final_maps(
        mc_fixed=mc_fixed,
        mc_moving=mc_moving,
        class_fixed=class_fixed,
        class_moving=class_moving,
        exp_fixed=exp_fixed,
        exp_moving=exp_moving,
    )
    use_cuda = cuda_available()
    sample_stride = _FINAL_SAMPLE_STRIDE
    scorer = MapOverlapBatchScorer(
        final_fixed,
        final_moving,
        sample_stride=sample_stride,
        use_cuda=use_cuda,
    )
    print(f"# [MapPoseLocalRefine] map_only=True cuda={use_cuda} backend={scorer.backend}")

    baseline = alignment.best
    baseline_score, baseline_source = _score_pose_from_maps(
        baseline.transform,
        mc_fixed=mc_fixed,
        mc_moving=mc_moving,
        class_fixed=class_fixed,
        class_moving=class_moving,
        exp_fixed=exp_fixed,
        exp_moving=exp_moving,
    )

    best_tf = baseline.transform
    best_score = float(baseline_score)
    chosen_source = "ftmatch"

    best_tf, trans_score = _refine_translation_dense(best_tf, scorer=scorer)
    if trans_score > best_score + 1e-6:
        best_score = trans_score
        chosen_source = "translation_dense"

    best_tf, euler_score = _refine_euler_dense(best_tf, scorer=scorer)
    if euler_score > best_score + 1e-6:
        best_score = euler_score
        chosen_source = "euler_dense"

    best_tf, trans_score = _refine_translation_dense(best_tf, scorer=scorer)
    if trans_score > best_score + 1e-6:
        best_score = trans_score
        chosen_source = "translation_dense_final"

    best_tf, powell_score, powell_eval_count = _refine_powell(best_tf, scorer=scorer)
    if powell_score > best_score + 1e-6:
        best_score = powell_score
        chosen_source = "powell"

    applied = (
        best_score > baseline_score + 1e-6
        or not np.allclose(best_tf.rotation, baseline.transform.rotation, atol=1e-5)
        or not np.allclose(best_tf.translation, baseline.transform.translation, atol=1e-3)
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
        report_path = str(Path(match_dir) / "map_pose_local_refine.json")
        euler_out = matrix_to_euler_zyx(new_alignment.best.transform.rotation)
        payload = {
            "map_only": True,
            "applied": applied,
            "baseline_score": float(baseline_score),
            "baseline_score_source": baseline_source,
            "best_score": float(best_score),
            "best_score_source": final_source,
            "backend": scorer.backend,
            "translation_grid_step_angstrom": _TRANSLATION_GRID_STEP,
            "translation_grid_window_angstrom": _TRANSLATION_GRID_WINDOW,
            "euler_grid_step_deg": _EULER_GRID_STEP,
            "euler_grid_window_deg": _EULER_GRID_WINDOW,
            "powell_xtol_deg_or_angstrom": _POWELL_XTOL,
            "powell_eval_count": int(powell_eval_count),
            "chosen_source": chosen_source,
            "best_euler_zyx_deg": [float(v) for v in np.rad2deg(euler_out)],
            "best_translation": [float(v) for v in new_alignment.best.transform.translation],
        }
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")

    print(
        "# [MapPoseLocalRefine] "
        f"baseline={baseline_score:.6f} best={best_score:.6f} "
        f"applied={applied} source={chosen_source}"
    )
    return MapPoseLocalRefineResult(
        alignment=new_alignment,
        applied=applied,
        baseline_score=float(baseline_score),
        best_score=float(best_score),
        score_source=final_source,
        chosen_source=chosen_source,
        report_path=report_path,
    )
