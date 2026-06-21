"""Merge mc/exp FTMatch candidate pools with --exp_pose_mix_alpha blending."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np

from emalign.pipeline.ftmatch_align import AlignmentCandidate, AlignmentResult
from emalign.pipeline.map_pose_rerank import _load_map_grid, _score_pose_from_maps
from emalign.pipeline.transforms import RigidTransform


@dataclass
class PoseMixAlphaEstimate:
    alpha: float
    reason: str
    conf_mc: float
    conf_exp: float
    top1_rmsd_angstrom: float
    gap_mc: float
    gap_exp: float
    self_mc: float | None
    self_exp: float | None
    cross_exp_on_mc_top1: float | None
    cross_mc_on_exp_top1: float | None
    alpha_prior: float
    alpha_data: float


@dataclass
class PoseMixInfo:
    alpha: float
    branch: str
    n_candidates_mc: int
    n_candidates_exp: int
    n_merged: int
    chosen_branch: str
    best_z_mc: float | None
    best_z_exp: float | None
    best_final_score: float
    alpha_mode: str = "fixed"
    alpha_reason: str | None = None
    conf_mc: float | None = None
    conf_exp: float | None = None
    top1_rmsd_angstrom: float | None = None
    consistency_lambda: float = 0.0


def _zscore(values: list[float | None]) -> list[float]:
    arr = np.asarray([v if v is not None else np.nan for v in values], dtype=np.float64)
    valid = np.isfinite(arr)
    if not np.any(valid):
        return [0.0 if v is not None else float("nan") for v in values]
    mu = float(np.nanmean(arr[valid]))
    sigma = float(np.nanstd(arr[valid]))
    if sigma <= 1e-12:
        sigma = 1.0
    out: list[float] = []
    for v in values:
        if v is None or not np.isfinite(v):
            out.append(float("nan"))
        else:
            out.append(float((v - mu) / sigma))
    return out


def _transform_key(transform: RigidTransform, *, decimals: int = 2) -> tuple:
    r = np.asarray(transform.rotation, dtype=np.float64).reshape(3, 3)
    t = np.asarray(transform.translation, dtype=np.float64).reshape(3)
    return tuple(np.round(np.r_[r.ravel(), t], decimals=decimals).tolist())


def _normalize_map_score(score: float | None) -> float:
    if score is None or not np.isfinite(score):
        return 0.0
    return float(np.clip(0.5 + 0.5 * float(score), 0.0, 1.0))


def _branch_gap(alignment: AlignmentResult) -> float:
    if len(alignment.candidates) < 2:
        return 0.0
    return max(0.0, float(alignment.candidates[0].base_score_z - alignment.candidates[1].base_score_z))


def _pose_ldps_rmsd(
    transform_a: RigidTransform,
    transform_b: RigidTransform,
    moving_coords: np.ndarray,
) -> float:
    coords = np.asarray(moving_coords, dtype=np.float64).reshape(-1, 3)
    pa = transform_a.apply(coords)
    pb = transform_b.apply(coords)
    return float(np.sqrt(np.mean(np.sum((pa - pb) ** 2, axis=1))))


def _score_mc(transform: RigidTransform, *, mc_fixed, mc_moving, class_fixed, class_moving) -> float | None:
    if mc_fixed is None or mc_moving is None:
        return None
    score, _ = _score_pose_from_maps(
        transform,
        mc_fixed=mc_fixed,
        mc_moving=mc_moving,
        class_fixed=class_fixed,
        class_moving=class_moving,
        exp_fixed=None,
        exp_moving=None,
    )
    return float(score)


def _score_exp(transform: RigidTransform, *, exp_fixed, exp_moving) -> float | None:
    if exp_fixed is None or exp_moving is None:
        return None
    score, _ = _score_pose_from_maps(
        transform,
        mc_fixed=None,
        mc_moving=None,
        class_fixed=None,
        class_moving=None,
        exp_fixed=exp_fixed,
        exp_moving=exp_moving,
    )
    return float(score)


def _load_blend_grids(
    *,
    mc_moving_map: str | None,
    mc_fixed_map: str | None,
    mc_moving_class: str | None,
    mc_fixed_class: str | None,
    exp_moving_map: str | None,
    exp_fixed_map: str | None,
    apix: float,
):
    mc_fixed = _load_map_grid(mc_fixed_map, apix=float(apix)) if mc_fixed_map else None
    mc_moving = _load_map_grid(mc_moving_map, apix=float(apix)) if mc_moving_map else None
    class_fixed = _load_map_grid(mc_fixed_class, apix=float(apix)) if mc_fixed_class else None
    class_moving = _load_map_grid(mc_moving_class, apix=float(apix)) if mc_moving_class else None
    exp_fixed = _load_map_grid(exp_fixed_map, apix=float(apix)) if exp_fixed_map else None
    exp_moving = _load_map_grid(exp_moving_map, apix=float(apix)) if exp_moving_map else None
    return mc_fixed, mc_moving, class_fixed, class_moving, exp_fixed, exp_moving


def estimate_pose_mix_alpha(
    *,
    align_mc: AlignmentResult,
    align_exp: AlignmentResult,
    mc_fixed,
    mc_moving,
    class_fixed,
    class_moving,
    exp_fixed,
    exp_moving,
    ft_moving: np.ndarray,
    resolution1: float,
    resolution2: float,
) -> PoseMixAlphaEstimate:
    """Estimate blend weight from branch gaps and cross-map validation (no GT)."""
    t_mc = align_mc.best.transform
    t_exp = align_exp.best.transform
    self_mc = _score_mc(
        t_mc, mc_fixed=mc_fixed, mc_moving=mc_moving, class_fixed=class_fixed, class_moving=class_moving
    )
    self_exp = _score_exp(t_exp, exp_fixed=exp_fixed, exp_moving=exp_moving)
    cross_exp_on_mc_top1 = _score_exp(t_mc, exp_fixed=exp_fixed, exp_moving=exp_moving)
    cross_mc_on_exp_top1 = _score_mc(
        t_exp, mc_fixed=mc_fixed, mc_moving=mc_moving, class_fixed=class_fixed, class_moving=class_moving
    )

    gap_mc = _branch_gap(align_mc)
    gap_exp = _branch_gap(align_exp)
    top1_rmsd = _pose_ldps_rmsd(t_mc, t_exp, ft_moving)

    norm_self_mc = _normalize_map_score(self_mc)
    norm_self_exp = _normalize_map_score(self_exp)
    norm_cross_exp_on_mc = _normalize_map_score(cross_exp_on_mc_top1)
    norm_cross_mc_on_exp = _normalize_map_score(cross_mc_on_exp_top1)

    conf_mc = (
        0.35 * norm_self_mc
        + 0.35 * norm_cross_exp_on_mc
        + 0.20 * float(np.clip(gap_mc / 2.0, 0.0, 1.0))
        + 0.10 * max(0.0, norm_self_mc - norm_self_exp)
    )
    conf_exp = (
        0.35 * norm_self_exp
        + 0.35 * norm_cross_mc_on_exp
        + 0.20 * float(np.clip(gap_exp / 2.0, 0.0, 1.0))
        + 0.10 * max(0.0, norm_self_exp - norm_self_mc)
    )

    mean_res = 0.5 * (float(resolution1) + float(resolution2))
    alpha_prior = float(np.clip((mean_res - 3.0) / 12.0, 0.05, 0.75))
    alpha_data = conf_exp / (conf_mc + conf_exp + 1e-6)
    reason = "cross_map_confidence"
    alpha = float(np.clip(0.25 * alpha_prior + 0.75 * alpha_data, 0.05, 0.95))

    if top1_rmsd < 3.0:
        if max(conf_mc, conf_exp) < 0.20:
            alpha = min(alpha, 0.12)
            reason = "top1_agreement_weak_prefer_mc"
        elif norm_self_mc > norm_self_exp + 0.06:
            alpha = min(alpha, 0.12)
            reason = "top1_agreement_prefer_mc"
        elif norm_self_exp > norm_self_mc + 0.06:
            alpha = max(alpha, 0.88)
            reason = "top1_agreement_prefer_exp"
        else:
            alpha = 0.5
            reason = "top1_agreement_balanced"

    if norm_cross_exp_on_mc > norm_self_exp + 0.12 and norm_self_mc + 0.05 >= norm_self_exp:
        alpha = min(alpha, 0.20)
        reason = "mc_cross_validation"
    elif norm_cross_mc_on_exp > norm_self_mc + 0.12 and norm_self_exp + 0.05 >= norm_self_mc:
        alpha = max(alpha, 0.80)
        reason = "exp_cross_validation"

    return PoseMixAlphaEstimate(
        alpha=float(alpha),
        reason=reason,
        conf_mc=float(conf_mc),
        conf_exp=float(conf_exp),
        top1_rmsd_angstrom=float(top1_rmsd),
        gap_mc=float(gap_mc),
        gap_exp=float(gap_exp),
        self_mc=self_mc,
        self_exp=self_exp,
        cross_exp_on_mc_top1=cross_exp_on_mc_top1,
        cross_mc_on_exp_top1=cross_mc_on_exp_top1,
        alpha_prior=float(alpha_prior),
        alpha_data=float(alpha_data),
    )


def _fill_missing_z(z_val: float, z_pool: list[float], alpha: float, *, missing_side: str) -> float:
    if np.isfinite(z_val):
        return float(z_val)
    if missing_side == "mc" and alpha >= 1.0:
        return 0.0
    if missing_side == "exp" and alpha <= 0.0:
        return 0.0
    finite = [z for z in z_pool if np.isfinite(z)]
    if finite:
        return float(np.nanmin(finite))
    return 0.0


def _blend_final_score(
    z_mc: float,
    z_exp: float,
    alpha: float,
    *,
    consistency_lambda: float = 0.0,
    min_boost: float = 0.0,
) -> float:
    linear = (1.0 - alpha) * float(z_mc) + alpha * float(z_exp)
    consistency = float(consistency_lambda) * abs(float(z_mc) - float(z_exp))
    min_term = float(min_boost) * min(float(z_mc), float(z_exp)) if min_boost > 0.0 else 0.0
    return linear - consistency + min_term


def merge_pose_mix_alignments(
    *,
    align_mc: AlignmentResult | None,
    align_exp: AlignmentResult | None,
    alpha: float | None,
    ft_moving: np.ndarray,
    mc_moving_map: str | None,
    mc_fixed_map: str | None,
    mc_moving_class: str | None,
    mc_fixed_class: str | None,
    exp_moving_map: str | None,
    exp_fixed_map: str | None,
    apix: float,
    auto_alpha: bool = False,
    resolution1: float | None = None,
    resolution2: float | None = None,
) -> tuple[AlignmentResult, PoseMixInfo]:
    alpha_mode = "auto" if auto_alpha else "fixed"
    consistency_lambda = 0.0
    min_boost = 0.0
    alpha_estimate: PoseMixAlphaEstimate | None = None

    if auto_alpha:
        if align_mc is None or align_exp is None:
            raise ValueError("merge_pose_mix_alignments: auto_alpha requires both align_mc and align_exp")
        if resolution1 is None or resolution2 is None:
            raise ValueError("merge_pose_mix_alignments: auto_alpha requires resolution1/resolution2")
        grids = _load_blend_grids(
            mc_moving_map=mc_moving_map,
            mc_fixed_map=mc_fixed_map,
            mc_moving_class=mc_moving_class,
            mc_fixed_class=mc_fixed_class,
            exp_moving_map=exp_moving_map,
            exp_fixed_map=exp_fixed_map,
            apix=float(apix),
        )
        alpha_estimate = estimate_pose_mix_alpha(
            align_mc=align_mc,
            align_exp=align_exp,
            mc_fixed=grids[0],
            mc_moving=grids[1],
            class_fixed=grids[2],
            class_moving=grids[3],
            exp_fixed=grids[4],
            exp_moving=grids[5],
            ft_moving=ft_moving,
            resolution1=float(resolution1),
            resolution2=float(resolution2),
        )
        alpha = float(alpha_estimate.alpha)
        consistency_lambda = 0.25
        min_boost = 0.10
        print(
            "# [PoseMix] auto_alpha="
            f"{alpha:.3f} reason={alpha_estimate.reason} "
            f"conf_mc={alpha_estimate.conf_mc:.3f} conf_exp={alpha_estimate.conf_exp:.3f} "
            f"top1_rmsd={alpha_estimate.top1_rmsd_angstrom:.2f}Å "
            f"prior={alpha_estimate.alpha_prior:.3f} data={alpha_estimate.alpha_data:.3f}"
        )
        if alpha <= 0.15 and align_mc is not None:
            print("# [PoseMix] auto_alpha low -> mc branch rank1 fallback (skip merge pool)")
            return align_mc, PoseMixInfo(
                alpha=float(alpha),
                branch="mc",
                n_candidates_mc=len(align_mc.candidates),
                n_candidates_exp=len(align_exp.candidates),
                n_merged=len(align_mc.candidates),
                chosen_branch="mc",
                best_z_mc=align_mc.best.base_score_z,
                best_z_exp=align_exp.best.base_score_z,
                best_final_score=float(align_mc.best.ranking_score),
                alpha_mode=alpha_mode,
                alpha_reason=f"{alpha_estimate.reason}_mc_fallback",
                conf_mc=alpha_estimate.conf_mc,
                conf_exp=alpha_estimate.conf_exp,
                top1_rmsd_angstrom=alpha_estimate.top1_rmsd_angstrom,
                consistency_lambda=0.0,
            )
        if alpha >= 0.85 and align_exp is not None:
            print("# [PoseMix] auto_alpha high -> exp branch rank1 fallback (skip merge pool)")
            return align_exp, PoseMixInfo(
                alpha=float(alpha),
                branch="exp",
                n_candidates_mc=len(align_mc.candidates),
                n_candidates_exp=len(align_exp.candidates),
                n_merged=len(align_exp.candidates),
                chosen_branch="exp",
                best_z_mc=align_mc.best.base_score_z,
                best_z_exp=align_exp.best.base_score_z,
                best_final_score=float(align_exp.best.ranking_score),
                alpha_mode=alpha_mode,
                alpha_reason=f"{alpha_estimate.reason}_exp_fallback",
                conf_mc=alpha_estimate.conf_mc,
                conf_exp=alpha_estimate.conf_exp,
                top1_rmsd_angstrom=alpha_estimate.top1_rmsd_angstrom,
                consistency_lambda=0.0,
            )
    else:
        alpha = float(np.clip(float(alpha or 0.0), 0.0, 1.0))

    if not auto_alpha and alpha <= 0.0:
        if align_mc is None:
            raise ValueError("merge_pose_mix_alignments: align_mc required when alpha=0")
        return align_mc, PoseMixInfo(
            alpha=0.0,
            branch="mc",
            n_candidates_mc=len(align_mc.candidates),
            n_candidates_exp=0,
            n_merged=len(align_mc.candidates),
            chosen_branch="mc",
            best_z_mc=align_mc.best.base_score_z,
            best_z_exp=None,
            best_final_score=float(align_mc.best.ranking_score),
            alpha_mode=alpha_mode,
        )
    if not auto_alpha and alpha >= 1.0:
        if align_exp is None:
            raise ValueError("merge_pose_mix_alignments: align_exp required when alpha=1")
        return align_exp, PoseMixInfo(
            alpha=1.0,
            branch="exp",
            n_candidates_mc=0,
            n_candidates_exp=len(align_exp.candidates),
            n_merged=len(align_exp.candidates),
            chosen_branch="exp",
            best_z_mc=None,
            best_z_exp=align_exp.best.base_score_z,
            best_final_score=float(align_exp.best.ranking_score),
            alpha_mode=alpha_mode,
        )

    if auto_alpha:
        mc_fixed, mc_moving, class_fixed, class_moving, exp_fixed, exp_moving = grids
    else:
        mc_fixed, mc_moving, class_fixed, class_moving, exp_fixed, exp_moving = _load_blend_grids(
            mc_moving_map=mc_moving_map,
            mc_fixed_map=mc_fixed_map,
            mc_moving_class=mc_moving_class,
            mc_fixed_class=mc_fixed_class,
            exp_moving_map=exp_moving_map,
            exp_fixed_map=exp_fixed_map,
            apix=float(apix),
        )

    pooled: list[tuple[RigidTransform, AlignmentCandidate, str]] = []
    seen: set[tuple] = set()
    for tag, alignment in (("mc", align_mc), ("exp", align_exp)):
        if alignment is None:
            continue
        for cand in alignment.candidates:
            key = _transform_key(cand.transform)
            if key in seen:
                continue
            seen.add(key)
            pooled.append((cand.transform, cand, tag))

    if not pooled:
        raise RuntimeError("merge_pose_mix_alignments: empty candidate pool")

    raw_mc = [
        _score_mc(tf, mc_fixed=mc_fixed, mc_moving=mc_moving, class_fixed=class_fixed, class_moving=class_moving)
        for tf, _, _ in pooled
    ]
    raw_exp = [_score_exp(tf, exp_fixed=exp_fixed, exp_moving=exp_moving) for tf, _, _ in pooled]
    z_mc = _zscore(raw_mc)
    z_exp = _zscore(raw_exp)

    def final_for(i: int) -> float:
        zm = _fill_missing_z(z_mc[i], z_mc, alpha, missing_side="mc")
        ze = _fill_missing_z(z_exp[i], z_exp, alpha, missing_side="exp")
        return _blend_final_score(
            zm,
            ze,
            alpha,
            consistency_lambda=consistency_lambda,
            min_boost=min_boost,
        )

    best_idx = max(range(len(pooled)), key=final_for)
    best_final = final_for(best_idx)

    best_tf, best_cand, best_tag = pooled[best_idx]
    moved = best_tf.apply(ft_moving).astype(np.float32)
    updated = AlignmentCandidate(
        rank=1,
        solution6=best_cand.solution6,
        base_score=best_cand.base_score,
        base_score_z=best_cand.base_score_z,
        label_penalty=best_cand.label_penalty,
        mismatch_ratio=best_cand.mismatch_ratio,
        ranking_score=float(best_final),
        transformed_moving=moved,
        transform=best_tf,
    )

    rest: list[AlignmentCandidate] = []
    rank = 2
    order = sorted(range(len(pooled)), key=final_for, reverse=True)
    for i in order:
        if i == best_idx:
            continue
        tf, cand, _ = pooled[i]
        rest.append(
            replace(
                cand,
                rank=rank,
                transformed_moving=tf.apply(ft_moving).astype(np.float32),
                transform=tf,
                ranking_score=final_for(i),
            )
        )
        rank += 1

    base = align_mc if align_mc is not None else align_exp
    assert base is not None
    merged = AlignmentResult(
        candidates=[updated] + rest,
        moving_centroid=base.moving_centroid,
        fixed_centroid=base.fixed_centroid,
        mean_score=base.mean_score,
        std_score=base.std_score,
        class_guidance_active=bool(align_mc.class_guidance_active if align_mc else False),
    )
    info = PoseMixInfo(
        alpha=float(alpha),
        branch="blend" if auto_alpha or (0.0 < alpha < 1.0) else ("exp" if alpha >= 1.0 else "mc"),
        n_candidates_mc=len(align_mc.candidates) if align_mc else 0,
        n_candidates_exp=len(align_exp.candidates) if align_exp else 0,
        n_merged=len(pooled),
        chosen_branch=best_tag,
        best_z_mc=z_mc[best_idx] if np.isfinite(z_mc[best_idx]) else None,
        best_z_exp=z_exp[best_idx] if np.isfinite(z_exp[best_idx]) else None,
        best_final_score=float(best_final),
        alpha_mode=alpha_mode,
        alpha_reason=alpha_estimate.reason if alpha_estimate else None,
        conf_mc=alpha_estimate.conf_mc if alpha_estimate else None,
        conf_exp=alpha_estimate.conf_exp if alpha_estimate else None,
        top1_rmsd_angstrom=alpha_estimate.top1_rmsd_angstrom if alpha_estimate else None,
        consistency_lambda=float(consistency_lambda),
    )
    print(
        "# [PoseMix] "
        f"alpha={alpha:.3f} mode={alpha_mode} merged={len(pooled)} "
        f"chosen={best_tag} final={best_final:.4f} "
        f"z_mc={info.best_z_mc} z_exp={info.best_z_exp} "
        f"consistency_lambda={consistency_lambda:.2f}"
    )
    return merged, info


def pose_mix_info_to_dict(info: PoseMixInfo) -> dict:
    return asdict(info)
