from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from emalign.pipeline.ftmatch import ftmatch
from emalign.pipeline.ldps_io import LdpsData
from emalign.pipeline.transforms import RigidTransform, from_solution6_centered
from emalign.utils.class_utils import Params


@dataclass
class AlignmentCandidate:
    rank: int
    solution6: np.ndarray
    base_score: float
    label_penalty: float
    mismatch_ratio: float
    transformed_moving: np.ndarray
    transform: RigidTransform
    base_score_z: float = 0.0
    ranking_score: float = 0.0


@dataclass
class AlignmentResult:
    candidates: list[AlignmentCandidate]
    moving_centroid: np.ndarray
    fixed_centroid: np.ndarray
    mean_score: float
    std_score: float
    class_guidance_active: bool

    @property
    def best(self) -> AlignmentCandidate:
        return self.candidates[0]


def _bbox_centroid(coords: np.ndarray) -> np.ndarray:
    coords = np.asarray(coords, dtype=np.float32).reshape(-1, 3)
    return ((coords.min(axis=0) + coords.max(axis=0)) * 0.5).astype(np.float32)


def _label_mismatch_ratio(
    fixed_coords: np.ndarray,
    fixed_labels: np.ndarray,
    moving_coords_trans: np.ndarray,
    moving_labels: np.ndarray,
    radius: float,
) -> float:
    try:
        from scipy.spatial import cKDTree
    except Exception as exc:
        raise ImportError("scipy is required for label mismatch KDTree") from exc

    tree = cKDTree(fixed_coords)
    dist, idx = tree.query(moving_coords_trans, k=1, distance_upper_bound=float(radius))
    n_fixed = fixed_coords.shape[0]
    valid = np.isfinite(dist) & (idx < n_fixed)

    mismatch = np.zeros((moving_coords_trans.shape[0],), dtype=bool)
    if np.any(valid):
        same = moving_labels[valid] == fixed_labels[idx[valid]]
        mismatch[valid] = ~same
    mismatch[~valid] = True
    return float(np.mean(mismatch.astype(np.float32)))


def _build_signed_class_densities(labels: np.ndarray, densities: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels, dtype=np.int32).reshape(-1)
    abs_dens = np.abs(np.asarray(densities, dtype=np.float32).reshape(-1))
    signed = np.zeros_like(abs_dens, dtype=np.float32)
    signed[labels == 1] = abs_dens[labels == 1]
    signed[labels == 2] = -abs_dens[labels == 2]
    return signed


def _scaled_label_penalty(mismatch_ratio: float, weight: float) -> float:
    mismatch_ratio = float(np.clip(float(mismatch_ratio), 0.0, 1.0))
    # Use a convex penalty so protein/nucleic clashes become decisive once the
    # mismatch ratio is already high. Linear penalties were too small relative
    # to the FTMatch score scale and had little effect on candidate ordering.
    return float(weight) * mismatch_ratio * (1.0 + mismatch_ratio)


def align_ldps_ftmatch(
    fixed: LdpsData,
    moving: LdpsData,
    *,
    resolution1: float,
    resolution2: float,
    angle_step: float,
    fft_grid: float,
    simplex_grid: float,
    num_trans: int,
    rmsd_cut: float,
    cutoff_score: float,
    n_top: int,
    n_least: int,
    use_gpu: bool,
    deterministic: bool,
    random_seed: int,
    top_k: int,
    label_match_radius: float = 2.0,
    label_penalty_weight: float = 0.0,
    class_guidance_weight: float = 0.0,
    fft_batch_size: int,
    fft_topk_mode: str,
    simplex_topn: int,
    simplex_seed_pool_factor: float,
    simplex_seed_pool_cap: int,
    cluster_diversity_fraction: float,
    cluster_diversity_pool_factor: float,
    cluster_input_cap: int,
    candidate_pool_size: int | None = None,
    strict_fortran_parity: bool = False,
) -> AlignmentResult:
    p = Params()
    p.resolution = 0.5 * (float(resolution1) + float(resolution2))
    p.resolution1 = float(resolution1)
    p.resolution2 = float(resolution2)
    p.fgrid = float(fft_grid)
    p.sgrid = float(simplex_grid)
    p.angle_step = float(angle_step)
    p.n_trans = int(num_trans)
    p.n_top = int(n_top)
    p.n_least = int(n_least)
    p.rmsdcut1 = float(rmsd_cut)
    p.cutoff_score1 = float(cutoff_score)
    p.use_gpu = bool(use_gpu)
    p.deterministic = bool(deterministic)
    p.random_seed = int(random_seed)
    p.fft_batch_size = int(fft_batch_size)
    p.fft_topk_mode = str(fft_topk_mode)
    p.simplex_topn = int(simplex_topn)
    p.simplex_seed_pool_factor = float(simplex_seed_pool_factor)
    p.simplex_seed_pool_cap = int(simplex_seed_pool_cap)
    p.cluster_diversity_fraction = float(cluster_diversity_fraction)
    p.cluster_diversity_pool_factor = float(cluster_diversity_pool_factor)
    p.cluster_input_cap = int(cluster_input_cap)

    fixed_centroid = _bbox_centroid(fixed.coords)
    moving_centroid = _bbox_centroid(moving.coords)
    single_label_mode = (np.unique(fixed.labels).size <= 1) and (np.unique(moving.labels).size <= 1)
    signed_class_dens_a = None
    signed_class_dens_b = None
    class_guidance_active = False
    if (not strict_fortran_parity) and float(class_guidance_weight) > 0.0 and not single_label_mode:
        signed_a = _build_signed_class_densities(fixed.labels, fixed.densities)
        signed_b = _build_signed_class_densities(moving.labels, moving.densities)
        if np.any(np.abs(signed_a) > 0.0) and np.any(np.abs(signed_b) > 0.0):
            signed_class_dens_a = signed_a
            signed_class_dens_b = signed_b
            class_guidance_active = True

    if strict_fortran_parity:
        dens_a = fixed.densities.astype(np.float32)
        dens_b = moving.densities.astype(np.float32)
        effective_class_guidance_weight = 0.0
    else:
        dens_a = np.abs(fixed.densities).astype(np.float32)
        dens_b = np.abs(moving.densities).astype(np.float32)
        effective_class_guidance_weight = float(class_guidance_weight)

    clusters, mean_score, std_score = ftmatch(
        coords_a=fixed.coords.T,
        dens_a=dens_a,
        coords_b=moving.coords.T,
        dens_b=dens_b,
        class_dens_a=signed_class_dens_a,
        class_dens_b=signed_class_dens_b,
        snums=np.ones((moving.n,), dtype=np.int32),
        num_s=1,
        params=p,
        cutoff_score=float(cutoff_score),
        class_guidance_weight=effective_class_guidance_weight,
        use_gpu=bool(use_gpu),
        verbose=True,
    )
    if clusters.shape[0] == 0:
        raise ValueError("FTMatch returned no candidates")

    score_scale = max(abs(float(std_score)), 1e-8)
    scored = []
    for row in clusters:
        sol6 = np.asarray(row[:6], dtype=np.float32)
        base = float(row[6])
        base_z = float(base / score_scale)
        tf = from_solution6_centered(sol6, moving_centroid=moving_centroid)
        moved = tf.apply(moving.coords)
        if single_label_mode or float(label_penalty_weight) <= 0.0 or strict_fortran_parity:
            mismatch_ratio = 0.0
            penalty = 0.0
        else:
            mismatch_ratio = _label_mismatch_ratio(
                fixed_coords=fixed.coords,
                fixed_labels=fixed.labels,
                moving_coords_trans=moved,
                moving_labels=moving.labels,
                radius=float(label_match_radius),
            )
            penalty = _scaled_label_penalty(mismatch_ratio, float(label_penalty_weight))
        total = float(base) + penalty if strict_fortran_parity else base_z + penalty
        scored.append((total, base_z, base, penalty, mismatch_ratio, sol6, moved, tf))

    scored.sort(key=lambda x: x[0])
    desired_keep = int(top_k)
    if candidate_pool_size is not None:
        desired_keep = max(desired_keep, int(candidate_pool_size))
    keep_n = max(1, min(desired_keep, len(scored)))

    candidates: list[AlignmentCandidate] = []
    for i in range(keep_n):
        total, base_z, base, pen, mis, sol6, moved, tf = scored[i]
        candidates.append(
            AlignmentCandidate(
                rank=i + 1,
                solution6=sol6,
                base_score=float(base),
                base_score_z=float(base_z),
                label_penalty=float(pen),
                mismatch_ratio=float(mis),
                ranking_score=float(total),
                transformed_moving=moved.astype(np.float32),
                transform=tf,
            )
        )

    return AlignmentResult(
        candidates=candidates,
        moving_centroid=moving_centroid,
        fixed_centroid=fixed_centroid,
        mean_score=float(mean_score),
        std_score=float(std_score),
        class_guidance_active=class_guidance_active,
    )
