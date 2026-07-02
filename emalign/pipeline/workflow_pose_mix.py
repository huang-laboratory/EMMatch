"""Exp-branch and dual-branch pose-mix runners for ``EmalignRunWorkflow``."""

from __future__ import annotations

import os
from pathlib import Path
from time import perf_counter

from emalign.pipeline.fortran_backend import run_fortran_pipeline
from emalign.pipeline.map_ldps import extract_ldps_from_maps
from emalign.pipeline.pred_exp_map import PredictorNotReadyError
from emalign.pipeline.run_outputs import consider_class_map_enabled, finalize_run_outputs
from emalign.pipeline.structure_transform import apply_transform_to_structure
from emalign.pipeline.transforms import save_transform_bundle
from emalign.pipeline.ldps_io import LdpsData, write_ldps_pdb
from emalign.pipeline.workflow import (
    SideConfig,
    SidePrepared,
    _enhance_exp_map_path,
    _infer_exp_map_from_mc_path,
)
from emalign.utils.runtime_config import resolve_pipeline_backend


def _ldps_for_ftmatch(wf, ldps: LdpsData) -> LdpsData:
    if consider_class_map_enabled(wf.args):
        return ldps
    return wf._force_single_label(ldps)


def _resolve_exp_map_path(side_cfg: SideConfig) -> str:
    if side_cfg.exp_map_path:
        return str(side_cfg.exp_map_path)
    if side_cfg.mc_map_path:
        mc_path = str(side_cfg.mc_map_path)
        if mc_path.lower().endswith(".map"):
            return mc_path
        inferred = _infer_exp_map_from_mc_path(mc_path)
        if inferred:
            return inferred
    if side_cfg.source_kind == "exp_map":
        return str(side_cfg.source_path)
    raise ValueError(
        f"{side_cfg.name}: exp branch requires --{side_cfg.name}_exp_map, an EMD .map on "
        f"--{side_cfg.name}_mc_map, or a pred_map layout inferrable to emd_*.map"
    )


def _prepare_exp_branch_side(wf, side_cfg: SideConfig, side_dir: str, *, threshold_arg, resolution: float) -> SidePrepared:
    from emalign.pipeline.exp_map_threshold import resolve_ms_exp_threshold

    os.makedirs(side_dir, exist_ok=True)
    exp_path = _resolve_exp_map_path(side_cfg)
    threshold, threshold_source = resolve_ms_exp_threshold(
        threshold_arg,
        exp_path,
        resolution=float(resolution),
        apix=float(wf.args.apix),
    )
    print(
        f"# [Run] {side_cfg.name} exp branch map={exp_path} "
        f"ms_exp_threshold={threshold:.6g} ({threshold_source})"
    )
    ldps_dir = str(Path(side_dir) / "ldps")
    res = extract_ldps_from_maps(
        mc_map_path=str(exp_path),
        class_map_path=None,
        out_dir=ldps_dir,
        resolution=float(resolution),
        threshold=float(threshold),
        max_shift=float(wf.args.ms_max_shift),
        merge_cut=float(wf.args.ms_merge_cut),
        density_cut=float(wf.args.ms_density_cut),
        use_gpu=bool(wf.use_gpu),
        vote_radius=float(wf.args.ms_vote_radius),
        resample_apix=float(wf.args.apix),
        num_threads=int(wf.args.num_threads),
        mean_shift_max_iter=int(getattr(wf.args, "ms_max_iter", 256)),
        vote_batch_size=int(wf.args.ms_vote_batch_size),
        ms_mode=wf.args.ms_mode,
        merge_backend=str(getattr(wf.args, "ms_merge_backend", "ckdtree")),
    )
    mc_for_scoring = side_cfg.mc_map_path
    if mc_for_scoring is None and side_cfg.source_kind == "mc_map" and not str(exp_path).lower().endswith(".map"):
        mc_for_scoring = side_cfg.source_path
    return SidePrepared(
        name=side_cfg.name,
        source_kind="exp_map",
        source_path=exp_path,
        ldps=res.ldps,
        ldps_pdb=res.ldps_pdb,
        structure_path=side_cfg.structure_path,
        exp_map_path=exp_path,
        mc_map_path=str(mc_for_scoring) if mc_for_scoring else None,
        class_map_path=None,
        ignored_inputs=side_cfg.ignored_inputs,
    )


def _run_preamble(wf):
    stage_times: dict[str, float] = {}
    side1_cfg = wf._resolve_side_config("input1")
    side2_cfg = wf._resolve_side_config("input2")

    pipeline_backend = resolve_pipeline_backend(wf.args, wf.gpu_status)
    print(f"# [Run] pipeline_backend={pipeline_backend}")
    wf.use_fortran_meanshift = False
    if pipeline_backend == "python":
        print("# [Run] mean-shift backend=python_gpu (Fortran-parity map2gp/merge + numba_cuda shift)")
    if pipeline_backend == "fortran":
        return run_fortran_pipeline(
            args=wf.args,
            out_dir=wf.out_dir,
            use_gpu=bool(wf.use_gpu),
            gpu_status=wf.gpu_status,
            side1_cfg=side1_cfg,
            side2_cfg=side2_cfg,
        )

    for side in (side1_cfg, side2_cfg):
        if side.ignored_inputs:
            print(f"# [Run] {side.name}: ignored by priority: {', '.join(side.ignored_inputs)}")

    return side1_cfg, side2_cfg, stage_times


def finalize_run_from_alignment(
    wf,
    *,
    side1_cfg: SideConfig,
    side2_cfg: SideConfig,
    side1: SidePrepared,
    side2: SidePrepared,
    ft_moving,
    ft_fixed,
    alignment,
    match_dir: str,
    stage_times: dict[str, float],
    ft_moving_pdb: str | None = None,
    ft_fixed_pdb: str | None = None,
    pose_mix_info: dict | None = None,
):
    moving_side = side1
    fixed_side = side2
    map_pose_global_search_info = None
    map_pose_local_refine_info = None

    if bool(getattr(wf.args, "map_pose_global_search", False)):
        from emalign.pipeline.map_global_search import global_map_pose_search

        t_stage = perf_counter()
        global_out = global_map_pose_search(
            alignment=alignment,
            moving_mc_map=moving_side.mc_map_path,
            fixed_mc_map=fixed_side.mc_map_path,
            apix=float(wf.args.apix),
            moving_coords=ft_moving.coords,
            match_dir=match_dir,
            moving_class_map=moving_side.class_map_path,
            fixed_class_map=fixed_side.class_map_path,
            moving_exp_map=_enhance_exp_map_path(side1_cfg, moving_side),
            fixed_exp_map=_enhance_exp_map_path(side2_cfg, fixed_side),
        )
        stage_times["map_pose_global_search"] = perf_counter() - t_stage
        if global_out is not None:
            alignment = global_out.alignment
            map_pose_global_search_info = {
                "applied": global_out.applied,
                "baseline_score": global_out.baseline_score,
                "best_score": global_out.best_score,
                "score_source": global_out.score_source,
                "chosen_source": global_out.chosen_source,
                "report_path": global_out.report_path,
            }

    if bool(getattr(wf.args, "map_pose_local_refine", False)):
        from emalign.pipeline.map_pose_local_refine import local_refine_map_pose

        t_stage = perf_counter()
        local_out = local_refine_map_pose(
            alignment=alignment,
            moving_mc_map=moving_side.mc_map_path,
            fixed_mc_map=fixed_side.mc_map_path,
            apix=float(wf.args.apix),
            moving_coords=ft_moving.coords,
            match_dir=match_dir,
            moving_class_map=moving_side.class_map_path,
            fixed_class_map=fixed_side.class_map_path,
            moving_exp_map=_enhance_exp_map_path(side1_cfg, moving_side),
            fixed_exp_map=_enhance_exp_map_path(side2_cfg, fixed_side),
        )
        stage_times["map_pose_local_refine"] = perf_counter() - t_stage
        if local_out is not None:
            alignment = local_out.alignment
            map_pose_local_refine_info = {
                "applied": local_out.applied,
                "baseline_score": local_out.baseline_score,
                "best_score": local_out.best_score,
                "score_source": local_out.score_source,
                "chosen_source": local_out.chosen_source,
                "report_path": local_out.report_path,
            }

    best = alignment.best
    t_stage = perf_counter()
    profile_write_outputs = bool(getattr(wf.args, "profile_write_outputs", False))

    transform_json = save_transform_bundle(
        str(Path(match_dir) / "transform_rank1.json"),
        moving_to_fixed=best.transform,
        pivot_centre=moving_side.ldps.bbox_centroid(),
    )
    cand_tsv = wf._write_candidates(str(Path(match_dir) / "candidates.tsv"), alignment)

    moving_aligned = LdpsData(
        coords=best.transformed_moving,
        densities=ft_moving.densities,
        labels=ft_moving.labels,
        source=ft_moving.source,
    )
    fixed_to_moving_tf = best.transform.inverse()
    fixed_aligned = LdpsData(
        coords=fixed_to_moving_tf.apply(ft_fixed.coords),
        densities=ft_fixed.densities,
        labels=ft_fixed.labels,
        source=ft_fixed.source,
    )
    moving_aligned_pdb = write_ldps_pdb(str(Path(match_dir) / "input1_aligned_ldps.pdb"), moving_aligned, ter_each=True)
    fixed_aligned_pdb = write_ldps_pdb(str(Path(match_dir) / "input2_aligned_ldps.pdb"), fixed_aligned, ter_each=True)

    out_fmt = str(wf.args.output_format).lower()
    ext = "pdb" if out_fmt == "pdb" else "cif"
    out_root = Path(wf.out_dir)
    moving_to_fixed_structure = None
    fixed_to_moving_structure = None

    if moving_side.structure_path is not None:
        moving_to_fixed_structure = apply_transform_to_structure(
            input_path=moving_side.structure_path,
            output_path=str(out_root / f"moving_to_fixed.{ext}"),
            transform=best.transform,
            output_format=out_fmt,
            profile=profile_write_outputs,
            profile_tag="moving_to_fixed",
        )
    if fixed_side.structure_path is not None:
        fixed_to_moving_structure = apply_transform_to_structure(
            input_path=fixed_side.structure_path,
            output_path=str(out_root / f"fixed_to_moving.{ext}"),
            transform=fixed_to_moving_tf,
            output_format=out_fmt,
            profile=profile_write_outputs,
            profile_tag="fixed_to_moving",
        )

    keep_temp = bool(getattr(wf.args, "keep_temp", False))
    deliverables = finalize_run_outputs(
        out_root,
        transform_json=transform_json,
        moving_to_fixed=moving_to_fixed_structure,
        fixed_to_moving=fixed_to_moving_structure,
        keep_temp=keep_temp,
    )
    stage_times["write_outputs"] = perf_counter() - t_stage

    runtime_sec = perf_counter() - wf.t0
    if ft_moving_pdb is None:
        ft_moving_pdb = str(Path(match_dir) / "input1_ldps_for_ftmatch.pdb")
    if ft_fixed_pdb is None:
        ft_fixed_pdb = str(Path(match_dir) / "input2_ldps_for_ftmatch.pdb")

    summary = {
        "keep_temp": keep_temp,
        "consider_class_map": bool(getattr(wf.args, "consider_class_map", False)),
        "exp_pose_mix_alpha": str(getattr(wf.args, "exp_pose_mix_alpha", "0.0") or "0.0"),
        "outputs": {
            "transform_rank1": deliverables.transform_rank1,
            "moving_to_fixed": deliverables.moving_to_fixed,
            "fixed_to_moving": deliverables.fixed_to_moving,
        },
        "input1": {
            "role": "moving",
            "source_kind": side1.source_kind,
            "source_path": side1.source_path,
            "exp_map_path": side1.exp_map_path,
            "mc_map_path": side1.mc_map_path,
            "class_map_path": side1.class_map_path,
            "structure_path": side1.structure_path,
            "ldps_pdb": side1.ldps_pdb,
            "ignored_inputs": side1.ignored_inputs,
        },
        "input2": {
            "role": "fixed",
            "source_kind": side2.source_kind,
            "source_path": side2.source_path,
            "exp_map_path": side2.exp_map_path,
            "mc_map_path": side2.mc_map_path,
            "class_map_path": side2.class_map_path,
            "structure_path": side2.structure_path,
            "ldps_pdb": side2.ldps_pdb,
            "ignored_inputs": side2.ignored_inputs,
        },
        "match": {
            "resolution_moving": float(wf.args.resolution1),
            "resolution_fixed": float(wf.args.resolution2),
            "match_backend": wf.match_backend_name,
            "moving_ldps_for_ftmatch_pdb": ft_moving_pdb,
            "fixed_ldps_for_ftmatch_pdb": ft_fixed_pdb,
            "transform_rank1": deliverables.transform_rank1,
            "candidates_tsv": cand_tsv,
            "moving_aligned_ldps": moving_aligned_pdb,
            "fixed_aligned_ldps": fixed_aligned_pdb,
            "moving_to_fixed": deliverables.moving_to_fixed,
            "fixed_to_moving": deliverables.fixed_to_moving,
            "output_format_requested": out_fmt,
            "best_base_score": best.base_score,
            "best_base_score_z": best.base_score_z,
            "best_label_penalty": best.label_penalty,
            "best_mismatch_ratio": best.mismatch_ratio,
            "best_ranking_score": best.ranking_score,
            "map_pose_global_search": map_pose_global_search_info,
            "map_pose_local_refine": map_pose_local_refine_info,
        },
        "stage_times_sec": stage_times,
        "runtime_sec": runtime_sec,
    }
    if pose_mix_info is not None:
        summary["pose_mix"] = pose_mix_info

    summary_path = wf._write_summary(summary)
    print(f"# [Run] label_mode=fortran_signed_density")
    print(
        "# [Run] "
        f"best_base_score={best.base_score:.6f} "
        f"best_base_score_z={best.base_score_z:.6f} "
        f"ranking_score={best.ranking_score:.6f} "
        f"mismatch={best.mismatch_ratio:.4f}"
    )
    for stage_name, dt in stage_times.items():
        print(f"# [Run] Stage {stage_name} time consumption: {dt:.6f} s")
    print(f"# [Run] transform={deliverables.transform_rank1}")
    if deliverables.moving_to_fixed is not None:
        print(f"# [Run] moving_to_fixed={deliverables.moving_to_fixed}")
    if deliverables.fixed_to_moving is not None:
        print(f"# [Run] fixed_to_moving={deliverables.fixed_to_moving}")
    print(f"# [Run] keep_temp={keep_temp}")
    print(f"# [Run] summary={summary_path}")
    print(f"# [Run] Total time consumption: {runtime_sec:.6f} s")
    return summary


def run_exp_only(wf):
    preamble = _run_preamble(wf)
    if not isinstance(preamble, tuple):
        return preamble
    side1_cfg, side2_cfg, stage_times = preamble

    if bool(getattr(wf.args, "dl_only", False)):
        raise ValueError("--dl_only is incompatible with --exp_pose_mix_alpha > 0")

    side1_dir = str(Path(wf.temp_root) / "input1")
    side2_dir = str(Path(wf.temp_root) / "input2")
    try:
        t_stage = perf_counter()
        side1 = _prepare_exp_branch_side(
            wf,
            side1_cfg,
            side1_dir,
            threshold_arg=getattr(wf.args, "ms_exp_threshold1", None),
            resolution=float(wf.args.resolution1),
        )
        stage_times["input1_prepare_exp"] = perf_counter() - t_stage

        t_stage = perf_counter()
        side2 = _prepare_exp_branch_side(
            wf,
            side2_cfg,
            side2_dir,
            threshold_arg=getattr(wf.args, "ms_exp_threshold2", None),
            resolution=float(wf.args.resolution2),
        )
        stage_times["input2_prepare_exp"] = perf_counter() - t_stage
    except PredictorNotReadyError as exc:
        raise RuntimeError(str(exc)) from exc

    print("# [Run] exp_pose_mix_alpha=1.0 (exp branch only)")
    print(f"# [Run] input1 (moving) source={side1.source_kind} ldps={side1.ldps.n}")
    print(f"# [Run] input2 (fixed) source={side2.source_kind} ldps={side2.ldps.n}")

    ft_moving = _ldps_for_ftmatch(wf, side1.ldps)
    ft_fixed = _ldps_for_ftmatch(wf, side2.ldps)
    match_dir = str(Path(wf.temp_root) / "match")
    os.makedirs(match_dir, exist_ok=True)
    ft_moving_pdb = write_ldps_pdb(str(Path(match_dir) / "input1_ldps_for_ftmatch.pdb"), ft_moving, ter_each=True)
    ft_fixed_pdb = write_ldps_pdb(str(Path(match_dir) / "input2_ldps_for_ftmatch.pdb"), ft_fixed, ter_each=True)

    print(f"# [Run] match_backend={wf.match_backend_name}")
    t_stage = perf_counter()
    alignment, align_stage_key = wf._align_ldps(
        ft_fixed=ft_fixed,
        ft_moving=ft_moving,
        match_dir=match_dir,
        ftmatch_overrides={},
    )
    stage_times[align_stage_key] = perf_counter() - t_stage

    return finalize_run_from_alignment(
        wf,
        side1_cfg=side1_cfg,
        side2_cfg=side2_cfg,
        side1=side1,
        side2=side2,
        ft_moving=ft_moving,
        ft_fixed=ft_fixed,
        alignment=alignment,
        match_dir=match_dir,
        stage_times=stage_times,
        ft_moving_pdb=ft_moving_pdb,
        ft_fixed_pdb=ft_fixed_pdb,
        pose_mix_info={"alpha": 1.0, "branch": "exp"},
    )


def run_pose_mix(wf, alpha: float | None, *, auto_alpha: bool = False):
    from emalign.pipeline.pose_mix import merge_pose_mix_alignments, pose_mix_info_to_dict

    preamble = _run_preamble(wf)
    if not isinstance(preamble, tuple):
        return preamble
    side1_cfg, side2_cfg, stage_times = preamble

    try:
        t_stage = perf_counter()
        side1_mc = wf._prepare_side(
            side=side1_cfg,
            side_dir=str(Path(wf.temp_root) / "input1_mc"),
            threshold=float(wf.args.ms_threshold1),
            resolution=float(wf.args.resolution1),
        )
        stage_times["input1_prepare_mc"] = perf_counter() - t_stage

        t_stage = perf_counter()
        side2_mc = wf._prepare_side(
            side=side2_cfg,
            side_dir=str(Path(wf.temp_root) / "input2_mc"),
            threshold=float(wf.args.ms_threshold2),
            resolution=float(wf.args.resolution2),
        )
        stage_times["input2_prepare_mc"] = perf_counter() - t_stage

        t_stage = perf_counter()
        side1_exp = _prepare_exp_branch_side(
            wf,
            side1_cfg,
            str(Path(wf.temp_root) / "input1_exp"),
            threshold_arg=getattr(wf.args, "ms_exp_threshold1", None),
            resolution=float(wf.args.resolution1),
        )
        stage_times["input1_prepare_exp"] = perf_counter() - t_stage

        t_stage = perf_counter()
        side2_exp = _prepare_exp_branch_side(
            wf,
            side2_cfg,
            str(Path(wf.temp_root) / "input2_exp"),
            threshold_arg=getattr(wf.args, "ms_exp_threshold2", None),
            resolution=float(wf.args.resolution2),
        )
        stage_times["input2_prepare_exp"] = perf_counter() - t_stage
    except PredictorNotReadyError as exc:
        raise RuntimeError(str(exc)) from exc

    if auto_alpha:
        print("# [Run] exp_pose_mix_alpha=auto (mc + exp dual branch, data-driven blend)")
    else:
        print(f"# [Run] exp_pose_mix_alpha={float(alpha):.3f} (mc + exp dual branch)")
    ft_moving_mc = _ldps_for_ftmatch(wf, side1_mc.ldps)
    ft_fixed_mc = _ldps_for_ftmatch(wf, side2_mc.ldps)
    ft_moving_exp = _ldps_for_ftmatch(wf, side1_exp.ldps)
    ft_fixed_exp = _ldps_for_ftmatch(wf, side2_exp.ldps)

    match_mc_dir = str(Path(wf.temp_root) / "match_mc")
    match_exp_dir = str(Path(wf.temp_root) / "match_exp")
    os.makedirs(match_mc_dir, exist_ok=True)
    os.makedirs(match_exp_dir, exist_ok=True)

    t_stage = perf_counter()
    align_mc, _ = wf._align_ldps(ft_fixed=ft_fixed_mc, ft_moving=ft_moving_mc, match_dir=match_mc_dir)
    stage_times["ftmatch_align_mc"] = perf_counter() - t_stage

    t_stage = perf_counter()
    align_exp, _ = wf._align_ldps(ft_fixed=ft_fixed_exp, ft_moving=ft_moving_exp, match_dir=match_exp_dir)
    stage_times["ftmatch_align_exp"] = perf_counter() - t_stage

    moving_exp_map = side1_exp.exp_map_path or _resolve_exp_map_path(side1_cfg)
    fixed_exp_map = side2_exp.exp_map_path or _resolve_exp_map_path(side2_cfg)
    alignment, mix_info = merge_pose_mix_alignments(
        align_mc=align_mc,
        align_exp=align_exp,
        alpha=alpha,
        ft_moving=ft_moving_mc.coords,
        mc_moving_map=side1_mc.mc_map_path,
        mc_fixed_map=side2_mc.mc_map_path,
        mc_moving_class=side1_mc.class_map_path,
        mc_fixed_class=side2_mc.class_map_path,
        exp_moving_map=moving_exp_map,
        exp_fixed_map=fixed_exp_map,
        apix=float(wf.args.apix),
        auto_alpha=bool(auto_alpha),
        resolution1=float(wf.args.resolution1),
        resolution2=float(wf.args.resolution2),
    )

    match_dir = str(Path(wf.temp_root) / "match")
    os.makedirs(match_dir, exist_ok=True)
    ft_moving_pdb = write_ldps_pdb(str(Path(match_dir) / "input1_ldps_for_ftmatch.pdb"), ft_moving_mc, ter_each=True)
    ft_fixed_pdb = write_ldps_pdb(str(Path(match_dir) / "input2_ldps_for_ftmatch.pdb"), ft_fixed_mc, ter_each=True)

    pose_mix_info = pose_mix_info_to_dict(mix_info)

    if mix_info.branch == "exp":
        out_side1, out_side2 = side1_exp, side2_exp
        ft_moving_out, ft_fixed_out = ft_moving_exp, ft_fixed_exp
    else:
        out_side1, out_side2 = side1_mc, side2_mc
        ft_moving_out, ft_fixed_out = ft_moving_mc, ft_fixed_mc

    return finalize_run_from_alignment(
        wf,
        side1_cfg=side1_cfg,
        side2_cfg=side2_cfg,
        side1=out_side1,
        side2=out_side2,
        ft_moving=ft_moving_out,
        ft_fixed=ft_fixed_out,
        alignment=alignment,
        match_dir=match_dir,
        stage_times=stage_times,
        ft_moving_pdb=ft_moving_pdb,
        ft_fixed_pdb=ft_fixed_pdb,
        pose_mix_info=pose_mix_info,
    )
