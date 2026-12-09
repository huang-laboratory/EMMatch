"""Object-oriented workflow for end-to-end rigid alignment."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from emmatch.pipeline.fortran_backend import _prepare_fortran_side, run_fortran_pipeline
from emmatch.pipeline.ftmatch_align import align_ldps_ftmatch
from emmatch.pipeline.map_ldps import assign_labels_to_existing_ldps, extract_ldps_from_maps
from emmatch.pipeline.pred_exp_map import PredictorNotReadyError
from emmatch.pipeline.pred_exp_map import main as pred_exp_map_main
from emmatch.pipeline.run_outputs import effective_class_map_path, finalize_run_outputs
from emmatch.pipeline.structure_ldps import extract_backbone_ldps, structure_atom_selection_from_args
from emmatch.pipeline.structure_transform import apply_transform_to_structure
from emmatch.pipeline.transforms import save_transform_bundle, transform_to_dict
from emmatch.pipeline.ldps_io import LdpsData, load_ldps_pdb, write_ldps_pdb
from emmatch.utils.runtime_config import configure_threading, detect_gpu_backends, resolve_pipeline_backend, resolve_use_gpu


@dataclass
class SideConfig:
    name: str
    ldps_path: str | None
    exp_map_path: str | None
    mc_map_path: str | None
    class_map_path: str | None
    structure_path: str | None
    source_kind: str
    source_path: str
    ignored_inputs: list[str]


@dataclass
class SidePrepared:
    name: str
    source_kind: str
    source_path: str
    ldps: LdpsData
    ldps_pdb: str
    structure_path: str | None
    exp_map_path: str | None
    mc_map_path: str | None
    class_map_path: str | None
    ignored_inputs: list[str]


def _enhance_map_path(side_cfg: SideConfig, side_prepared: SidePrepared, field: str) -> str | None:
    """Map paths for enhance scoring (class maps remain available when --consider_class_map is set)."""
    prepared_val = getattr(side_prepared, field, None)
    if prepared_val is not None:
        return str(prepared_val)
    cfg_val = getattr(side_cfg, field, None)
    return str(cfg_val) if cfg_val is not None else None


def _infer_exp_map_from_mc_path(mc_map_path: str | None) -> str | None:
    """Infer EMD experimental map from pred_map layout, e.g. .../8097_5IOU/mc_pred.mrc."""
    if not mc_map_path:
        return None
    match = re.match(r"^(\d+)_", Path(mc_map_path).parent.name)
    if not match:
        return None
    candidate = Path(f"/data_gu02/hcao/Database/maps/emd_{match.group(1)}.map")
    return str(candidate) if candidate.is_file() else None


def _enhance_exp_map_path(side_cfg: SideConfig, side_prepared: SidePrepared) -> str | None:
    explicit = _enhance_map_path(side_cfg, side_prepared, "exp_map_path")
    if explicit:
        return explicit
    inferred = _infer_exp_map_from_mc_path(_enhance_map_path(side_cfg, side_prepared, "mc_map_path"))
    if inferred:
        print(f"# [Run] inferred exp map for {side_prepared.name}: {inferred}")
    return inferred


class EmmatchRunWorkflow:
    """Main workflow executor for `emmatch run`."""

    def __init__(self, args) -> None:
        self.args = args
        self.t0 = perf_counter()

        configure_threading(int(self.args.num_threads), int(self.args.stacksize))
        self.gpu_status = detect_gpu_backends()
        self.use_gpu, reason = resolve_use_gpu(self.args.gpu, self.args.use_cpu, self.gpu_status)

        print(
            "# [Run] CUDA backends | "
            f"torch={self.gpu_status.torch_cuda} numba={self.gpu_status.numba_cuda}"
        )
        if int(self.gpu_status.total_mem_bytes) > 0:
            free_gb = float(self.gpu_status.free_mem_bytes) / (1024.0**3)
            total_gb = float(self.gpu_status.total_mem_bytes) / (1024.0**3)
            print(f"# [Run] CUDA device={self.gpu_status.device_name} free={free_gb:.2f}GB total={total_gb:.2f}GB")
        print(f"# [Run] Device request: gpu={self.args.gpu} use_cpu={bool(self.args.use_cpu)} -> use_gpu={self.use_gpu} ({reason})")
        print(
            "# [Run] Batch config | "
            f"pred={int(self.args.pred_batch_size)} "
            f"fft={int(self.args.match_fft_batch_size)} "
            f"fft_topk_mode={str(self.args.match_fft_topk_mode)}"
        )

        self.out_dir = str(Path(self.args.out_dir).resolve())
        os.makedirs(self.out_dir, exist_ok=True)
        self.temp_root = str(Path(self.out_dir) / "temp")

    @staticmethod
    def _abspath_or_none(path: str | None) -> str | None:
        if path is None:
            return None
        p = str(Path(path).expanduser().resolve())
        if not Path(p).exists():
            raise FileNotFoundError(f"Input path does not exist: {p}")
        return p

    def _resolve_side_config(self, name: str) -> SideConfig:
        ldps_path = self._abspath_or_none(getattr(self.args, f"{name}_ldps", None))
        exp_map = self._abspath_or_none(getattr(self.args, f"{name}_exp_map"))
        mc_map = self._abspath_or_none(getattr(self.args, f"{name}_mc_map"))
        class_map = self._abspath_or_none(getattr(self.args, f"{name}_class_map"))
        structure = self._abspath_or_none(getattr(self.args, f"{name}_structure"))

        if ldps_path is None and exp_map is None and mc_map is None and structure is None:
            raise ValueError(
                f"{name}: at least one of --{name}_ldps / --{name}_exp_map / --{name}_mc_map / --{name}_structure is required"
            )

        if class_map is not None and ldps_path is None and mc_map is None:
            if exp_map is None:
                raise ValueError(
                    f"{name}: --{name}_class_map requires --{name}_ldps or --{name}_mc_map or --{name}_exp_map"
                )
            class_map = None

        ignored: list[str] = []
        if ldps_path is not None:
            source_kind = "ldps"
            source_path = ldps_path
            if exp_map is not None:
                ignored.append(f"--{name}_exp_map")
            if mc_map is not None:
                ignored.append(f"--{name}_mc_map")
        elif mc_map is not None:
            source_kind = "mc_map"
            source_path = mc_map
            if exp_map is not None:
                ignored.append(f"--{name}_exp_map")
        elif exp_map is not None:
            source_kind = "exp_map"
            source_path = exp_map
        else:
            source_kind = "structure"
            source_path = structure  # type: ignore[assignment]

        if source_kind not in {"ldps", "mc_map"} and class_map is not None:
            ignored.append(f"--{name}_class_map")
            class_map = None

        return SideConfig(
            name=name,
            ldps_path=ldps_path,
            exp_map_path=exp_map,
            mc_map_path=mc_map,
            class_map_path=class_map if source_kind in {"ldps", "mc_map"} else None,
            structure_path=structure,
            source_kind=source_kind,
            source_path=source_path,
            ignored_inputs=ignored,
        )

    @staticmethod
    def _write_candidates(path: str, alignment) -> str:
        out = str(Path(path).resolve())
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle, delimiter="\t")
            writer.writerow(
                [
                    "rank",
                    "base_score",
                    "base_score_z",
                    "label_penalty",
                    "mismatch_ratio",
                    "ranking_score",
                    "euler_z_rad",
                    "euler_y_rad",
                    "euler_x_rad",
                    "tx",
                    "ty",
                    "tz",
                ]
            )
            for c in alignment.candidates:
                t = transform_to_dict(c.transform)
                e = t["euler_zyx_rad"]
                tr = t["translation"]
                writer.writerow(
                    [
                        c.rank,
                        c.base_score,
                        c.base_score_z,
                        c.label_penalty,
                        c.mismatch_ratio,
                        c.ranking_score,
                        e[0],
                        e[1],
                        e[2],
                        tr[0],
                        tr[1],
                        tr[2],
                    ]
                )
        return out

    def _predict_maps_for_exp(self, side: SideConfig, side_dir: str) -> tuple[str, str]:
        pred_dir = str(Path(side_dir) / "pred")
        os.makedirs(pred_dir, exist_ok=True)

        pred_args = argparse.Namespace(
            input_map=side.source_path,
            out_dir=pred_dir,
            model_path=str(self.args.model_weight),
            batch_size=int(self.args.pred_batch_size),
            box_size=int(self.args.pred_box_size),
            stride=int(self.args.pred_stride),
            exp_percentile=float(self.args.pred_exp_percentile),
            contour=float(self.args.pred_contour),
            pred_assembly_mode=str(self.args.pred_assembly_mode),
            pred_gaussian_sigma_scale=float(self.args.pred_gaussian_sigma_scale),
            pred_retain_size=int(self.args.pred_retain_size),
            gpu=str(self.args.gpu),
            use_cpu=bool(self.args.use_cpu),
            ignore_nxyzstart=False,
            apix=float(self.args.apix),
        )
        stats = pred_exp_map_main(pred_args) or {}
        return str(stats["output_mc_map"]), str(stats["output_class_map"])

    def _prepare_side(self, side: SideConfig, side_dir: str, threshold: float, resolution: float) -> SidePrepared:
        os.makedirs(side_dir, exist_ok=True)
        ldps_dir = str(Path(side_dir) / "ldps")

        if side.source_kind == "ldps":
            os.makedirs(ldps_dir, exist_ok=True)
            ldps_path = str(side.ldps_path)
            effective_class = effective_class_map_path(self.args, side.class_map_path)
            if effective_class is not None:
                res = assign_labels_to_existing_ldps(
                    ldps_path=ldps_path,
                    class_map_path=str(effective_class),
                    vote_radius=float(self.args.ms_vote_radius),
                    resample_apix=float(self.args.apix),
                    vote_batch_size=int(self.args.ms_vote_batch_size),
                )
                ldps = res.ldps
                ldps_pdb = res.ldps_pdb
            else:
                ldps = load_ldps_pdb(ldps_path, source=ldps_path, default_label=1)
                ldps_pdb = ldps_path
            return SidePrepared(
                name=side.name,
                source_kind=side.source_kind,
                source_path=side.source_path,
                ldps=ldps,
                ldps_pdb=ldps_pdb,
                structure_path=side.structure_path,
                exp_map_path=side.exp_map_path,
                mc_map_path=side.mc_map_path,
                class_map_path=effective_class,
                ignored_inputs=side.ignored_inputs,
            )

        if side.source_kind == "structure":
            protein_atoms, nucleic_atoms = structure_atom_selection_from_args(self.args)
            ldps = extract_backbone_ldps(
                side.source_path,
                protein_atoms=protein_atoms,
                nucleic_atoms=nucleic_atoms,
            )
            ldps_pdb = write_ldps_pdb(str(Path(ldps_dir) / "ldps.pdb"), ldps=ldps, ter_each=True)
            return SidePrepared(
                name=side.name,
                source_kind=side.source_kind,
                source_path=side.source_path,
                ldps=ldps,
                ldps_pdb=ldps_pdb,
                structure_path=side.structure_path,
                exp_map_path=side.exp_map_path,
                mc_map_path=side.mc_map_path,
                class_map_path=None,
                ignored_inputs=side.ignored_inputs,
            )

        if side.source_kind == "mc_map" or side.source_kind == "exp_map":
            if getattr(self, "use_fortran_meanshift", False):
                prepared = _prepare_fortran_side(
                    args=self.args,
                    side_cfg=side,
                    side_dir=Path(side_dir),
                    use_gpu=bool(self.use_gpu),
                    resolution=float(resolution),
                    threshold=float(threshold),
                )
                return SidePrepared(
                    name=side.name,
                    source_kind=side.source_kind,
                    source_path=side.source_path,
                    ldps=prepared.ldps,
                    ldps_pdb=prepared.ldps_pdb,
                    structure_path=side.structure_path,
                    exp_map_path=side.exp_map_path,
                    mc_map_path=prepared.mc_map_path,
                    class_map_path=prepared.class_map_path,
                    ignored_inputs=side.ignored_inputs,
                )

            if side.source_kind == "mc_map" or self._skip_deep_learning(side.name):
                if side.source_kind == "mc_map":
                    mc_map_path = str(side.mc_map_path)
                    class_map_path = effective_class_map_path(self.args, str(side.class_map_path) if side.class_map_path is not None else None)
                else:
                    mc_map_path = str(side.source_path)
                    class_map_path = None
                    from emmatch.pipeline.exp_map_threshold import threshold_for_original_map

                    threshold, threshold_source = threshold_for_original_map(
                        self.args, side.name, mc_map_path, float(resolution)
                    )
                    print(
                        f"# [Run] {side.name}: deep learning skipped; mean-shift uses {mc_map_path} "
                        f"contour={threshold:.6g} ({threshold_source})"
                    )
            else:
                mc_map_path, predicted_class = self._predict_maps_for_exp(side, side_dir)
                class_map_path = effective_class_map_path(self.args, predicted_class)

            res = extract_ldps_from_maps(
                mc_map_path=str(mc_map_path),
                class_map_path=class_map_path,
                out_dir=ldps_dir,
                resolution=float(resolution),
                threshold=float(threshold),
                max_shift=float(self.args.ms_max_shift),
                merge_cut=float(self.args.ms_merge_cut),
                density_cut=float(self.args.ms_density_cut),
                use_gpu=bool(self.use_gpu),
                vote_radius=float(self.args.ms_vote_radius),
                resample_apix=float(self.args.apix),
                num_threads=int(self.args.num_threads),
                mean_shift_max_iter=int(getattr(self.args, "ms_max_iter", 256)),
                vote_batch_size=int(self.args.ms_vote_batch_size),
                ms_mode=self.args.ms_mode,
                merge_backend=str(getattr(self.args, "ms_merge_backend", "ckdtree")),
            )

            return SidePrepared(
                name=side.name,
                source_kind=side.source_kind,
                source_path=side.source_path,
                ldps=res.ldps,
                ldps_pdb=res.ldps_pdb,
                structure_path=side.structure_path,
                exp_map_path=side.exp_map_path,
                mc_map_path=str(mc_map_path),
                class_map_path=class_map_path,
                ignored_inputs=side.ignored_inputs,
            )

        raise ValueError(f"Unsupported side source_kind: {side.source_kind}")

    def _predict_only_side(self, side: SideConfig, side_dir: str) -> dict:
        if side.source_kind != "exp_map":
            raise ValueError(
                f"--dl_only requires both inputs to resolve to exp_map. "
                f"{side.name} resolved to {side.source_kind}."
            )
        if self._skip_deep_learning(side.name):
            print(f"# [Run] {side.name}: deep learning skipped; original map kept at {side.source_path}")
            return {
                "source_kind": side.source_kind,
                "source_path": side.source_path,
                "ldps_path": side.ldps_path,
                "exp_map_path": side.exp_map_path,
                "pred_dir": None,
                "pred_mc_map_path": side.source_path,
                "pred_class_map_path": None,
                "ignored_inputs": side.ignored_inputs,
                "runtime_sec": 0.0,
                "skip_deep_learning": True,
            }
        pred_dir = str(Path(side_dir) / "pred")
        os.makedirs(pred_dir, exist_ok=True)
        t0 = perf_counter()
        mc_map_path, class_map_path = self._predict_maps_for_exp(side, side_dir)
        dt = perf_counter() - t0
        print(f"# [Run] {side.name} dl_only prediction finished in {dt:.3f}s")
        return {
            "source_kind": side.source_kind,
            "source_path": side.source_path,
            "ldps_path": side.ldps_path,
            "exp_map_path": side.exp_map_path,
            "pred_dir": pred_dir,
            "pred_mc_map_path": str(mc_map_path),
            "pred_class_map_path": str(class_map_path),
            "ignored_inputs": side.ignored_inputs,
            "runtime_sec": dt,
        }

    def _write_summary(self, summary: dict) -> str:
        summary_path = str(Path(self.out_dir) / "summary.json")
        with open(summary_path, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
            handle.write("\n")
        return summary_path

    @staticmethod
    def _force_single_label(ldps: LdpsData) -> LdpsData:
        labels = np.ones((ldps.n,), dtype=np.int32)
        return LdpsData(
            coords=ldps.coords.copy(),
            densities=ldps.densities.copy(),
            labels=labels,
            source=ldps.source,
        )

    @property
    def match_backend_name(self) -> str:
        return "ftmatch"

    def _align_ldps(
        self,
        *,
        ft_fixed: LdpsData,
        ft_moving: LdpsData,
        match_dir: str,
        ftmatch_overrides: dict[str, object] | None = None,
    ):
        overrides = ftmatch_overrides or {}
        candidate_pool_size = overrides.get("candidate_pool_size")
        if candidate_pool_size is not None:
            candidate_pool_size = int(candidate_pool_size)
            if candidate_pool_size <= 0:
                candidate_pool_size = None
        alignment = align_ldps_ftmatch(
            fixed=ft_fixed,
            moving=ft_moving,
            resolution1=float(self.args.resolution2),
            resolution2=float(self.args.resolution1),
            angle_step=float(self.args.match_angle_step),
            fft_grid=float(self.args.match_fft_grid),
            simplex_grid=float(self.args.match_simplex_grid),
            num_trans=int(self.args.match_num_trans),
            rmsd_cut=float(self.args.match_rmsd_cut),
            cutoff_score=float(self.args.match_cutoff_score),
            n_top=int(overrides.get("n_top", self.args.match_n_top)),
            n_least=int(overrides.get("n_least", self.args.match_n_least)),
            use_gpu=bool(self.gpu_status.numba_cuda) and bool(self.use_gpu),
            deterministic=bool(self.args.deterministic),
            random_seed=int(self.args.random_seed),
            top_k=int(self.args.top_k),
            fft_batch_size=int(self.args.match_fft_batch_size),
            fft_topk_mode=str(self.args.match_fft_topk_mode),
            simplex_topn=int(self.args.match_simplex_topn),
            simplex_seed_pool_factor=float(
                overrides.get(
                    "simplex_seed_pool_factor",
                    getattr(self.args, "match_simplex_seed_pool_factor", 1.0),
                )
            ),
            simplex_seed_pool_cap=int(getattr(self.args, "match_simplex_seed_pool_cap", 768)),
            cluster_diversity_fraction=float(
                overrides.get(
                    "cluster_diversity_fraction",
                    getattr(self.args, "match_cluster_diversity_fraction", 1.0),
                )
            ),
            cluster_diversity_pool_factor=float(
                overrides.get(
                    "cluster_diversity_pool_factor",
                    getattr(self.args, "match_cluster_diversity_pool_factor", 1.0),
                )
            ),
            cluster_input_cap=int(getattr(self.args, "match_cluster_input_cap", 600)),
            candidate_pool_size=candidate_pool_size,
            strict_fortran_parity=True,
        )
        return alignment, "ftmatch_align"

    @staticmethod
    def _write_debug_tsv(path: str, rows: list[dict[str, object]]) -> str | None:
        if not rows:
            return None
        out = str(Path(path).resolve())
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(rows[0].keys())
        with open(out, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        return out

    @staticmethod
    def _exp_pose_mix_mode(args) -> tuple[str, float | None]:
        raw = str(getattr(args, "exp_pose_mix_alpha", "0.0") or "0.0").strip().lower()
        if raw == "auto":
            return "auto", None
        alpha = float(raw)
        return "fixed", float(max(0.0, min(1.0, alpha)))

    def _skip_deep_learning(self, side_name: str) -> bool:
        index = 1 if side_name == "input1" else 2
        return bool(getattr(self.args, f"skip_deep_learning{index}", False))

    def _side_needs_prediction(self, side: SideConfig) -> bool:
        return side.source_kind == "exp_map" and not self._skip_deep_learning(side.name)

    def run(self):
        from emmatch.utils.resolution import apply_resolution_policy

        apply_resolution_policy(self.args)
        mode, alpha = self._exp_pose_mix_mode(self.args)
        if mode == "auto":
            from emmatch.pipeline.workflow_pose_mix import run_pose_mix

            return run_pose_mix(self, alpha=None, auto_alpha=True)
        if alpha <= 0.0:
            return self._run_mainline()
        from emmatch.pipeline.workflow_pose_mix import run_exp_only, run_pose_mix

        if alpha >= 1.0:
            return run_exp_only(self)
        return run_pose_mix(self, alpha=alpha, auto_alpha=False)

    def _run_mainline(self):
        stage_times: dict[str, float] = {}

        side1_cfg = self._resolve_side_config("input1")
        side2_cfg = self._resolve_side_config("input2")

        pipeline_backend = resolve_pipeline_backend(self.args, self.gpu_status)
        print(f"# [Run] pipeline_backend={pipeline_backend}")
        self.use_fortran_meanshift = False
        if pipeline_backend == "python":
            print("# [Run] mean-shift backend=python_gpu (Fortran-parity map2gp/merge + numba_cuda shift)")
        if pipeline_backend == "fortran":
            return run_fortran_pipeline(
                args=self.args,
                out_dir=self.out_dir,
                use_gpu=bool(self.use_gpu),
                gpu_status=self.gpu_status,
                side1_cfg=side1_cfg,
                side2_cfg=side2_cfg,
            )

        exp_prediction_needed = self._side_needs_prediction(side1_cfg) or self._side_needs_prediction(side2_cfg)
        if exp_prediction_needed and bool(self.args.use_cpu):
            raise RuntimeError(
                "exp-map deep prediction cannot run with `--use_cpu` in the current EMmatch build because "
                "the bundled main-chain checkpoint is Mamba-based and requires CUDA. Please rerun with the "
                "default GPU path (`--gpu 0`), or precompute mc_map/class_map first and then use those files as inputs."
            )
        if exp_prediction_needed and (not bool(self.gpu_status.torch_cuda)):
            raise RuntimeError(
                "exp-map deep prediction requires CUDA in the current EMmatch build, but torch CUDA is not available. "
                "Please verify the CUDA-enabled PyTorch environment and rerun with the default `--gpu 0`, "
                "or precompute mc_map/class_map first and then use those files as inputs."
            )

        for side in (side1_cfg, side2_cfg):
            if side.ignored_inputs:
                print(f"# [Run] {side.name}: ignored by priority: {', '.join(side.ignored_inputs)}")

        side1_dir = str(Path(self.temp_root) / "input1")
        side2_dir = str(Path(self.temp_root) / "input2")

        if bool(getattr(self.args, "dl_only", False)):
            t_stage = perf_counter()
            pred1 = self._predict_only_side(side1_cfg, side1_dir)
            stage_times["input1_predict_only"] = perf_counter() - t_stage

            t_stage = perf_counter()
            pred2 = self._predict_only_side(side2_cfg, side2_dir)
            stage_times["input2_predict_only"] = perf_counter() - t_stage

            runtime_sec = perf_counter() - self.t0
            summary = {
                "mode": "dl_only",
                "input1": pred1,
                "input2": pred2,
                "stage_times_sec": stage_times,
                "runtime_sec": runtime_sec,
            }
            summary_path = self._write_summary(summary)
            print("# [Run] dl_only=True, skipped LDPS/FTMatch alignment.")
            for stage_name, dt in stage_times.items():
                print(f"# [Run] Stage {stage_name} time consumption: {dt:.6f} s")
            print(f"# [Run] summary={summary_path}")
            print(f"# [Run] Total time consumption: {runtime_sec:.6f} s")
            return summary

        try:
            t_stage = perf_counter()
            side1 = self._prepare_side(
                side=side1_cfg,
                side_dir=side1_dir,
                threshold=float(self.args.ms_threshold1),
                resolution=float(self.args.resolution1),
            )
            stage_times["input1_prepare"] = perf_counter() - t_stage

            t_stage = perf_counter()
            side2 = self._prepare_side(
                side=side2_cfg,
                side_dir=side2_dir,
                threshold=float(self.args.ms_threshold2),
                resolution=float(self.args.resolution2),
            )
            stage_times["input2_prepare"] = perf_counter() - t_stage
        except PredictorNotReadyError as exc:
            raise RuntimeError(str(exc)) from exc

        print(f"# [Run] input1 (moving) source={side1.source_kind} ldps={side1.ldps.n}")
        print(f"# [Run] input2 (fixed) source={side2.source_kind} ldps={side2.ldps.n}")

        moving_side = side1
        fixed_side = side2
        if bool(getattr(self.args, "consider_class_map", False)):
            ft_moving = moving_side.ldps
            ft_fixed = fixed_side.ldps
        else:
            print("# [Run] consider_class_map disabled: using single LDPS class for mean-shift/FTMatch")
            ft_moving = self._force_single_label(moving_side.ldps)
            ft_fixed = self._force_single_label(fixed_side.ldps)

        match_dir = str(Path(self.temp_root) / "match")
        os.makedirs(match_dir, exist_ok=True)

        ft_moving_pdb = write_ldps_pdb(str(Path(match_dir) / "input1_ldps_for_ftmatch.pdb"), ft_moving, ter_each=True)
        ft_fixed_pdb = write_ldps_pdb(str(Path(match_dir) / "input2_ldps_for_ftmatch.pdb"), ft_fixed, ter_each=True)

        print(f"# [Run] match_backend={self.match_backend_name}")

        t_stage = perf_counter()
        alignment, align_stage_key = self._align_ldps(
            ft_fixed=ft_fixed,
            ft_moving=ft_moving,
            match_dir=match_dir,
            ftmatch_overrides={},
        )
        stage_times[align_stage_key] = perf_counter() - t_stage

        map_pose_global_search_info = None
        map_pose_local_refine_info = None
        if bool(getattr(self.args, "map_pose_global_search", False)):
            from emmatch.pipeline.map_global_search import global_map_pose_search

            t_stage = perf_counter()
            global_out = global_map_pose_search(
                alignment=alignment,
                moving_mc_map=moving_side.mc_map_path,
                fixed_mc_map=fixed_side.mc_map_path,
                apix=float(self.args.apix),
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

        if bool(getattr(self.args, "map_pose_local_refine", False)):
            from emmatch.pipeline.map_pose_local_refine import local_refine_map_pose

            t_stage = perf_counter()
            local_out = local_refine_map_pose(
                alignment=alignment,
                moving_mc_map=moving_side.mc_map_path,
                fixed_mc_map=fixed_side.mc_map_path,
                apix=float(self.args.apix),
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
        profile_write_outputs = bool(getattr(self.args, "profile_write_outputs", False))

        t_step = perf_counter()
        transform_json = save_transform_bundle(
            str(Path(match_dir) / "transform_rank1.json"),
            moving_to_fixed=best.transform,
            pivot_centre=moving_side.ldps.bbox_centroid(),
        )
        dt_transform_json = perf_counter() - t_step

        t_step = perf_counter()
        cand_tsv = self._write_candidates(str(Path(match_dir) / "candidates.tsv"), alignment)
        dt_candidates_tsv = perf_counter() - t_step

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

        t_step = perf_counter()
        moving_aligned_pdb = write_ldps_pdb(str(Path(match_dir) / "input1_aligned_ldps.pdb"), moving_aligned, ter_each=True)
        dt_moving_aligned_ldps = perf_counter() - t_step

        t_step = perf_counter()
        fixed_aligned_pdb = write_ldps_pdb(str(Path(match_dir) / "input2_aligned_ldps.pdb"), fixed_aligned, ter_each=True)
        dt_fixed_aligned_ldps = perf_counter() - t_step

        out_fmt = str(self.args.output_format).lower()
        ext = "pdb" if out_fmt == "pdb" else "cif"
        out_root = Path(self.out_dir)
        moving_to_fixed_structure = None
        fixed_to_moving_structure = None
        dt_side2_structure = 0.0
        dt_side1_structure = 0.0

        if moving_side.structure_path is not None:
            t_step = perf_counter()
            moving_to_fixed_structure = apply_transform_to_structure(
                input_path=moving_side.structure_path,
                output_path=str(out_root / f"moving_to_fixed.{ext}"),
                transform=best.transform,
                output_format=out_fmt,
                profile=profile_write_outputs,
                profile_tag="moving_to_fixed",
            )
            dt_side1_structure = perf_counter() - t_step
        if fixed_side.structure_path is not None:
            t_step = perf_counter()
            fixed_to_moving_structure = apply_transform_to_structure(
                input_path=fixed_side.structure_path,
                output_path=str(out_root / f"fixed_to_moving.{ext}"),
                transform=fixed_to_moving_tf,
                output_format=out_fmt,
                profile=profile_write_outputs,
                profile_tag="fixed_to_moving",
            )
            dt_side2_structure = perf_counter() - t_step

        if out_fmt == "pdb":
            if moving_to_fixed_structure is not None and str(moving_to_fixed_structure).lower().endswith(".cif"):
                print("# [Run] moving_to_fixed auto-switched to CIF because PDB limits were exceeded.")
            if fixed_to_moving_structure is not None and str(fixed_to_moving_structure).lower().endswith(".cif"):
                print("# [Run] fixed_to_moving auto-switched to CIF because PDB limits were exceeded.")

        keep_temp = bool(getattr(self.args, "keep_temp", False))
        deliverables = finalize_run_outputs(
            out_root,
            transform_json=transform_json,
            moving_to_fixed=moving_to_fixed_structure,
            fixed_to_moving=fixed_to_moving_structure,
            keep_temp=keep_temp,
        )
        transform_json = deliverables.transform_rank1
        moving_to_fixed_structure = deliverables.moving_to_fixed
        fixed_to_moving_structure = deliverables.fixed_to_moving
        stage_times["write_outputs"] = perf_counter() - t_stage
        if profile_write_outputs:
            print(
                "# [WriteOutputs] "
                f"transform_json={dt_transform_json:.6f}s "
                f"candidates_tsv={dt_candidates_tsv:.6f}s "
                f"ldps_input2={dt_moving_aligned_ldps:.6f}s "
                f"ldps_input1={dt_fixed_aligned_ldps:.6f}s "
                f"structure_input2={dt_side2_structure:.6f}s "
                f"structure_input1={dt_side1_structure:.6f}s "
                f"total={stage_times['write_outputs']:.6f}s"
            )

        runtime_sec = perf_counter() - self.t0
        summary = {
            "keep_temp": keep_temp,
            "consider_class_map": bool(getattr(self.args, "consider_class_map", False)),
            "outputs": {
                "transform_rank1": transform_json,
                "moving_to_fixed": moving_to_fixed_structure,
                "fixed_to_moving": fixed_to_moving_structure,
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
                "resolution_moving": float(self.args.resolution1),
                "resolution_fixed": float(self.args.resolution2),
                "match_backend": self.match_backend_name,
                "moving_ldps_for_ftmatch_pdb": ft_moving_pdb,
                "fixed_ldps_for_ftmatch_pdb": ft_fixed_pdb,
                "transform_rank1": transform_json,
                "candidates_tsv": cand_tsv,
                "moving_aligned_ldps": moving_aligned_pdb,
                "fixed_aligned_ldps": fixed_aligned_pdb,
                "moving_to_fixed": moving_to_fixed_structure,
                "fixed_to_moving": fixed_to_moving_structure,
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

        summary_path = self._write_summary(summary)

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
        print(f"# [Run] transform={transform_json}")
        if moving_to_fixed_structure is not None:
            print(f"# [Run] moving_to_fixed={moving_to_fixed_structure}")
        if fixed_to_moving_structure is not None:
            print(f"# [Run] fixed_to_moving={fixed_to_moving_structure}")
        print(f"# [Run] keep_temp={keep_temp}")
        print(f"# [Run] summary={summary_path}")
        print(f"# [Run] Total time consumption: {runtime_sec:.6f} s")
        return summary
