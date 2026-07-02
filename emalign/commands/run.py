"""`emalign run` command."""

from __future__ import annotations

import argparse
from pathlib import Path

from emalign.pipeline.workflow import EmalignRunWorkflow

_MAP_SUFFIXES = {".mrc", ".map", ".ccp4"}
_STRUCTURE_SUFFIXES = {".pdb", ".cif"}


def _classify_input(path: str, *, allow_structure: bool, arg_name: str) -> str:
    suffix = Path(path).suffix.lower()
    if suffix in _MAP_SUFFIXES:
        return "map"
    if allow_structure and suffix in _STRUCTURE_SUFFIXES:
        return "structure"
    allowed = sorted(_MAP_SUFFIXES | (_STRUCTURE_SUFFIXES if allow_structure else set()))
    allowed_text = ", ".join(allowed)
    raise ValueError(f"{arg_name} must end with one of: {allowed_text}")


def configure_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--input1", "-i1", type=str, required=True, help="Moving input path. Supports map (.mrc/.map/.ccp4) or structure (.pdb/.cif).")
    parser.add_argument("--input2", "-i2", type=str, required=True, help="Fixed/reference input path. Supports map only (.mrc/.map/.ccp4).")
    parser.add_argument("--out_dir", "-bo", "-o", type=str, required=True, help="Output directory. All intermediate and final results are written under this directory. required.")
    parser.add_argument("--resolution1", "-br1", "-r1", type=float, default=4.0, help="Input1 (moving) map/structure resolution in Angstrom. default: 4.0.")
    parser.add_argument("--resolution2", "-br2", "-r2", type=float, default=4.0, help="Input2 (fixed/reference) map resolution in Angstrom. default: 4.0.")
    parser.add_argument("--gpu", "-bg", "-g", type=str, default="0", help="GPU device id used when CUDA is available; default: 0.")
    parser.add_argument("--num_threads", "-bnt", "-nt", type=int, default=16, help="Unified CPU thread count for OpenMP/BLAS in this run. default: 16.")
    parser.add_argument("--pred_stride", "-pps", "-s", type=int, default=32, help="Sliding-window stride for exp-map neural inference. default: 32.")
    parser.add_argument("--pred_batch_size", "-ppbs", "-b", type=int, default=8, help="Batch size for exp-map neural inference on GPU. Reduce on 8GB GPUs. default: 8.")
    parser.add_argument("--consider_class_map", action="store_true", default=False, help="Consider class labels in mean-shift/FTMatch.")
    parser.add_argument(
        "--exp_pose_mix_alpha",
        type=str,
        default="0.0",
        help=(
            "Blend weight for exp-branch pose scores. 0=mc only, 1=exp only, "
            "(0,1)=dual-branch merge, auto=data-driven dual-branch merge. default: 0.0."
        ),
    )
    parser.add_argument("--enhance", action="store_true", default=False, help="Enable both global-search and local-refine enhancement stages.")
    parser.add_argument("--keep_temp", action="store_true", default=False, help="Keep intermediate directories.")
    return parser


def _build_workflow_args(args) -> argparse.Namespace:
    input1_kind = _classify_input(args.input1, allow_structure=True, arg_name="--input1/-i1")
    input2_kind = _classify_input(args.input2, allow_structure=False, arg_name="--input2/-i2")

    return argparse.Namespace(
        out_dir=str(args.out_dir),
        resolution1=float(args.resolution1),
        resolution2=float(args.resolution2),
        output_format="cif",
        apix=1.0,
        gpu=str(args.gpu),
        use_cpu=False,
        num_threads=int(args.num_threads),
        stacksize=1024,
        deterministic=False,
        random_seed=1024,
        profile_write_outputs=False,
        keep_temp=bool(args.keep_temp),
        pipeline_backend="auto",
        input1_ldps=None,
        input1_exp_map=str(args.input1) if input1_kind == "map" else None,
        input1_mc_map=None,
        input1_class_map=None,
        input1_structure=str(args.input1) if input1_kind == "structure" else None,
        input2_ldps=None,
        input2_exp_map=str(args.input2) if input2_kind == "map" else None,
        input2_mc_map=None,
        input2_class_map=None,
        input2_structure=None,
        structure_protein_atoms="CA",
        structure_nucleic_atoms="C3',C3*",
        model_weight="bimcunet.pt",
        consider_class_map=bool(args.consider_class_map),
        pred_box_size=64,
        pred_stride=int(args.pred_stride),
        pred_batch_size=int(args.pred_batch_size),
        pred_contour=1e-6,
        pred_exp_percentile=99.999,
        pred_assembly_mode="gaussian",
        pred_gaussian_sigma_scale=0.5,
        pred_retain_size=58,
        dl_only=False,
        ms_threshold1=6.5,
        ms_threshold2=6.5,
        ms_mode="numba_cuda",
        ms_max_shift=1.5,
        ms_merge_cut=2.0,
        ms_merge_backend="ckdtree",
        ms_density_cut=0.0,
        ms_vote_radius=3.0,
        ms_max_iter=10000,
        ms_vote_batch_size=8192,
        ms_exp_threshold1=None,
        ms_exp_threshold2=None,
        exp_pose_mix_alpha=str(args.exp_pose_mix_alpha),
        match_angle_step=15.0,
        match_fft_grid=3.0,
        match_simplex_grid=1.5,
        match_num_trans=8,
        match_fft_batch_size=48,
        match_fft_topk_mode="batch",
        match_rmsd_cut=0.5,
        match_cutoff_score=-0.5,
        match_n_top=30,
        match_n_least=5,
        match_simplex_topn=0,
        match_simplex_seed_pool_factor=1.0,
        match_simplex_seed_pool_cap=768,
        match_cluster_diversity_fraction=1.0,
        match_cluster_diversity_pool_factor=1.0,
        match_cluster_input_cap=600,
        top_k=20,
        map_pose_global_search=bool(args.enhance),
        map_pose_local_refine=bool(args.enhance),
    )


def execute(args) -> int:
    workflow_args = _build_workflow_args(args)
    EmalignRunWorkflow(workflow_args).run()
    return 0
