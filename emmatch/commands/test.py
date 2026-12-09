"""`emmatch test` command."""

from __future__ import annotations

import argparse

from emmatch.pipeline.workflow import EmmatchRunWorkflow


def configure_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    basic_groups = parser.add_argument_group("Basic Arguments")
    basic_groups.add_argument("--out_dir", "-bo", type=str, required=True, help="Output directory. All intermediate and final results are written under this directory. required.")
    basic_groups.add_argument(
        "--resolution1",
        "-br1",
        type=float,
        required=True,
        help="Input1 (moving). " + "Resolution in Angstrom. Recommended 2-15; values outside that range are clamped to 2 or 15. Set -1 to skip deep learning for this input and use the original map. Independent of input2. required.",
    )
    basic_groups.add_argument(
        "--resolution2",
        "-br2",
        type=float,
        required=True,
        help="Input2 (fixed/reference). " + "Resolution in Angstrom. Recommended 2-15; values outside that range are clamped to 2 or 15. Set -1 to skip deep learning for this input and use the original map. Independent of input1. required.",
    )
    basic_groups.add_argument("--output_format", "-bf", choices=["pdb", "cif"], default="cif", help="Output format for transformed structures; default: cif. If pdb is requested but PDB limits are exceeded, output automatically falls back to cif.")
    basic_groups.add_argument("--apix", "-ba", type=float, default=1.0, help="Target voxel size in Angstrom for map resampling before prediction and mean-shift; default: 1.0.")
    basic_groups.add_argument("--gpu", "-bg", type=str, default="0", help="GPU device id used when CUDA is available; default: 0.")
    basic_groups.add_argument("--use_cpu", action="store_true", default=False, help="Force CPU mode. Note: exp-map deep prediction is not available on CPU because the Mamba model requires GPU. default: False.")
    basic_groups.add_argument("--num_threads", "-bnt", type=int, default=16, help="Unified CPU thread count for OpenMP/BLAS in this run. default: 16.")
    basic_groups.add_argument("--stacksize", "-bst", type=int, default=1024, help="Thread stack size hint in MB; default: 1024.")
    basic_groups.add_argument("--deterministic", "-bd", action="store_true", default=False, help="Reserved for stricter reproducibility hooks (CuPy tie-break, GPU atomics). FTMatch simplex is always seeded via --random_seed. default: False.")
    basic_groups.add_argument("--random_seed", "-brs", type=int, default=1024, help="Random seed for FTMatch simplex initialization (matches Fortran iseed=1024). default: 1024.")
    basic_groups.add_argument("--profile_write_outputs", "-bpwo", action="store_true", default=False, help="Print fine-grained timing breakdown for write_outputs and structure transform IO. default: False.")
    basic_groups.add_argument("--keep_temp", action="store_true", default=False, help="Keep intermediate directories (input1/, input2/, match/ or temp/). Default: only summary.json, transform_rank1.json, moving_to_fixed.*, and fixed_to_moving.* remain at out_dir root.")
    basic_groups.add_argument("--pipeline_backend", "-bpl", choices=["auto", "python", "fortran"], default="auto", help="Pipeline backend. auto=python GPU when numba CUDA is available, else fortran. default: auto.")

    input1_groups = parser.add_argument_group("Input1 Arguments (moving / A)")
    input1_groups.add_argument("--input1_ldps", "-i1l", type=str, default=None, help="Moving-side LDPS file (.pdb). Highest priority source for input1.")
    input1_groups.add_argument("--input1_exp_map", "-i1e", type=str, default=None, help="Moving experimental density map (.mrc/.map). Used when --input1_mc_map is not provided.")
    input1_groups.add_argument("--input1_mc_map", "-i1m", type=str, default=None, help="Moving main-chain probability map (.mrc/.map). Highest priority source for input1 LDPS.")
    input1_groups.add_argument("--input1_class_map", "-i1c", type=str, default=None, help="Optional moving class map (0/1/2); used with --input1_mc_map only when --consider_class_map is set.")
    input1_groups.add_argument("--input1_structure", "-i1s", type=str, default=None, help="Moving structure (.pdb/.cif). Used as LDPS source only if no map is provided; otherwise transformed to fixed frame (moving_to_fixed.*).")
    structure_groups = parser.add_argument_group("Structure-to-LDPS Arguments (atomic model / §2.4)")
    structure_groups.add_argument(
        "--structure_protein_atoms",
        type=str,
        default="CA",
        help="Comma-separated protein representative atom names for -i*s structure LDPS (MM-align default: CA).",
    )
    structure_groups.add_argument(
        "--structure_nucleic_atoms",
        type=str,
        default="C3',C3*",
        help="Comma-separated nucleic representative atom names for -i*s structure LDPS (MM-align default: C3', then C3*).",
    )

    input2_groups = parser.add_argument_group("Input2 Arguments (fixed / B / reference)")
    input2_groups.add_argument("--input2_ldps", "-i2l", type=str, default=None, help="Fixed-side LDPS file (.pdb). Highest priority source for input2.")
    input2_groups.add_argument("--input2_exp_map", "-i2e", type=str, default=None, help="Fixed/reference experimental density map (.mrc/.map). Used when --input2_mc_map is not provided.")
    input2_groups.add_argument("--input2_mc_map", "-i2m", type=str, default=None, help="Fixed main-chain probability map (.mrc/.map). Highest priority source for input2 LDPS.")
    input2_groups.add_argument("--input2_class_map", "-i2c", type=str, default=None, help="Optional fixed class map (0/1/2); used with --input2_mc_map only when --consider_class_map is set.")
    input2_groups.add_argument("--input2_structure", "-i2s", type=str, default=None, help="Fixed/reference structure (.pdb/.cif). Optional; if provided, writes fixed_to_moving.*.")

    predict_groups = parser.add_argument_group("Prediction Arguments")
    predict_groups.add_argument(
        "--model_weight",
        "-pmw",
        type=str,
        default="bimcunet.pt",
        help=(
            "BiMCUNet joint exp->(mc,class) checkpoint for exp-map inputs. "
            "Default auto-discovers bimcunet.pt under emmatch/model_weights/."
        ),
    )
    predict_groups.add_argument(
        "--consider_class_map",
        action="store_true",
        default=False,
        help=(
            "Consider class labels in mean-shift/FTMatch: apply predicted/user class maps on map inputs, "
            "and retain structure-derived LDPS labels (protein=1, nucleic=2). "
            "By default, class maps are ignored and LDPS labels are collapsed to a single class."
        ),
    )
    predict_groups.add_argument("--pred_box_size", "-ppb", type=int, default=64, help="Sliding-window box size for exp-map neural inference. default: 64.")
    predict_groups.add_argument("--pred_stride", "-pps", type=int, default=32, help="Sliding-window stride for exp-map neural inference. default: 32.")
    predict_groups.add_argument("--pred_batch_size", "-ppbs", type=int, default=8, help="Batch size for exp-map neural inference on GPU. Reduce on 8GB GPUs. default: 8.")
    predict_groups.add_argument("--pred_contour", "-ppc", type=float, default=1e-6, help="Contour mask threshold applied to predicted mc/class maps. default: 1e-6.")
    predict_groups.add_argument("--pred_exp_percentile", "-ppe", type=float, default=99.999, help="Percentile used when normalizing exp maps. default: 99.999.")
    predict_groups.add_argument("--pred_assembly_mode", choices=["mean", "gaussian", "retain"], default="gaussian", help="Patch assembly mode for exp-map prediction; choices: mean|gaussian|retain; default: gaussian.")
    predict_groups.add_argument("--pred_gaussian_sigma_scale", type=float, default=0.5, help="Gaussian sigma scale for assembly when --pred_assembly_mode=gaussian; default: 0.5.")
    predict_groups.add_argument("--pred_retain_size", type=int, default=58, help="Centered retain region size when --pred_assembly_mode=retain; default: 58.")
    predict_groups.add_argument("--dl_only", action="store_true", default=False, help="Only run deep learning prediction for exp-map inputs (predict mc_map and class_map) and stop before LDPS/FTMatch alignment. Both inputs must resolve to exp_map when enabled. default: False.")

    meanshift_groups = parser.add_argument_group("Mean-shift Arguments")
    meanshift_groups.add_argument("--ms_threshold1", "-ms1t", type=float, default=6.5, help="Mean-shift seed threshold for input1 (moving) mc map. default: 6.5.")
    meanshift_groups.add_argument("--ms_threshold2", "-ms2t", type=float, default=6.5, help="Mean-shift seed threshold for input2 (fixed) mc map. default: 6.5.")
    meanshift_groups.add_argument("--ms_mode", type=str.lower, choices=["numba", "numba_cuda"], default="numba_cuda", help="Ignored in Fortran backend; kept for CLI compatibility.")
    meanshift_groups.add_argument("--ms_max_shift", "-msms", type=float, default=1.5, help="Maximum mean-shift displacement from the original seed in Angstrom. default: 1.5.")
    meanshift_groups.add_argument("--ms_merge_cut", "-msmc", type=float, default=2.0, help="Distance cutoff in Angstrom for merging mean-shift points into LDPS. default: 2.0.")
    meanshift_groups.add_argument(
        "--ms_merge_backend",
        type=str.lower,
        choices=["ckdtree", "fortran"],
        default="ckdtree",
        help="Python mean-shift merge backend: ckdtree (scipy, no Fortran) or fortran (O(n^2) numba). default: ckdtree.",
    )
    meanshift_groups.add_argument("--ms_density_cut", "-msdc", type=float, default=0.0, help="Fraction of low-probability points filtered during merge. default: 0.0.")
    meanshift_groups.add_argument("--ms_vote_radius", "-msvr", type=float, default=3.0, help="Class-voting radius in Angstrom around each LDPS when a class map is available. default: 3.0.")
    meanshift_groups.add_argument("--ms_max_iter", "-msmi", type=int, default=10000, help="Maximum iteration count for each mean-shift seed. default: 10000.")
    meanshift_groups.add_argument("--ms_vote_batch_size", "-msvb", type=int, default=8192, help="Batch size for GPU LDPS class voting. Reduce on 8GB GPUs. default: 8192.")
    meanshift_groups.add_argument(
        "--ms_exp_threshold1",
        "-mse1t",
        type=float,
        default=None,
        help="Mean-shift seed threshold for input1 (moving) exp map in the exp branch. default: None (auto, ChimeraX-like).",
    )
    meanshift_groups.add_argument(
        "--ms_exp_threshold2",
        "-mse2t",
        type=float,
        default=None,
        help="Mean-shift seed threshold for input2 (fixed) exp map in the exp branch. default: None (auto, ChimeraX-like).",
    )

    fusion_groups = parser.add_argument_group(
        "Exp/MC pose fusion",
        description=(
            "Dual-branch pose fusion after independent mean-shift + FTMatch on mc and exp maps. "
            "alpha=0 uses the mc branch only (default, identical to the legacy mainline). "
            "alpha=1 uses the exp branch only. Intermediate values merge both candidate pools."
        ),
    )
    fusion_groups.add_argument(
        "--exp_pose_mix_alpha",
        type=str,
        default="0.0",
        help=(
            "Blend weight for exp-branch pose scores. 0=mc only, 1=exp only, "
            "(0,1)=dual-branch merge, auto=data-driven dual-branch merge. default: 0.0."
        ),
    )

    ftmatch_groups = parser.add_argument_group("FTMatch Arguments")
    ftmatch_groups.add_argument("--match_angle_step", "-fmas", type=float, default=15.0, help="Euler angle sampling step in degrees for FFT rotational search. default: 15.0.")
    ftmatch_groups.add_argument("--match_fft_grid", "-fmfg", type=float, default=3.0, help="FFT search grid spacing in Angstrom. default: 3.0.")
    ftmatch_groups.add_argument("--match_simplex_grid", "-fmsg", type=float, default=1.5, help="Simplex refinement grid spacing in Angstrom. default: 1.5.")
    ftmatch_groups.add_argument("--match_num_trans", "-fmnt", type=int, default=8, help="Number of best translations kept per rotation in the FFT stage. default: 8.")
    ftmatch_groups.add_argument("--match_fft_batch_size", "-fmfbs", type=int, default=48, help="Rotation batch size for GPU FFT correlation. Reduce on 8GB GPUs. default: 48.")
    ftmatch_groups.add_argument("--match_fft_topk_mode", "-fmftm", choices=["batch", "per_rotation"], default="batch", help="How FFT top-k translations are extracted on GPU. default: batch.")
    ftmatch_groups.add_argument("--match_rmsd_cut", "-fmrc", type=float, default=0.5, help="RMSD cutoff in Angstrom for clustering candidate transforms. default: 0.5.")
    ftmatch_groups.add_argument("--match_cutoff_score", "-fmcs", type=float, default=-0.5, help="Z-score cutoff for candidate filtering after clustering. default: -0.5.")
    ftmatch_groups.add_argument("--match_n_top", "-fmntp", type=int, default=30, help="Maximum number of candidates kept before cutoff filtering. default: 30.")
    ftmatch_groups.add_argument("--match_n_least", "-fmnls", type=int, default=5, help="Minimum number of candidates kept even when the cutoff is strict. default: 5.")
    ftmatch_groups.add_argument("--match_simplex_topn", "-fmstn", type=int, default=0, help="Number of FFT seeds sent to simplex refinement. Set <=0 to use all FFT candidates. default: 0.")
    ftmatch_groups.add_argument("--match_simplex_seed_pool_factor", type=float, default=1.0, help="FFT seed pool factor for simplex diversity selection. default: 1.0.")
    ftmatch_groups.add_argument("--match_simplex_seed_pool_cap", type=int, default=768, help="Hard cap on FFT seeds examined for simplex diversity. default: 768.")
    ftmatch_groups.add_argument("--match_cluster_diversity_fraction", type=float, default=1.0, help="Fraction of cluster reps kept by score before diversity supplementation. default: 1.0.")
    ftmatch_groups.add_argument("--match_cluster_diversity_pool_factor", type=float, default=1.0, help="Cluster diversity pool factor. default: 1.0.")
    ftmatch_groups.add_argument("--match_cluster_input_cap", type=int, default=600, help="Hard cap on refined candidates for final clustering. default: 600.")
    ftmatch_groups.add_argument("--top_k", "-fmtk", type=int, default=20, help="Number of final transform candidates saved. default: 20.")

    enhance_groups = parser.add_argument_group(
        "Enhancement Arguments",
        description=(
            "Optional post-FTMatch map-pose enhancements. All disabled by default; "
            "the main pipeline is unchanged unless one of these flags is set. "
            "Enhance scoring uses only density maps (exp/class/mc); input structures "
            "are applied only when writing final aligned structure outputs."
        ),
    )
    enhance_groups.add_argument(
        "--map_pose_global_search",
        action="store_true",
        default=False,
        help=(
            "Search global map poses on an euler grid with map-centroid translation. "
            "Map-only overlap scoring (exp > class > mc). default: False."
        ),
    )
    enhance_groups.add_argument(
        "--map_pose_local_refine",
        action="store_true",
        default=False,
        help=(
            "Locally refine pose with dense translation/euler grids. "
            "Map-only overlap scoring (CUDA batch when available). default: False."
        ),
    )
    return parser


def execute(args) -> int:
    EmmatchRunWorkflow(args).run()
    return 0
