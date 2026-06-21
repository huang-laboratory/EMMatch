"""`emalign meanshift` — auto-select Python GPU or Fortran backend."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from emalign.pipeline.fortran_backend import _run_fortran_meanshift
from emalign.pipeline.fortran_backend import compile_fortran_binary
from emalign.pipeline.fortran_backend import resolve_fortran_compiler
from emalign.pipeline.ldps_io import write_ldps_pdb
from emalign.utils.runtime_config import configure_threading
from emalign.utils.runtime_config import detect_gpu_backends
from emalign.utils.runtime_config import resolve_alignment_backend


def configure_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--prob_map", "-i", type=str, required=True, help="Input main-chain probability map (.mrc/.map).")
    parser.add_argument("--class_map", "-c", type=str, default=None, help="Optional class map (0/1/2) for grid-level sign flip.")
    parser.add_argument("--out_dir", "-o", type=str, required=True, help="Output directory.")
    parser.add_argument("--threshold", "-t", "-ms1t", type=float, default=6.5, help="Probability threshold; voxels below are ignored. default: 6.5.")
    parser.add_argument(
        "--ms_exp_threshold",
        "-mset",
        type=float,
        default=None,
        help="Experimental-map seed threshold; None triggers ChimeraX-like auto (use with exp .map inputs). default: None.",
    )
    parser.add_argument("--resolution", "-r", type=float, default=6.0, help="Map resolution in Angstrom. default: 6.0.")
    parser.add_argument("--max_shift", "-ms", "--ms_max_shift", "-msms", type=float, default=1.5, help="Maximum mean-shift radius in Angstrom. default: 1.5.")
    parser.add_argument("--merge_cut", "-mc", "--ms_merge_cut", "-msmc", type=float, default=2.0, help="Merge radius in Angstrom. default: 2.0.")
    parser.add_argument("--density_cut", "-dc", "--ms_density_cut", "-msdc", type=float, default=0.0, help="Low-density filter fraction after merge. default: 0.0.")
    parser.add_argument("--apix", "-a", "-ba", type=float, default=1.0, help="Target voxel size in Angstrom. default: 1.0.")
    parser.add_argument("--num_threads", "-nt", "-bnt", type=int, default=16, help="CPU thread count. default: 16.")
    parser.add_argument("--stacksize", "-bst", type=int, default=1024, help="Thread stack size hint in MB. default: 1024.")
    parser.add_argument("--gpu", "-bg", type=str, default="0", help="CUDA device id for Python GPU path. default: 0.")
    parser.add_argument("--use_cpu", action="store_true", default=False, help="Force CPU; disables Python GPU auto selection.")
    parser.add_argument(
        "--backend",
        type=str.lower,
        choices=["auto", "python", "fortran"],
        default="auto",
        help="Mean-shift backend: auto (GPU→python, else fortran), python, or fortran. default: auto.",
    )
    parser.add_argument("--ms_mode", type=str.lower, choices=["numba", "numba_cuda"], default="numba_cuda", help="Python shift kernel. default: numba_cuda.")
    parser.add_argument(
        "--merge_backend",
        "--ms_merge_backend",
        type=str.lower,
        choices=["ckdtree", "fortran"],
        default="ckdtree",
        help="Python merge backend. default: ckdtree.",
    )
    parser.add_argument("--ms_max_iter", "-msmi", type=int, default=10000, help="Maximum mean-shift iterations per seed. default: 10000.")
    parser.add_argument("--force_rebuild", action="store_true", default=False, help="Force recompile Fortran binary (fortran backend only).")
    parser.add_argument(
        "--fortran_compiler",
        type=str.lower,
        choices=["auto", "ifort", "gfortran"],
        default="auto",
        help="Prebuilt Fortran binary variant (ifort or gfortran). default: auto.",
    )
    return parser


def _fortran_compiler_choice(args) -> str | None:
    choice = str(getattr(args, "fortran_compiler", "auto")).lower()
    return None if choice == "auto" else choice


def _execute_fortran(args) -> dict:
    compiler = _fortran_compiler_choice(args)
    compile_fortran_binary(
        "emalign_meanshift",
        "meanshift_driver.f90",
        force=bool(args.force_rebuild),
        compiler=compiler,
    )
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    class _Side:
        source_kind = "mc_map"
        source_path = str(args.prob_map)
        structure_path = None
        mc_map_path = str(args.prob_map)
        class_map_path = str(args.class_map) if args.class_map else None
        ignored_inputs: list[str] = []

    ms_args = argparse.Namespace(
        ms_max_shift=float(args.max_shift),
        ms_merge_cut=float(args.merge_cut),
        ms_density_cut=float(args.density_cut),
        apix=float(args.apix),
        num_threads=int(args.num_threads),
    )
    prepared = _run_fortran_meanshift(
        args=ms_args,
        side_cfg=_Side(),
        side_dir=out_dir,
        mc_map_path=str(args.prob_map),
        class_map_path=str(args.class_map) if args.class_map else None,
        resolution=float(args.resolution),
        threshold=float(args.threshold),
        fortran_compiler=compiler,
    )
    ldps_pdb = write_ldps_pdb(str(out_dir / "mc.pdb"), ldps=prepared.ldps, ter_each=True)
    return {
        "backend": f"fortran_meanshift_{resolve_fortran_compiler(compiler)}",
        "input_map": str(Path(args.prob_map).resolve()),
        "class_map": str(Path(args.class_map).resolve()) if args.class_map else None,
        "output_pdb": ldps_pdb,
        "output_txt": prepared.ldps_txt,
        "n_ldps": prepared.ldps.n,
        "stats": prepared.stats,
    }


def _execute_python(args) -> dict:
    from emalign.pipeline import prob_map_to_atom
    from emalign.pipeline.exp_map_threshold import resolve_ms_exp_threshold

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(getattr(args, "gpu", "0"))

    threshold = float(args.threshold)
    threshold_source = "user"
    exp_threshold = getattr(args, "ms_exp_threshold", None)
    if exp_threshold is not None or str(args.prob_map).lower().endswith(".map"):
        threshold, threshold_source = resolve_ms_exp_threshold(
            exp_threshold,
            str(args.prob_map),
            resolution=float(args.resolution),
            apix=float(args.apix),
        )
        print(f"# [MeanShift] exp threshold={threshold:.6g} ({threshold_source})")

    prob_args = argparse.Namespace(
        prob_map=str(args.prob_map),
        out_dir=str(out_dir),
        threshold=float(threshold),
        resolution=float(args.resolution),
        max_shift=float(args.max_shift),
        merge_cut=float(args.merge_cut),
        density_cut=float(args.density_cut),
        apix=float(args.apix),
        num_threads=int(args.num_threads),
        use_gpu=True,
        max_iter=int(args.ms_max_iter),
        ms_mode=str(args.ms_mode),
        class_map=str(args.class_map) if args.class_map else None,
        merge_backend=str(args.merge_backend),
        gpu=str(getattr(args, "gpu", "0")),
        use_cpu=False,
    )
    stats = prob_map_to_atom.main(prob_args) or {}
    from emalign.io.structure_io import parse_ldps

    mc_pdb = str(stats.get("output_path", out_dir / "mc.pdb"))
    coords_3n, dens = parse_ldps(mc_pdb)
    from emalign.pipeline.ldps_io import LdpsData

    ldps = LdpsData(
        coords=coords_3n.T.astype(np.float32),
        densities=dens.astype(np.float32),
        labels=np.ones((len(dens),), dtype=np.int32),
        source=str(args.prob_map),
    )
    ldps_pdb = write_ldps_pdb(str(out_dir / "ldps.pdb"), ldps=ldps, ter_each=True)
    return {
        "backend": "python_meanshift",
        "ms_mode": str(args.ms_mode),
        "merge_backend": str(args.merge_backend),
        "input_map": str(Path(args.prob_map).resolve()),
        "class_map": str(Path(args.class_map).resolve()) if args.class_map else None,
        "output_pdb": ldps_pdb,
        "output_txt": str(out_dir / "ldps.txt"),
        "n_ldps": int(stats.get("merged_points", 0)),
        "stats": stats,
    }


def execute(args) -> int:
    configure_threading(int(args.num_threads), int(args.stacksize))
    gpu_status = detect_gpu_backends()
    backend, _ = resolve_alignment_backend(
        str(getattr(args, "backend", "auto")),
        gpu_status=gpu_status,
        use_cpu=bool(getattr(args, "use_cpu", False)),
        command="MeanShift",
    )
    print(f"# [MeanShift] selected_backend={backend}")

    summary = _execute_python(args) if backend == "python" else _execute_fortran(args)
    out_dir = Path(args.out_dir).resolve()
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0
