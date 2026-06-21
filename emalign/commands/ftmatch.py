"""`emalign ftmatch` — auto-select Python GPU or Fortran backend."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from emalign.pipeline.fortran_backend import _PreparedLdps
from emalign.pipeline.fortran_backend import _load_ldps_text
from emalign.pipeline.fortran_backend import _run_fortran_ftmatch
from emalign.pipeline.fortran_backend import _write_candidates_tsv
from emalign.pipeline.fortran_backend import compile_fortran_binary
from emalign.pipeline.fortran_backend import resolve_fortran_compiler
from emalign.pipeline.ftmatch_align import align_ldps_ftmatch
from emalign.pipeline.ldps_io import write_ldps_pdb
from emalign.pipeline.transforms import save_transform_bundle
from emalign.pipeline.transforms import transform_to_dict
from emalign.utils.runtime_config import configure_threading
from emalign.utils.runtime_config import detect_gpu_backends
from emalign.utils.runtime_config import resolve_alignment_backend


def configure_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--fixed_ldps", "-f", type=str, required=True, help="Fixed-side LDPS text file (x y z density per line).")
    parser.add_argument("--moving_ldps", "-m", type=str, required=True, help="Moving-side LDPS text file.")
    parser.add_argument("--out_dir", "-o", type=str, required=True, help="Output directory.")
    parser.add_argument("--resolution1", "-r1", "-br2", type=float, required=True, help="Fixed-side resolution in Angstrom.")
    parser.add_argument("--resolution2", "-r2", "-br1", type=float, required=True, help="Moving-side resolution in Angstrom.")
    parser.add_argument("--match_angle_step", "-as", "-fmas", type=float, default=15.0, help="Euler angle step in degrees. default: 15.0.")
    parser.add_argument("--match_fft_grid", "-fg", "-fmfg", type=float, default=3.0, help="FFT grid spacing in Angstrom. default: 3.0.")
    parser.add_argument("--match_simplex_grid", "-sg", "-fmsg", type=float, default=1.5, help="Simplex grid spacing in Angstrom. default: 1.5.")
    parser.add_argument("--match_num_trans", "-ntrans", "-fmnt", type=int, default=8, help="Top translations per rotation. default: 8.")
    parser.add_argument("--match_fft_batch_size", "-fmfbs", type=int, default=48, help="Rotation batch size for GPU FFT correlation. default: 48.")
    parser.add_argument("--match_fft_topk_mode", "-fmftm", choices=["batch", "per_rotation"], default="batch", help="GPU FFT top-k mode. default: batch.")
    parser.add_argument("--match_rmsd_cut", "-rc", "-fmrc", type=float, default=0.5, help="RMSD clustering cutoff in Angstrom. default: 0.5.")
    parser.add_argument("--match_n_top", "-ntp", "-fmntp", type=int, default=30, help="Maximum candidates before cutoff. default: 30.")
    parser.add_argument("--match_n_least", "-nls", "-fmnls", type=int, default=5, help="Minimum candidates kept. default: 5.")
    parser.add_argument("--match_cutoff_score", "-cs", "-fmcs", type=float, default=-0.5, help="Z-score cutoff. default: -0.5.")
    parser.add_argument("--match_simplex_topn", "-fmstn", type=int, default=0, help="FFT seeds sent to simplex; <=0 uses all. default: 0.")
    parser.add_argument("--match_simplex_seed_pool_factor", type=float, default=1.0, help="Simplex seed pool factor. default: 1.0.")
    parser.add_argument("--match_simplex_seed_pool_cap", type=int, default=768, help="Simplex seed pool cap. default: 768.")
    parser.add_argument("--match_cluster_diversity_fraction", type=float, default=1.0, help="Cluster diversity fraction. default: 1.0.")
    parser.add_argument("--match_cluster_diversity_pool_factor", type=float, default=1.0, help="Cluster diversity pool factor. default: 1.0.")
    parser.add_argument("--match_cluster_input_cap", type=int, default=600, help="Cluster input cap. default: 600.")
    parser.add_argument("--top_k", "-fmtk", type=int, default=20, help="Number of final transform candidates saved. default: 20.")
    parser.add_argument("--num_threads", "-nt", "-bnt", type=int, default=16, help="CPU thread count. default: 16.")
    parser.add_argument("--stacksize", "-bst", type=int, default=1024, help="Thread stack size hint in MB. default: 1024.")
    parser.add_argument("--gpu", "-bg", type=str, default="0", help="CUDA device id for Python GPU path. default: 0.")
    parser.add_argument("--use_cpu", action="store_true", default=False, help="Force CPU; disables Python GPU auto selection.")
    parser.add_argument(
        "--backend",
        type=str.lower,
        choices=["auto", "python", "fortran"],
        default="auto",
        help="FTMatch backend: auto (GPU→python, else fortran), python, or fortran. default: auto.",
    )
    parser.add_argument("--deterministic", "-bd", action="store_true", default=False, help="Stricter reproducibility hooks on GPU. default: False.")
    parser.add_argument("--random_seed", "-brs", type=int, default=1024, help="Simplex RNG seed. default: 1024.")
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


def _side_from_txt(path: str, source: str) -> _PreparedLdps:
    ldps = _load_ldps_text(path, source=source)
    side_dir = Path(path).resolve().parent
    ldps_pdb = write_ldps_pdb(str(side_dir / "ldps.pdb"), ldps=ldps, ter_each=True)
    return _PreparedLdps(
        source_kind="ldps_txt",
        source_path=str(Path(path).resolve()),
        ldps=ldps,
        ldps_pdb=ldps_pdb,
        ldps_txt=str(Path(path).resolve()),
        structure_path=None,
        mc_map_path=None,
        class_map_path=None,
        stats={"n_ldps": ldps.n},
    )


def _write_python_candidates(path: Path, alignment) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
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
    return str(path.resolve())


def _execute_fortran(args, out_dir: Path) -> dict:
    compiler = _fortran_compiler_choice(args)
    compile_fortran_binary(
        "emalign_ftmatch",
        "ftmatch_driver.f90",
        force=bool(args.force_rebuild),
        compiler=compiler,
    )
    fixed = _side_from_txt(str(args.fixed_ldps), source="fixed")
    moving = _side_from_txt(str(args.moving_ldps), source="moving")
    ft_args = argparse.Namespace(
        resolution1=float(args.resolution1),
        resolution2=float(args.resolution2),
        match_angle_step=float(args.match_angle_step),
        match_fft_grid=float(args.match_fft_grid),
        match_simplex_grid=float(args.match_simplex_grid),
        match_num_trans=int(args.match_num_trans),
        match_rmsd_cut=float(args.match_rmsd_cut),
        match_n_top=int(args.match_n_top),
        match_n_least=int(args.match_n_least),
        match_cutoff_score=float(args.match_cutoff_score),
        num_threads=int(args.num_threads),
    )
    candidates, ft_stats = _run_fortran_ftmatch(
        args=ft_args,
        fixed=fixed,
        moving=moving,
        out_root=out_dir,
        resolution_fixed=float(args.resolution1),
        resolution_moving=float(args.resolution2),
        fortran_compiler=compiler,
    )
    if not candidates:
        raise RuntimeError("Fortran FTMatch returned no candidates.")
    best = candidates[0]["transform"]
    match_dir = out_dir / "match"
    match_dir.mkdir(parents=True, exist_ok=True)
    transform_json = save_transform_bundle(
        match_dir / "transform_rank1.json",
        moving_to_fixed=best,
        pivot_centre=moving.ldps.bbox_centroid(),
    )
    cand_tsv = _write_candidates_tsv(match_dir / "candidates.tsv", candidates)
    return {
        "backend": f"fortran_ftmatch_{resolve_fortran_compiler(compiler)}",
        "fixed_ldps": str(Path(args.fixed_ldps).resolve()),
        "moving_ldps": str(Path(args.moving_ldps).resolve()),
        "transform_rank1": transform_json,
        "candidates_tsv": cand_tsv,
        "n_candidates": len(candidates),
        "ftmatch_stats": ft_stats,
    }


def _execute_python(args, out_dir: Path) -> dict:
    fixed = _load_ldps_text(str(args.fixed_ldps), source="fixed")
    moving = _load_ldps_text(str(args.moving_ldps), source="moving")
    alignment = align_ldps_ftmatch(
        fixed=fixed,
        moving=moving,
        resolution1=float(args.resolution1),
        resolution2=float(args.resolution2),
        angle_step=float(args.match_angle_step),
        fft_grid=float(args.match_fft_grid),
        simplex_grid=float(args.match_simplex_grid),
        num_trans=int(args.match_num_trans),
        rmsd_cut=float(args.match_rmsd_cut),
        cutoff_score=float(args.match_cutoff_score),
        n_top=int(args.match_n_top),
        n_least=int(args.match_n_least),
        use_gpu=True,
        deterministic=bool(args.deterministic),
        random_seed=int(args.random_seed),
        top_k=int(args.top_k),
        fft_batch_size=int(args.match_fft_batch_size),
        fft_topk_mode=str(args.match_fft_topk_mode),
        simplex_topn=int(args.match_simplex_topn),
        simplex_seed_pool_factor=float(args.match_simplex_seed_pool_factor),
        simplex_seed_pool_cap=int(args.match_simplex_seed_pool_cap),
        cluster_diversity_fraction=float(args.match_cluster_diversity_fraction),
        cluster_diversity_pool_factor=float(args.match_cluster_diversity_pool_factor),
        cluster_input_cap=int(args.match_cluster_input_cap),
        strict_fortran_parity=True,
    )
    if not alignment.candidates:
        raise RuntimeError("Python FTMatch returned no candidates.")
    match_dir = out_dir / "match"
    match_dir.mkdir(parents=True, exist_ok=True)
    transform_json = save_transform_bundle(
        match_dir / "transform_rank1.json",
        moving_to_fixed=alignment.best.transform,
        pivot_centre=alignment.moving_centroid,
    )
    cand_tsv = _write_python_candidates(match_dir / "candidates.tsv", alignment)
    return {
        "backend": "python_ftmatch",
        "random_seed": int(args.random_seed),
        "fixed_ldps": str(Path(args.fixed_ldps).resolve()),
        "moving_ldps": str(Path(args.moving_ldps).resolve()),
        "transform_rank1": transform_json,
        "candidates_tsv": cand_tsv,
        "n_candidates": len(alignment.candidates),
        "ftmatch_stats": {
            "mean_score": float(alignment.mean_score),
            "std_score": float(alignment.std_score),
            "n_candidates": len(alignment.candidates),
        },
    }


def execute(args) -> int:
    configure_threading(int(args.num_threads), int(args.stacksize))
    gpu_status = detect_gpu_backends()
    backend, _ = resolve_alignment_backend(
        str(getattr(args, "backend", "auto")),
        gpu_status=gpu_status,
        use_cpu=bool(getattr(args, "use_cpu", False)),
        command="FTMatch",
    )
    print(f"# [FTMatch] selected_backend={backend}")

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = _execute_python(args, out_dir) if backend == "python" else _execute_fortran(args, out_dir)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0
