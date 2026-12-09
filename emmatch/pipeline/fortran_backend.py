from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from emmatch.pipeline.ldps_io import LdpsData, write_ldps_pdb
from emmatch.pipeline.pred_exp_map import PredictorNotReadyError
from emmatch.pipeline.pred_exp_map import main as pred_exp_map_main
from emmatch.pipeline.structure_ldps import extract_backbone_ldps, structure_atom_selection_from_args
from emmatch.pipeline.run_outputs import effective_class_map_path, finalize_run_outputs
from emmatch.pipeline.structure_transform import apply_transform_to_structure
from emmatch.pipeline.transforms import RigidTransform, from_solution6_centered, save_transform_bundle, transform_to_dict


@dataclass
class _FortranCandidate:
    rank: int
    transform: RigidTransform


@dataclass
class _PreparedLdps:
    source_kind: str
    source_path: str
    ldps: LdpsData
    ldps_pdb: str
    ldps_txt: str
    structure_path: str | None
    mc_map_path: str | None
    class_map_path: str | None
    stats: dict


def _source_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "fortran"


def _build_root() -> Path:
    return _source_dir() / "_build"


def _binary_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "bin"


def _binary_path(tool_name: str) -> Path:
    return _binary_dir() / tool_name


def resolve_fortran_compiler(explicit: str | None = None) -> str:
    """Return ``ifort`` or ``gfortran`` for prebuilt/runtime Fortran binaries."""
    choice = (explicit or os.environ.get("EMMATCH_FORTRAN_COMPILER", "auto")).strip().lower()
    if choice in {"ifort", "intel"}:
        return "ifort"
    if choice in {"gfortran", "gnu", "gcc"}:
        return "gfortran"
    if shutil.which("ifort") is not None and _binary_path("emmatch_meanshift_ifort").exists():
        return "ifort"
    if _binary_path("emmatch_meanshift_gfortran").exists():
        return "gfortran"
    return "ifort" if shutil.which("ifort") is not None else "gfortran"


def fortran_binary_name(tool_base: str, compiler: str | None = None) -> str:
    return f"{tool_base}_{resolve_fortran_compiler(compiler)}"


def resolve_fortran_binary(tool_base: str, compiler: str | None = None) -> Path:
    primary = _binary_path(fortran_binary_name(tool_base, compiler))
    if primary.exists():
        return primary
    for alt in ("ifort", "gfortran"):
        alt_path = _binary_path(f"{tool_base}_{alt}")
        if alt_path.exists():
            return alt_path
    return primary


def _find_compiler(compiler: str | None = None) -> tuple[str, list[str], list[str], bool]:
    compiler_name = resolve_fortran_compiler(compiler)
    if compiler_name == "ifort":
        return (
            "ifort",
            [
                "ifort",
                "-openmp",
                "-I/usr/include",
                "-L/usr/lib/x86_64-linux-gnu",
            ],
            [
                "-lfftw3",
            ],
            False,
        )
    gfortran_cmd = [
        "gfortran",
        "-O3",
        "-fopenmp",
        "-I/usr/include",
        "-ffree-line-length-none",
        "-std=legacy",
    ]
    probe = subprocess.run(
        ["gfortran", "-fdec-format-defaults", "-E", "-x", "f95", "/dev/null"],
        check=False,
        capture_output=True,
    )
    if probe.returncode == 0:
        gfortran_cmd.append("-fdec-format-defaults")
    return (
        "gfortran",
        gfortran_cmd,
        [
            "-lfftw3",
            "-lfftw3f",
            "-lm",
        ],
        True,
    )


def _compat_patch(filename: str, content: str) -> str:
    patched = content.replace("(24x, a8, i)", "(24x, a8, i0)")
    patched = re.sub(r"(\w+)\s*==\s*\.true\.", r"\1 .eqv. .true.", patched)
    patched = re.sub(r"(\w+)\s*==\s*\.false\.", r"\1 .eqv. .false.", patched)
    return patched


def _fortran_source_dir(compiler: str | None = None) -> Path:
    src_dir = _source_dir()
    if any(src_dir.glob("*.f90")):
        return src_dir
    build_root = _build_root()
    compiler_name = resolve_fortran_compiler(compiler)
    fallback = build_root / ("src_compat" if compiler_name == "gfortran" else "src_ifort")
    if fallback.exists():
        return fallback
    return src_dir


def _prepare_build_tree(force: bool = False, compiler: str | None = None) -> tuple[Path, str, list[str], list[str], bool]:
    src_dir = _fortran_source_dir(compiler)
    build_root = _build_root()
    build_src = build_root / "src_compat"
    build_ifort = build_root / "src_ifort"

    compiler_name, compiler_cmd, link_flags, needs_compat = _find_compiler(compiler)
    build_dir = build_src if needs_compat else build_ifort
    if force and build_dir.exists():
        shutil.rmtree(build_dir)
    if not build_dir.exists():
        build_dir.mkdir(parents=True, exist_ok=True)

    for path in src_dir.iterdir():
        if not path.is_file():
            continue
        if path.suffix.lower() == ".mod":
            continue
        target = build_dir / path.name
        if needs_compat and path.suffix.lower() == ".f90":
            target.write_text(_compat_patch(path.name, path.read_text(encoding="utf-8")), encoding="utf-8")
        else:
            shutil.copy2(path, target)

    compat_random = """
subroutine seed(iseed)
implicit none
integer, intent(in) :: iseed
integer :: n, i
integer, allocatable :: seed_values(:)
call random_seed(size=n)
allocate(seed_values(n))
do i = 1, n
    seed_values(i) = iseed + 37 * (i - 1)
end do
call random_seed(put=seed_values)
deallocate(seed_values)
end subroutine seed

subroutine random(value)
implicit none
real, intent(out) :: value
call random_number(value)
end subroutine random
""".strip() + "\n"
    (build_dir / "compat_random.f90").write_text(compat_random, encoding="utf-8")

    _binary_dir().mkdir(parents=True, exist_ok=True)
    return build_dir, compiler_name, compiler_cmd, link_flags, needs_compat


def compile_fortran_binary(
    tool_base: str,
    main_source: str,
    force: bool = False,
    compiler: str | None = None,
) -> Path:
    binary = resolve_fortran_binary(tool_base, compiler=compiler)
    if binary.exists() and (not force):
        return binary

    allow_compile = force or os.environ.get("EMMATCH_FORTRAN_COMPILE", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    if not allow_compile:
        raise RuntimeError(
            f"Fortran binary not found: {binary.resolve()}. "
            "This release ships prebuilt binaries under emmatch/bin/ (see README.md). "
            "Reinstall the package or use the Python GPU backend."
        )

    build_root = _build_root()
    build_dir, compiler_name, compiler_cmd, link_flags, needs_compat = _prepare_build_tree(
        force=force,
        compiler=compiler,
    )
    binary = _binary_path(fortran_binary_name(tool_base, compiler))

    cmd = [*compiler_cmd, main_source]
    if needs_compat or tool_base == "emmatch_ftmatch":
        cmd.append("compat_random.f90")
    cmd.extend(link_flags)
    cmd.extend(["-o", str(binary)])

    proc = subprocess.run(
        cmd,
        cwd=str(build_dir),
        check=False,
        capture_output=True,
        text=True,
    )
    (build_root / "compile.stdout.log").write_text(proc.stdout, encoding="utf-8")
    (build_root / "compile.stderr.log").write_text(proc.stderr, encoding="utf-8")
    (build_root / "compile.meta.json").write_text(
        json.dumps(
            {
                "tool": fortran_binary_name(tool_base, compiler),
                "tool_base": tool_base,
                "main_source": main_source,
                "compiler": compiler_name,
                "needs_compat": needs_compat,
                "command": cmd,
                "cwd": str(build_dir.resolve()),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Failed to compile vendored Fortran EMmatch with {compiler_name}. "
            f"See {(build_root / 'compile.stderr.log').resolve()}"
        )
    return binary


def _stage_input_path(work_dir: Path, source_path: str, link_name: str) -> str:
    """Expose long/absolute map paths to Fortran via a local symlink."""
    work_dir.mkdir(parents=True, exist_ok=True)
    link_path = work_dir / link_name
    source = Path(source_path).resolve()
    if link_path.is_symlink() or link_path.exists():
        if link_path.is_symlink():
            if Path(os.readlink(link_path)).resolve() == source:
                return link_name
            link_path.unlink()
        elif link_path.resolve() == source:
            return link_name
        else:
            link_path.unlink()
    os.symlink(source, link_path)
    return link_name


def _read_stats_file(path: str | Path) -> dict[str, float | int | str]:
    out: dict[str, float | int | str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        key, raw = parts
        try:
            if any(ch in raw.lower() for ch in (".", "e")):
                out[key] = float(raw)
            else:
                out[key] = int(raw)
        except Exception:
            out[key] = raw
    return out


def _load_ldps_text(path: str, source: str) -> LdpsData:
    arr = np.loadtxt(path, dtype=np.float32)
    if arr.size == 0:
        return LdpsData(
            coords=np.zeros((0, 3), dtype=np.float32),
            densities=np.zeros((0,), dtype=np.float32),
            labels=np.zeros((0,), dtype=np.int32),
            source=source,
        )
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[1] < 4:
        raise ValueError(f"Invalid LDPS text format: {path}")
    return LdpsData(
        coords=arr[:, :3],
        densities=arr[:, 3],
        labels=np.ones((arr.shape[0],), dtype=np.int32),
        source=source,
    )


def _write_ldps_text(path: str | Path, ldps: LdpsData) -> str:
    out = str(Path(path).resolve())
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    arr = np.column_stack([ldps.coords, ldps.densities]).astype(np.float32, copy=False)
    np.savetxt(out, arr, fmt="%.8f")
    return out


def _predict_maps_for_exp(args, source_path: str, side_dir: Path, use_gpu: bool) -> tuple[str, str]:
    pred_dir = side_dir / "pred"
    pred_dir.mkdir(parents=True, exist_ok=True)
    pred_args = argparse.Namespace(
        input_map=source_path,
        out_dir=str(pred_dir),
        model_path=str(args.model_weight),
        batch_size=int(args.pred_batch_size),
        box_size=int(args.pred_box_size),
        stride=int(args.pred_stride),
        exp_percentile=float(args.pred_exp_percentile),
        contour=float(args.pred_contour),
        pred_assembly_mode=str(getattr(args, "pred_assembly_mode", "gaussian")),
        pred_gaussian_sigma_scale=float(getattr(args, "pred_gaussian_sigma_scale", 0.5)),
        pred_retain_size=int(getattr(args, "pred_retain_size", 58)),
        gpu=str(args.gpu),
        use_cpu=not bool(use_gpu),
        ignore_nxyzstart=False,
        apix=float(args.apix),
    )
    stats = pred_exp_map_main(pred_args) or {}
    return str(stats["output_mc_map"]), str(stats["output_class_map"])


def _predict_only_side(args, side_cfg, side_dir: Path, use_gpu: bool) -> dict:
    if side_cfg.source_kind != "exp_map":
        raise ValueError(
            f"--dl_only requires both inputs to resolve to exp_map. {side_cfg.name} resolved to {side_cfg.source_kind}."
        )
    t0 = perf_counter()
    mc_map_path, class_map_path = _predict_maps_for_exp(args, side_cfg.source_path, side_dir, use_gpu=use_gpu)
    dt = perf_counter() - t0
    return {
        "source_kind": side_cfg.source_kind,
        "source_path": side_cfg.source_path,
        "exp_map_path": side_cfg.exp_map_path,
        "pred_dir": str((side_dir / "pred").resolve()),
        "pred_mc_map_path": mc_map_path,
        "pred_class_map_path": class_map_path,
        "ignored_inputs": side_cfg.ignored_inputs,
        "runtime_sec": dt,
    }


def _run_fortran_meanshift(
    *,
    args,
    side_cfg,
    side_dir: Path,
    mc_map_path: str,
    class_map_path: str | None,
    resolution: float,
    threshold: float,
    fortran_compiler: str | None = None,
) -> _PreparedLdps:
    ldps_dir = side_dir / "ldps"
    ldps_dir.mkdir(parents=True, exist_ok=True)

    binary = compile_fortran_binary(
        "emmatch_meanshift",
        "meanshift_driver.f90",
        force=False,
        compiler=fortran_compiler,
    )
    raw_txt = ldps_dir / "ldps_raw.txt"
    stats_txt = ldps_dir / "meanshift_stats.txt"
    stdout_log = ldps_dir / "meanshift.stdout.log"
    stderr_log = ldps_dir / "meanshift.stderr.log"

    mc_arg = _stage_input_path(ldps_dir, mc_map_path, "input_mc.mrc")
    class_arg = "NONE"
    if class_map_path is not None:
        class_arg = _stage_input_path(ldps_dir, class_map_path, "input_class.mrc")

    cmd = [
        str(binary),
        mc_arg,
        "ldps_raw.txt",
        "meanshift_stats.txt",
        str(float(threshold)),
        str(float(resolution)),
        str(float(args.ms_max_shift)),
        str(float(args.ms_merge_cut)),
        str(float(args.ms_density_cut)),
        str(float(args.apix)),
        str(int(args.num_threads)),
        class_arg,
    ]
    proc = subprocess.run(cmd, cwd=str(ldps_dir), check=False, capture_output=True, text=True)
    stdout_log.write_text(proc.stdout, encoding="utf-8")
    stderr_log.write_text(proc.stderr, encoding="utf-8")
    if proc.returncode != 0 or (not raw_txt.exists()):
        raise RuntimeError(
            "Fortran mean-shift driver failed. "
            f"See {(stderr_log).resolve()} and {(stdout_log).resolve()}"
        )

    ldps = _load_ldps_text(str(raw_txt), source=mc_map_path)
    labels = np.ones((ldps.n,), dtype=np.int32) if ldps.n > 0 else np.zeros((0,), dtype=np.int32)
    ldps = LdpsData(
        coords=ldps.coords,
        densities=ldps.densities,
        labels=labels,
        source=mc_map_path,
    )

    ldps_pdb = write_ldps_pdb(str(ldps_dir / "ldps.pdb"), ldps=ldps, ter_each=True)
    ldps_txt = _write_ldps_text(ldps_dir / "ldps.txt", ldps)
    stats = _read_stats_file(stats_txt)
    stats["binary"] = str(binary.resolve())
    stats["stdout_log"] = str(stdout_log.resolve())
    stats["stderr_log"] = str(stderr_log.resolve())
    stats["raw_ldps_txt"] = str(raw_txt.resolve())

    return _PreparedLdps(
        source_kind=side_cfg.source_kind,
        source_path=side_cfg.source_path,
        ldps=ldps,
        ldps_pdb=ldps_pdb,
        ldps_txt=ldps_txt,
        structure_path=side_cfg.structure_path,
        mc_map_path=mc_map_path,
        class_map_path=class_map_path,
        stats=stats,
    )


def _prepare_fortran_side(args, side_cfg, side_dir: Path, use_gpu: bool, resolution: float, threshold: float) -> _PreparedLdps:
    if side_cfg.source_kind == "structure":
        ldps_dir = side_dir / "ldps"
        ldps_dir.mkdir(parents=True, exist_ok=True)
        protein_atoms, nucleic_atoms = structure_atom_selection_from_args(args)
        ldps = extract_backbone_ldps(
            side_cfg.source_path,
            protein_atoms=protein_atoms,
            nucleic_atoms=nucleic_atoms,
        )
        ldps_pdb = write_ldps_pdb(str(ldps_dir / "ldps.pdb"), ldps=ldps, ter_each=True)
        ldps_txt = _write_ldps_text(ldps_dir / "ldps.txt", ldps)
        return _PreparedLdps(
            source_kind=side_cfg.source_kind,
            source_path=side_cfg.source_path,
            ldps=ldps,
            ldps_pdb=ldps_pdb,
            ldps_txt=ldps_txt,
            structure_path=side_cfg.structure_path,
            mc_map_path=None,
            class_map_path=None,
            stats={"backend": "python_structure_ldps", "n_ldps": ldps.n},
        )

    skip_dl = bool(getattr(args, "skip_deep_learning1" if side_cfg.name == "input1" else "skip_deep_learning2", False))
    if side_cfg.source_kind == "mc_map" or (side_cfg.source_kind == "exp_map" and skip_dl):
        if side_cfg.source_kind == "mc_map":
            mc_map_path = str(side_cfg.mc_map_path)
            class_map_path = effective_class_map_path(args, str(side_cfg.class_map_path) if side_cfg.class_map_path is not None else None)
        else:
            mc_map_path = str(side_cfg.source_path)
            class_map_path = None
            from emmatch.pipeline.exp_map_threshold import threshold_for_original_map

            threshold, threshold_source = threshold_for_original_map(
                args, side_cfg.name, mc_map_path, float(resolution)
            )
            print(
                f"# [Run] {side_cfg.name}: deep learning skipped; mean-shift uses {mc_map_path} "
                f"contour={threshold:.6g} ({threshold_source})"
            )
    else:
        if not use_gpu:
            raise PredictorNotReadyError(
                "Fortran pipeline requested exp-map prediction, but no GPU is available. "
                "Please precompute mc_map/class_map first or rerun with CUDA."
            )
        mc_map_path, predicted_class = _predict_maps_for_exp(args, side_cfg.source_path, side_dir, use_gpu=use_gpu)
        class_map_path = effective_class_map_path(args, predicted_class)

    prepared = _run_fortran_meanshift(
        args=args,
        side_cfg=side_cfg,
        side_dir=side_dir,
        mc_map_path=mc_map_path,
        class_map_path=class_map_path,
        resolution=float(resolution),
        threshold=float(threshold),
    )
    prepared.stats["threshold_used"] = float(threshold)
    return prepared


_INNER_LOG_TAG_RE = re.compile(r"^\s*(?:\[[^\]]+\]\s*)+")
_OMP_STACKWARN_RE = re.compile(r"^OMP:\s*Warning\s*#181\b", re.IGNORECASE)
_FTMATCH_FFT_GRID_RE = re.compile(
    r"^\[FTMatch\]\s*The dimension of the FFT grid is:\s*(-?\d+)\s+(-?\d+)\s+(-?\d+)",
    re.IGNORECASE,
)
_FTMATCH_SIMPLEX_GRID_RE = re.compile(
    r"^\[Simplex\]\s*The dimension of the refinement grid is:\s*(-?\d+)\s+(-?\d+)\s+(-?\d+)",
    re.IGNORECASE,
)
_FTMATCH_ROTATIONS_RE = re.compile(r"^\[FTMatch\]\s*Number of rotations:\s*(\d+)", re.IGNORECASE)
_FTMATCH_FFT_TIME_RE = re.compile(
    r"^\[FTMatch\]\s*FFT alignment time consumption:\s*([0-9.+-Ee]+)\s*s",
    re.IGNORECASE,
)
_FTMATCH_SIMPLEX_TIME_RE = re.compile(
    r"^\[FTMatch\]\s*Simplex refinement time consumption:\s*([0-9.+-Ee]+)\s*s",
    re.IGNORECASE,
)


def _truthy_stat(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"1", "t", "true", "y", "yes"}


def _print_fortran_meanshift_logs(prepared: _PreparedLdps, threshold: float) -> None:
    """Emit MeanShift logs in the same shape as the Python GPU pipeline."""
    stats = prepared.stats
    mc_path = prepared.mc_map_path or prepared.source_path
    threshold_voxels = int(stats.get("threshold_voxels", 0))
    merged_points = int(stats.get("merged_points", prepared.ldps.n))
    runtime_sec = float(stats.get("runtime_sec", 0.0))

    print(f"# [MeanShift] Input map path: {mc_path}")
    print(f"# [MeanShift] Output MCP path: {prepared.ldps_pdb}")
    print(f"# [MeanShift] threshold: {threshold}")
    print("# [MeanShift] ms_mode=fortran")
    print(
        "# [MeanShift] "
        f"backend=fortran threshold_voxels={threshold_voxels} shifted={threshold_voxels}"
    )
    print(f"# [MeanShift] Points before merge: {threshold_voxels}")
    print(f"# [MeanShift] Points after merge: {merged_points}")
    if _truthy_stat(stats.get("class_sign_flip", False)):
        print("# [MeanShift] class_sign_flip=fortran_grid_vote")
    print(f"# [MeanShift] Mean shift time consumption {runtime_sec:.6f} s")


def _parse_fortran_ftmatch_stdout(text: str) -> dict[str, float | int | tuple[int, int, int]]:
    parsed: dict[str, float | int | tuple[int, int, int]] = {}
    for raw in text.splitlines():
        normalized = _normalize_stage_log_line(raw)
        if normalized is None:
            continue
        match = _FTMATCH_FFT_GRID_RE.match(normalized)
        if match:
            parsed["fft_grid"] = (int(match.group(1)), int(match.group(2)), int(match.group(3)))
            continue
        match = _FTMATCH_SIMPLEX_GRID_RE.match(normalized)
        if match:
            parsed["simplex_grid"] = (int(match.group(1)), int(match.group(2)), int(match.group(3)))
            continue
        match = _FTMATCH_ROTATIONS_RE.match(normalized)
        if match:
            parsed["n_rotations"] = int(match.group(1))
            continue
        match = _FTMATCH_FFT_TIME_RE.match(normalized)
        if match:
            parsed["fft_sec"] = float(match.group(1))
            continue
        match = _FTMATCH_SIMPLEX_TIME_RE.match(normalized)
        if match:
            parsed["simplex_sec"] = float(match.group(1))
    return parsed


def _print_fortran_ftmatch_logs(ft_stats: dict, stdout_text: str) -> None:
    """Emit FTMatch logs aligned with the Python GPU pipeline where possible."""
    parsed = _parse_fortran_ftmatch_stdout(stdout_text)
    runtime_sec = float(ft_stats.get("runtime_sec", 0.0))
    n_candidates = int(ft_stats.get("n_candidates", 0))
    mean_score = float(ft_stats.get("mean_score", 0.0))
    std_score = float(ft_stats.get("std_score", 0.0))

    print("# [Run] match_backend=fortran_ftmatch")
    print("# [FTMatch] Backend=fortran (prebuilt binary)")
    if "fft_grid" in parsed:
        nx, ny, nz = parsed["fft_grid"]
        print(f"# [FTMatch] FFT grid={nx} x {ny} x {nz}")
    if "n_rotations" in parsed:
        print(f"# [FTMatch] Number of rotations: {parsed['n_rotations']}")
    if "fft_sec" in parsed:
        print(f"# [FTMatch] FFT alignment time consumption: {parsed['fft_sec']:.6f} s")
    if "simplex_grid" in parsed:
        nx, ny, nz = parsed["simplex_grid"]
        print(f"# [FTMatch] Simplex grid={nx} x {ny} x {nz}")
    if "simplex_sec" in parsed:
        print(f"# [FTMatch] Simplex refinement time consumption: {parsed['simplex_sec']:.6f} s")
    print(f"# [FTMatch] total time consumption: {runtime_sec:.6f} s")
    print(
        "# [FTMatch] "
        f"n_candidates={n_candidates} mean_score={mean_score:.6E} std_score={std_score:.6E}"
    )


def _print_fortran_run_summary(
    *,
    args,
    side1: _PreparedLdps,
    side2: _PreparedLdps,
    candidates: list[dict],
    ft_stats: dict,
    stage_times: dict[str, float],
    transform_json: str,
    moving_to_fixed: str | None,
    fixed_to_moving: str | None,
    keep_temp: bool,
    summary_path: str,
    runtime_sec: float,
) -> None:
    best = candidates[0]
    best_base_score = float(best["base_score"])
    mean_score = float(ft_stats.get("mean_score", 0.0))
    std_score = float(ft_stats.get("std_score", 0.0))
    best_z = (best_base_score - mean_score) / std_score if std_score else 0.0

    if bool(getattr(args, "consider_class_map", False)):
        print("# [Run] consider_class_map enabled: class labels used in mean-shift/FTMatch")
    else:
        print("# [Run] consider_class_map disabled: using single LDPS class for mean-shift/FTMatch")

    print(f"# [Run] input1 (moving) source={side1.source_kind} ldps={side1.ldps.n}")
    print(f"# [Run] input2 (fixed) source={side2.source_kind} ldps={side2.ldps.n}")
    print("# [Run] label_mode=fortran_signed_density")
    print(
        "# [Run] "
        f"best_base_score={best_base_score:.6f} "
        f"best_base_score_z={best_z:.6f} "
        f"ranking_score={best_base_score:.6f} "
        f"mismatch=0.0000"
    )
    for stage_name, dt in stage_times.items():
        if stage_name == "fortran_compile":
            continue
        print(f"# [Run] Stage {stage_name} time consumption: {dt:.6f} s")
    print(f"# [Run] transform={transform_json}")
    if moving_to_fixed is not None:
        print(f"# [Run] moving_to_fixed={moving_to_fixed}")
    if fixed_to_moving is not None:
        print(f"# [Run] fixed_to_moving={fixed_to_moving}")
    print(f"# [Run] keep_temp={keep_temp}")
    print(f"# [Run] summary={summary_path}")
    print(f"# [Run] Total time consumption: {runtime_sec:.6f} s")


def _normalize_stage_log_line(line: str) -> str | None:
    """Strip nested Fortran tags like [EMmatch]; keep one Python-style stage tag at echo time."""
    stripped = line.strip()
    if not stripped:
        return None
    if _OMP_STACKWARN_RE.match(stripped):
        return None
    normalized = _INNER_LOG_TAG_RE.sub("", stripped).strip()
    return normalized or None


def _echo_log_file(path: Path, tag: str) -> None:
    """Mirror Fortran stage logs to stdout so batch jobs capture meanshift/ftmatch output."""
    # Path("") resolves to cwd ('.') which exists but is not a log file.
    if not str(path).strip() or not path.is_file():
        return
    text = path.read_text(encoding="utf-8", errors="replace").rstrip()
    if not text:
        return
    lines: list[str] = []
    for raw in text.splitlines():
        normalized = _normalize_stage_log_line(raw)
        if normalized is not None:
            lines.append(normalized)
    if not lines:
        return
    print(f"# [{tag}] log={path}")
    for line in lines:
        print(f"# [{tag}] {line}")


def _parse_fortran_candidates(path: str) -> np.ndarray:
    rows: list[list[float]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("phi "):
                continue
            rows.append([float(v) for v in line.split()])
    if not rows:
        return np.zeros((0, 8), dtype=np.float32)
    return np.asarray(rows, dtype=np.float32)


def _run_fortran_ftmatch(
    args,
    fixed: _PreparedLdps,
    moving: _PreparedLdps,
    out_root: Path,
    *,
    resolution_fixed: float,
    resolution_moving: float,
    fortran_compiler: str | None = None,
) -> tuple[list[dict], dict]:
    match_dir = out_root / "match"
    match_dir.mkdir(parents=True, exist_ok=True)

    binary = compile_fortran_binary(
        "emmatch_ftmatch",
        "ftmatch_driver.f90",
        force=False,
        compiler=fortran_compiler,
    )
    raw_tsv = match_dir / "fortran_candidates_raw.tsv"
    stats_txt = match_dir / "fortran_ftmatch_stats.txt"
    stdout_log = match_dir / "fortran_ftmatch.stdout.log"
    stderr_log = match_dir / "fortran_ftmatch.stderr.log"

    cmd = [
        str(binary),
        fixed.ldps_txt,
        moving.ldps_txt,
        str(raw_tsv),
        str(stats_txt),
        str(float(resolution_fixed)),
        str(float(resolution_moving)),
        str(float(args.match_angle_step)),
        str(float(args.match_fft_grid)),
        str(float(args.match_simplex_grid)),
        str(int(args.match_num_trans)),
        str(float(args.match_rmsd_cut)),
        str(int(args.match_n_top)),
        str(int(args.match_n_least)),
        str(float(args.match_cutoff_score)),
        str(int(args.num_threads)),
    ]

    proc = subprocess.run(cmd, cwd=str(match_dir), check=False, capture_output=True, text=True)
    stdout_log.write_text(proc.stdout, encoding="utf-8")
    stderr_log.write_text(proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(
            "Fortran FTMatch driver failed. "
            f"See {(stderr_log).resolve()} and {(stdout_log).resolve()}"
        )

    rows = _parse_fortran_candidates(str(raw_tsv))
    moving_centroid = moving.ldps.bbox_centroid()

    scored: list[dict] = []
    for idx, row in enumerate(rows, start=1):
        sol6 = np.asarray(row[:6], dtype=np.float32)
        base = float(row[6])
        rmsd = float(row[7])
        tf = from_solution6_centered(sol6, moving_centroid=moving_centroid)
        penalty = 0.0
        mismatch_ratio = 0.0
        scored.append(
            {
                "raw_rank": idx,
                "solution6": sol6,
                "base_score": base,
                "rmsd": rmsd,
                "label_penalty": penalty,
                "mismatch_ratio": mismatch_ratio,
                "total_score": base + penalty,
                "transform": tf,
            }
        )

    scored.sort(key=lambda x: float(x["total_score"]))
    for rank, item in enumerate(scored, start=1):
        item["rank"] = rank

    stats = _read_stats_file(stats_txt)
    stats["binary"] = str(binary.resolve())
    stats["stdout_log"] = str(stdout_log.resolve())
    stats["stderr_log"] = str(stderr_log.resolve())
    stats["raw_candidates_tsv"] = str(raw_tsv.resolve())
    return scored, stats


def _write_candidates_tsv(path: str, candidates: list[dict]) -> str:
    out = str(Path(path).resolve())
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(
            [
                "rank",
                "base_score",
                "label_penalty",
                "mismatch_ratio",
                "total_score",
                "euler_z_rad",
                "euler_y_rad",
                "euler_x_rad",
                "tx",
                "ty",
                "tz",
                ]
            )
        for cand in candidates:
            payload = transform_to_dict(cand["transform"])
            euler = payload["euler_zyx_rad"]
            trans = payload["translation"]
            writer.writerow(
                [
                    cand["rank"],
                    cand["base_score"],
                    cand["label_penalty"],
                    cand["mismatch_ratio"],
                    cand["total_score"],
                    euler[0],
                    euler[1],
                    euler[2],
                    trans[0],
                    trans[1],
                    trans[2],
                ]
            )
    return out


def _finalize_run_layout(
    *,
    out_root: Path,
    temp_root: Path,
    side1: _PreparedLdps,
    side2: _PreparedLdps,
    best: RigidTransform,
    fixed_to_moving_tf: RigidTransform,
    transform_json: str,
    keep_temp: bool,
    output_format: str,
    profile_write_outputs: bool,
) -> tuple[str | None, str | None, str]:
    """Promote key artifacts to out_root and optionally remove temp/."""
    out_root.mkdir(parents=True, exist_ok=True)
    out_fmt = str(output_format).lower()
    ext = "pdb" if out_fmt == "pdb" else "cif"

    moving_to_fixed_structure = None
    fixed_to_moving_structure = None
    if side2.structure_path is not None:
        fixed_to_moving_structure = apply_transform_to_structure(
            input_path=side2.structure_path,
            output_path=str(out_root / f"fixed_to_moving.{ext}"),
            transform=fixed_to_moving_tf,
            output_format=out_fmt,
            profile=profile_write_outputs,
            profile_tag="fixed_to_moving",
        )
    if side1.structure_path is not None:
        moving_to_fixed_structure = apply_transform_to_structure(
            input_path=side1.structure_path,
            output_path=str(out_root / f"moving_to_fixed.{ext}"),
            transform=best,
            output_format=out_fmt,
            profile=profile_write_outputs,
            profile_tag="moving_to_fixed",
        )

    deliverables = finalize_run_outputs(
        out_root,
        transform_json=transform_json,
        moving_to_fixed=moving_to_fixed_structure,
        fixed_to_moving=fixed_to_moving_structure,
        keep_temp=keep_temp,
    )
    return moving_to_fixed_structure, fixed_to_moving_structure, deliverables.transform_rank1


def run_fortran_pipeline(args, out_dir: str, use_gpu: bool, gpu_status, side1_cfg, side2_cfg):
    stage_times: dict[str, float] = {}
    t_pipeline0 = perf_counter()
    out_root = Path(out_dir)
    temp_root = out_root / "temp"
    input1_dir = temp_root / "input1"
    input2_dir = temp_root / "input2"
    input1_dir.mkdir(parents=True, exist_ok=True)
    input2_dir.mkdir(parents=True, exist_ok=True)
    keep_temp = bool(getattr(args, "keep_temp", False))

    if bool(getattr(args, "dl_only", False)):
        t0 = perf_counter()
        pred1 = _predict_only_side(args, side1_cfg, input1_dir, use_gpu=use_gpu)
        stage_times["input1_predict_only"] = perf_counter() - t0
        t0 = perf_counter()
        pred2 = _predict_only_side(args, side2_cfg, input2_dir, use_gpu=use_gpu)
        stage_times["input2_predict_only"] = perf_counter() - t0
        summary = {
            "mode": "dl_only",
            "pipeline_backend": "fortran",
            "input1": pred1,
            "input2": pred2,
            "stage_times_sec": stage_times,
        }
        summary_path = out_root / "summary.json"
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary

    t0 = perf_counter()
    meanshift_bin = compile_fortran_binary("emmatch_meanshift", "meanshift_driver.f90", force=False)
    ftmatch_bin = compile_fortran_binary("emmatch_ftmatch", "ftmatch_driver.f90", force=False)
    stage_times["fortran_compile"] = perf_counter() - t0
    print("# [Run] mean-shift backend=fortran (prebuilt binary)")

    t0 = perf_counter()
    side1 = _prepare_fortran_side(
        args=args,
        side_cfg=side1_cfg,
        side_dir=input1_dir,
        use_gpu=use_gpu,
        resolution=float(args.resolution1),
        threshold=float(args.ms_threshold1),
    )
    stage_times["input1_prepare"] = perf_counter() - t0
    _print_fortran_meanshift_logs(side1, float(side1.stats.get("threshold_used", args.ms_threshold1)))

    t0 = perf_counter()
    side2 = _prepare_fortran_side(
        args=args,
        side_cfg=side2_cfg,
        side_dir=input2_dir,
        use_gpu=use_gpu,
        resolution=float(args.resolution2),
        threshold=float(args.ms_threshold2),
    )
    stage_times["input2_prepare"] = perf_counter() - t0
    _print_fortran_meanshift_logs(side2, float(side2.stats.get("threshold_used", args.ms_threshold2)))

    t0 = perf_counter()
    candidates, ft_stats = _run_fortran_ftmatch(
        args=args,
        fixed=side2,
        moving=side1,
        out_root=temp_root,
        resolution_fixed=float(args.resolution2),
        resolution_moving=float(args.resolution1),
    )
    stage_times["ftmatch_align"] = perf_counter() - t0
    ft_stdout_path = Path(str(ft_stats.get("stdout_log", "")))
    ft_stdout_text = ft_stdout_path.read_text(encoding="utf-8", errors="replace") if ft_stdout_path.is_file() else ""
    _print_fortran_ftmatch_logs(ft_stats, ft_stdout_text)
    if not candidates:
        raise RuntimeError("Fortran FTMatch driver returned no candidates.")
    best = candidates[0]["transform"]
    fixed_to_moving = best.inverse()

    match_dir = temp_root / "match"
    match_dir.mkdir(parents=True, exist_ok=True)
    moving_pivot = side1.ldps.bbox_centroid()
    transform_json = save_transform_bundle(
        match_dir / "transform_rank1.json",
        moving_to_fixed=best,
        pivot_centre=moving_pivot,
    )
    _write_candidates_tsv(match_dir / "candidates.tsv", candidates)

    t0 = perf_counter()
    moving_to_fixed, fixed_to_moving, transform_json = _finalize_run_layout(
        out_root=out_root,
        temp_root=temp_root,
        side1=side1,
        side2=side2,
        best=best,
        fixed_to_moving_tf=fixed_to_moving,
        transform_json=transform_json,
        keep_temp=keep_temp,
        output_format=str(getattr(args, "output_format", "cif")),
        profile_write_outputs=bool(getattr(args, "profile_write_outputs", False)),
    )
    stage_times["write_outputs"] = perf_counter() - t0

    runtime_sec = perf_counter() - t_pipeline0
    summary = {
        "pipeline_backend": "fortran",
        "keep_temp": keep_temp,
        "fortran_binaries": {
            "meanshift": str(meanshift_bin.resolve()),
            "ftmatch": str(ftmatch_bin.resolve()),
        },
        "fortran_source_dir": str(_source_dir().resolve()),
        "outputs": {
            "transform_rank1": transform_json,
            "moving_to_fixed": moving_to_fixed,
            "fixed_to_moving": fixed_to_moving,
            "temp_dir": str(temp_root.resolve()) if keep_temp and temp_root.exists() else None,
        },
        "input1": {
            "source_kind": side1.source_kind,
            "source_path": side1.source_path,
            "mc_map_path": side1.mc_map_path,
            "class_map_path": side1.class_map_path,
            "structure_path": side1.structure_path,
            "ldps_pdb": side1.ldps_pdb,
            "ldps_txt": side1.ldps_txt,
            "n_ldps": side1.ldps.n,
            "stats": side1.stats,
        },
        "input2": {
            "source_kind": side2.source_kind,
            "source_path": side2.source_path,
            "mc_map_path": side2.mc_map_path,
            "class_map_path": side2.class_map_path,
            "structure_path": side2.structure_path,
            "ldps_pdb": side2.ldps_pdb,
            "ldps_txt": side2.ldps_txt,
            "n_ldps": side2.ldps.n,
            "stats": side2.stats,
        },
        "match": {
            "transform_rank1": transform_json,
            "moving_to_fixed": moving_to_fixed,
            "fixed_to_moving": fixed_to_moving,
            "match_backend": "fortran_ftmatch_driver",
            "ftmatch_stats": ft_stats,
        },
        "stage_times_sec": stage_times,
        "runtime_sec": runtime_sec,
    }
    summary_path = out_root / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _print_fortran_run_summary(
        args=args,
        side1=side1,
        side2=side2,
        candidates=candidates,
        ft_stats=ft_stats,
        stage_times=stage_times,
        transform_json=transform_json,
        moving_to_fixed=moving_to_fixed,
        fixed_to_moving=fixed_to_moving,
        keep_temp=keep_temp,
        summary_path=str(summary_path.resolve()),
        runtime_sec=runtime_sec,
    )
    return summary
