"""Apply rigid transform to a density map via UCSF Chimera (resample on target grid)."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from emalign.pipeline.transforms import matrix_to_euler_zyx
from emalign.scripts.transformer_structure import _resolve_transform


def _load_pivot_from_json(path: str, branch: str) -> np.ndarray | None:
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    conv = data.get("convention") or {}
    if "pivot_centre" in conv:
        return np.asarray(conv["pivot_centre"], dtype=np.float64).reshape(3)
    if branch in data and "pivot_centre" in data[branch]:
        return np.asarray(data[branch]["pivot_centre"], dtype=np.float64).reshape(3)
    return None


def _load_summary_json_near_transform(transform_json: str) -> dict | None:
    candidate = Path(transform_json).resolve().parent / "summary.json"
    if not candidate.is_file():
        return None
    with open(candidate, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _pick_grid_from_summary(summary: dict, branch: str) -> str | None:
    if branch == "moving_to_fixed":
        side = summary.get("input2") or {}
    else:
        side = summary.get("input1") or {}

    for key in ("exp_map_path", "mc_map_path", "source_path"):
        value = side.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _abs_path(path: str) -> str:
    return str(Path(path).expanduser().resolve())


def _chimera_save_path(output_map: str) -> tuple[str, str | None]:
    """Chimera writes IMOD (.hed/.img) for .map; use .mrc for MRC2014 then rename if needed."""
    out = Path(output_map)
    if out.suffix.lower() == ".map":
        save_path = str(out.with_suffix(".mrc"))
        return save_path, output_map
    return str(out), None


def _chimera_move_translation(rotation: np.ndarray, translation: np.ndarray, pivot: np.ndarray) -> np.ndarray:
    """Map move vector for Chimera after pivot rotation.

    transform_rank1.json stores t for x_fixed = R @ x_moving + t (same as transs).
    Chimera does R @ (x - c) + c then move; need T_move = t + R @ c - c.
    """
    rot = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    trans = np.asarray(translation, dtype=np.float64).reshape(3)
    pivot = np.asarray(pivot, dtype=np.float64).reshape(3)
    return trans + rot @ pivot - pivot


def _write_chimera_script(
    script_path: Path,
    *,
    moving_map: str,
    grid_map: str,
    output_map: str,
    euler_zyx_deg: np.ndarray,
    translation: np.ndarray,
    pivot: np.ndarray,
) -> str:
    """Write a Chimera command script (.cmd) with absolute paths and return volume save path."""
    chimera_out, _ = _chimera_save_path(output_map)
    cx, cy, cz = (float(v) for v in pivot.reshape(3))
    tx, ty, tz = (float(v) for v in translation.reshape(3))
    phi, the, psi = (float(v) for v in euler_zyx_deg.reshape(3))
    center = f"{cx},{cy},{cz}"

    lines = [
        f"open mrc:{moving_map}",
        f"open mrc:{grid_map}",
        f"turn z {-phi} center {center} models #0",
        f"turn x {-the} center {center} models #0",
        f"turn z {-psi} center {center} models #0",
        f"move {tx},{ty},{tz} coord #1 models #0",
        "vop #0 resample onGrid #1",
        f"volume #2 save {chimera_out}",
        "stop now",
    ]
    script_path.write_text("\n".join(lines), encoding="utf-8")
    return chimera_out


def _find_chimera(explicit: str | None) -> str:
    if explicit:
        path = shutil.which(explicit) or explicit
        if not path or not Path(path).exists():
            raise FileNotFoundError(f"Chimera executable not found: {explicit}")
        return _abs_path(path)
    for cand in ("chimera", "chimeraX", "chimerax"):
        path = shutil.which(cand)
        if path:
            return path
    raise FileNotFoundError(
        "Chimera not found in PATH. Install UCSF Chimera 1.x or pass --chimera /path/to/chimera"
    )


def _resolve_out_cmd_path(args) -> tuple[Path, bool]:
    """Return (script_path, keep_after_run)."""
    explicit = args.out_cmd or args.chimera_script
    if explicit:
        script_path = Path(_abs_path(explicit))
        script_path.parent.mkdir(parents=True, exist_ok=True)
        return script_path, True

    handle, temp_name = tempfile.mkstemp(
        prefix="emalign_transm_",
        suffix=".cmd",
        dir=str(Path(args.output).expanduser().resolve().parent),
        text=True,
    )
    os.close(handle)
    return Path(temp_name), False


def get_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "--input",
        "-i",
        required=True,
        type=str,
        help="Input map to transform (.mrc/.map)",
    )
    parser.add_argument(
        "--output",
        "-o",
        required=True,
        type=str,
        help="Output map path (.mrc/.map)",
    )
    parser.add_argument(
        "-g",
        "--grid",
        required=False,
        type=str,
        help="Target map defining the output voxel grid (fixed/reference map). Optional when -tj points to a run output directory with summary.json.",
    )
    parser.add_argument(
        "--transform_json",
        "-tj",
        type=str,
        default=None,
        help="Optional transform_rank1.json (default branch: moving_to_fixed)",
    )
    parser.add_argument(
        "--json_branch",
        type=str,
        default="moving_to_fixed",
        choices=["moving_to_fixed", "fixed_to_moving"],
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--pivot",
        nargs=3,
        type=float,
        metavar=("PX", "PY", "PZ"),
        default=None,
        help="Rotation/translation pivot (Å). Default: pivot_centre from JSON convention, else origin",
    )

    parser.add_argument("--translation", nargs=3, type=float, metavar=("TX", "TY", "TZ"), default=None, help="Translation vector")
    parser.add_argument("--euler_zyx_rad", nargs=3, type=float, metavar=("PHI", "THE", "PSI"), default=None, help="Euler ZYX in radians")
    parser.add_argument("--euler_zyx_deg", nargs=3, type=float, metavar=("PHI", "THE", "PSI"), default=None, help="Euler ZYX in degrees")
    parser.add_argument("--quat_wxyz", nargs=4, type=float, metavar=("W", "X", "Y", "Z"), default=None, help="Quaternion in w x y z")
    parser.add_argument("--quat_xyzw", nargs=4, type=float, metavar=("X", "Y", "Z", "W"), default=None, help="Quaternion in x y z w")

    parser.add_argument("--chimera", type=str, default=None, help="Chimera executable (default: search PATH)")
    parser.add_argument(
        "--out_cmd",
        "-oc",
        type=str,
        default=None,
        help="Save Chimera command script to this path (absolute paths inside; for manual reproduction)",
    )
    parser.add_argument(
        "--chimera_script",
        type=str,
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Only write Chimera script; do not launch Chimera",
    )
    return parser


def main(args) -> dict:
    moving_map = _abs_path(args.input)
    output_map = _abs_path(args.output)

    if not Path(moving_map).is_file():
        raise FileNotFoundError(f"Input map not found: {moving_map}")

    grid_map = None
    if args.grid is not None:
        grid_map = _abs_path(args.grid)
    elif args.transform_json is not None:
        summary = _load_summary_json_near_transform(args.transform_json)
        if summary is not None:
            inferred = _pick_grid_from_summary(summary, args.json_branch)
            if inferred:
                grid_map = _abs_path(inferred)
                print(f"# [TransformMap] inferred grid from summary.json: {grid_map}")

    if grid_map is None:
        raise ValueError(
            "--grid is required unless -tj resolves to a run output directory with summary.json"
        )
    if not Path(grid_map).is_file():
        raise FileNotFoundError(f"Grid map not found: {grid_map}")

    if args.transform_json is None and args.translation is None:
        raise ValueError("--translation is required when --transform_json is not provided")

    rot, trans = _resolve_transform(args)
    euler_rad = matrix_to_euler_zyx(rot)
    euler_deg = np.rad2deg(euler_rad)

    pivot = None
    if args.pivot is not None:
        pivot = np.asarray(args.pivot, dtype=np.float64).reshape(3)
    elif args.transform_json is not None:
        pivot = _load_pivot_from_json(args.transform_json, args.json_branch)
    if pivot is None:
        pivot = np.zeros(3, dtype=np.float64)

    chimera_move = _chimera_move_translation(rot, trans, pivot)

    Path(output_map).parent.mkdir(parents=True, exist_ok=True)

    script_path, keep_script = _resolve_out_cmd_path(args)

    chimera_save, rename_to = _chimera_save_path(output_map)
    _write_chimera_script(
        script_path,
        moving_map=moving_map,
        grid_map=grid_map,
        output_map=output_map,
        euler_zyx_deg=euler_deg,
        translation=chimera_move,
        pivot=pivot,
    )

    print(f"# [TransformMap] input={moving_map}")
    print(f"# [TransformMap] grid={grid_map}")
    print(f"# [TransformMap] output={output_map}")
    print(f"# [TransformMap] out_cmd={script_path}")
    print(f"# [TransformMap] pivot={pivot.tolist()}")
    print(f"# [TransformMap] euler_zyx_deg={euler_deg.tolist()}")
    print(f"# [TransformMap] translation_json={trans.tolist()}")
    print(f"# [TransformMap] chimera_move={chimera_move.tolist()}")

    if args.dry_run:
        print("# [TransformMap] dry_run=1 (Chimera not launched)")
        return {
            "input": moving_map,
            "grid": grid_map,
            "output": output_map,
            "out_cmd": str(script_path),
            "dry_run": True,
        }

    chimera_bin = _find_chimera(args.chimera)
    cmd = [chimera_bin, "--nogui", str(script_path)]
    print(f"# [TransformMap] running: {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(script_path.parent), capture_output=True, text=True)
    chimera_log = (proc.stdout or "") + (proc.stderr or "")
    if chimera_log.strip():
        print(chimera_log.rstrip())
    if proc.returncode != 0:
        raise RuntimeError(f"Chimera failed (exit {proc.returncode}). See log above.")

    for extra in (str(script_path) + "c",):
        if Path(extra).exists():
            try:
                os.remove(extra)
            except OSError:
                pass

    saved = Path(chimera_save)
    if not saved.is_file():
        raise FileNotFoundError(
            f"Chimera finished but output map missing: {chimera_save}\n"
            f"Chimera command script used: {script_path}"
        )
    if rename_to:
        if Path(rename_to).exists():
            Path(rename_to).unlink()
        saved.rename(rename_to)
        print(f"# [TransformMap] wrote {rename_to} (from {chimera_save})")
    else:
        print(f"# [TransformMap] wrote {chimera_save}")

    if not keep_script:
        try:
            script_path.unlink(missing_ok=True)
            print("# [TransformMap] removed temporary Chimera cmd file")
        except OSError:
            pass

    return {
        "input": moving_map,
        "grid": grid_map,
        "output": output_map,
        "out_cmd": str(script_path) if keep_script else None,
        "pivot": pivot.tolist(),
        "euler_zyx_rad": euler_rad.tolist(),
        "euler_zyx_deg": euler_deg.tolist(),
        "translation": trans.tolist(),
        "chimera_move": chimera_move.tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Transform a map with Chimera (rigid body).")
    get_args(parser)
    main(parser.parse_args())
