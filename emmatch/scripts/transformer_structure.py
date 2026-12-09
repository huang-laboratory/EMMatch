from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from emmatch.pipeline.transforms import euler_zyx_to_matrix, matrix_to_euler_zyx


SCI_RE = re.compile(r"^[+-]?(\d+)(?:\.(\d*))?[eE]([+-]?\d+)$")


def _split_line_ending(line: str) -> tuple[str, str]:
    if line.endswith("\r\n"):
        return line[:-2], "\r\n"
    if line.endswith("\n"):
        return line[:-1], "\n"
    if line.endswith("\r"):
        return line[:-1], "\r"
    return line, ""


def _transform_xyz(x: float, y: float, z: float, rot: np.ndarray, trans: np.ndarray) -> tuple[float, float, float]:
    xyz = np.asarray([x, y, z], dtype=np.float64)
    xyz_new = rot @ xyz + trans
    return float(xyz_new[0]), float(xyz_new[1]), float(xyz_new[2])


def _format_like_token(original: str, value: float) -> str:
    token = original.strip()
    if token in {".", "?"}:
        return token

    m = SCI_RE.match(token)
    if m is not None:
        decimals = len(m.group(2) or "")
        exp_raw = m.group(3)
        exp_digits = max(2, len(exp_raw.lstrip("+-")))
        formatted = f"{value:.{decimals}e}"
        mantissa, exp = formatted.split("e")
        exp_int = int(exp)
        exp_sign = "+" if exp_int >= 0 else "-"
        return f"{mantissa}e{exp_sign}{abs(exp_int):0{exp_digits}d}"

    if "." in token:
        decimals = len(token.split(".", 1)[1])
        return f"{value:.{decimals}f}"

    return f"{value:.3f}"


def _detect_structure_format(path: str) -> str:
    ext = Path(path).suffix.lower()
    if ext in {".cif", ".mmcif"}:
        return "cif"
    if ext == ".pdb":
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as handle:
                for _ in range(32):
                    line = handle.readline()
                    if not line:
                        break
                    stripped = line.strip()
                    if not stripped:
                        continue
                    low = stripped.lower()
                    if low.startswith("data_") or low.startswith("loop_") or low.startswith("_atom_site."):
                        return "cif"
                    if stripped.startswith(("ATOM", "HETATM", "MODEL", "HEADER", "REMARK")):
                        return "pdb"
        except Exception:
            return "pdb"
        return "pdb"
    raise ValueError(f"Unsupported input structure file extension: {path}. Use .pdb/.cif/.mmcif")


def _process_pdb_lines(lines: list[str], rot: np.ndarray, trans: np.ndarray) -> list[str]:
    out_lines: list[str] = []
    for line in lines:
        core, eol = _split_line_ending(line)
        if (core.startswith("ATOM  ") or core.startswith("HETATM")) and len(core) >= 54:
            try:
                x = float(core[30:38])
                y = float(core[38:46])
                z = float(core[46:54])
            except ValueError:
                out_lines.append(line)
                continue
            x_new, y_new, z_new = _transform_xyz(x, y, z, rot, trans)
            core = f"{core[:30]}{x_new:8.3f}{y_new:8.3f}{z_new:8.3f}{core[54:]}"
        out_lines.append(core + eol)
    return out_lines


def _find_atom_site_xyz_indices(headers: list[str]) -> tuple[int, int, int] | None:
    idx_map = {h.lower(): idx for idx, h in enumerate(headers)}
    x_name = "_atom_site.cartn_x"
    y_name = "_atom_site.cartn_y"
    z_name = "_atom_site.cartn_z"
    if x_name in idx_map and y_name in idx_map and z_name in idx_map:
        return idx_map[x_name], idx_map[y_name], idx_map[z_name]
    return None


def _replace_cif_xyz(line: str, xyz_idx: tuple[int, int, int], rot: np.ndarray, trans: np.ndarray) -> str:
    core, eol = _split_line_ending(line)
    matches = list(re.finditer(r"\S+", core))
    max_idx = max(xyz_idx)
    if len(matches) <= max_idx:
        return line

    tokens = [m.group(0) for m in matches]
    try:
        x = float(tokens[xyz_idx[0]])
        y = float(tokens[xyz_idx[1]])
        z = float(tokens[xyz_idx[2]])
    except ValueError:
        return line

    x_new, y_new, z_new = _transform_xyz(x, y, z, rot, trans)
    replaced = {
        xyz_idx[0]: _format_like_token(tokens[xyz_idx[0]], x_new),
        xyz_idx[1]: _format_like_token(tokens[xyz_idx[1]], y_new),
        xyz_idx[2]: _format_like_token(tokens[xyz_idx[2]], z_new),
    }

    parts: list[str] = []
    cursor = 0
    for idx, match in enumerate(matches):
        start, end = match.span()
        parts.append(core[cursor:start])
        parts.append(replaced.get(idx, match.group(0)))
        cursor = end
    parts.append(core[cursor:])
    return "".join(parts) + eol


def _process_cif_lines(lines: list[str], rot: np.ndarray, trans: np.ndarray) -> list[str]:
    out_lines = list(lines)
    i = 0
    n = len(out_lines)
    while i < n:
        line = out_lines[i]
        if line.strip().startswith("loop_"):
            j = i + 1
            headers: list[str] = []
            while j < n:
                stripped = out_lines[j].strip()
                if stripped.startswith("_"):
                    headers.append(stripped.split()[0])
                    j += 1
                else:
                    break

            xyz_idx = _find_atom_site_xyz_indices(headers)
            if xyz_idx is not None:
                k = j
                while k < n:
                    stripped = out_lines[k].strip()
                    if (
                        (not stripped)
                        or stripped.startswith("#")
                        or stripped.startswith("_")
                        or stripped.startswith("loop_")
                        or stripped.startswith("data_")
                        or stripped.startswith(";")
                    ):
                        break
                    out_lines[k] = _replace_cif_xyz(out_lines[k], xyz_idx, rot, trans)
                    k += 1
                i = k
                continue
        i += 1
    return out_lines


def _quat_to_matrix(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        raise ValueError("Quaternion norm is zero")
    q = q / n
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.asarray(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _load_transform_from_json(path: str, branch: str) -> tuple[np.ndarray, np.ndarray]:
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if branch not in data:
        raise KeyError(f"{path} missing key: {branch}")
    payload = data[branch]
    rot = np.asarray(payload["rotation_matrix"], dtype=np.float64).reshape(3, 3)
    trans = np.asarray(payload["translation"], dtype=np.float64).reshape(3)
    return rot, trans


def _resolve_transform(args) -> tuple[np.ndarray, np.ndarray]:
    if args.transform_json is not None:
        rot, trans = _load_transform_from_json(args.transform_json, args.json_branch)
        return rot, trans

    trans = np.asarray(args.translation, dtype=np.float64).reshape(3)
    has_euler = (args.euler_zyx_rad is not None) or (args.euler_zyx_deg is not None)
    has_quat = (args.quat_wxyz is not None) or (args.quat_xyzw is not None)
    if has_euler and has_quat:
        raise ValueError("Specify either Euler or quaternion, not both")
    if (not has_euler) and (not has_quat):
        raise ValueError("Specify one transform input: Euler or quaternion")

    if args.euler_zyx_rad is not None:
        euler_rad = np.asarray(args.euler_zyx_rad, dtype=np.float64).reshape(3)
        rot = euler_zyx_to_matrix(euler_rad)
        return rot, trans
    if args.euler_zyx_deg is not None:
        euler_rad = np.deg2rad(np.asarray(args.euler_zyx_deg, dtype=np.float64).reshape(3))
        rot = euler_zyx_to_matrix(euler_rad)
        return rot, trans

    if args.quat_wxyz is not None:
        quat_wxyz = np.asarray(args.quat_wxyz, dtype=np.float64).reshape(4)
        rot = _quat_to_matrix(quat_wxyz)
        return rot, trans

    quat_xyzw = np.asarray(args.quat_xyzw, dtype=np.float64).reshape(4)
    quat_wxyz = np.asarray([quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]], dtype=np.float64)
    rot = _quat_to_matrix(quat_wxyz)
    return rot, trans


def get_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "--input", 
        "-i", 
        required=True, 
        type=str, 
        help="Input structure (.pdb/.cif/.mmcif)"
    )
    parser.add_argument(
        "--output", 
        "-o", 
        required=True, 
        type=str, 
        help="Output structure path (same format as input)"
    )

    parser.add_argument(
        "--transform_json", 
        "-tj", 
        type=str, 
        default=None, 
        help="Optional transform_rank1.json path"
    )
    
    parser.add_argument(
        "--json_branch",
        type=str,
        default="moving_to_fixed",
        choices=["moving_to_fixed", "fixed_to_moving"],
        help=argparse.SUPPRESS,
    )

    parser.add_argument("--translation", nargs=3, type=float, metavar=("TX", "TY", "TZ"), default=None, help="Translation vector")
    parser.add_argument("--euler_zyx_rad", nargs=3, type=float, metavar=("PHI", "THE", "PSI"), default=None, help="Euler ZYX in radians")
    parser.add_argument("--euler_zyx_deg", nargs=3, type=float, metavar=("PHI", "THE", "PSI"), default=None, help="Euler ZYX in degrees")
    parser.add_argument("--quat_wxyz", nargs=4, type=float, metavar=("W", "X", "Y", "Z"), default=None, help="Quaternion in w x y z")
    parser.add_argument("--quat_xyzw", nargs=4, type=float, metavar=("X", "Y", "Z", "W"), default=None, help="Quaternion in x y z w")
    return parser


def main(args):
    input_path = str(Path(args.input).expanduser().resolve())
    output_path = str(Path(args.output).expanduser().resolve())
    in_fmt = _detect_structure_format(input_path)
    out_fmt = _detect_structure_format(output_path)
    if in_fmt != out_fmt:
        raise ValueError(f"Input/output format mismatch: {in_fmt} -> {out_fmt}. Please keep same format.")

    if args.transform_json is None and args.translation is None:
        raise ValueError("--translation is required when --transform_json is not provided")

    rot, trans = _resolve_transform(args)
    euler_rad = matrix_to_euler_zyx(rot)
    euler_deg = np.rad2deg(euler_rad)

    with open(input_path, "r", encoding="utf-8", errors="ignore", newline="") as handle:
        lines = handle.readlines()

    if in_fmt == "pdb":
        out_lines = _process_pdb_lines(lines, rot=rot, trans=trans)
    else:
        out_lines = _process_cif_lines(lines, rot=rot, trans=trans)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8", newline="") as handle:
        handle.writelines(out_lines)

    print(f"# [TransformStruct] input={input_path}")
    print(f"# [TransformStruct] output={output_path}")
    print(f"# [TransformStruct] format={in_fmt}")
    print(f"# [TransformStruct] euler_zyx_rad={euler_rad.tolist()}")
    print(f"# [TransformStruct] euler_zyx_deg={euler_deg.tolist()}")
    print(f"# [TransformStruct] translation={trans.tolist()}")
    return {
        "input": input_path,
        "output": output_path,
        "format": in_fmt,
        "rotation_matrix": rot.tolist(),
        "translation": trans.tolist(),
        "euler_zyx_rad": euler_rad.tolist(),
        "euler_zyx_deg": euler_deg.tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Apply rigid transform to PDB/CIF coordinates only.")
    args = get_args(parser).parse_args()
    main(args)
