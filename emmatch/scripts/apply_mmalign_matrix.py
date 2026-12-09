from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

from emmatch.pipeline.structure_transform import apply_transform_to_structure
from emmatch.pipeline.transforms import RigidTransform, save_transform_bundle, transform_to_dict


_ROW_RE = re.compile(
    r"^\s*([0-2])\s+"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s+"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s+"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s+"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*$"
)


def _parse_mmalign_matrix(path: str) -> RigidTransform:
    matrix_path = str(Path(path).expanduser().resolve())
    rows: dict[int, tuple[float, float, float, float]] = {}
    with open(matrix_path, "r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            match = _ROW_RE.match(line)
            if match is None:
                continue
            idx = int(match.group(1))
            t = float(match.group(2))
            u0 = float(match.group(3))
            u1 = float(match.group(4))
            u2 = float(match.group(5))
            rows[idx] = (t, u0, u1, u2)

    if set(rows.keys()) != {0, 1, 2}:
        raise ValueError(
            "Failed to parse a complete 3x4 MMalign matrix from "
            f"{matrix_path}. Expected rows indexed 0,1,2."
        )

    translation = np.asarray([rows[i][0] for i in range(3)], dtype=np.float64)
    rotation = np.asarray([[rows[i][1], rows[i][2], rows[i][3]] for i in range(3)], dtype=np.float64)
    return RigidTransform(rotation=rotation, translation=translation)


def get_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "--matrix",
        "-m",
        required=True,
        type=str,
        help="MMalign -m output matrix file. This transform maps Structure_1 onto Structure_2.",
    )
    parser.add_argument(
        "--input",
        "-i",
        required=True,
        type=str,
        help="Input structure to transform (.pdb/.cif/.mmcif). For direct MMalign reproduction, this should be Structure_1.",
    )
    parser.add_argument(
        "--output",
        "-o",
        required=True,
        type=str,
        help="Output transformed structure path (.pdb/.cif/.mmcif).",
    )
    parser.add_argument(
        "--inverse",
        action="store_true",
        default=False,
        help="Apply the inverse transform (Structure_2 -> Structure_1) instead of the default MMalign direction.",
    )
    parser.add_argument(
        "--save_transform_json",
        type=str,
        default=None,
        help="Optional path to save an EMmatch transform_rank1-style JSON bundle.",
    )
    parser.add_argument(
        "--output_format",
        type=str.lower,
        choices=["auto", "pdb", "cif"],
        default="auto",
        help="Requested output format. auto infers from --output suffix; default: auto.",
    )
    return parser


def main(args):
    matrix_path = str(Path(args.matrix).expanduser().resolve())
    input_path = str(Path(args.input).expanduser().resolve())
    output_path = str(Path(args.output).expanduser().resolve())

    transform = _parse_mmalign_matrix(matrix_path)
    if bool(args.inverse):
        transform = transform.inverse()

    output_format = str(args.output_format).lower()
    if output_format == "auto":
        output_format = "cif" if Path(output_path).suffix.lower() in {".cif", ".mmcif"} else "pdb"

    transformed_path = apply_transform_to_structure(
        input_path=input_path,
        output_path=output_path,
        transform=transform,
        output_format=output_format,
        profile=False,
        profile_tag="apply_mmalign_matrix",
    )

    transform_json = None
    if args.save_transform_json is not None:
        transform_json = save_transform_bundle(args.save_transform_json, moving_to_fixed=transform)

    payload = transform_to_dict(transform)
    print(f"# [MMalignMatrix] matrix={matrix_path}")
    print(f"# [MMalignMatrix] input={input_path}")
    print(f"# [MMalignMatrix] output={transformed_path}")
    print(f"# [MMalignMatrix] inverse={bool(args.inverse)}")
    print(f"# [MMalignMatrix] translation={payload['translation']}")
    print(f"# [MMalignMatrix] euler_zyx_deg={payload['euler_zyx_deg']}")
    if transform_json is not None:
        print(f"# [MMalignMatrix] transform_json={transform_json}")

    return {
        "matrix": matrix_path,
        "input": input_path,
        "output": str(Path(transformed_path).resolve()),
        "inverse": bool(args.inverse),
        "transform_json": str(Path(transform_json).resolve()) if transform_json is not None else None,
        **payload,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Apply an MMalign rotation/translation matrix to a structure file."
    )
    main(get_args(parser).parse_args())
