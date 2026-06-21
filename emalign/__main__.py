"""Command line entry point for EMAlign."""

from __future__ import annotations

import argparse
import sys
import warnings

import emalign
from emalign.commands import predmap as predmap_command
from emalign.commands import apply_mmalign_matrix as mmalign_matrix_command
from emalign.commands import calculate_rmsd as rmsd_command
from emalign.commands import ftmatch as ftmatch_command
from emalign.commands import meanshift as meanshift_command
from emalign.commands import run as run_command
from emalign.commands import transform_map as transform_map_command
from emalign.commands import transform_structure as transform_command


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="emalign",
        description=__doc__,
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"EMAlign {emalign.__version__}",
    )

    subparsers = parser.add_subparsers(dest="command")

    predmap_parser = subparsers.add_parser(
        "predmap",
        help="Predict mc_pred.mrc and class_pred.mrc from an experimental density map.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    predmap_command.configure_parser(predmap_parser)
    predmap_parser.set_defaults(_command_handler=predmap_command.execute)

    run_parser = subparsers.add_parser(
        "run",
        help="Run map-to-map alignment (auto: Python GPU when CUDA available, else Fortran).",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    run_command.configure_parser(run_parser)
    run_parser.set_defaults(_command_handler=run_command.execute)

    meanshift_parser = subparsers.add_parser(
        "meanshift",
        help="Mean-shift on one mc map → LDPS (auto: Python GPU or Fortran).",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    meanshift_command.configure_parser(meanshift_parser)
    meanshift_parser.set_defaults(_command_handler=meanshift_command.execute)

    ftmatch_parser = subparsers.add_parser(
        "ftmatch",
        help="Align two LDPS text files (auto: Python GPU or Fortran).",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    ftmatch_command.configure_parser(ftmatch_parser)
    ftmatch_parser.set_defaults(_command_handler=ftmatch_command.execute)

    transform_parser = subparsers.add_parser(
        "transs",
        help="Apply a rigid transform to a structure file.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    transform_command.configure_parser(transform_parser)
    transform_parser.set_defaults(_command_handler=transform_command.execute)

    transform_map_parser = subparsers.add_parser(
        "transm",
        help="Apply a rigid transform to a map (Chimera resample on target grid).",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    transform_map_command.configure_parser(transform_map_parser)
    transform_map_parser.set_defaults(_command_handler=transform_map_command.execute)

    rmsd_parser = subparsers.add_parser(
        "crmsd",
        help="Calculate RMSD between two structures.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    rmsd_command.configure_parser(rmsd_parser)
    rmsd_parser.set_defaults(_command_handler=rmsd_command.execute)

    mmalign_matrix_parser = subparsers.add_parser(
        "applymm",
        help="Apply an MMalign -m matrix to a structure file.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    mmalign_matrix_command.configure_parser(mmalign_matrix_parser)
    mmalign_matrix_parser.set_defaults(_command_handler=mmalign_matrix_command.execute)

    return parser


def main(argv: list[str] | None = None) -> int:
    warnings.filterwarnings("ignore")
    if argv is None:
        argv = list(sys.argv[1:])
    else:
        argv = list(argv)

    parser = build_parser()
    if not argv:
        parser.print_help()
        return 0

    args = parser.parse_args(argv)
    handler = getattr(args, "_command_handler", None)
    if handler is None:
        parser.print_help()
        return 2
    return int(handler(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
