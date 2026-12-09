"""Command line entry point for EMmatch."""

from __future__ import annotations

import argparse
import sys
import warnings

import emmatch
from emmatch.commands import calculate_rmsd as rmsd_command
from emmatch.commands import run as run_command
from emmatch.commands import transform_map as transform_map_command
from emmatch.commands import transform_structure as transform_command


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="emmatch",
        description=__doc__,
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"EMmatch {emmatch.__version__}",
    )

    subparsers = parser.add_subparsers(
        dest="command",
        metavar="{run,transs,transm,crmsd}",
    )

    run_parser = subparsers.add_parser(
        "run",
        help="Run map-to-map alignment (auto: Python GPU when CUDA available, else Fortran).",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    run_command.configure_parser(run_parser)
    run_parser.set_defaults(_command_handler=run_command.execute)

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
