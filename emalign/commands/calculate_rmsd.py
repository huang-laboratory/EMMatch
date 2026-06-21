"""`emalign crmsd` command."""

from __future__ import annotations

import argparse

from emalign.scripts import calculate_rmsd as rmsd_module


def configure_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    return rmsd_module.get_args(parser)


def execute(args) -> int:
    rmsd_module.main(args)
    return 0
