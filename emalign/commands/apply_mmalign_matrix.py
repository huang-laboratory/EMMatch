"""`emalign applymm` command."""

from __future__ import annotations

import argparse

from emalign.scripts import apply_mmalign_matrix as module


def configure_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    return module.get_args(parser)


def execute(args) -> int:
    module.main(args)
    return 0
