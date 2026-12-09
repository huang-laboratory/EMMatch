"""`emmatch transs` command."""

from __future__ import annotations

import argparse

from emmatch.scripts import transformer_structure as transformer_module


def configure_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    return transformer_module.get_args(parser)


def execute(args) -> int:
    transformer_module.main(args)
    return 0
