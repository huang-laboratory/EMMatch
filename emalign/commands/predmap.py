"""`emalign predmap` command — predict mc_map and class_map from an exp map."""

from __future__ import annotations

import argparse

from emalign.pipeline import pred_exp_map as predict_module


def configure_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    return predict_module.get_args(parser)


def execute(args) -> int:
    predict_module.main(args)
    return 0
