"""Promote final run artifacts to out_dir and optionally remove intermediates."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RunDeliverables:
    transform_rank1: str
    moving_to_fixed: str | None
    fixed_to_moving: str | None


def consider_class_map_enabled(args) -> bool:
    """Return True when the user passed ``--consider_class_map``."""
    return bool(getattr(args, "consider_class_map", False))


def effective_class_map_path(args, class_map_path: str | None) -> str | None:
    """Return class map path only when ``--consider_class_map`` is set."""
    if class_map_path is None:
        return None
    if not consider_class_map_enabled(args):
        return None
    return class_map_path


def promote_transform_json(out_root: Path, transform_json: str | Path) -> str:
    out_root.mkdir(parents=True, exist_ok=True)
    final_path = out_root / "transform_rank1.json"
    shutil.copy2(transform_json, final_path)
    return str(final_path.resolve())


def cleanup_run_intermediates(out_root: Path, *, keep_temp: bool) -> None:
    if keep_temp:
        return
    fixed_names = (
        "input1",
        "input2",
        "match",
        "temp",
        "input1_mc",
        "input2_mc",
        "input1_exp",
        "input2_exp",
        "match_mc",
        "match_exp",
    )
    for name in fixed_names:
        path = out_root / name
        if path.exists():
            shutil.rmtree(path)


def finalize_run_outputs(
    out_root: Path,
    *,
    transform_json: str | Path,
    moving_to_fixed: str | None,
    fixed_to_moving: str | None,
    keep_temp: bool,
) -> RunDeliverables:
    """Ensure root-level deliverables exist and drop intermediate dirs unless requested."""
    out_root = Path(out_root)
    final_transform = promote_transform_json(out_root, transform_json)
    cleanup_run_intermediates(out_root, keep_temp=keep_temp)
    return RunDeliverables(
        transform_rank1=final_transform,
        moving_to_fixed=str(Path(moving_to_fixed).resolve()) if moving_to_fixed else None,
        fixed_to_moving=str(Path(fixed_to_moving).resolve()) if fixed_to_moving else None,
    )
