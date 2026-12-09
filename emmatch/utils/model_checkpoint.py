"""Resolve the BiMCUNet checkpoint used by exp-map prediction."""

from __future__ import annotations

import os
from pathlib import Path

BIMCUNET_FILENAME = "bimcunet.pt"
DEFAULT_MODEL_ARG = BIMCUNET_FILENAME
ENV_MODEL_WEIGHT = "EMMATCH_MODEL_WEIGHT"


class ModelCheckpointNotFoundError(FileNotFoundError):
    """Raised when no usable model checkpoint can be located."""


def get_model_weights_dir() -> Path:
    """Directory where users place downloaded weights after `pip install`."""
    return Path(__file__).resolve().parents[1] / "model_weights"


def resolve_model_checkpoint(model_path: str | None = DEFAULT_MODEL_ARG) -> Path:
    """
    Locate the BiMCUNet checkpoint used by exp-map prediction.

    Search order:
    1. ``EMMATCH_MODEL_WEIGHT`` when set
    2. Explicit ``model_path`` when it is not the default basename
    3. Auto-discovery of ``bimcunet.pt`` under ``emmatch/model_weights/`` or cwd
    """
    env_path = os.environ.get(ENV_MODEL_WEIGHT, "").strip()
    if env_path:
        candidate = Path(env_path).expanduser()
        if candidate.is_file():
            return candidate.resolve()
        raise ModelCheckpointNotFoundError(
            f"Model checkpoint missing: {candidate.resolve()}. "
            f"`{ENV_MODEL_WEIGHT}` is set but the file does not exist."
        )

    requested = str(model_path or DEFAULT_MODEL_ARG).strip()
    requested_path = Path(requested).expanduser()
    is_default_request = requested == DEFAULT_MODEL_ARG

    if not is_default_request:
        if requested_path.is_file():
            return requested_path.resolve()

        cwd_candidate = Path.cwd() / requested_path
        if cwd_candidate.is_file():
            return cwd_candidate.resolve()

    if not is_default_request and requested_path.name != BIMCUNET_FILENAME:
        missing = requested_path if requested_path.is_absolute() else cwd_candidate
        raise ModelCheckpointNotFoundError(
            f"Model checkpoint missing: {missing.resolve()}. "
            "Pass an existing path with `-pmw`/`-mp`, or install weights "
            f"under {get_model_weights_dir()}."
        )

    searched: list[str] = []
    for directory in (get_model_weights_dir(), Path.cwd()):
        candidate = directory / BIMCUNET_FILENAME
        searched.append(str(candidate.resolve()))
        if candidate.is_file():
            return candidate.resolve()

    model_dir = get_model_weights_dir()
    searched_text = "\n  ".join(searched)
    raise ModelCheckpointNotFoundError(
        f"Model checkpoint not found. Place `{BIMCUNET_FILENAME}` in `{model_dir}` "
        f"or set `{ENV_MODEL_WEIGHT}`.\n"
        f"Searched:\n  {searched_text}"
    )
