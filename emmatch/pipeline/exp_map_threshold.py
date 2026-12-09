"""Experimental-map mean-shift threshold helpers (ChimeraX-inspired auto level)."""

from __future__ import annotations

import numpy as np

from emmatch.io.mrc_io import parse_and_shift_mrc


def auto_exp_meanshift_threshold(
    exp_map_path: str,
    *,
    apix: float = 1.0,
    resolution: float | None = None,
) -> float:
    """Pick a contour-like seed threshold for cryo-EM experimental maps.

    Mimics the behaviour of opening a map in ChimeraX: keep a resolution-dependent
    fraction of the positive density envelope above noise. When ``resolution`` is
    provided (Angstrom), the target visible mass fraction decreases for lower-res
    maps (fewer voxels seeded). Falls back to ~15% visible mass otherwise.
    """
    data, _, _ = parse_and_shift_mrc(str(exp_map_path), apix=float(apix), verbose=False)
    vals = np.asarray(data[data > 0.0], dtype=np.float64)
    if vals.size == 0:
        return 0.0

    q25 = float(np.percentile(vals, 25.0))
    noise = vals[vals <= q25]
    if noise.size < 64:
        noise = vals[vals <= float(np.percentile(vals, 50.0))]
    mu_n = float(np.mean(noise))
    sig_n = float(np.std(noise))
    if sig_n <= 1e-12:
        sig_n = float(np.std(vals)) * 0.01 or 1e-6

    if resolution is not None and float(resolution) > 0.0:
        target_frac = float(np.clip(0.6 - 0.05 * float(resolution), 0.08, 0.40))
    else:
        target_frac = 0.15

    t_pct = float(np.percentile(vals, 100.0 * (1.0 - target_frac)))
    t_noise = mu_n + 2.0 * sig_n
    return float(max(t_pct, t_noise))


def threshold_for_original_map(args, side_name: str, map_path: str, resolution: float) -> tuple[float, str]:
    """Contour for a deposited map when deep learning is skipped.

    Uses ``--ms_exp_threshold1/2`` when the user set one, otherwise the
    ChimeraX-like automatic level.
    """
    index = 1 if side_name == "input1" else 2
    user_threshold = getattr(args, f"ms_exp_threshold{index}", None)
    return resolve_ms_exp_threshold(
        user_threshold,
        map_path,
        resolution=float(resolution),
        apix=float(getattr(args, "apix", 1.0)),
    )


def resolve_ms_exp_threshold(
    threshold: float | None,
    exp_map_path: str,
    *,
    resolution: float,
    apix: float = 1.0,
) -> tuple[float, str]:
    if threshold is not None:
        return float(threshold), "user"
    resolved = auto_exp_meanshift_threshold(
        exp_map_path,
        apix=float(apix),
        resolution=float(resolution),
    )
    return resolved, "auto_chimerax"
