"""Resolution policy for ``emmatch run``.

The recommended range is 2-15 Angstrom. Values outside that range are
clamped inside the program and are not rejected. ``-1`` skips deep
learning for that input and uses the original map path. The two inputs
are independent.
"""

from __future__ import annotations

RECOMMENDED_MIN = 2.0
RECOMMENDED_MAX = 15.0
SKIP_DEEP_LEARNING = -1.0
# Numeric resolution used for mean-shift when deep learning is skipped.
SKIP_FALLBACK = 4.0

RESOLUTION_HELP = (
    "Resolution in Angstrom. Recommended range is 2-15. "
    "Values below 2 are set to 2 and values above 15 are set to 15 inside the program; "
    "they are not rejected. "
    "Set -1 to skip deep learning for this input and use the original map path. "
    "The two resolutions are independent: -1 on one side does not affect the other. "
    "If both are -1, neither map is passed through the network. "
    "default: 4.0."
)


def normalize_resolution(value: float, *, side: str) -> tuple[float, bool, str | None]:
    """Return ``(effective_resolution, skip_deep_learning, note)``.

    ``note`` is a one-line message when the input is clamped or deep
    learning is skipped. ``None`` when the value is already in range.
    """
    raw = float(value)
    if raw == SKIP_DEEP_LEARNING:
        return (
            SKIP_FALLBACK,
            True,
            (
                f"# [Run] {side} resolution -1: skip deep learning and use the original map; "
                f"mean-shift resolution set to {SKIP_FALLBACK:.1f} A"
            ),
        )
    if raw < RECOMMENDED_MIN:
        return (
            RECOMMENDED_MIN,
            False,
            f"# [Run] {side} resolution {raw:g} A is below {RECOMMENDED_MIN:.0f} A; using {RECOMMENDED_MIN:.0f} A",
        )
    if raw > RECOMMENDED_MAX:
        return (
            RECOMMENDED_MAX,
            False,
            f"# [Run] {side} resolution {raw:g} A is above {RECOMMENDED_MAX:.0f} A; using {RECOMMENDED_MAX:.0f} A",
        )
    return raw, False, None


def apply_resolution_policy(args) -> None:
    """Clamp ``resolution1``/``resolution2`` and record per-side skip flags."""
    for index, side in ((1, "input1"), (2, "input2")):
        raw = getattr(args, f"resolution{index}")
        effective, skip, note = normalize_resolution(raw, side=side)
        setattr(args, f"resolution{index}", effective)
        setattr(args, f"skip_deep_learning{index}", skip)
        if note:
            print(note)
