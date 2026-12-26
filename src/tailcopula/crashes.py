"""Count how often two stocks really crashed on the same day.

"Crash" is relative: a day in a stock's own worst ``q`` share of days. Both stocks are below ``q``
exactly when the larger of their two ranks is, so that one number per day covers every ``q``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from tailcopula.copulas import Copula
from tailcopula.margins import Array, to_ranks

TRADING_DAYS = 252


def joint_crashes(ranks: Array, q: float) -> int:
    """Days on which both stocks were in their worst ``q`` share."""
    return int((ranks.max(axis=1) <= q).sum())


def joint_booms(ranks: Array, q: float) -> int:
    """Days on which both stocks were in their best ``q`` share."""
    return int((ranks.min(axis=1) >= 1 - q).sum())


def co_crash_curve(ranks: Array, levels: Sequence[float]) -> Array:
    """Chance that one stock crashes given that the other does, at every crash size."""
    q = np.asarray(levels, dtype=float)
    worst = np.sort(ranks.max(axis=1))
    return np.searchsorted(worst, q, side="right") / (len(ranks) * q)


def model_curve(copula: Copula, levels: Sequence[float]) -> Array:
    """The same chance according to a copula."""
    return np.array([copula.both_below(q) / q for q in levels])


def curve_interval(
    values: Array,
    levels: Sequence[float],
    *,
    block: int = 21,
    draws: int = 500,
    seed: int = 0,
) -> tuple[Array, Array]:
    """95% interval for the observed curve, from a circular block bootstrap.

    Whole blocks of days are redrawn and ranked again, so clustered crashes stay clustered.
    """
    rng = np.random.default_rng(seed)
    n = len(values)
    curves = np.empty((draws, len(levels)))
    for i in range(draws):
        starts = rng.integers(0, n, -(-n // block))
        days = ((starts[:, None] + np.arange(block)) % n).ravel()[:n]
        curves[i] = co_crash_curve(to_ranks(values[days]), levels)
    low, high = np.quantile(curves, [0.025, 0.975], axis=0)
    return low, high


def years_between(probability: float) -> float:
    """Average wait, in years, for a day with this probability."""
    return 1 / (probability * TRADING_DAYS)
