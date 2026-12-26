"""Fit on the past, then count joint crashes in days the copulas have not seen."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import ndtr

from tailcopula.copulas import fit_gaussian, fit_t
from tailcopula.margins import Array, ranks_against, to_ranks

WINDOW = 1260  # five years
MODELS = ("gaussian", "t")


@dataclass(frozen=True)
class Forecasts:
    """``days`` has one row per unseen day, ``fits`` one row per refit."""

    days: pd.DataFrame
    fits: pd.DataFrame


def refit_days(index: pd.DatetimeIndex, window: int) -> list[int]:
    """Positions of the first trading day of each quarter that has a full window behind it."""
    quarter = index.year * 4 + index.quarter
    return [i for i in range(window, len(index)) if i == window or quarter[i] != quarter[i - 1]]


def walk_forward(
    values: pd.DataFrame, levels: tuple[float, ...], *, window: int = WINDOW
) -> Forecasts:
    """Refit both copulas every quarter and forecast the quarter that follows.

    Crash thresholds come from the window too, so nothing about the test days leaks in.
    """
    index = pd.DatetimeIndex(values.index)
    data = values.to_numpy(dtype=float)
    starts = refit_days(index, window)
    if not starts:
        raise ValueError(f"need more than {window} days, got {len(values)}")
    parts, fits = [], []
    for start, stop in zip(starts, [*starts[1:], len(values)], strict=True):
        past, new = data[start - window : start], data[start:stop]
        ranks = to_ranks(past)
        copulas = {"gaussian": fit_gaussian(ranks).copula, "t": fit_t(ranks).copula}
        unseen = ranks_against(past, new)
        part: dict[str, Array | float] = {"rank_a": unseen[:, 0], "rank_b": unseen[:, 1]}
        for name, copula in copulas.items():
            part[f"score_{name}"] = copula.log_density(unseen)
            for q in levels:
                part[f"{name}_{q}"] = copula.both_below(q)
        parts.append(pd.DataFrame(part, index[start:stop]))
        t = copulas["t"]
        fits.append(
            {
                "date": index[start],
                "rho_gaussian": copulas["gaussian"].rho,
                "rho_t": t.rho,
                "nu": t.nu,
                "tail_dependence": t.tail_dependence,
            }
        )
    return Forecasts(pd.concat(parts), pd.DataFrame(fits).set_index("date"))


def crash_counts(days: pd.DataFrame, q: float) -> dict[str, float]:
    """Crashes seen in ``days`` against the number each copula expected."""
    a, b = days["rank_a"] <= q, days["rank_b"] <= q
    return {
        "days": len(days),
        "crashes_a": int(a.sum()),
        "crashes_b": int(b.sum()),
        "both": int((a & b).sum()),
        **{name: float(days[f"{name}_{q}"].sum()) for name in MODELS},
    }


def mean_test(difference: Array, *, lags: int = 21) -> tuple[float, float]:
    """Mean of a daily series, and a p-value that allows for a month of autocorrelation."""
    n = len(difference)
    mean = float(difference.mean())
    e = difference - mean
    variance = float(e @ e)
    for lag in range(1, min(lags, n - 1) + 1):
        variance += 2 * (1 - lag / (lags + 1)) * float(e[lag:] @ e[:-lag])
    if variance <= 0:
        return mean, 1.0 if mean == 0 else 0.0
    return mean, float(2 * ndtr(-abs(mean) * n / np.sqrt(variance)))


def co_crash_test(
    groups: list[pd.DataFrame], q: float, *, block: int = 63, draws: int = 2000, seed: int = 0
) -> dict[str, dict[str, float]]:
    """When one stock crashed, how often did the other? Observed against each copula.

    Dividing by the crashes that happened keeps a badly forecast *number* of crashes, which is a
    matter of volatility, out of the verdict on how the stocks are joined. ``groups`` holds the
    days of one pair, or of many pairs to pool. Blocks of a quarter are redrawn for all pairs at
    once, because pairs crash together.
    """
    both = sum(((d["rank_a"] <= q) & (d["rank_b"] <= q)).to_numpy(dtype=float) for d in groups)
    single = sum(
        ((d["rank_a"] <= q).astype(float) + (d["rank_b"] <= q)).to_numpy() / 2 for d in groups
    )
    expected = {m: np.mean([d[f"{m}_{q}"].to_numpy() for d in groups], axis=0) / q for m in MODELS}
    columns = np.column_stack([both, single, *expected.values()])
    n = len(columns)
    blocks = -(-n // block)
    # Sums over every possible block, so that a redraw only has to add blocks up.
    wrapped = np.vstack([np.zeros(columns.shape[1]), np.vstack([columns, columns[:block]])])
    total = wrapped.cumsum(axis=0)
    sums = total[block : block + n] - total[:n]
    picks = np.random.default_rng(seed).integers(0, n, (draws, blocks))
    drawn = sums[picks].sum(axis=1)

    def rates(row: Array) -> Array:
        """Observed rate, then the rate each copula expected on average."""
        with np.errstate(invalid="ignore", divide="ignore"):
            observed = row[..., 0] / row[..., 1]
        size = n if row.ndim == 1 else blocks * block
        return np.stack([observed, *(row[..., 2 + i] / size for i in range(len(MODELS)))], axis=-1)

    actual = rates(columns.sum(axis=0))
    if not np.isfinite(actual[0]):
        raise ValueError("no crashes in the test period")
    simulated = rates(drawn)
    simulated = simulated[np.isfinite(simulated[:, 0])]
    low, high = np.quantile(simulated[:, 0], [0.025, 0.975])
    out = {"observed": {"rate": float(actual[0]), "low": float(low), "high": float(high)}}
    for i, model in enumerate(MODELS, start=1):
        gap = actual[0] - actual[i]
        spread = simulated[:, 0] - simulated[:, i] - gap
        p = (int((np.abs(spread) >= abs(gap)).sum()) + 1) / (len(spread) + 1)
        out[model] = {"rate": float(actual[i]), "p_value": p}
    return out
