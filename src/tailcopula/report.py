"""Turn fits and backtests into the numbers and the static page that get published."""

from __future__ import annotations

import base64
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from importlib.resources import files
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tailcopula.backtest import (
    MODELS,
    Forecasts,
    co_crash_test,
    crash_counts,
    mean_test,
    walk_forward,
)
from tailcopula.copulas import fit_gaussian, fit_t, likelihood_ratio_p
from tailcopula.crashes import (
    co_crash_curve,
    curve_interval,
    joint_booms,
    joint_crashes,
    model_curve,
    years_between,
)
from tailcopula.data import UNIVERSE
from tailcopula.margins import margins, to_ranks

LEVELS = (0.05, 0.01)  # the worst 1 day in 20, and the worst 1 in 100
CURVE = tuple(float(q) for q in np.geomspace(0.1, 0.0025, 24).round(5))


def full_sample(values: pd.DataFrame) -> dict[str, Any]:
    """Fit both copulas to every day and compare them with what happened on those days."""
    data = values.to_numpy(dtype=float)
    ranks = to_ranks(data)
    gaussian, t = fit_gaussian(ranks), fit_t(ranks)
    low, high = curve_interval(data, CURVE)
    counts = {}
    for q in LEVELS:
        chance = {"gaussian": gaussian.copula.both_below(q), "t": t.copula.both_below(q)}
        counts[str(q)] = {
            "both": joint_crashes(ranks, q),
            "both_up": joint_booms(ranks, q),
            **{name: p * len(ranks) for name, p in chance.items()},
            **{f"{name}_years": years_between(p) for name, p in chance.items()},
        }
    return {
        "days": len(ranks),
        "rho_gaussian": gaussian.copula.rho,
        "rho_t": t.copula.rho,
        "nu": t.copula.nu,
        "tail_dependence": t.copula.tail_dependence,
        "log_likelihood_gain": t.log_likelihood - gaussian.log_likelihood,
        "likelihood_ratio_p": likelihood_ratio_p(gaussian, t),
        "counts": counts,
        "curve": {
            "observed": co_crash_curve(ranks, CURVE).tolist(),
            "low": low.tolist(),
            "high": high.tolist(),
            "gaussian": model_curve(gaussian.copula, CURVE).tolist(),
            "t": model_curve(t.copula, CURVE).tolist(),
        },
    }


def _judge(days: pd.DataFrame, q: float) -> dict[str, Any]:
    counts = crash_counts(days, q)
    crashed = counts["crashes_a"] + counts["crashes_b"] > 0
    return {**counts, "co_crash": co_crash_test([days], q) if crashed else None}


def _study(
    job: tuple[str, str, str], *, data: dict[str, pd.DataFrame], window: int
) -> tuple[dict[str, Any], Forecasts]:
    version, a, b = job
    values = data[version][[a, b]]
    forecasts = walk_forward(values, LEVELS, window=window)
    days = forecasts.days
    gain, p = mean_test((days["score_t"] - days["score_gaussian"]).to_numpy())
    years = days.groupby(pd.DatetimeIndex(days.index).year)
    return {
        **full_sample(values),
        "test": {
            "counts": {str(q): _judge(days, q) for q in LEVELS},
            "by_year": {
                str(q): [
                    [c["both"], c["gaussian"], c["t"]]
                    for c in (crash_counts(part, q) for _, part in years)
                ]
                for q in LEVELS
            },
            "score_gain": gain,
            "score_p": p,
        },
        "fits": forecasts.fits[["rho_gaussian", "rho_t", "nu", "tail_dependence"]]
        .to_numpy()
        .tolist(),
    }, forecasts


def pool(studies: list[dict[str, Any]], days: list[pd.DataFrame]) -> dict[str, Any]:
    """Results over all pairs together, judged on unseen days."""
    gain = np.mean([(d["score_t"] - d["score_gaussian"]).to_numpy() for d in days], axis=0)
    mean, p = mean_test(gain)
    counts = {}
    for q in LEVELS:
        rows = [s["test"]["counts"][str(q)] for s in studies]
        counts[str(q)] = {
            **{k: sum(row[k] for row in rows) for k in ("both", *MODELS)},
            "t_closer": sum(abs(r["t"] - r["both"]) < abs(r["gaussian"] - r["both"]) for r in rows),
            "co_crash": co_crash_test(days, q),
        }
    return {
        "pairs": len(studies),
        "pairs_score_better": sum(s["test"]["score_gain"] > 0 for s in studies),
        "score_gain": mean,
        "score_p": p,
        "counts": counts,
    }


def _rounded(value: Any) -> Any:
    if isinstance(value, float):
        return float(f"{value:.5g}")
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    return [_rounded(v) for v in value] if isinstance(value, list) else value


def _pack_ranks(values: pd.DataFrame) -> dict[str, str]:
    """Each stock's daily rank, 1 for its worst day, as base64 little-endian 16-bit integers."""
    ranks = values.rank(method="first")
    return {
        str(s): base64.b64encode(ranks[s].to_numpy(dtype="<u2").tobytes()).decode() for s in ranks
    }


def summarize(returns: pd.DataFrame, *, window: int) -> dict[str, Any]:
    """Everything the dashboard shows. The first two stocks are the headline pair."""
    if len(returns) >= 2**16:
        raise ValueError("too many days for the dashboard's rank encoding")
    data = margins(returns)
    symbols = [str(s) for s in returns.columns]
    pairs = list(combinations(symbols, 2))
    jobs = [(version, a, b) for version in data for a, b in pairs]
    # One maths thread per worker: more would only compete for the same cores. A spawned worker
    # reads the setting when it starts, on every platform.
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    with ProcessPoolExecutor(mp_context=get_context("spawn")) as executor:
        done = list(executor.map(partial(_study, data=data, window=window), jobs))
    versions = {}
    for i, version in enumerate(data):
        part = done[i * len(pairs) : (i + 1) * len(pairs)]
        first = part[0][1]
        studies = [study for study, _ in part]
        versions[version] = {
            "pairs": {f"{a}-{b}": s for (a, b), s in zip(pairs, studies, strict=True)},
            "pooled": pool(studies, [forecasts.days for _, forecasts in part]),
            "ranks": _pack_ranks(data[version]),
        }
    index = pd.DatetimeIndex(first.days.index)
    summary = {
        "settings": {"window": window, "levels": list(LEVELS), "curve": list(CURVE)},
        "sample_start": f"{data['raw'].index[0]:%Y-%m-%d}",
        "test_start": f"{index[0]:%Y-%m-%d}",
        "as_of": f"{index[-1]:%Y-%m-%d}",
        "test_days": len(index),
        "test_years": sorted({int(y) for y in index.year}),
        "refits": [f"{d:%Y-%m-%d}" for d in first.fits.index],
        "stocks": [{"symbol": s, "name": UNIVERSE.get(s, s)} for s in symbols],
        "versions": versions,
    }
    rounded: dict[str, Any] = _rounded(summary)
    return rounded


def write_site(summary: dict[str, Any], out: Path) -> None:
    """Write ``results.json`` and a self-contained ``index.html``."""
    text = json.dumps(summary, allow_nan=False, separators=(",", ":"))
    template = files("tailcopula").joinpath("dashboard.html").read_text(encoding="utf-8")
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(text, encoding="utf-8")
    # "<" is escaped so that no string in the data can close the script element.
    page = template.replace("__DATA__", text.replace("<", "\\u003c"))
    (out / "index.html").write_text(page, encoding="utf-8")
