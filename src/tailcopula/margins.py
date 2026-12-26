"""Take each stock's own distribution out of its returns, leaving only ranks.

A rank says how bad a day was *for that stock*, so a calm stock and a wild one become comparable.
What is left in the ranks of two stocks is purely how they are joined: their copula.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import rankdata

Array = NDArray[np.float64]

EWMA_DECAY = 0.94  # the RiskMetrics value for daily data
BURN_IN = 60  # days used to start the volatility estimate


def to_ranks(values: Array) -> Array:
    """Ranks scaled into (0, 1), column by column. The worst day gets the lowest rank."""
    ranks: Array = rankdata(values, axis=0) / (len(values) + 1)
    return ranks


def ranks_against(history: Array, new: Array) -> Array:
    """Where each new value would have ranked among past values of the same column."""
    out = np.empty_like(new, dtype=float)
    for j in range(history.shape[1]):
        past = np.sort(history[:, j])
        middle = (np.searchsorted(past, new[:, j]) + np.searchsorted(past, new[:, j], "right")) / 2
        out[:, j] = (middle + 0.5) / (len(past) + 1)
    return out


def remove_volatility(returns: pd.DataFrame) -> pd.DataFrame:
    """Divide each return by the volatility expected the evening before.

    In a turbulent month every stock has bad days, which makes stocks look joined in the tail even
    if they are not. This removes that effect, and uses only earlier days to do so.
    """
    variance = (returns**2).ewm(alpha=1 - EWMA_DECAY, adjust=True).mean().shift(1)
    return returns.div(variance.pow(0.5)).iloc[BURN_IN:]


def margins(returns: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The two versions of the data every result is reported for, on the same days."""
    return {"raw": returns.iloc[BURN_IN:], "filtered": remove_volatility(returns)}
