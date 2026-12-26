import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def returns() -> pd.DataFrame:
    """Three stocks that share a daily shock size, so they crash together."""
    rng = np.random.default_rng(5)
    days = 700
    normal = 0.7 * rng.standard_normal((days, 1)) + 0.7 * rng.standard_normal((days, 3))
    shock = np.sqrt(3 / rng.chisquare(3, (days, 1)))
    index = pd.bdate_range("2020-01-01", periods=days, name="date")
    return pd.DataFrame(0.01 * normal * shock, index, ["JPM", "BAC", "XOM"])
