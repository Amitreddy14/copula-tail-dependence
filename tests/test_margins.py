import numpy as np
import pandas as pd
import pytest

from tailcopula.margins import BURN_IN, margins, ranks_against, remove_volatility, to_ranks


def test_ranks_ignore_each_stocks_own_distribution():
    x = np.random.default_rng(0).standard_normal((50, 2))
    stretched = np.column_stack([np.exp(x[:, 0]), 100 * x[:, 1] ** 3])
    np.testing.assert_array_equal(to_ranks(x), to_ranks(stretched))


def test_ranks_stay_inside_the_unit_interval():
    ranks = to_ranks(np.array([[3.0], [1.0], [2.0]]))
    assert ranks.ravel().tolist() == [0.75, 0.25, 0.5]


def test_new_values_are_ranked_against_history():
    history = np.arange(9.0)[:, None]
    ranks = ranks_against(history, np.array([[-5.0], [4.0], [99.0]])).ravel()
    assert ranks.tolist() == pytest.approx([0.05, 0.5, 0.95])


def test_volatility_removal_evens_out_calm_and_wild_periods():
    rng = np.random.default_rng(1)
    scale = np.repeat([0.005, 0.04], 1000)
    index = pd.bdate_range("2015-01-01", periods=2000)
    wild = pd.DataFrame({"A": rng.standard_normal(2000) * scale}, index)
    clean = remove_volatility(wild)["A"].to_numpy()
    assert clean[-900:].std() / clean[:900].std() == pytest.approx(1, abs=0.1)


def test_volatility_removal_does_not_look_ahead(returns):
    changed = returns.copy()
    changed.iloc[400:] *= 10
    before = slice(None, 400 - BURN_IN)
    pd.testing.assert_frame_equal(
        remove_volatility(returns).iloc[before], remove_volatility(changed).iloc[before]
    )


def test_both_versions_cover_the_same_days(returns):
    data = margins(returns)
    assert data["raw"].index.equals(data["filtered"].index)
