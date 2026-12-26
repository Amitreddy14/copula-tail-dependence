import numpy as np
import pandas as pd
import pytest

from tailcopula.backtest import (
    co_crash_test,
    crash_counts,
    mean_test,
    refit_days,
    walk_forward,
)
from tailcopula.copulas import Copula

LEVELS = (0.05,)


@pytest.fixture
def pair(returns):
    return returns[["JPM", "BAC"]]


def test_refits_happen_once_a_quarter(returns):
    starts = refit_days(pd.DatetimeIndex(returns.index), 300)
    dates = returns.index[starts]
    assert starts[0] == 300
    assert not pd.PeriodIndex(dates, freq="Q").duplicated().any()


def test_forecasts_do_not_look_ahead(pair):
    changed = pair.copy()
    changed.iloc[500:] = changed.iloc[500:].to_numpy()[::-1] * 3
    before, after = (walk_forward(p, LEVELS, window=300) for p in (pair, changed))
    cut = pair.index[500]
    pd.testing.assert_frame_equal(before.days[:cut].iloc[:-1], after.days[:cut].iloc[:-1])
    known = before.fits.index <= cut
    pd.testing.assert_frame_equal(before.fits[known], after.fits[known])
    assert not before.days.equals(after.days)


def test_every_unseen_day_is_forecast_once(pair):
    days = walk_forward(pair, LEVELS, window=300).days
    assert days.index.equals(pair.index[300:])


def test_too_little_history_is_reported(pair):
    with pytest.raises(ValueError, match="more than 700"):
        walk_forward(pair, LEVELS, window=700)


def forecast_days(truth, n=8000):
    """Days drawn from ``truth``, with the t(3) and Gaussian copulas as the two forecasters."""
    ranks = truth.sample(n, np.random.default_rng(0))
    return pd.DataFrame(
        {
            "rank_a": ranks[:, 0],
            "rank_b": ranks[:, 1],
            "gaussian_0.05": Copula(0.6).both_below(0.05),
            "t_0.05": Copula(0.6, 3).both_below(0.05),
        }
    )


def test_crash_counts():
    days = forecast_days(Copula(0.6, 3)).iloc[:1000]
    counts = crash_counts(days, 0.05)
    both = ((days["rank_a"] <= 0.05) & (days["rank_b"] <= 0.05)).sum()
    assert counts["both"] == both
    assert counts["gaussian"] == pytest.approx(1000 * Copula(0.6).both_below(0.05))


@pytest.mark.parametrize(
    ("truth", "right", "wrong"),
    [(Copula(0.6, 3), "t", "gaussian"), (Copula(0.6), "gaussian", "t")],
)
def test_the_wrong_copula_is_caught(truth, right, wrong):
    result = co_crash_test([forecast_days(truth)], 0.05, draws=500)
    assert result[right]["p_value"] > 0.05
    assert result[wrong]["p_value"] < 0.05
    assert result["observed"]["low"] < result["observed"]["rate"] < result["observed"]["high"]


def test_pooling_a_pair_with_itself_changes_nothing():
    days = forecast_days(Copula(0.6, 3))
    one, two = co_crash_test([days], 0.05, draws=200), co_crash_test([days, days], 0.05, draws=200)
    assert one["observed"] == pytest.approx(two["observed"])
    assert one["t"] == pytest.approx(two["t"])


def test_no_crashes_is_reported():
    days = forecast_days(Copula(0.6)).assign(rank_a=0.5, rank_b=0.5)
    with pytest.raises(ValueError, match="no crashes"):
        co_crash_test([days], 0.05)


def test_mean_test_allows_for_autocorrelation():
    noise = np.random.default_rng(0).standard_normal(5000)
    sticky = np.convolve(noise, np.ones(15), "valid")
    shuffled = np.random.default_rng(1).permutation(sticky)
    assert mean_test(sticky + 0.3)[1] > mean_test(shuffled + 0.3)[1]
    assert mean_test(noise + 0.2)[1] < 1e-6
    assert mean_test(np.zeros(50)) == (0.0, 1.0)
