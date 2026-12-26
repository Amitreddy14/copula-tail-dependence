import numpy as np
import pytest

from tailcopula.copulas import Copula
from tailcopula.crashes import (
    co_crash_curve,
    curve_interval,
    joint_booms,
    joint_crashes,
    model_curve,
    years_between,
)

RANKS = np.array([[0.01, 0.04], [0.02, 0.5], [0.5, 0.5], [0.97, 0.99], [0.96, 0.2]])


def test_a_joint_crash_needs_both_stocks():
    assert joint_crashes(RANKS, 0.05) == 1
    assert joint_crashes(RANKS, 0.03) == 0
    assert joint_booms(RANKS, 0.05) == 1


def test_curve_agrees_with_counting():
    q = 0.05
    assert co_crash_curve(RANKS, [q])[0] == pytest.approx(joint_crashes(RANKS, q) / (5 * q))


def test_curve_follows_the_copula_that_made_the_data():
    copula, levels = Copula(0.6, 3), [0.1, 0.02]
    draws = copula.sample(50_000, np.random.default_rng(0))
    np.testing.assert_allclose(
        co_crash_curve(draws, levels), model_curve(copula, levels), atol=0.04
    )


def test_interval_surrounds_the_truth():
    copula, levels = Copula(0.6, 3), [0.1, 0.05]
    low, high = curve_interval(copula.sample(4000, np.random.default_rng(1)), levels, draws=100)
    truth = model_curve(copula, levels)
    assert (low < truth).all()
    assert (truth < high).all()


def test_waiting_time():
    assert years_between(1 / 252) == pytest.approx(1)
