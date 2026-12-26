import numpy as np
import pytest
from scipy.integrate import dblquad
from scipy.stats import multivariate_normal, multivariate_t, norm
from scipy.stats import t as student

from tailcopula.copulas import Copula, Fit, fit_gaussian, fit_t, likelihood_ratio_p
from tailcopula.margins import to_ranks


@pytest.mark.parametrize("rho", [-0.4, 0.0, 0.6, 0.95])
@pytest.mark.parametrize("q", [0.05, 0.01, 0.001])
def test_gaussian_joint_probability_matches_scipy(rho, q):
    limit = norm.ppf(q)
    expected = multivariate_normal.cdf([limit, limit], cov=[[1, rho], [rho, 1]])
    assert Copula(rho).both_below(q) == pytest.approx(expected, rel=1e-4, abs=1e-12)


@pytest.mark.parametrize("nu", [2.5, 4, 12])
@pytest.mark.parametrize("q", [0.05, 0.01])
def test_t_joint_probability_matches_scipy(nu, q):
    limit = student.ppf(q, nu)
    expected = multivariate_t.cdf(
        [limit, limit], shape=[[1, 0.6], [0.6, 1]], df=nu, maxpts=10**6, random_state=0
    )
    assert Copula(0.6, nu).both_below(q) == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("copula", [Copula(0.5), Copula(0.5, 4)])
def test_density_integrates_to_the_joint_probability(copula):
    def density(v, u):
        return np.exp(copula.log_density(np.array([[u, v]])))[0]

    area, _ = dblquad(density, 0.2, 0.6, 0.1, 0.5)
    corners = (
        copula.both_below(0.6, 0.5)
        - copula.both_below(0.2, 0.5)
        - copula.both_below(0.6, 0.1)
        + copula.both_below(0.2, 0.1)
    )
    assert area == pytest.approx(corners, abs=1e-6)


def test_independent_stocks_crash_together_by_chance_only():
    assert Copula(0.0).both_below(0.05) == pytest.approx(0.0025)
    # With a shared shock size they do not, even at zero correlation.
    assert Copula(0.0, 3).both_below(0.05) > 0.005


def test_tail_dependence_is_the_limit_of_rare_crashes():
    t = Copula(0.6, 3)
    q = 1e-7
    assert t.both_below(q) / q == pytest.approx(t.tail_dependence, rel=0.01)
    assert Copula(0.6).tail_dependence == 0
    assert Copula(0.6).both_below(q) / q < 0.02


def test_t_approaches_gaussian():
    assert Copula(0.6, 1e6).both_below(0.01) == pytest.approx(
        Copula(0.6).both_below(0.01), rel=1e-3
    )


def test_fit_recovers_a_t_copula():
    ranks = to_ranks(Copula(0.6, 4).sample(6000, np.random.default_rng(0)))
    fit = fit_t(ranks)
    assert fit.copula.rho == pytest.approx(0.6, abs=0.03)
    assert fit.copula.nu == pytest.approx(4, abs=0.8)
    assert likelihood_ratio_p(fit_gaussian(ranks), fit) < 1e-6


def test_fit_does_not_invent_tail_dependence():
    ranks = to_ranks(Copula(0.6).sample(6000, np.random.default_rng(1)))
    gaussian, t = fit_gaussian(ranks), fit_t(ranks)
    assert gaussian.copula.rho == pytest.approx(0.6, abs=0.03)
    assert t.copula.nu > 25
    assert t.copula.tail_dependence < 0.02
    assert likelihood_ratio_p(gaussian, t) > 0.01


def test_likelihood_ratio_is_a_one_sided_test():
    base = Copula(0.5)
    assert likelihood_ratio_p(Fit(base, 10.0), Fit(base, 10.0)) == pytest.approx(0.5)


def test_sample_has_uniform_margins():
    draws = Copula(0.7, 3).sample(20000, np.random.default_rng(2))
    np.testing.assert_allclose(
        np.quantile(draws, [0.05, 0.5], axis=0).T, [[0.05, 0.5]] * 2, atol=0.02
    )


@pytest.mark.parametrize(("rho", "nu"), [(1.0, 4), (-1.0, 4), (0.5, 0)])
def test_impossible_parameters_are_rejected(rho, nu):
    with pytest.raises(ValueError, match="must"):
        Copula(rho, nu)
