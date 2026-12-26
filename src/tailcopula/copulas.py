"""Gaussian and Student t copulas for two stocks.

The Gaussian copula is the t copula with infinitely many degrees of freedom, so one class covers
both. Few degrees of freedom mean that extreme days tend to be shared.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import inf, isinf

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import gammaln, ndtr, ndtri, stdtr, stdtrit
from scipy.stats import chi2, kendalltau

from tailcopula.margins import Array

MIN_NU, MAX_NU = 1.0, 200.0  # at 200 the t copula is Gaussian for every practical purpose
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(200)


@dataclass(frozen=True)
class Copula:
    """How two stocks are joined: a correlation ``rho`` and degrees of freedom ``nu``."""

    rho: float
    nu: float = inf

    def __post_init__(self) -> None:
        if not -1 < self.rho < 1:
            raise ValueError("rho must lie strictly between -1 and 1")
        if not self.nu > 0:
            raise ValueError("nu must be positive")

    def quantile(self, u: Array) -> Array:
        """Turn ranks into the normal or t values that have those ranks."""
        return ndtri(u) if isinf(self.nu) else stdtrit(self.nu, u)

    def log_density(self, ranks: Array) -> Array:
        """Log copula density at each row of two ranks."""
        return self._log_density(self.quantile(ranks))

    def _log_density(self, values: Array) -> Array:
        x, y = values[:, 0], values[:, 1]
        rho, nu, left = self.rho, self.nu, 1 - self.rho**2
        form = (x * x - 2 * rho * x * y + y * y) / left
        if isinf(nu):
            return -0.5 * np.log(left) - 0.5 * (form - x * x - y * y)
        constant = gammaln(nu / 2 + 1) + gammaln(nu / 2) - 2 * gammaln((nu + 1) / 2)
        return (
            constant
            - 0.5 * np.log(left)
            - (nu / 2 + 1) * np.log1p(form / nu)
            + (nu + 1) / 2 * (np.log1p(x * x / nu) + np.log1p(y * y / nu))
        )

    def both_below(self, q: float, r: float | None = None) -> float:
        """Chance that the first rank is below ``q`` and the second below ``r`` on the same day.

        Given the first rank, the second stock's normal or t value has a known distribution, so the
        joint probability is a one-dimensional integral over the first rank.
        """
        r = q if r is None else r
        s = (_NODES + 1) / 2
        u = q * s**2  # crowds the nodes towards rank zero, where the integrand bends most
        x, limit = self.quantile(u), self.quantile(np.array([r]))[0]
        gap, left = limit - self.rho * x, 1 - self.rho**2
        if isinf(self.nu):
            chance = ndtr(gap / np.sqrt(left))
        else:
            nu = self.nu
            chance = stdtr(nu + 1, gap * np.sqrt((nu + 1) / ((nu + x * x) * left)))
        return float(np.sum(_WEIGHTS * chance * q * s))

    @property
    def tail_dependence(self) -> float:
        """Chance that one stock crashes given that the other does, as crashes get ever rarer."""
        if isinf(self.nu):
            return 0.0
        nu, rho = self.nu, self.rho
        return float(2 * stdtr(nu + 1, -np.sqrt((nu + 1) * (1 - rho) / (1 + rho))))

    def sample(self, n: int, rng: np.random.Generator) -> Array:
        """Draw ``n`` days of ranks."""
        z = rng.standard_normal((n, 2))
        z[:, 1] = self.rho * z[:, 0] + np.sqrt(1 - self.rho**2) * z[:, 1]
        if isinf(self.nu):
            return ndtr(z)
        # One shared shock size per day is what makes both stocks extreme on the same day.
        return stdtr(self.nu, z / np.sqrt(rng.chisquare(self.nu, (n, 1)) / self.nu))


@dataclass(frozen=True)
class Fit:
    """A fitted copula and its log-likelihood."""

    copula: Copula
    log_likelihood: float


def fit_gaussian(ranks: Array) -> Fit:
    """Maximum likelihood Gaussian copula."""
    values = ndtri(ranks)
    found = minimize_scalar(
        lambda z: -Copula(float(np.tanh(z)))._log_density(values).sum(),
        bounds=(-3.5, 3.5),
        method="bounded",
    )
    return Fit(Copula(float(np.tanh(found.x))), -float(found.fun))


def fit_t(ranks: Array) -> Fit:
    """Maximum likelihood t copula, over correlation and degrees of freedom together."""
    # Stocks share the same set of ranks, so each t quantile is looked up instead of recomputed.
    levels, where = np.unique(ranks, return_inverse=True)
    where = where.reshape(ranks.shape)
    n = len(ranks)

    def loss(point: Array) -> float:
        copula = Copula(float(np.tanh(point[0])), float(1 / point[1]))
        return -float(copula._log_density(copula.quantile(levels)[where]).sum()) / n

    tau = float(kendalltau(ranks[:, 0], ranks[:, 1]).statistic)
    start = float(np.clip(np.arctanh(np.clip(np.sin(np.pi * tau / 2), -0.99, 0.99)), -3, 3))
    # Searching over 1/nu makes the approach to the Gaussian case smooth.
    found = minimize(
        loss,
        np.array([start, 0.2]),
        method="L-BFGS-B",
        bounds=[(-3.5, 3.5), (1 / MAX_NU, 1 / MIN_NU)],
    )
    copula = Copula(float(np.tanh(found.x[0])), float(1 / found.x[1]))
    return Fit(copula, -float(found.fun) * n)


def likelihood_ratio_p(gaussian: Fit, t: Fit) -> float:
    """p-value of the Gaussian copula against the t copula.

    The Gaussian sits on the edge of the t family, so half the usual chi-squared p-value applies.
    It treats days as independent, which makes it too small when volatility clusters.
    """
    return float(chi2.sf(max(0.0, 2 * (t.log_likelihood - gaussian.log_likelihood)), 1) / 2)
