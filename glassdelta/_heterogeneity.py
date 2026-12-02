"""τ² estimators and the Q-profile CI of τ²."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import chi2

_F64 = np.float64
_METHODS_FE: frozenset[str] = frozenset({"FE", "CE"})
_METHODS_RE: frozenset[str] = frozenset({"DL", "REML", "ML", "PM", "EB", "SJ"})
_METHODS_ALL: frozenset[str] = _METHODS_FE | _METHODS_RE


def _brentq(f: Callable[[float], float], a: float, b: float, **kwargs: Any) -> float:
    """The root of `f` in `[a, b]`, by `scipy.optimize.brentq()`."""
    return float(cast(float, brentq(f, a, b, **kwargs)))


# ── τ² estimators ─────────────────────────────────────────────────────────────
#
# Each estimator is implemented once, for a mixed-effects model with design matrix X, following
# metafor's `rma.uni()`. `meta()` uses the intercept-only case through `_tau2()`.

# Fisher scoring stops when a step changes τ² by less than this fraction of τ² + mean(vᵢ).
# (metafor's default is an absolute change of 1e-5.)
_FS_RTOL = 1e-10
_FS_MAXITER = 500


def _wls_fit(
    yi: NDArray[_F64], X: NDArray[_F64], wi: NDArray[_F64]
) -> tuple[NDArray[_F64], NDArray[_F64], NDArray[_F64]]:
    """Weighted least squares: returns `(beta, inv(X'WX), residuals)`."""
    if X.shape[1] == 1:  # e.g. intercept-only; skips numpy.linalg overhead in hot loops
        x = X[:, 0]
        cov = np.array([[1.0 / float(np.sum(wi * x * x))]])
        beta = cov[0] * float(np.sum(wi * x * yi))
        return beta, cov, yi - x * beta[0]
    XtW = X.T * wi
    cov = np.linalg.inv(XtW @ X)
    beta = cov @ (XtW @ yi)
    return beta, cov, yi - X @ beta


def _tr_p1(wi: NDArray[_F64]) -> float:
    """tr(P) for the intercept-only model, Σw − Σw²/Σw, without cancellation.

    It equals 2 Σ_{i<j} wᵢwⱼ / Σw, a sum of positive terms. The difference loses all precision
    when one weight dwarfs the rest (Σw² ≈ (Σw)²).
    """
    cum = np.cumsum(wi)
    return float(2.0 * np.sum(wi[1:] * cum[:-1]) / cum[-1])


def _tau2_neg_ll(
    yi: NDArray[_F64], vi: NDArray[_F64], X: NDArray[_F64], tau2: float, reml: bool
) -> float:
    """Negative (restricted) log-likelihood of τ², up to an additive constant."""
    wi = 1.0 / (vi + tau2)
    _, cov, resid = _wls_fit(yi, X, wi)
    val = float(np.sum(np.log(vi + tau2))) + float(np.sum(wi * resid**2))
    if reml:
        val -= float(np.linalg.slogdet(cov)[1])  # + log|X'WX|
    return 0.5 * val


def _tau2_fisher_step(
    yi: NDArray[_F64], vi: NDArray[_F64], X: NDArray[_F64], tau2: float, reml: bool
) -> float:
    """The Fisher scoring step for ML or REML τ²: the score over its expected information.

    The information is positive, so the step has the sign of the score.
    """
    wi = 1.0 / (vi + tau2)
    _, cov, resid = _wls_fit(yi, X, wi)
    py = wi * resid  # P y, with P = W − W X (X'WX)⁻¹ X' W
    if not reml:
        return (float(py @ py) - float(wi.sum())) / float(np.sum(wi**2))
    # tr(P) and tr(P²) without forming the k × k matrix P.
    a_w2 = cov @ ((X.T * wi**2) @ X)
    tr_p = float(wi.sum() - np.trace(a_w2))
    sum_w2 = float(np.sum(wi**2))
    tr_pp = float(sum_w2 - 2.0 * np.trace(cov @ ((X.T * wi**3) @ X)) + np.trace(a_w2 @ a_w2))
    if tr_pp <= 1e-8 * sum_w2:
        # When one weight dwarfs the rest, the identity above cancels to nothing (or below 0).
        # Form P instead, as metafor does: tr(P²) is then a sum of squares.
        wx = X * wi[:, None]
        p_mat = np.diag(wi) - wx @ cov @ wx.T
        tr_pp = float(np.sum(p_mat * p_mat))
    return (float(py @ py) - tr_p) / tr_pp


def _tau2_fisher(
    yi: NDArray[_F64], vi: NDArray[_F64], X: NDArray[_F64], reml: bool
) -> float | None:
    """ML or REML τ² by Fisher scoring, as in metafor; `None` if it does not converge."""
    k, p = X.shape
    scale = float(np.mean(vi))

    # Hedges' estimator as the starting value, as metafor uses: the OLS residual sum of squares
    # minus its expectation under τ² = 0, tr((I − H)V).
    ols_cov = np.linalg.inv(X.T @ X)
    ols_resid = yi - X @ (ols_cov @ (X.T @ yi))
    tr_pv = float(vi.sum() - np.trace(ols_cov @ ((X.T * vi) @ X)))
    tau2 = max(0.0, (float(ols_resid @ ols_resid) - tr_pv) / (k - p))

    def step(tau2: float) -> float:
        return _tau2_fisher_step(yi, vi, X, tau2, reml)

    for _ in range(_FS_MAXITER):
        adj = step(tau2)
        if tau2 + adj < 0.0:
            # The step leaves the parameter space. Stop at the boundary if the score there is
            # non-positive; otherwise halve the step, as metafor does.
            if tau2 == 0.0 or step(0.0) <= 0.0:
                return 0.0
            while tau2 + adj < 0.0:
                adj /= 2.0
        tau2 += adj
        if abs(adj) <= _FS_RTOL * (tau2 + scale):
            return tau2
    return None


def _tau2_score_root(
    yi: NDArray[_F64], vi: NDArray[_F64], X: NDArray[_F64], tau2: float, reml: bool
) -> float:
    """Refine an approximate ML or REML optimum `tau2` to the root of the score next to it.

    Bounded optimisation of the likelihood locates the optimum only to about √ε relative, as the
    likelihood is flat there; the score crosses 0 steeply. If the score at 0 is already
    non-positive the optimum is the boundary. If no sign change is found close by, `tau2` is
    returned unchanged.
    """
    scale = float(np.mean(vi))
    width = 1e-6 * (tau2 + scale)
    while width <= 1e-2 * (tau2 + scale):
        lo, hi = max(0.0, tau2 - width), tau2 + width
        f_lo = _tau2_fisher_step(yi, vi, X, lo, reml)
        if lo == 0.0 and f_lo <= 0.0:
            return 0.0
        if f_lo > 0.0 > _tau2_fisher_step(yi, vi, X, hi, reml):
            return _brentq(
                lambda t: _tau2_fisher_step(yi, vi, X, t, reml), lo, hi, xtol=1e-15 * scale
            )
        width *= 10.0
    return tau2


def _tau2_upper(yi: NDArray[_F64], vi: NDArray[_F64]) -> float:
    """A starting upper bracket for τ², scaled to the data; callers widen it as needed."""
    return 10.0 * (float(np.var(yi)) + float(vi.max())) + 1e-8


def _tau2_mixed(
    yi: NDArray[_F64], vi: NDArray[_F64], X: NDArray[_F64], method: str = "REML"
) -> float:
    """τ² for a mixed-effects meta-regression model with design matrix X.

    Follows metafor's `rma.uni()` (Viechtbauer, 2005, 2010), but converges more tightly than
    metafor's defaults:

    * `"DL"`: the generalized DerSimonian-Laird (1986) moment estimator, `(Q_E − (k − p)) / tr(P)`.
    * `"REML"`, `"ML"`: Fisher scoring from Hedges' estimate. As in metafor, τ² is set to 0 (with
      a warning) if τ² = 0 has a higher likelihood than the converged value. If Fisher scoring
      oscillates (metafor then stops with an error), bounded optimisation of the likelihood
      takes over, with a warning, and its result is refined to the root of the score.
    * `"PM"`: the root of the generalized Q-statistic `Q*(τ²) = k − p` (Paule & Mandel, 1982).
    * `"EB"`: the empirical Bayes estimator (Morris, 1983; Berkey et al., 1995). metafor solves
      `Q*(τ²) · k / (k − p) = k`, which is the PM equation, so EB and PM are identical.
    * `"SJ"`: the one-step Sidik-Jonkman (2005) estimator `τ0² · Q*(τ0²) / (k − p)`, where
      `τ0² = Σ(yᵢ − ȳ)² / k` and `Q*` is the residual Q with weights `1 / (vᵢ + τ0²)`.
    """
    k, p = X.shape
    if method not in _METHODS_RE:
        raise ValueError(f"Unknown τ² method {method!r}. Use one of {sorted(_METHODS_RE)}.")

    if method == "DL":
        wi = 1.0 / vi
        _, cov, resid = _wls_fit(yi, X, wi)
        q_e = float(np.sum(wi * resid**2))
        # tr(P) with P = W - W X (X'WX)^-1 X' W
        if p == 1 and np.all(X == 1.0):
            tr_p = _tr_p1(wi)
        else:
            tr_p = float(wi.sum() - np.trace(cov @ ((X.T * wi**2) @ X)))
        return max(0.0, (q_e - (k - p)) / tr_p)

    if method == "SJ":
        tau2_0 = float(np.var(yi))
        wi = 1.0 / (vi + tau2_0)
        _, _, resid = _wls_fit(yi, X, wi)
        return tau2_0 * float(np.sum(wi * resid**2)) / (k - p)

    if method in ("PM", "EB"):

        def q_gen(tau2: float) -> float:
            wi = 1.0 / (vi + tau2)
            _, _, resid = _wls_fit(yi, X, wi)
            return float(np.sum(wi * resid**2)) - (k - p)

        if q_gen(0.0) <= 0.0:
            return 0.0
        upper = _tau2_upper(yi, vi)
        while q_gen(upper) > 0.0:
            upper *= 10.0
        xtol = 1e-12 * float(np.mean(vi))
        return _brentq(q_gen, 0.0, upper, xtol=xtol)

    reml = method == "REML"
    tau2_hat = _tau2_fisher(yi, vi, X, reml)
    if tau2_hat is None:
        warnings.warn(
            f"Fisher scoring for the {method} τ² estimate did not converge in {_FS_MAXITER} "
            "iterations; using bounded optimisation of the likelihood instead.",
            RuntimeWarning,
            stacklevel=3,
        )

        def neg_ll(t: float) -> float:
            return _tau2_neg_ll(yi, vi, X, t, reml)

        upper = _tau2_upper(yi, vi)
        while True:
            opt = minimize_scalar(
                neg_ll,
                bounds=(0.0, upper),
                method="bounded",
                options={"xatol": 1e-12 * float(np.mean(vi))},
            )
            tau2_hat = max(0.0, float(opt.x))  # type: ignore[union-attr]
            if tau2_hat < 0.99 * upper:
                break
            upper *= 10.0
        if not opt.success:  # type: ignore[union-attr]
            warnings.warn(
                f"The bounded optimisation of the {method} likelihood did not converge either; "
                "the τ² estimate may be inaccurate.",
                RuntimeWarning,
                stacklevel=3,
            )
        tau2_hat = _tau2_score_root(yi, vi, X, tau2_hat, reml)

    # metafor's `ll0check`. Log-likelihood differences do not depend on the scale of y.
    ll_gain_at_zero = _tau2_neg_ll(yi, vi, X, tau2_hat, reml) - _tau2_neg_ll(yi, vi, X, 0.0, reml)
    if tau2_hat > 0.0 and ll_gain_at_zero > 1e-8:
        warnings.warn(
            f"The {method} τ² estimate converged to a local maximum of the likelihood; "
            "τ² = 0 has a higher likelihood, so τ² is set to 0.",
            RuntimeWarning,
            stacklevel=3,
        )
        return 0.0
    return tau2_hat


def _tau2(yi: NDArray[_F64], vi: NDArray[_F64], method: str) -> float:
    """τ² for the intercept-only random-effects model."""
    return _tau2_mixed(yi, vi, np.ones((len(yi), 1)), method)


def _tau2_ci_qprofile(
    yi: NDArray[_F64],
    vi: NDArray[_F64],
    *,
    conf_level: float = 0.95,
) -> tuple[float, float]:
    """Q-profile confidence interval for τ².

    Finds τ² values where Q(τ²) = χ²_{k-1, α/2} (upper bound) and
    Q(τ²) = χ²_{k-1, 1-α/2} (lower bound). Q is monotone decreasing in τ²,
    so the lower CI bound corresponds to the higher Q quantile.

    Viechtbauer (2007), J. Stat. Soft.
    """
    k = len(yi)
    q_df = k - 1
    alpha = 1.0 - conf_level
    chi2_lo = float(chi2.ppf(alpha / 2.0, df=q_df))  # lower χ² quantile
    chi2_hi = float(chi2.ppf(1.0 - alpha / 2.0, df=q_df))  # upper χ² quantile

    def _q_tau2(tau2: float) -> float:
        wi = 1.0 / (vi + tau2)
        mu = float(np.sum(wi * yi) / wi.sum())
        return float(np.sum(wi * (yi - mu) ** 2))

    xtol = 1e-12 * float(np.mean(vi))  # in the units of τ², so the bounds are unit-free

    # Upper CI bound: Q(τ²) = chi2_lo  (small Q → large τ²)
    q_at_0 = _q_tau2(0.0)
    if q_at_0 <= chi2_lo:
        ci_high = 0.0
    else:
        # Search upper bound: find τ² where Q drops to chi2_lo
        tau2_max = float(np.var(yi, ddof=1)) + 10.0 * float(np.mean(vi))
        while _q_tau2(tau2_max) > chi2_lo:
            tau2_max *= 10.0
        ci_high = _brentq(lambda t: _q_tau2(t) - chi2_lo, 0.0, tau2_max, xtol=xtol)

    # Lower CI bound: Q(τ²) = chi2_hi  (large Q → small τ²)
    if q_at_0 < chi2_hi:
        ci_low = 0.0
    else:
        tau2_max2 = max(ci_high, 1.0)
        ci_low = _brentq(lambda t: _q_tau2(t) - chi2_hi, 0.0, tau2_max2, xtol=xtol)

    return max(0.0, ci_low), max(0.0, ci_high)
