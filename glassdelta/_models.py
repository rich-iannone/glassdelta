"""Inverse-variance pooling: fixed/common and random effects with τ² estimators.

All formulae follow Viechtbauer (2010; metafor) and Borenstein et al. (2009).
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any, TypeVar

import narwhals as nw
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.stats import binom, chi2, nct, norm, rankdata
from scipy.stats import f as f_dist
from scipy.stats import kendalltau as _kendalltau
from scipy.stats import t as t_dist

from glassdelta._effect_sizes import EffectSizeResult, _to_frame
from glassdelta._effect_sizes import _compute as _compute_effects
from glassdelta._result import (
    _BT_MEASURES,
    Result,
    Summary,
    _back_transform,
    _estimate_columns,
    _estimate_rows,
    _Format,
    _frame_library,
    _measure_labels,
    _row,
)

__all__ = [
    "BaujatResult",
    "BeggResult",
    "CumulativeResult",
    "DoiResult",
    "EggerResult",
    "EquivResult",
    "FailsafeResult",
    "GoshResult",
    "InfluenceResult",
    "LooResult",
    "Meta3Result",
    "MetaMHResult",
    "MetaPowerResult",
    "MetaRegResult",
    "MetaResult",
    "MvmetaResult",
    "ProfileCIResult",
    "PuniformResult",
    "RveResult",
    "SelectionResult",
    "SubgroupResult",
    "TrimFillResult",
    "baujat",
    "begg_test",
    "cumulative",
    "doi",
    "egger_test",
    "equiv_test",
    "failsafe",
    "gosh",
    "influence",
    "loo",
    "meta",
    "meta3",
    "meta_mh",
    "meta_power",
    "metareg",
    "mvmeta",
    "profile_ci",
    "puniform",
    "rve",
    "selection_model",
    "subgroup",
    "trimfill",
]

_F64 = np.float64
_METHODS_FE: frozenset[str] = frozenset({"FE", "CE"})
_METHODS_RE: frozenset[str] = frozenset({"DL", "REML", "ML", "PM", "EB", "SJ"})
_METHODS_ALL: frozenset[str] = _METHODS_FE | _METHODS_RE
# Predictors of egger_test(), as in metafor's regtest().
_EGGER_PREDICTORS: tuple[str, ...] = ("sei", "vi", "ni", "ninv", "sqrtni", "sqrtninv")


# ── Core helpers ──────────────────────────────────────────────────────────────


def _pool(yi: NDArray[_F64], wi: NDArray[_F64]) -> tuple[float, float, float]:
    """Compute pooled estimate, variance, and Cochran's Q for given weights.

    Returns `(estimate, variance, Q)`.
    """
    sum_wi = float(wi.sum())
    mu = float(np.sum(wi * yi) / sum_wi)
    v = float(1.0 / sum_wi)
    q = float(np.sum(wi * (yi - mu) ** 2))
    return mu, v, q


def _omit_missing(
    es: EffectSizeResult, fn: str, *, stacklevel: int = 3
) -> tuple[EffectSizeResult, NDArray[np.bool_] | None]:
    """Drop the studies with a NaN yᵢ or vᵢ, as metafor's default `na.action = "na.omit"` does.

    Returns the complete studies and the mask of those kept, or `es` itself and `None` when no
    study is missing. The kept studies keep their labels (by default "Study i" for the i-th study
    of `es`). Warns which studies were omitted. Raises for infinite values, non-positive
    variances, or when no study is left.
    """
    yi, vi = es.yi, es.vi
    keep = ~(np.isnan(yi) | np.isnan(vi))
    if np.isinf(yi[keep]).any() or np.isinf(vi[keep]).any():
        raise ValueError(
            f"{fn}() needs finite effect sizes and sampling variances; use NaN for a missing value."
        )
    if np.any(vi[keep] <= 0):
        raise ValueError(f"{fn}() needs positive sampling variances.")
    if keep.all():
        return es, None
    if not keep.any():
        raise ValueError(f"{fn}() needs at least one study with a yi and vi; all are NaN.")
    labels = es.labels if es.labels is not None else [f"Study {i + 1}" for i in range(es.k)]
    dropped = np.flatnonzero(~keep)
    n = len(dropped)
    warnings.warn(
        f"{n} {'study' if n == 1 else 'studies'} with a NaN yi or vi omitted from {fn}(): "
        f"{', '.join(labels[i] for i in dropped)}.",
        stacklevel=stacklevel,
    )
    complete = es._subset(keep)
    complete.labels = [labels[i] for i in np.flatnonzero(keep)]
    return complete, keep


def _keep_rows(values: Any, keep: NDArray[np.bool_] | None) -> Any:
    """`values` without the studies that `_omit_missing()` dropped, if it has one per study.

    Leaves `values` as it is when nothing was dropped or its length doesn't match, for the
    caller's own length check.
    """
    if keep is None or len(values) != keep.size:
        return values
    if isinstance(values, np.ndarray):
        return values[keep]
    return [v for v, kept in zip(values, keep, strict=True) if kept]


def _check_meta_result(result: Any, fn: str) -> MetaResult:
    """`result`, after raising a TypeError unless it is a `MetaResult`."""
    if not isinstance(result, MetaResult):
        hint = (
            " A MetaResult keeps the effect sizes it was fitted to, so `es` is no longer passed."
            if isinstance(result, EffectSizeResult)
            else ""
        )
        raise TypeError(
            f"{fn}() needs a MetaResult from meta(); got {type(result).__name__}.{hint}"
        )
    return result


def _check_choice(name: str, value: Any, choices: Sequence[str]) -> str:
    """`value` spelled as in `choices` (matched ignoring case), or a ValueError if it isn't one."""
    if isinstance(value, str):
        for choice in choices:
            if value.casefold() == choice.casefold():
                return choice
    valid = ", ".join(f'"{c}"' for c in choices)
    raise ValueError(f"Unknown {name} {value!r}. Valid: {valid}.")


def _check_conf_level(conf_level: float) -> None:
    """Raise a ValueError unless `conf_level` is in (0, 1)."""
    if not 0.0 < conf_level < 1.0:
        raise ValueError(f"`conf_level` must be in (0, 1); got {conf_level}.")


def _es_or_result(
    x: EffectSizeResult | MetaResult, fn: str
) -> tuple[EffectSizeResult, MetaResult | None]:
    """The complete studies of `x` and, if `x` is a `MetaResult`, `x` itself.

    For an `EffectSizeResult`, studies with a NaN yᵢ or vᵢ are omitted with a warning.
    """
    if isinstance(x, MetaResult):
        return x.es, x
    if isinstance(x, EffectSizeResult):
        return _omit_missing(x, fn, stacklevel=4)[0], None
    raise TypeError(f"{fn}() needs an EffectSizeResult or a MetaResult; got {type(x).__name__}.")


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
            return float(
                brentq(  # pyright: ignore[reportArgumentType]
                    lambda t: _tau2_fisher_step(yi, vi, X, t, reml), lo, hi, xtol=1e-15 * scale
                )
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
        return float(brentq(q_gen, 0.0, upper, xtol=xtol))  # pyright: ignore[reportArgumentType]

    reml = method == "REML"
    tau2_hat = _tau2_fisher(yi, vi, X, reml)
    if tau2_hat is None:
        warnings.warn(
            f"Fisher scoring for the {method} τ² estimate did not converge in {_FS_MAXITER} "
            "iterations; using bounded optimisation of the likelihood instead.",
            RuntimeWarning,
            stacklevel=3,
        )
        upper = _tau2_upper(yi, vi)
        while True:
            opt = minimize_scalar(
                lambda t: _tau2_neg_ll(yi, vi, X, t, reml),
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
        ci_high = float(brentq(lambda t: _q_tau2(t) - chi2_lo, 0.0, tau2_max, xtol=xtol))

    # Lower CI bound: Q(τ²) = chi2_hi  (large Q → small τ²)
    if q_at_0 < chi2_hi:
        ci_low = 0.0
    else:
        tau2_max2 = max(ci_high, 1.0)
        ci_low = float(brentq(lambda t: _q_tau2(t) - chi2_hi, 0.0, tau2_max2, xtol=xtol))

    return max(0.0, ci_low), max(0.0, ci_high)


# ── Result object ─────────────────────────────────────────────────────────────

_DEFAULT_CUTS = (0.025, 1.00)  # the three-parameter selection model


_R = TypeVar("_R", bound=Result)


def _with_backend(result: _R, source: Any) -> _R:
    """`result`, carrying the frame library of `source`: a Narwhals frame or a result."""
    if isinstance(source, Result):
        result._backend = source._frame_backend()
    elif source is not None:
        result._backend = _frame_library(source)
    return result


def _pooled_note(fmt: _Format, result: MetaResult, back_transform: bool, label: str) -> str:
    """A summary note of a pooled estimate with its CI, τ² and I²."""
    est, low, high = result.estimate, result.ci_low, result.ci_high
    if back_transform and result.measure in _BT_MEASURES:
        est, low, high = (float(_back_transform(x, result.measure)) for x in (est, low, high))
    return (
        f"{label}: {fmt.num(est)} {fmt.ci(low, high)}, τ² = {fmt.num(result.tau2)}, "
        f"I² = {fmt.pct(result.i2)}."
    )


class MetaResult(Result):
    """Pooled meta-analytic estimate and associated statistics.

    Attributes
    ----------
    estimate : float
        Pooled effect-size estimate.
    se : float
        Standard error of `estimate` (Hartung-Knapp adjusted when `hartung_knapp` is True).
    ci_low : float
        Lower bound of the confidence interval.
    ci_high : float
        Upper bound of the confidence interval.
    tau2 : float
        Between-study variance estimate (0 for fixed/common effects).
    i2 : float
        I² in percent, as in metafor: 100·τ² / (τ² + ṽ) for random-effects models, where ṽ is
        the typical within-study variance, and max(0, 100·(Q − (k − 1)) / Q) for fixed effects.
    h2 : float
        H², as in metafor: τ² / ṽ + 1 for random-effects models and Q / (k − 1) for fixed
        effects.
    q : float
        Cochran's Q statistic (fixed-effects weights).
    q_df : int
        Degrees of freedom for Q (k - 1).
    q_pval : float
        Two-sided p-value for the Q test of homogeneity.
    k : int
        Number of studies.
    method : str
        Pooling method / τ² estimator code.
    conf_level : float
        Confidence level used for the interval.
    hartung_knapp : bool
        Whether the Hartung-Knapp variance adjustment was applied.
    pi_type : str
        How the prediction interval was computed: `"default"`, `"simple"`, `"riley"` or `"t"`.
    measure : str
        Effect-size measure inherited from the input `EffectSizeResult`.
    weights : ndarray, shape (k,)
        Relative study weights as percentages (sum to 100).
    pred_low : float or None
        Lower bound of the prediction interval. `None` for fixed-effects models.
    pred_high : float or None
        Upper bound of the prediction interval. `None` for fixed-effects models.
    tau2_ci_low : float or None
        Lower bound of the Q-profile confidence interval for τ². `None` for fixed-effects models.
    tau2_ci_high : float or None
        Upper bound of the Q-profile confidence interval for τ². `None` for fixed-effects models.
    i2_ci_low : float or None
        Lower bound of the I² confidence interval derived from the τ² CI. `None` for FE models.
    i2_ci_high : float or None
        Upper bound of the I² confidence interval derived from the τ² CI. `None` for FE models.
    es : EffectSizeResult
        The studies the model was fitted to: the `es` given to `meta()`, without any study with a
        missing yᵢ or vᵢ. The methods and the functions that take this result use them.
    """

    def __init__(
        self,
        *,
        es: EffectSizeResult,
        estimate: float,
        se: float,
        ci_low: float,
        ci_high: float,
        tau2: float,
        i2: float,
        h2: float,
        q: float,
        q_df: int,
        q_pval: float,
        k: int,
        method: str,
        conf_level: float,
        hartung_knapp: bool,
        measure: str,
        weights: NDArray[_F64],
        pi_type: str = "default",
        pred_low: float | None = None,
        pred_high: float | None = None,
        tau2_ci_low: float | None = None,
        tau2_ci_high: float | None = None,
        i2_ci_low: float | None = None,
        i2_ci_high: float | None = None,
        _keep: NDArray[np.bool_] | None = None,
    ) -> None:
        self.es = es
        # Which of the studies given to meta() were kept (None: all of them), so that per-study
        # arguments with an entry for every one of those studies can be subset.
        self._keep = _keep
        self.estimate = estimate
        self.se = se
        self.ci_low = ci_low
        self.ci_high = ci_high
        self.tau2 = tau2
        self.i2 = i2
        self.h2 = h2
        self.q = q
        self.q_df = q_df
        self.q_pval = q_pval
        self.k = k
        self.method = method
        self.conf_level = conf_level
        self.hartung_knapp = hartung_knapp
        self.measure = measure
        self.weights = weights
        self.pi_type = pi_type
        self.pred_low = pred_low
        self.pred_high = pred_high
        self.tau2_ci_low = tau2_ci_low
        self.tau2_ci_high = tau2_ci_high
        self.i2_ci_low = i2_ci_low
        self.i2_ci_high = i2_ci_high

    @property
    def zval(self) -> float:
        """Test statistic (z or t when `hartung_knapp` is True)."""
        if self.se == 0.0:  # a Hartung-Knapp scale of 0: ±inf, or NaN for a zero estimate
            return float(np.sign(self.estimate) * np.inf) if self.estimate != 0.0 else float("nan")
        return self.estimate / self.se

    @property
    def pval(self) -> float:
        """Two-sided p-value for H₀: θ = 0."""
        if self.hartung_knapp:
            return float(2.0 * t_dist.sf(abs(self.zval), df=self.k - 1))
        return float(2.0 * norm.sf(abs(self.zval)))

    def forest(
        self,
        *,
        x_label: str | None = None,
        back_transform: bool | None = None,
        add_pi: bool = True,
        sort_by: str | None = None,
        sort_ascending: bool = False,
        width: int = 700,
    ) -> Any:
        """Render a publication-ready forest plot.

        Parameters
        ----------
        x_label : str, optional
            X-axis label. Inferred from the measure when omitted.
        back_transform : bool, optional
            Exponentiate the axis for log-scale measures (`OR`, `RR`, `PLO`, `IRR`).
            Defaults to `True` for those measures and `False` otherwise.
        add_pi : bool
            Overlay the prediction interval as a dashed line at the summary row.
            Only shown for random-effects models with k ≥ 3. Default `True`.
        sort_by : {"weight", "estimate", "label"} or None
            Sort studies before plotting. `None` keeps the original order.
        sort_ascending : bool
            Sort direction. Default `False` (descending).
        width : int
            Total chart width in pixels. Default 700.

        Returns
        -------
        altair.Chart
        """
        from glassdelta._render_gt import forest_plot

        return forest_plot(
            self,
            x_label=x_label,
            back_transform=back_transform,
            add_pi=add_pi,
            sort_by=sort_by,
            sort_ascending=sort_ascending,
            width=width,
        )

    def funnel(
        self,
        *,
        x_label: str | None = None,
        back_transform: bool | None = None,
        add_contours: bool = True,
        width: int = 500,
    ) -> Any:
        """Render a funnel plot for visual assessment of publication bias.

        Parameters
        ----------
        x_label : str, optional
            X-axis label. Inferred from the measure when omitted.
        back_transform : bool, optional
            Exponentiate the x-axis for log-scale measures (`OR`, `RR`, `PLO`, `IRR`).
            Defaults to `False` (log scale is standard for funnel plots).
        add_contours : bool
            Overlay significance contour lines at p = 0.10, 0.05, and 0.01.
            Default `True`.
        width : int
            Total chart width in pixels. Default 500.

        Returns
        -------
        altair.Chart
        """
        from glassdelta._render_gt import funnel_plot

        return funnel_plot(
            self,
            x_label=x_label,
            back_transform=back_transform,
            add_contours=add_contours,
            width=width,
        )

    def loo(self) -> Any:
        """Run leave-one-out sensitivity analysis using this result's settings. See `loo()`.

        Returns
        -------
        LooResult
        """
        return loo(self)

    def subgroup(self, groups: Any) -> Any:
        """Run subgroup analysis using this result's settings.

        Parameters
        ----------
        groups : sequence of str, length k
            Group label for each study. Studies with the same label are pooled
            together as a subgroup.

        Returns
        -------
        SubgroupResult
        """
        return subgroup(self, groups)

    def metareg(self, moderators: Any) -> Any:
        """Fit a meta-regression using this result's settings.

        Parameters
        ----------
        moderators : dict[str, array-like] or DataFrame
            Moderator variables, as for `metareg()`: a dict of arrays or a data
            frame. String and categorical moderators are dummy-coded, with the
            first level (sorted, or as declared for a categorical) as reference.

        Returns
        -------
        MetaRegResult
        """
        return metareg(self, moderators)

    def cumulative(
        self,
        *,
        order: Any = None,
    ) -> Any:
        """Run a cumulative meta-analysis using this result's settings.

        Parameters
        ----------
        order : array-like of int, optional
            Indices that define the accumulation order. Defaults to the original study order
            (0, 1, ..., k-1).

        Returns
        -------
        CumulativeResult
        """
        return cumulative(self, order=order)

    def egger_test(
        self,
        *,
        model: str = "rma",
        predictor: str = "sei",
        ni: Any = None,
    ) -> Any:
        """Egger's regression test for funnel-plot asymmetry, with this result's settings.

        Like metafor's `regtest()` on a fitted model, the regression inherits the τ² method,
        Hartung-Knapp setting and confidence level. See `egger_test()`.

        Parameters
        ----------
        model : str
            `"rma"` (default) or `"lm"` (the classic test, which ignores the settings).
        predictor : str
            `"sei"` (default), `"vi"`, `"ni"`, `"ninv"`, `"sqrtni"`, or `"sqrtninv"`.
        ni : array-like, optional
            Sample sizes for the sample-size predictors, one per study (or one for every study
            given to `meta()`). Defaults to the `ni` of the effect sizes this result was fitted to.

        Returns
        -------
        EggerResult
        """
        keep = self._keep
        if ni is not None and keep is not None:
            ni_arr = np.asarray(ni, dtype=np.float64)
            ni = ni_arr[keep] if ni_arr.shape == keep.shape else ni_arr
        return egger_test(
            self.es,
            model=model,
            predictor=predictor,
            ni=ni,
            method=self.method,
            hartung_knapp=self.hartung_knapp,
            conf_level=self.conf_level,
        )

    def begg_test(self) -> Any:
        """Begg & Mazumdar's rank correlation test on the studies of this result.

        The test uses the fixed-effects estimate whatever the result's settings, as metafor's
        `ranktest()` does on a fitted model. See `begg_test()`.

        Returns
        -------
        BeggResult
        """
        return begg_test(self.es)

    def trimfill(
        self,
        *,
        side: str | None = None,
        estimator: str = "L0",
        maxiter: int = 100,
    ) -> Any:
        """Run trim-and-fill publication-bias correction.

        Parameters
        ----------
        side : str, optional
            Side on which studies are assumed missing: `"left"` or `"right"`. By default it is
            chosen from the sign of the Egger-type slope, as in metafor. See `trimfill()`.
        estimator : str
            Estimator for k0: `"L0"` (default), `"R0"`, or `"Q0"`.
        maxiter : int
            Maximum number of iterations. Default 100.

        Returns
        -------
        TrimFillResult
        """
        return trimfill(self, side=side, estimator=estimator, maxiter=maxiter)

    def baujat(self) -> Any:
        """Compute Baujat statistics for a diagnostic scatter plot.

        Returns
        -------
        BaujatResult
        """
        return baujat(self)

    def influence(self) -> Any:
        """Compute per-study influence diagnostics.

        Returns
        -------
        InfluenceResult
        """
        return influence(self)

    def radial(
        self,
        *,
        width: int = 500,
        height: int = 400,
    ) -> Any:
        """Render a Galbraith radial plot.

        Each study is plotted at (1/SE_i, y_i/SE_i). The main line has slope equal to the pooled
        estimate. Dashed lines at ±1.96 mark the 95% reference band.

        Parameters
        ----------
        width : int
            Chart width in pixels. Default 500.
        height : int
            Chart height in pixels. Default 400.

        Returns
        -------
        altair.Chart
        """
        from glassdelta._render_gt import radial_plot

        return radial_plot(self, width=width, height=height)

    def labbe(
        self,
        *,
        back_transform: bool = False,
        ci: bool = False,
        pi: bool = False,
        width: int = 400,
        height: int = 400,
    ) -> Any:
        """Render a L'Abbé plot of this model.

        See `labbe_plot()`. The effect sizes must have been computed from counts, with measure
        `"OR"`, `"RR"`, `"RD"` or `"IRR"`.

        Parameters
        ----------
        back_transform : bool
            Show probabilities, risks or rates instead of the log scale. Default `False`.
        ci : bool
            Shade the confidence band of the effect line. Default `False`.
        pi : bool
            Shade the prediction band of the effect line. Default `False`.
        width : int
            Chart width in pixels. Default 400.
        height : int
            Chart height in pixels. Default 400.

        Returns
        -------
        altair.Chart
        """
        from glassdelta._render_gt import labbe_plot

        return labbe_plot(
            self, back_transform=back_transform, ci=ci, pi=pi, width=width, height=height
        )

    def doi(self) -> Any:
        """Compute the Doi plot and the LFK index for publication-bias assessment.

        See `doi()`. The LFK index depends only on the effect sizes; this result's estimate is
        marked on the plot.

        Returns
        -------
        DoiResult
        """
        return doi(self)

    def gosh(
        self,
        *,
        max_subsets: int = 10_000,
        seed: int = 23,
    ) -> Any:
        """Run a GOSH (Generating Optimal Subsets Homogeneity) analysis.

        Parameters
        ----------
        max_subsets : int
            Maximum number of subsets to evaluate. All 2^k − 1 subsets are used when there are no
            more than this; otherwise this many are drawn at random, each study being included
            with probability 1/2, as in metafor. Default 10 000.
        seed : int
            Random seed for the sampled subsets. Default 23.

        Returns
        -------
        GoshResult
        """
        return gosh(self, max_subsets=max_subsets, seed=seed)

    def failsafe(
        self,
        *,
        alpha: float = 0.05,
        d_target: float | None = None,
        d_missing: float = 0.0,
        weighted: bool = True,
    ) -> Any:
        """Compute the Rosenthal, Orwin and Rosenberg fail-safe N statistics.

        Parameters
        ----------
        alpha : float
            Significance level: one-sided for Rosenthal's N, two-sided for Rosenberg's N.
            Default 0.05.
        d_target : float, optional
            Orwin's target effect. Defaults to half of Orwin's mean effect.
        d_missing : float
            Effect size of the missing studies in Orwin's N. Default 0.0.
        weighted : bool
            Whether Orwin's mean is inverse-variance weighted. Default `True`.

        Returns
        -------
        FailsafeResult
            See `failsafe()`. The statistics are computed from the effect sizes alone.
        """
        return failsafe(
            self, alpha=alpha, d_target=d_target, d_missing=d_missing, weighted=weighted
        )

    def selection_model(
        self,
        *,
        cuts: float | tuple[float, ...] = _DEFAULT_CUTS,
        alternative: str = "greater",
        conf_level: float = 0.95,
    ) -> Any:
        """Fit a step-function selection model; see `selection_model()`.

        Parameters
        ----------
        cuts : float or tuple of float
            Upper bounds of the p-value intervals. Default `(0.025, 1.0)`.
        alternative : str
            Direction of the p-values: `"greater"` (default), `"less"` or `"two.sided"`.
        conf_level : float
            Confidence level. Default 0.95.

        Returns
        -------
        SelectionResult
        """
        return selection_model(self, cuts=cuts, alternative=alternative, conf_level=conf_level)

    def puniform(
        self,
        *,
        side: str | None = None,
        method: str = "P",
        alpha: float = 0.05,
        conf_level: float = 0.95,
    ) -> Any:
        """Apply the p-uniform publication-bias correction.

        Parameters
        ----------
        side : str or None
            `"right"` or `"left"`: the side on which significant studies are taken to be
            selected. Default `None` takes the sign of this result's estimate.
        method : str
            `"P"` (default), `"LNP"`, `"LN1MINP"` or `"ML"`.
        alpha : float
            Two-sided significance level for study selection. Default 0.05.
        conf_level : float
            Confidence level. Default 0.95.

        Returns
        -------
        PuniformResult
        """
        return puniform(self, side=side, method=method, alpha=alpha, conf_level=conf_level)

    def equiv_test(
        self,
        *,
        lower: float,
        upper: float,
        alpha: float = 0.05,
    ) -> Any:
        """Test whether the pooled effect falls within an equivalence region.

        Parameters
        ----------
        lower : float
            Lower equivalence bound. Must be less than `upper`.
        upper : float
            Upper equivalence bound.
        alpha : float
            One-sided significance level, in (0, 0.5). Default 0.05. The tests use t(k − 1)
            if this result uses the Hartung-Knapp adjustment, otherwise the normal.

        Returns
        -------
        EquivResult
        """
        return equiv_test(self, lower=lower, upper=upper, alpha=alpha)

    def profile_ci(
        self,
        *,
        conf_level: float | None = None,
    ) -> Any:
        """Compute a profile likelihood CI for the pooled effect.

        The profile is that of the random-effects ML likelihood whatever τ² estimator this
        result used, or of the fixed-effect model for FE/CE results. See `profile_ci()`.

        Parameters
        ----------
        conf_level : float, optional
            Confidence level. Defaults to `result.conf_level`.

        Returns
        -------
        ProfileCIResult
        """
        return profile_ci(self, conf_level=conf_level)

    def to_dataframe(self, *, studies: bool = False, backend: str | None = None) -> Any:
        """The result as a data frame: a row of the pooled estimate, or a row per study.

        Parameters
        ----------
        studies : bool
            Give a row per study instead, with the columns `label`, `yi`, `vi`, `se`, `ci_low`
            and `ci_high` (the normal-based interval at `conf_level`, as in the forest plot)
            and `weight` (in percent). Default `False`.
        backend : str, optional
            The frame library, as narwhals names it (`"pandas"`, `"polars"`, `"pyarrow"`, …).
            Defaults to the library of the data frame the analysis started from, or for array
            input the first of pandas, polars and pyarrow that is installed.

        Returns
        -------
        DataFrame
            By default one row, with the columns `estimate`, `se`, `zval`, `pval`, `ci_low`,
            `ci_high`, `pred_low`, `pred_high`, `tau2`, `tau2_ci_low`, `tau2_ci_high`, `i2`,
            `i2_ci_low`, `i2_ci_high`, `h2`, `q`, `q_df`, `q_pval`, `k`, `method`, `measure`,
            `conf_level`, `hartung_knapp` and `pi_type`.

        Examples
        --------
        ```{python}
        import glassdelta as gd

        es = gd.EffectSizeResult(
            yi=[0.21, 0.48, 0.12, 0.39, 0.30], vi=[0.04, 0.05, 0.03, 0.06, 0.02], measure="SMD"
        )
        m = gd.meta(es)
        m.to_dataframe(studies=True)
        ```
        """
        if not studies:
            return super().to_dataframe(backend=backend)
        es = self.es
        z = float(norm.ppf(1.0 - (1.0 - self.conf_level) / 2.0))
        return self._frame(
            {
                "label": es._labels(),
                "yi": es.yi,
                "vi": es.vi,
                "se": es.sei,
                "ci_low": es.yi - z * es.sei,
                "ci_high": es.yi + z * es.sei,
                "weight": self.weights,
            },
            backend,
        )

    def _columns(self) -> dict[str, Any]:
        return _row(
            estimate=self.estimate,
            se=self.se,
            zval=self.zval,
            pval=self.pval,
            ci_low=self.ci_low,
            ci_high=self.ci_high,
            pred_low=self.pred_low,
            pred_high=self.pred_high,
            tau2=self.tau2,
            tau2_ci_low=self.tau2_ci_low,
            tau2_ci_high=self.tau2_ci_high,
            i2=self.i2,
            i2_ci_low=self.i2_ci_low,
            i2_ci_high=self.i2_ci_high,
            h2=self.h2,
            q=self.q,
            q_df=self.q_df,
            q_pval=self.q_pval,
            k=self.k,
            method=self.method,
            measure=self.measure,
            conf_level=self.conf_level,
            hartung_knapp=self.hartung_knapp,
            pi_type=self.pi_type,
        )

    def _summary(self, fmt: _Format, back_transform: bool) -> Summary:
        level = fmt.level(self.conf_level)
        method = f"{self.method} (Hartung-Knapp)" if self.hartung_knapp else self.method
        pooled = [("Method", method), ("k (studies)", str(self.k))]
        pooled += _estimate_rows(
            fmt,
            self.measure,
            self.estimate,
            self.ci_low,
            self.ci_high,
            self.conf_level,
            back_transform,
        )
        if self.pred_low is not None and self.pred_high is not None:
            pooled.append((f"{level} PI", fmt.ci(self.pred_low, self.pred_high)))
            if back_transform and self.measure in _BT_MEASURES:
                low, high = (
                    float(_back_transform(x, self.measure)) for x in (self.pred_low, self.pred_high)
                )
                pooled.append((f"{level} PI (back-transformed)", fmt.ci(low, high)))
        stat = f"t({self.k - 1})" if self.hartung_knapp else "z"
        pooled += [
            ("SE", fmt.num(self.se)),
            (stat, fmt.num(self.zval)),
            ("p-value", fmt.p(self.pval)),
        ]
        heterogeneity = [
            ("Q", fmt.num(self.q)),
            ("df", str(self.q_df)),
            ("p(Q)", fmt.p(self.q_pval)),
            ("I²", fmt.pct(self.i2)),
        ]
        if self.i2_ci_low is not None and self.i2_ci_high is not None:
            heterogeneity.append((f"I² {level} CI", fmt.pct_ci(self.i2_ci_low, self.i2_ci_high)))
        heterogeneity.append(("τ²", fmt.num(self.tau2)))
        if self.tau2_ci_low is not None and self.tau2_ci_high is not None:
            heterogeneity.append((f"τ² {level} CI", fmt.ci(self.tau2_ci_low, self.tau2_ci_high)))
        heterogeneity.append(("H²", fmt.num(self.h2)))
        return Summary(
            "Meta-Analysis Results",
            subtitle=[f"measure = {self.measure}"],
            sections=[("Pooled estimate", pooled), ("Heterogeneity", heterogeneity)],
        )

    def __repr__(self) -> str:
        hk = ", HK" if self.hartung_knapp else ""
        pi_part = ""
        if self.pred_low is not None and self.pred_high is not None:
            pi_part = f", pi=[{self.pred_low:.4f}, {self.pred_high:.4f}]"
        tau2_ci_part = ""
        if self.tau2_ci_low is not None and self.tau2_ci_high is not None:
            tau2_ci_part = f", tau2_ci=[{self.tau2_ci_low:.4f}, {self.tau2_ci_high:.4f}]"
        i2_ci_part = ""
        if self.i2_ci_low is not None and self.i2_ci_high is not None:
            i2_ci_part = f" [{self.i2_ci_low:.1f}%, {self.i2_ci_high:.1f}%]"
        return (
            f"MetaResult(method={self.method!r}{hk}, k={self.k}, "
            f"estimate={self.estimate:.4f}, "
            f"ci=[{self.ci_low:.4f}, {self.ci_high:.4f}]{pi_part}, "
            f"tau2={self.tau2:.4f}{tau2_ci_part}, I2={self.i2:.1f}%{i2_ci_part})"
        )


# ── Public API ────────────────────────────────────────────────────────────────


def meta(
    es: EffectSizeResult,
    *,
    method: str = "REML",
    conf_level: float = 0.95,
    hartung_knapp: bool = False,
    pi_type: str = "default",
) -> MetaResult:
    """Pool effect sizes using inverse-variance weighting.

    Parameters
    ----------
    es : EffectSizeResult
        Effect sizes and sampling variances from `effect_size()`.
    method : str
        Pooling method / τ² estimator. One of:

        * `"FE"` / `"CE"` — fixed/common effects (τ² = 0)
        * `"DL"` — DerSimonian & Laird (1986) moment estimator
        * `"REML"` — restricted maximum likelihood (default)
        * `"ML"` — maximum likelihood
        * `"PM"` — Paule & Mandel (1982) generalized Q-statistic
        * `"EB"` — empirical Bayes (Morris 1983); as defined in metafor, it equals `"PM"`
        * `"SJ"` — Sidik & Jonkman (2005) one-step estimator

        All estimators follow metafor's `rma.uni()`. REML and ML use Fisher scoring, iterated more
        tightly than metafor's default (which stops at a τ² change of 1e-5).

    conf_level : float
        Confidence level (default 0.95).
    hartung_knapp : bool
        Apply the Hartung-Knapp (2001) adjustment, as metafor's `test="knha"` does. It scales the
        standard error by sqrt(Q* / (k - 1)), where Q* is the weighted residual sum of squares of
        the fitted model, and uses a t(k − 1) reference distribution. For fixed/common effects
        Q* is Cochran's Q. With a single study it is dropped with a warning, and the z test is
        used, as in metafor.
    pi_type : str
        Prediction interval for random-effects models, μ̂ ± c·sqrt(SE² + τ²), with the options of
        metafor's `predict(pi.type=)`:

        * `"default"`: c is the z quantile, or the t(k − 1) quantile with `hartung_knapp=True`.
        * `"simple"`: μ̂ ± z·τ̂, ignoring the uncertainty in μ̂.
        * `"riley"`: c is the t(k − 2) quantile (Higgins, Thompson & Spiegelhalter, 2009;
          Riley et al., 2011).
        * `"t"`: c is the t(k − 1) quantile.

        The degrees of freedom are at least 1. SE is the Hartung-Knapp one when that adjustment
        is applied. Fixed/common-effect models have no prediction interval.

    Returns
    -------
    MetaResult

    Notes
    -----
    As in metafor, a single study can be pooled with any method: τ² is 0, so the result is that
    study's estimate and standard error, with I² = 0 and H² = 1, and no CI for τ² or I².

    Studies with a missing (NaN) yᵢ or vᵢ are omitted with a warning, as metafor's default
    `na.action = "na.omit"` does, and `k` counts the studies that remain. The result keeps the
    remaining studies as `es`, and the functions that take it (`loo()`, `subgroup()`,
    `metareg()`, the plots, and so on) work with those. Their per-study arguments, such as the
    groups of `subgroup()`, may have an entry for each remaining study or for every study given
    to `meta()`, in which case the entries of the omitted studies are dropped. Infinite values
    and zero or negative variances raise a `ValueError`.

    Examples
    --------
    Pool log odds ratios from BCG-trial data using REML random effects:

    ```{python}
    import pandas as pd
    import glassdelta as gd

    bcg = pd.DataFrame({
        "tpos": [4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27],
        "tneg": [119, 300, 228, 13536, 5036, 1361, 2537, 87886, 7470, 1699, 50448, 2493, 16886],
        "cpos": [11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29],
        "cneg": [128, 274, 209, 12619, 5761, 1079, 619, 87892, 7232, 1600, 27197, 2338, 17825],
    })
    es = gd.effect_size(bcg, measure="OR", ai="tpos", bi="tneg", ci="cpos", di="cneg")
    m = gd.meta(es, method="REML")
    m
    ```
    """
    method = _check_choice("method", method, sorted(_METHODS_ALL))
    if method == "CE":
        method = "FE"
    pi_type = _check_choice("pi_type", pi_type, ("default", "simple", "riley", "t"))
    _check_conf_level(conf_level)

    es, keep = _omit_missing(es, "meta")
    yi = es.yi
    vi = es.vi
    k = es.k

    if k < 1:
        raise ValueError("meta() needs at least 1 study; got k=0.")
    if k < 2 and hartung_knapp:
        warnings.warn(
            "The Hartung-Knapp adjustment needs k ≥ 2 studies; using the z test since k = 1.",
            RuntimeWarning,
            stacklevel=2,
        )
        hartung_knapp = False

    # Fixed-effects Q (always computed; used for I², H², and heterogeneity tests)
    wi_fe = 1.0 / vi
    mu_fe, v_fe, q = _pool(yi, wi_fe)
    q_df = k - 1
    q_pval = float(chi2.sf(q, df=q_df)) if q_df > 0 else 1.0

    alpha = 1.0 - conf_level

    if method in _METHODS_FE:
        tau2 = 0.0
        mu, v = mu_fe, v_fe
        wi = wi_fe
        q_star = q
    else:
        tau2 = _tau2(yi, vi, method) if k > 1 else 0.0  # metafor: τ² = 0 for a single study
        wi = 1.0 / (vi + tau2)
        mu, v, q_star = _pool(yi, wi)
    if hartung_knapp:
        # metafor sets the scale to 0 when the residual sum of squares is ≤ machine epsilon.
        v *= q_star / q_df if q_star > np.finfo(float).eps else 0.0
    se = float(np.sqrt(v))
    if hartung_knapp:
        crit = float(t_dist.ppf(1.0 - alpha / 2.0, df=q_df))
    else:
        crit = float(norm.ppf(1.0 - alpha / 2.0))
    ci_low = mu - crit * se
    ci_high = mu + crit * se

    weights = wi / wi.sum() * 100.0

    # I² and H², as in metafor: Q-based for fixed effects, τ²-based otherwise. vt is the
    # "typical" within-study variance (k − 1) / tr(P) (Higgins & Thompson, 2002).
    vt = q_df / _tr_p1(wi_fe) if k > 1 else 0.0
    if k < 2:
        i2, h2 = 0.0, 1.0
    elif method in _METHODS_FE:
        i2 = max(0.0, 100.0 * (q - q_df) / q) if q > 0.0 else 0.0
        h2 = q / q_df
    else:
        i2 = 100.0 * tau2 / (vt + tau2)
        h2 = tau2 / vt + 1.0

    # Prediction interval, as in metafor's predict(): μ ± c · sqrt(SE² + τ²), RE only.
    pred_low: float | None = None
    pred_high: float | None = None
    if method not in _METHODS_FE:
        if pi_type == "simple" or (pi_type == "default" and not hartung_knapp):
            c_pi = float(norm.ppf(1.0 - alpha / 2.0))
        else:
            pi_df = max(1, k - 2) if pi_type == "riley" else max(1, q_df)
            c_pi = float(t_dist.ppf(1.0 - alpha / 2.0, df=pi_df))
        pi_se = float(np.sqrt((0.0 if pi_type == "simple" else v) + tau2))
        pred_low = float(mu) - c_pi * pi_se
        pred_high = float(mu) + c_pi * pi_se

    # Q-profile CI for τ², RE only (metafor's confint() stops at k = 1)
    tau2_ci_low: float | None = None
    tau2_ci_high: float | None = None
    if method not in _METHODS_FE and k > 1:
        tau2_ci_low, tau2_ci_high = _tau2_ci_qprofile(yi, vi, conf_level=conf_level)

    # I² CI from the τ² CI, with the same typical within-study variance as I².
    i2_ci_low: float | None = None
    i2_ci_high: float | None = None
    if method not in _METHODS_FE and tau2_ci_low is not None and tau2_ci_high is not None:
        i2_ci_low = max(0.0, 100.0 * tau2_ci_low / (tau2_ci_low + vt))
        i2_ci_high = min(100.0, 100.0 * tau2_ci_high / (tau2_ci_high + vt))

    return MetaResult(
        es=es,
        _keep=keep,
        estimate=float(mu),
        se=se,
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        tau2=tau2,
        i2=i2,
        h2=h2,
        q=float(q),
        q_df=q_df,
        q_pval=q_pval,
        k=k,
        method=method,
        conf_level=conf_level,
        hartung_knapp=hartung_knapp,
        measure=es.measure,
        weights=weights,
        pi_type=pi_type,
        pred_low=pred_low,
        pred_high=pred_high,
        tau2_ci_low=tau2_ci_low,
        tau2_ci_high=tau2_ci_high,
        i2_ci_low=i2_ci_low,
        i2_ci_high=i2_ci_high,
    )


# ── Egger's test ──────────────────────────────────────────────────────────────


class EggerResult(Result):
    """Result of Egger's regression test for funnel-plot asymmetry.

    The test regresses the observed effects on a measure of precision, by default their standard
    errors, `y_i = b_0 + b_1 se_i`, and tests H₀: b₁ = 0. The coefficient b₁ is the asymmetry
    (bias) term; for the standard error it equals the intercept of Egger's original regression of
    `y_i / se_i` on `1 / se_i`. The coefficient b₀ is the *limit estimate*, the expected effect
    as `se_i → 0`.

    Attributes
    ----------
    bias : float
        Asymmetry coefficient b₁ (coefficient on the predictor).
    se : float
        Standard error of `bias`.
    stat : float
        Test statistic for H₀: b₁ = 0. A z-statistic when `df` is `None`, otherwise a
        t-statistic on `df` degrees of freedom.
    pval : float
        Two-sided p-value for the asymmetry test.
    df : int or None
        Degrees of freedom (k - 2) for t-based tests; `None` for z-based tests.
    limit_estimate : float
        Limit estimate b₀ (the effect as `se_i → 0`). `nan` for the predictors `"ni"` and
        `"sqrtni"`, which grow rather than vanish as precision increases (metafor reports none).
    limit_ci_low, limit_ci_high : float
        Confidence interval for the limit estimate (`nan` when it is).
    model : str
        `"rma"` (mixed-effects meta-regression) or `"lm"` (classic Egger regression).
    predictor : str
        Predictor in the regression: `"sei"`, `"vi"`, `"ni"`, `"ninv"`, `"sqrtni"`, or
        `"sqrtninv"`.
    method : str
        τ² estimator for `model="rma"` (`"FE"` when τ² is fixed at 0); `"lm"` for the classic test.
    tau2 : float
        Residual heterogeneity τ² of the regression model (0 for `model="lm"` and FE).
    conf_level : float
        Confidence level for the limit-estimate interval.
    k : int
        Number of studies.
    """

    def __init__(
        self,
        *,
        bias: float,
        se: float,
        stat: float,
        pval: float,
        df: int | None,
        limit_estimate: float,
        limit_ci_low: float,
        limit_ci_high: float,
        model: str,
        method: str,
        tau2: float,
        conf_level: float,
        k: int,
        predictor: str = "sei",
    ) -> None:
        self.bias = bias
        self.se = se
        self.stat = stat
        self.pval = pval
        self.df = df
        self.limit_estimate = limit_estimate
        self.limit_ci_low = limit_ci_low
        self.limit_ci_high = limit_ci_high
        self.model = model
        self.method = method
        self.tau2 = tau2
        self.conf_level = conf_level
        self.k = k
        self.predictor = predictor

    @property
    def stat_label(self) -> str:
        """Label for the test statistic, e.g. `"z"` or `"t(11)"`."""
        return "z" if self.df is None else f"t({self.df})"

    def _columns(self) -> dict[str, Any]:
        return _row(
            bias=self.bias,
            se=self.se,
            stat=self.stat,
            df=self.df,
            pval=self.pval,
            limit_estimate=self.limit_estimate,
            limit_ci_low=self.limit_ci_low,
            limit_ci_high=self.limit_ci_high,
            tau2=self.tau2,
            k=self.k,
            model=self.model,
            method=self.method,
            predictor=self.predictor,
            conf_level=self.conf_level,
        )

    def _summary(self, fmt: _Format, back_transform: bool) -> Summary:
        model = (
            "weighted regression (lm)" if self.model == "lm" else f"meta-regression ({self.method})"
        )
        test = [
            ("Model", model),
            ("Predictor", self.predictor),
            ("k (studies)", str(self.k)),
            ("Bias (slope)", fmt.num(self.bias)),
            ("SE", fmt.num(self.se)),
            (self.stat_label, fmt.num(self.stat)),
            ("p-value", fmt.p(self.pval)),
        ]
        if self.model != "lm":
            test.append(("τ² (residual)", fmt.num(self.tau2)))
        sections = [("Asymmetry test", test)]
        if np.isfinite(self.limit_estimate):
            level = fmt.level(self.conf_level)
            sections.append(
                (
                    "Limit estimate",
                    [
                        ("Estimate (as the predictor → 0)", fmt.num(self.limit_estimate)),
                        (f"{level} CI", fmt.ci(self.limit_ci_low, self.limit_ci_high)),
                    ],
                )
            )
        return Summary("Egger's regression test", sections=sections)

    def __repr__(self) -> str:
        return (
            f"EggerResult(model={self.model!r}, predictor={self.predictor!r}, k={self.k}, "
            f"bias={self.bias:.4f}, "
            f"se={self.se:.4f}, {self.stat_label}={self.stat:.4f}, p={self.pval:.4f}, "
            f"limit_estimate={self.limit_estimate:.4f})"
        )


def egger_test(
    es: EffectSizeResult,
    *,
    model: str = "rma",
    predictor: str = "sei",
    ni: Any = None,
    method: str = "REML",
    hartung_knapp: bool = False,
    conf_level: float = 0.95,
) -> EggerResult:
    """Egger's regression test for funnel-plot asymmetry.

    Regresses the observed effects on their standard errors,

    $$
    y_i = b_0 + b_1 \\, se_i + \\varepsilon_i,
    $$

    and tests H₀: b₁ = 0 (no asymmetry). A significant b₁ suggests the funnel plot is asymmetric,
    which may indicate publication bias or other small-study effects. The intercept b₀ is the
    limit estimate: the expected effect for a hypothetical study with `se_i → 0`. Requires k ≥ 3.

    `predictor` replaces `se_i` with another measure of precision, as in metafor's `regtest()`:
    the sampling variance `"vi"`, or, from the sample sizes `n_i`, `"ni"`, `"ninv"` (1/n),
    `"sqrtni"` (√n) or `"sqrtninv"` (1/√n). The limit estimate is reported for the predictors
    that go to 0 as precision grows (`"sei"`, `"vi"`, `"ninv"`, `"sqrtninv"`).

    Two variants are available, matching `regtest()` in metafor (Viechtbauer, 2010):

    * `model="rma"` (default) fits a mixed-effects meta-regression with weights
      `1 / (v_i + τ²)`, τ² estimated by `method`, and a z-test (or a t(k - 2) test with the
      Knapp-Hartung adjustment when `hartung_knapp=True`). This is the version recommended by
      Sterne & Egger (2005) when heterogeneity is present.
    * `model="lm"` is the classic test of Egger et al. (1997): weighted least squares with
      weights `1 / v_i`, a multiplicative residual variance, and a t(k - 2) test.

    Parameters
    ----------
    es : EffectSizeResult
        Effect sizes and sampling variances from `effect_size()`.
    model : str
        `"rma"` (default) or `"lm"`. See above.
    predictor : str
        `"sei"` (default), `"vi"`, `"ni"`, `"ninv"`, `"sqrtni"`, or `"sqrtninv"`. See above.
    ni : array-like, optional
        Sample sizes for the sample-size predictors. Defaults to `es.ni`, which `effect_size()`
        fills in for every measure but `"MN"`.
    method : str
        τ² estimator for `model="rma"`: `"REML"` (default), `"ML"`, `"DL"`, `"PM"`, `"EB"`,
        `"SJ"`, or `"FE"` / `"CE"` (τ² = 0). Ignored when `model="lm"`.
    hartung_knapp : bool
        Use the Knapp-Hartung adjustment and a t(k - 2) reference distribution for
        `model="rma"`. Default `False` (z-test). Ignored when `model="lm"`.
    conf_level : float
        Confidence level for the limit-estimate interval. Default 0.95.

    Returns
    -------
    EggerResult

    Examples
    --------
    Test for funnel asymmetry in BCG-trial log odds ratios:

    ```{python}
    import pandas as pd
    import glassdelta as gd

    bcg = pd.DataFrame({
        "tpos": [4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27],
        "tneg": [119, 300, 228, 13536, 5036, 1361, 2537, 87886, 7470, 1699, 50448, 2493, 16886],
        "cpos": [11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29],
        "cneg": [128, 274, 209, 12619, 5761, 1079, 619, 87892, 7232, 1600, 27197, 2338, 17825],
    })
    es = gd.effect_size(bcg, measure="OR", ai="tpos", bi="tneg", ci="cpos", di="cneg")
    gd.egger_test(es)
    ```

    The classic Egger regression:

    ```{python}
    gd.egger_test(es, model="lm")
    ```
    """
    es, keep = _omit_missing(es, "egger_test")
    k = es.k
    if k < 3:
        raise ValueError(f"egger_test requires k ≥ 3 studies; got k={k}.")
    model = _check_choice("model", model, ("rma", "lm"))
    if model == "rma":
        method = _check_choice("method", method, sorted(_METHODS_ALL))
    predictor = _check_choice("predictor", predictor, _EGGER_PREDICTORS)
    _check_conf_level(conf_level)

    yi = es.yi
    vi = es.vi
    if predictor == "sei":
        x = np.sqrt(vi)
    elif predictor == "vi":
        x = vi
    else:
        n = es.ni if ni is None else np.asarray(ni, dtype=np.float64)
        if n is not None and keep is not None and n.shape == keep.shape:
            n = n[keep]  # an `ni` for every study of `es`, including those omitted
        if n is None:
            raise ValueError(
                f"predictor={predictor!r} needs sample sizes: pass `ni`, or compute `es` with "
                "effect_size()."
            )
        if n.shape != (k,):
            raise ValueError(f"`ni` must have one value per study ({k}); got shape {n.shape}.")
        x = {"ni": n, "ninv": 1.0 / n, "sqrtni": np.sqrt(n), "sqrtninv": 1.0 / np.sqrt(n)}[
            predictor
        ]
    X = np.column_stack([np.ones(k), x])
    if np.linalg.matrix_rank(X) < 2:
        raise ValueError(
            f"The predictor {predictor!r} is constant across studies, so the test is undefined."
        )
    df_resid = k - 2
    alpha = 1.0 - conf_level

    if model == "lm":
        tau2 = 0.0
        beta, cov, resid = _wls_fit(yi, X, 1.0 / vi)
        sigma2 = float(np.sum(resid**2 / vi)) / df_resid
        cov = cov * sigma2
        df: int | None = df_resid
        method_used = "lm"
    else:
        tau2 = 0.0 if method in _METHODS_FE else _tau2_mixed(yi, vi, X, method)
        wi = 1.0 / (vi + tau2)
        beta, cov, resid = _wls_fit(yi, X, wi)
        if hartung_knapp:
            cov = cov * (float(np.sum(wi * resid**2)) / df_resid)
            df = df_resid
        else:
            df = None
        method_used = "FE" if method in _METHODS_FE else method

    se_all = np.sqrt(np.diag(cov))
    bias = float(beta[1])
    se_bias = float(se_all[1])
    stat = bias / se_bias
    if df is None:
        pval = float(2.0 * norm.sf(abs(stat)))
        crit = float(norm.ppf(1.0 - alpha / 2.0))
    else:
        pval = float(2.0 * t_dist.sf(abs(stat), df=df))
        crit = float(t_dist.ppf(1.0 - alpha / 2.0, df=df))

    if predictor in ("ni", "sqrtni"):  # no limit as precision grows
        limit = limit_lo = limit_hi = float("nan")
    else:
        limit = float(beta[0])
        limit_lo = limit - crit * float(se_all[0])
        limit_hi = limit + crit * float(se_all[0])
    result = EggerResult(
        bias=bias,
        se=se_bias,
        stat=stat,
        pval=pval,
        df=df,
        limit_estimate=limit,
        limit_ci_low=limit_lo,
        limit_ci_high=limit_hi,
        model=model,
        method=method_used,
        tau2=tau2,
        conf_level=conf_level,
        k=k,
        predictor=predictor,
    )
    return _with_backend(result, es)


# ── Begg's rank correlation test ─────────────────────────────────────────────


class BeggResult(Result):
    """Result of Begg & Mazumdar's rank correlation test for funnel-plot asymmetry.

    Attributes
    ----------
    tau : float
        Kendall's tau-b between the standardized deviations from the fixed-effects estimate
        and the sampling variances.
    zval : float
        Approximate z-statistic: `tau / sqrt(2*(2k+5) / (9*k*(k-1)))` (metafor reports none).
    pval : float
        Two-sided p-value for H₀: tau = 0 (no asymmetry): exact without ties, as metafor's
        `ranktest()` asks of R's `cor.test()`, and otherwise the normal approximation with the
        variance corrected for ties.
    k : int
        Number of studies.
    """

    def __init__(self, *, tau: float, zval: float, pval: float, k: int) -> None:
        self.tau = tau
        self.zval = zval
        self.pval = pval
        self.k = k

    def _columns(self) -> dict[str, Any]:
        return _row(tau=self.tau, zval=self.zval, pval=self.pval, k=self.k)

    def _summary(self, fmt: _Format, back_transform: bool) -> Summary:
        rows = [
            ("k (studies)", str(self.k)),
            ("Kendall's τ", fmt.num(self.tau)),
            ("z", fmt.num(self.zval)),
            ("p-value", fmt.p(self.pval)),
        ]
        return Summary("Begg's rank correlation test", sections=[("Rank correlation", rows)])

    def __repr__(self) -> str:
        return f"BeggResult(k={self.k}, tau={self.tau:.4f}, z={self.zval:.4f}, p={self.pval:.4f})"


def begg_test(es: EffectSizeResult) -> BeggResult:
    """Begg & Mazumdar's rank correlation test for funnel-plot asymmetry.

    Computes Kendall's tau between the standardized deviations from the fixed-effects estimate,
    `(y_i − μ̂) / sqrt(v_i − Var(μ̂))`, and the sampling variances, as metafor's `ranktest()`
    does. Under publication bias, larger studies tend to appear near the true effect and small
    studies with unfavorable results are missing, producing a non-zero correlation. Requires
    k ≥ 2.

    Parameters
    ----------
    es : EffectSizeResult
        Effect sizes and sampling variances from `effect_size()`.

    Returns
    -------
    BeggResult

    Examples
    --------
    Test for funnel asymmetry in BCG-trial log odds ratios:

    ```{python}
    import pandas as pd
    import glassdelta as gd

    bcg = pd.DataFrame({
        "tpos": [4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27],
        "tneg": [119, 300, 228, 13536, 5036, 1361, 2537, 87886, 7470, 1699, 50448, 2493, 16886],
        "cpos": [11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29],
        "cneg": [128, 274, 209, 12619, 5761, 1079, 619, 87892, 7232, 1600, 27197, 2338, 17825],
    })
    es = gd.effect_size(bcg, measure="OR", ai="tpos", bi="tneg", ci="cpos", di="cneg")
    gd.begg_test(es)
    ```
    """
    es, _ = _omit_missing(es, "begg_test")
    yi = es.yi.copy()
    vi = es.vi.copy()
    k = len(yi)
    if k < 2:
        raise ValueError(f"begg_test requires k ≥ 2 studies; got k={k}.")

    # FE pooled estimate and its variance (Begg & Mazumdar 1994). vi − v_fe > 0 for k ≥ 2.
    wi_fe = 1.0 / vi
    mu_fe = float(np.sum(wi_fe * yi) / wi_fe.sum())
    v_fe = 1.0 / wi_fe.sum()
    z_std = (yi - mu_fe) / np.sqrt(vi - v_fe)

    # As metafor: the exact p-value unless there are ties, where R's cor.test() falls back to
    # the tie-corrected normal approximation.
    ties = len(np.unique(z_std)) < k or len(np.unique(vi)) < k
    tau_val, pval = _kendalltau(z_std, vi, method="asymptotic" if ties else "exact")
    tau_val = float(tau_val)
    pval = min(1.0, float(pval))

    # Approximate z-statistic (Kendall SE formula)
    se_tau = float(np.sqrt(2.0 * (2 * k + 5) / (9.0 * k * (k - 1))))
    z_stat = tau_val / se_tau

    return _with_backend(BeggResult(tau=tau_val, zval=z_stat, pval=pval, k=k), es)


# ── Leave-one-out sensitivity ─────────────────────────────────────────────────


class LooResult(Result):
    """Results of a leave-one-out sensitivity analysis.

    Each row corresponds to one study being excluded and the model re-fitted
    on the remaining k − 1 studies using the same settings as the original.

    Attributes
    ----------
    labels : list of str
        Label of the excluded study for each row.
    estimates : ndarray, shape (k,)
        Pooled estimates with each study excluded.
    ci_lows : ndarray, shape (k,)
        Lower confidence-interval bounds.
    ci_highs : ndarray, shape (k,)
        Upper confidence-interval bounds.
    ses : ndarray, shape (k,)
        Standard errors of the leave-one-out pooled estimates.
    pvals : ndarray, shape (k,)
        Two-sided p-values of the test of μ = 0 with each study excluded.
    tau2s : ndarray, shape (k,)
        τ² estimates with each study excluded (0 for fixed effects).
    i2s : ndarray, shape (k,)
        I² values with each study excluded.
    h2s : ndarray, shape (k,)
        H² values with each study excluded.
    qs : ndarray, shape (k,)
        Cochran's Q of the remaining studies.
    original : MetaResult
        The pooled result for the full dataset (all k studies).
    k : int
        Number of studies (and rows in the result).
    method : str
        Pooling method used.
    conf_level : float
        Confidence level.
    hartung_knapp : bool
        Whether the Hartung-Knapp adjustment was applied.
    measure : str
        Effect-size measure.
    """

    def __init__(
        self,
        *,
        labels: list[str],
        estimates: NDArray[_F64],
        ci_lows: NDArray[_F64],
        ci_highs: NDArray[_F64],
        ses: NDArray[_F64],
        pvals: NDArray[_F64],
        tau2s: NDArray[_F64],
        i2s: NDArray[_F64],
        h2s: NDArray[_F64],
        qs: NDArray[_F64],
        original: MetaResult,
        k: int,
        method: str,
        conf_level: float,
        hartung_knapp: bool,
        measure: str,
    ) -> None:
        self.labels = labels
        self.estimates = estimates
        self.ci_lows = ci_lows
        self.ci_highs = ci_highs
        self.ses = ses
        self.pvals = pvals
        self.tau2s = tau2s
        self.i2s = i2s
        self.h2s = h2s
        self.qs = qs
        self.original = original
        self.k = k
        self.method = method
        self.conf_level = conf_level
        self.hartung_knapp = hartung_knapp
        self.measure = measure

    def plot(
        self,
        *,
        x_label: str | None = None,
        back_transform: bool | None = None,
        width: int = 600,
    ) -> Any:
        """Render a leave-one-out sensitivity plot. See `loo_plot()`.

        The compact summary chart: one row per omitted study, with the leave-one-out estimate and
        CI. For the forest-plot layout with a header row and a Δ column, use `forest()`.

        Parameters
        ----------
        x_label : str, optional
            X-axis label. Inferred from the measure when omitted.
        back_transform : bool, optional
            Exponentiate the x-axis for log-scale measures (`OR`, `RR`, `PLO`, `IRR`).
            Defaults to `True` for those measures, `False` otherwise.
        width : int
            Chart width in pixels. Default 600.

        Returns
        -------
        altair.Chart
        """
        from glassdelta._render_gt import loo_plot

        return loo_plot(
            self,
            x_label=x_label,
            back_transform=back_transform,
            width=width,
        )

    def forest(
        self,
        *,
        x_label: str | None = None,
        back_transform: bool | None = None,
        width: int = 700,
    ) -> Any:
        """Render a leave-one-out sensitivity analysis as a forest plot. See `loo_forest_plot()`.

        The forest-plot layout of `plot()`: it adds a header row and a Δ column showing the signed
        change in each LOO estimate relative to the full-data pooled estimate.

        Parameters
        ----------
        x_label : str, optional
            X-axis label. Inferred from the measure when omitted.
        back_transform : bool, optional
            Exponentiate the x-axis for log-scale measures (`OR`, `RR`,
            `PLO`, `IRR`). Defaults to `True` for those measures.
        width : int
            Total chart width in pixels. Default 700.

        Returns
        -------
        altair.Chart
        """
        from glassdelta._render_gt import loo_forest_plot

        return loo_forest_plot(
            self,
            x_label=x_label,
            back_transform=back_transform,
            width=width,
        )

    def _columns(self) -> dict[str, Any]:
        return {
            "label": list(self.labels),
            "estimate": self.estimates,
            "se": self.ses,
            "pval": self.pvals,
            "ci_low": self.ci_lows,
            "ci_high": self.ci_highs,
            "tau2": self.tau2s,
            "i2": self.i2s,
            "h2": self.h2s,
            "q": self.qs,
        }

    def _summary(self, fmt: _Format, back_transform: bool) -> Summary:
        columns: dict[str, list[str]] = {"Omitted": [str(label) for label in self.labels]}
        columns |= _estimate_columns(
            fmt,
            self.measure,
            self.estimates,
            self.ses,
            self.ci_lows,
            self.ci_highs,
            self.conf_level,
            back_transform,
        )
        columns |= {
            "p-value": [fmt.p(p) for p in self.pvals],
            "τ²": [fmt.num(t) for t in self.tau2s],
            "I²": [fmt.pct(i) for i in self.i2s],
            "Q": [fmt.num(q) for q in self.qs],
        }
        method = f"{self.method}, Hartung-Knapp" if self.hartung_knapp else self.method
        return Summary(
            "Leave-one-out analysis",
            subtitle=[f"method = {method}, k = {self.k}"],
            columns=columns,
            notes=[_pooled_note(fmt, self.original, back_transform, "All studies")],
        )

    def __repr__(self) -> str:
        level_pct = int(self.conf_level * 100)
        header = f"LooResult(method={self.method!r}, k={self.k}, {level_pct}% CI)\n"
        rows = []
        for i, lbl in enumerate(self.labels):
            rows.append(
                f"  -{lbl:<30s}  est={self.estimates[i]:.4f} "
                f"[{self.ci_lows[i]:.4f}, {self.ci_highs[i]:.4f}]  "
                f"tau2={self.tau2s[i]:.4f}  I2={self.i2s[i]:.1f}%"
            )
        return header + "\n".join(rows)


def loo(result: MetaResult) -> LooResult:
    """Run leave-one-out sensitivity analysis.

    Re-fits the meta-analytic model k times, excluding one study at a time, using the same
    settings (method, conf_level, hartung_knapp) as `result`, as metafor's `leave1out()` does.
    Requires k ≥ 2. With k = 2 each fit has one study, so τ² is 0 and the z test is used even
    under the Hartung-Knapp adjustment (as `meta()` does for a single study).

    Parameters
    ----------
    result : MetaResult
        Original pooled result from `meta()`. Provides the studies and the method, conf_level,
        hartung_knapp and pi_type settings, and is stored as the reference on `LooResult`.

    Returns
    -------
    LooResult

    Examples
    --------
    Assess sensitivity by dropping each BCG trial in turn:

    ```{python}
    import pandas as pd
    import glassdelta as gd

    bcg = pd.DataFrame({
        "tpos": [4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27],
        "tneg": [119, 300, 228, 13536, 5036, 1361, 2537, 87886, 7470, 1699, 50448, 2493, 16886],
        "cpos": [11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29],
        "cneg": [128, 274, 209, 12619, 5761, 1079, 619, 87892, 7232, 1600, 27197, 2338, 17825],
    })
    es = gd.effect_size(bcg, measure="OR", ai="tpos", bi="tneg", ci="cpos", di="cneg")
    m = gd.meta(es, method="REML")
    loo = gd.loo(m)
    loo
    ```
    """
    es = _check_meta_result(result, "loo").es
    k = es.k
    if k < 2:
        raise ValueError(f"loo requires k ≥ 2 studies; got k={k}.")

    default_labels = [f"Study {i + 1}" for i in range(k)]
    all_labels = es.labels if es.labels is not None else default_labels

    estimates_out: list[float] = []
    ci_lows_out: list[float] = []
    ci_highs_out: list[float] = []
    ses_out: list[float] = []
    pvals_out: list[float] = []
    tau2s_out: list[float] = []
    i2s_out: list[float] = []
    h2s_out: list[float] = []
    qs_out: list[float] = []

    idx = np.arange(k)
    for i in range(k):
        mask = idx != i
        yi_i = es.yi[mask]
        vi_i = es.vi[mask]
        labels_i = [all_labels[j] for j in range(k) if j != i]
        es_i = EffectSizeResult(
            yi=yi_i,
            vi=vi_i,
            measure=es.measure,
            labels=labels_i,
        )
        m_i = meta(
            es_i,
            method=result.method,
            conf_level=result.conf_level,
            hartung_knapp=result.hartung_knapp and k > 2,  # z for one study, as metafor
            pi_type=result.pi_type,
        )
        estimates_out.append(m_i.estimate)
        ci_lows_out.append(m_i.ci_low)
        ci_highs_out.append(m_i.ci_high)
        ses_out.append(m_i.se)
        pvals_out.append(m_i.pval)
        tau2s_out.append(m_i.tau2)
        i2s_out.append(m_i.i2)
        h2s_out.append(m_i.h2)
        qs_out.append(m_i.q)

    return LooResult(
        labels=list(all_labels),
        estimates=np.array(estimates_out),
        ci_lows=np.array(ci_lows_out),
        ci_highs=np.array(ci_highs_out),
        ses=np.array(ses_out),
        pvals=np.array(pvals_out),
        tau2s=np.array(tau2s_out),
        i2s=np.array(i2s_out),
        h2s=np.array(h2s_out),
        qs=np.array(qs_out),
        original=result,
        k=k,
        method=result.method,
        conf_level=result.conf_level,
        hartung_knapp=result.hartung_knapp,
        measure=es.measure,
    )


# ── Subgroup analysis ─────────────────────────────────────────────────────────


class SubgroupResult(Result):
    """Results of a subgroup analysis.

    Each subgroup is pooled independently using the same settings as the original model, with its
    own τ². Subgroup differences are tested with Q_between, a Wald-type test of the subgroup
    estimates.

    Attributes
    ----------
    group_names : list of str
        Unique group labels in order of first appearance.
    results : dict[str, MetaResult]
        Pooled result for each group, keyed by group label.
    q_between : float
        Test of subgroup differences, Σ w_g (μ̂_g − μ̄)², with μ̂_g the subgroup estimates,
        w_g = 1/SE_g² and μ̄ their weighted mean. For fixed effects without the Hartung-Knapp
        adjustment, this is Cochran's Q_total − Σ Q_within. NaN if a subgroup's SE is 0.
    q_between_df : int
        Degrees of freedom for Q_between (number of groups − 1).
    q_between_pval : float
        p-value of Q_between under χ²(q_between_df).
    original : MetaResult
        The pooled result for the full dataset (all k studies).
    groups : list of str
        Group label of each study of `original.es`.
    k : int
        Total number of studies.
    method : str
        Pooling method used within each group.
    conf_level : float
        Confidence level.
    hartung_knapp : bool
        Whether the Hartung-Knapp adjustment was applied.
    measure : str
        Effect-size measure.
    """

    def __init__(
        self,
        *,
        group_names: list[str],
        results: dict[str, MetaResult],
        q_between: float,
        q_between_df: int,
        q_between_pval: float,
        original: MetaResult,
        groups: list[str],
        k: int,
        method: str,
        conf_level: float,
        hartung_knapp: bool,
        measure: str,
    ) -> None:
        self.group_names = group_names
        self.results = results
        self.q_between = q_between
        self.q_between_df = q_between_df
        self.q_between_pval = q_between_pval
        self.original = original
        self.groups = groups
        self.k = k
        self.method = method
        self.conf_level = conf_level
        self.hartung_knapp = hartung_knapp
        self.measure = measure

    def forest(
        self,
        *,
        x_label: str | None = None,
        back_transform: bool | None = None,
        add_overall: bool = True,
        width: int = 700,
    ) -> Any:
        """Render a grouped forest plot, one block per subgroup. See `grouped_forest_plot()`.

        The forest-plot layout: every study, in its subgroup block with a subtotal diamond. For the
        group diamonds alone, use `plot()`.

        Parameters
        ----------
        x_label : str, optional
            X-axis label. Inferred from the measure when omitted.
        back_transform : bool, optional
            Exponentiate x-axis for log-scale measures. Defaults to `True` for
            `OR`, `RR`, `PLO`, `IRR`.
        add_overall : bool
            Append an overall pooled summary row. Default `True`.
        width : int
            Total chart width in pixels. Default 700.

        Returns
        -------
        altair.Chart
        """
        from glassdelta._render_gt import grouped_forest_plot

        return grouped_forest_plot(
            self,
            x_label=x_label,
            back_transform=back_transform,
            add_overall=add_overall,
            width=width,
        )

    def plot(
        self,
        *,
        x_label: str | None = None,
        back_transform: bool | None = None,
        width: int = 600,
    ) -> Any:
        """Render a subgroup comparison plot. See `subgroup_plot()`.

        The compact summary chart: one diamond per subgroup. For every study in its subgroup block,
        use `forest()`.

        Parameters
        ----------
        x_label : str, optional
            X-axis label. Inferred from the measure when omitted.
        back_transform : bool, optional
            Exponentiate the x-axis for log-scale measures (`OR`, `RR`, `PLO`, `IRR`). Defaults to
            `True` for those measures, `False` otherwise.
        width : int
            Chart width in pixels. Default 600.

        Returns
        -------
        altair.Chart
        """
        from glassdelta._render_gt import subgroup_plot

        return subgroup_plot(
            self,
            x_label=x_label,
            back_transform=back_transform,
            width=width,
        )

    def _columns(self) -> dict[str, Any]:
        results = [self.results[g] for g in self.group_names]
        return {
            "group": [str(g) for g in self.group_names],
            "k": [r.k for r in results],
            "estimate": [r.estimate for r in results],
            "se": [r.se for r in results],
            "zval": [r.zval for r in results],
            "pval": [r.pval for r in results],
            "ci_low": [r.ci_low for r in results],
            "ci_high": [r.ci_high for r in results],
            "tau2": [r.tau2 for r in results],
            "i2": [r.i2 for r in results],
            "q": [r.q for r in results],
        }

    def _summary(self, fmt: _Format, back_transform: bool) -> Summary:
        results = [self.results[g] for g in self.group_names] + [self.original]
        columns: dict[str, list[str]] = {
            "Subgroup": [str(g) for g in self.group_names] + ["Overall"],
            "k": [str(r.k) for r in results],
        }
        columns |= _estimate_columns(
            fmt,
            self.measure,
            [r.estimate for r in results],
            [r.se for r in results],
            [r.ci_low for r in results],
            [r.ci_high for r in results],
            self.conf_level,
            back_transform,
        )
        columns |= {
            "p-value": [fmt.p(r.pval) for r in results],
            "τ²": [fmt.num(r.tau2) for r in results],
            "I²": [fmt.pct(r.i2) for r in results],
        }
        method = f"{self.method}, Hartung-Knapp" if self.hartung_knapp else self.method
        note = (
            f"Test for subgroup differences: Q_between({self.q_between_df}) = "
            f"{fmt.num(self.q_between)}, {fmt.p_eq(self.q_between_pval)}."
        )
        return Summary(
            "Subgroup analysis",
            subtitle=[f"method = {method}, k = {self.k}"],
            columns=columns,
            notes=[note],
        )

    def __repr__(self) -> str:
        level_pct = int(self.conf_level * 100)
        lines = [
            f"SubgroupResult(method={self.method!r}, k={self.k}, "
            f"{level_pct}% CI, G={len(self.group_names)})",
        ]
        for g in self.group_names:
            r = self.results[g]
            lines.append(
                f"  {g:<28s}  k={r.k}  est={r.estimate:.4f} "
                f"[{r.ci_low:.4f}, {r.ci_high:.4f}]  "
                f"tau2={r.tau2:.4f}  I2={r.i2:.1f}%"
            )
        lines.append(
            f"  Q_between({self.q_between_df}) = {self.q_between:.4f}, "
            f"p = {self.q_between_pval:.4f}"
        )
        return "\n".join(lines)


def subgroup(
    result: MetaResult,
    groups: Any,
) -> SubgroupResult:
    """Run a subgroup analysis.

    Pools effect sizes independently within each group using the same method, conf_level,
    hartung_knapp and pi_type settings as `result`, so each subgroup has its own τ². Subgroup
    differences are tested with Q_between = Σ w_g (μ̂_g − μ̄)², with w_g = 1/SE_g² from the subgroup
    fits, which follows χ²(G − 1) when the subgroups share one true effect. This is the default
    test of R's meta package (`tau.common = FALSE`), and metafor's for subgroups with separate τ²:
    a fixed-effects meta-regression of the subgroup estimates on the subgroup. With fixed effects,
    it is Cochran's Q_total − Σ Q_within. Requires at least 2 groups and at least 2 studies per
    group.

    Parameters
    ----------
    result : MetaResult
        Original pooled result from `meta()`. Provides the studies and the method, conf_level,
        hartung_knapp and pi_type settings.
    groups : sequence of str, length k
        Group label for each study. Studies sharing a label are pooled together. It may also
        have an entry for every study given to `meta()`, including any it omitted.

    Returns
    -------
    SubgroupResult

    Examples
    --------
    Compare BCG vaccine trials by latitude band:

    ```{python}
    import pandas as pd
    import glassdelta as gd

    bcg = pd.DataFrame({
        "tpos": [4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27],
        "tneg": [119, 300, 228, 13536, 5036, 1361, 2537, 87886, 7470, 1699, 50448, 2493, 16886],
        "cpos": [11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29],
        "cneg": [128, 274, 209, 12619, 5761, 1079, 619, 87892, 7232, 1600, 27197, 2338, 17825],
        "latitude": ["High", "High", "High", "High", "Low", "Low",
                     "Low", "Low", "Low", "High", "Low", "High", "Low"],
    })
    es = gd.effect_size(bcg, measure="OR", ai="tpos", bi="tneg", ci="cpos", di="cneg")
    m = gd.meta(es, method="REML")
    gd.subgroup(m, bcg["latitude"])
    ```
    """
    es = _check_meta_result(result, "subgroup").es
    groups = _keep_rows(groups, result._keep)
    yi = es.yi
    vi = es.vi
    k = es.k

    # Normalise groups to a list of strings
    group_list: list[str] = [str(g) for g in groups]
    if len(group_list) != k:
        raise ValueError(f"Length of `groups` ({len(group_list)}) must equal k ({k}).")

    # Unique group names preserving first-appearance order
    seen: dict[str, None] = {}
    for g in group_list:
        seen[g] = None
    group_names = list(seen.keys())
    n_groups = len(group_names)

    if n_groups < 2:
        raise ValueError(f"subgroup requires at least 2 distinct groups; got {n_groups}.")

    default_labels = [f"Study {i + 1}" for i in range(k)]
    all_labels = es.labels if es.labels is not None else default_labels

    results: dict[str, MetaResult] = {}
    for g in group_names:
        mask = np.array([gl == g for gl in group_list])
        if int(mask.sum()) < 2:
            raise ValueError(
                f"Group {g!r} has fewer than 2 studies. Each group must have at least 2 studies."
            )
        yi_g = yi[mask]
        vi_g = vi[mask]
        labels_g = [all_labels[i] for i in range(k) if group_list[i] == g]
        es_g = EffectSizeResult(yi=yi_g, vi=vi_g, measure=es.measure, labels=labels_g)
        results[g] = meta(
            es_g,
            method=result.method,
            conf_level=result.conf_level,
            hartung_knapp=result.hartung_knapp,
            pi_type=result.pi_type,
        )

    # Wald-type test of the subgroup estimates, weighted by 1 / SE². With fixed effects, this is
    # Q_total − Σ Q_within. A Hartung-Knapp SE of 0 (a group with no residual variation) leaves
    # it undefined.
    est_g = np.array([results[g].estimate for g in group_names])
    se_g = np.array([results[g].se for g in group_names])
    q_between_df = n_groups - 1
    if np.all(se_g > 0.0):
        _, _, q_between = _pool(est_g, 1.0 / se_g**2)
        q_between = float(q_between)
        q_between_pval = float(chi2.sf(q_between, df=q_between_df))
    else:
        q_between = q_between_pval = float("nan")

    return SubgroupResult(
        group_names=group_names,
        results=results,
        q_between=q_between,
        q_between_df=q_between_df,
        q_between_pval=q_between_pval,
        original=result,
        groups=group_list,
        k=k,
        method=result.method,
        conf_level=result.conf_level,
        hartung_knapp=result.hartung_knapp,
        measure=es.measure,
    )


# ── Meta-regression ───────────────────────────────────────────────────────────


def _build_design_matrix(
    moderators: Any, k: int, keep: NDArray[np.bool_] | None = None
) -> tuple[NDArray[_F64], list[str]]:
    """Parse moderators into a design matrix X (intercept included) and names.

    `keep` drops the moderator values of the studies that `_omit_missing()` dropped, before the
    string moderators are dummy-coded.
    """
    cols: list[NDArray[_F64]] = [np.ones(k, dtype=float)]
    names: list[str] = ["intercept"]

    for name, values in _moderator_columns(moderators).items():
        arr, levels = _moderator_values(values, keep)
        if arr.shape[0] != k:
            raise ValueError(f"Moderator {name!r} has length {arr.shape[0]}, expected {k}.")
        if levels is None:
            cols.append(arr.astype(float))
            names.append(name)
            continue
        for level in levels[1:]:  # the first level is the reference
            cols.append((arr == level).astype(float))
            names.append(f"{name}[{level}]")

    return np.column_stack(cols), names


def _moderator_columns(moderators: Any) -> dict[str, Any]:
    """The moderators by name, from a dict, a data frame (eager or lazy) or a single array."""
    if isinstance(moderators, dict):
        return moderators
    frame = nw.from_native(moderators, allow_series=True, pass_through=True)
    if isinstance(frame, nw.LazyFrame):
        frame = frame.collect()
    if isinstance(frame, nw.DataFrame):
        return {name: frame[name] for name in frame.columns}
    if isinstance(frame, nw.Series) or np.ndim(moderators) == 1:
        return {"x": moderators}
    raise ValueError("Pass a dict[str, array] or DataFrame for multiple moderators.")


def _moderator_values(
    values: Any, keep: NDArray[np.bool_] | None
) -> tuple[NDArray[Any], list[str] | None]:
    """The values of one moderator, as strings with their levels if it is categorical.

    A string or categorical moderator has the levels that its kept studies take, in the declared
    order of a pandas `Categorical` or a polars `Enum` and otherwise sorted, as R's `factor()`
    orders them (values outside the declared levels, such as a missing value, come last). The
    levels are `None` for a numeric moderator.
    """
    series = nw.from_native(values, series_only=True, pass_through=True)
    declared: list[str] | None = None
    if isinstance(series, nw.Series):
        dtype = series.dtype
        if isinstance(dtype, nw.Enum):
            declared = [str(level) for level in dtype.categories]
        elif isinstance(dtype, nw.Categorical) and series.implementation.is_pandas_like():
            declared = [str(level) for level in series.cat.get_categories()]
        arr = series.to_numpy()
    elif hasattr(values, "categories") and hasattr(values, "codes"):  # a pandas Categorical
        declared = [str(level) for level in values.categories]
        arr = np.asarray(values)
    else:
        arr = np.asarray(values)
    arr = _keep_rows(arr, keep)
    if declared is None and arr.dtype.kind not in ("U", "S", "O"):
        return arr, None
    arr = arr.astype(str)
    present = set(arr.tolist())
    if declared is None:
        return arr, sorted(present)
    return arr, [v for v in declared if v in present] + sorted(present.difference(declared))


class MetaRegResult(Result):
    """Results of a meta-regression.

    Attributes
    ----------
    coef : dict[str, float]
        Regression coefficients, keyed by predictor name (including `"intercept"`).
    se : dict[str, float]
        Standard errors of the coefficients (Hartung-Knapp adjusted, if the result is).
    stat : dict[str, float]
        Test statistics, coefficient / SE: z-values, or t-values under the Hartung-Knapp
        adjustment.
    pval : dict[str, float]
        Two-sided p-values, from the standard normal or, under the Hartung-Knapp adjustment,
        t(k − p).
    ci_low : dict[str, float]
        Lower confidence-interval bounds for each coefficient.
    ci_high : dict[str, float]
        Upper confidence-interval bounds for each coefficient.
    df : int or None
        Degrees of freedom of the t reference distribution, k − p, under the Hartung-Knapp
        adjustment. `None` for the standard normal.
    tau2 : float
        Residual between-study variance (0 for fixed effects).
    i2 : float
        Residual I² (%): the share of the residual variability due to τ², 100·τ²/(τ² + ṽ), with
        ṽ = (k − p)/tr(P) the typical within-study variance. Q_E-based for fixed effects.
    h2 : float
        Residual H², τ²/ṽ + 1, or Q_E/(k − p) for fixed effects.
    r2 : float
        Pseudo-R², the proportion of τ² explained by the moderators: max(0, (τ²₀ − τ²)/τ²₀), with
        τ²₀ the τ² of the intercept-only model (0 when τ²₀ = 0). For fixed effects, the adjusted R²
        of the weighted least-squares fit, floored at 0. A proportion, not a percentage. `nan`
        for a model without moderators.
    q_model : float
        Omnibus Wald test of all non-intercept coefficients: χ²(q_model_df), or under the
        Hartung-Knapp adjustment the F statistic, Q_M / q_model_df, on (q_model_df, df) degrees of
        freedom. For a model without moderators, the test of the intercept, as in metafor.
    q_model_df : int
        Number of moderator coefficients (p − 1), or 1 for a model without moderators.
    q_model_pval : float
        p-value of the omnibus test.
    q_residual : float
        Residual heterogeneity statistic Q_E, with fixed-effects weights.
    q_residual_df : int
        k − p.
    q_residual_pval : float
        p-value of Q_E under χ²(k − p).
    k : int
        Number of studies.
    p : int
        Number of parameters (including intercept).
    method : str
        Pooling method used for τ² estimation.
    conf_level : float
        Confidence level.
    hartung_knapp : bool
        Whether the Knapp-Hartung adjustment was applied.
    predictor_names : list[str]
        All predictor names, including `"intercept"`.
    original : MetaResult
        The pooled result the regression was fitted from; `original.es` holds the studies.
    """

    def __init__(
        self,
        *,
        coef: dict[str, float],
        se: dict[str, float],
        stat: dict[str, float],
        pval: dict[str, float],
        ci_low: dict[str, float],
        ci_high: dict[str, float],
        df: int | None,
        tau2: float,
        i2: float,
        h2: float,
        r2: float,
        q_model: float,
        q_model_df: int,
        q_model_pval: float,
        q_residual: float,
        q_residual_df: int,
        q_residual_pval: float,
        k: int,
        p: int,
        method: str,
        conf_level: float,
        hartung_knapp: bool,
        predictor_names: list[str],
        original: MetaResult,
        _X: NDArray[_F64] | None = None,
        _beta: NDArray[_F64] | None = None,
    ) -> None:
        self.coef = coef
        self.se = se
        self.stat = stat
        self.pval = pval
        self.ci_low = ci_low
        self.ci_high = ci_high
        self.df = df
        self.tau2 = tau2
        self.i2 = i2
        self.h2 = h2
        self.r2 = r2
        self.q_model = q_model
        self.q_model_df = q_model_df
        self.q_model_pval = q_model_pval
        self.q_residual = q_residual
        self.q_residual_df = q_residual_df
        self.q_residual_pval = q_residual_pval
        self.k = k
        self.p = p
        self.method = method
        self.conf_level = conf_level
        self.hartung_knapp = hartung_knapp
        self.predictor_names = predictor_names
        self.original = original
        self._X = _X
        self._beta = _beta

    def _q_model_label(self) -> str:
        """The omnibus test as `Q_model(m)`, or as `F(m, k − p)` under Hartung-Knapp."""
        if self.df is None:
            return f"Q_model({self.q_model_df})"
        return f"F({self.q_model_df}, {self.df})"

    def plot(
        self,
        *,
        exclude_intercept: bool = True,
        width: int = 550,
    ) -> Any:
        """Render a coefficient plot.

        Parameters
        ----------
        exclude_intercept : bool
            Omit the intercept row. Default `True`.
        width : int
            Chart width in pixels. Default 550.

        Returns
        -------
        altair.Chart
        """
        from glassdelta._render_gt import metareg_plot

        return metareg_plot(self, exclude_intercept=exclude_intercept, width=width)

    def bubble(
        self,
        *,
        moderator: str | int | None = None,
        x_label: str | None = None,
        y_label: str | None = None,
        back_transform: bool | None = None,
        width: int = 500,
        height: int = 400,
    ) -> Any:
        """Render a bubble plot for this meta-regression.

        Parameters
        ----------
        moderator : str or int, optional
            Which moderator column to use for the x-axis. Defaults to the
            first non-intercept column. Pass a string to match by name or
            an int to select by index into the non-intercept columns.
        x_label : str, optional
            X-axis label. Defaults to the moderator name.
        y_label : str, optional
            Y-axis label. Inferred from the measure when omitted.
        back_transform : bool, optional
            Exponentiate y for log-scale measures. Defaults to `True` for
            OR, RR, PLO, IRR, IR.
        width : int
            Chart width in pixels. Default 500.
        height : int
            Chart height in pixels. Default 400.

        Returns
        -------
        altair.Chart
        """
        from glassdelta._render_gt import bubble_plot

        return bubble_plot(
            self,
            moderator=moderator,
            x_label=x_label,
            y_label=y_label,
            back_transform=back_transform,
            width=width,
            height=height,
        )

    def residual_plot(
        self,
        *,
        width: int = 450,
        height: int = 350,
    ) -> Any:
        """Residual plot for this meta-regression fit.

        Parameters
        ----------
        width : int
            Chart width. Default 450.
        height : int
            Chart height. Default 350.

        Returns
        -------
        altair.Chart
        """
        from glassdelta._render_gt import residual_plot

        return residual_plot(self, width=width, height=height)

    def qq_plot(
        self,
        *,
        width: int = 400,
        height: int = 400,
    ) -> Any:
        """Normal Q-Q plot of standardized residuals for this regression fit.

        Parameters
        ----------
        width : int
            Chart width. Default 400.
        height : int
            Chart height. Default 400.

        Returns
        -------
        altair.Chart
        """
        from glassdelta._render_gt import qq_plot

        return qq_plot(self, width=width, height=height)

    def _columns(self) -> dict[str, Any]:
        names = self.predictor_names
        return {
            "term": list(names),
            "coef": [self.coef[n] for n in names],
            "se": [self.se[n] for n in names],
            "stat": [self.stat[n] for n in names],
            "pval": [self.pval[n] for n in names],
            "ci_low": [self.ci_low[n] for n in names],
            "ci_high": [self.ci_high[n] for n in names],
        }

    def _summary(self, fmt: _Format, back_transform: bool) -> Summary:
        names = self.predictor_names
        level = fmt.level(self.conf_level)
        stat = "z" if self.df is None else f"t({self.df})"
        columns = {
            "Term": list(names),
            "Estimate": [fmt.num(self.coef[n]) for n in names],
            "SE": [fmt.num(self.se[n]) for n in names],
            stat: [fmt.num(self.stat[n]) for n in names],
            "p-value": [fmt.p(self.pval[n]) for n in names],
            f"{level} CI": [fmt.ci(self.ci_low[n], self.ci_high[n]) for n in names],
        }
        method = f"{self.method}, Hartung-Knapp" if self.hartung_knapp else self.method
        fit = f"τ² = {fmt.num(self.tau2)}, I² = {fmt.pct(self.i2)}"
        if not np.isnan(self.r2):
            fit += f", R² = {fmt.pct(100 * self.r2)}"
        notes = [
            f"Test of moderators: {self._q_model_label()} = {fmt.num(self.q_model)}, "
            f"{fmt.p_eq(self.q_model_pval)}.",
            f"Residual heterogeneity: Q_E({self.q_residual_df}) = {fmt.num(self.q_residual)}, "
            f"{fmt.p_eq(self.q_residual_pval)}.",
        ]
        return Summary(
            "Meta-regression",
            subtitle=[f"method = {method}, k = {self.k}", fit],
            columns=columns,
            notes=notes,
        )

    def __repr__(self) -> str:
        level_pct = int(self.conf_level * 100)
        lines = [
            f"MetaRegResult(method={self.method!r}, k={self.k}, p={self.p}, "
            f"{level_pct}% CI,  τ²={self.tau2:.4f},  I²={self.i2:.1f}%"
            + ("" if np.isnan(self.r2) else f",  R²={self.r2:.1%}")
            + ")",
        ]
        stat_name = "z" if self.df is None else "t"
        for name in self.predictor_names:
            lines.append(
                f"  {name:<28s}  coef={self.coef[name]:+.4f}  "
                f"SE={self.se[name]:.4f}  "
                f"{stat_name}={self.stat[name]:+.3f}  p={self.pval[name]:.4f}"
            )
        lines.append(
            f"  {self._q_model_label()} = {self.q_model:.3f}, "
            f"p = {self.q_model_pval:.4f};  "
            f"Q_res({self.q_residual_df}) = {self.q_residual:.3f}, "
            f"p = {self.q_residual_pval:.4f}"
        )
        return "\n".join(lines)


def metareg(
    result: MetaResult,
    moderators: Any,
) -> MetaRegResult:
    """Fit a mixed-effects meta-regression.

    Regresses the effect sizes on one or more moderators by weighted least squares, as metafor's
    `rma(mods = )` does. The residual τ² is estimated with the same method as `result` (and is 0
    for fixed effects). The coefficients get z-tests and the moderators a χ² omnibus test, unless
    `result` uses the Hartung-Knapp adjustment: then the covariance matrix is scaled by the
    weighted residual sum of squares over k − p (Knapp & Hartung, 2003), the coefficients get
    t(k − p) tests and the omnibus test is an F-test. Requires k > p (more studies than
    parameters).

    Parameters
    ----------
    result : MetaResult
        Original pooled result from `meta()`. Provides the studies, the method, conf_level and
        hartung_knapp settings, and the τ² of the intercept-only model for R².
    moderators : dict[str, array-like] or DataFrame
        Moderator variables: a dict of arrays or series, a data frame (pandas, polars, pyarrow or
        any Narwhals-compatible frame, lazy frames included), or a single array named `x`. Dict
        keys or column names become predictor names. Numeric moderators are used as-is; string
        and categorical moderators are dummy-coded, as R's `factor()` does: the levels are those
        of a pandas `Categorical` or polars `Enum` in their declared order, and otherwise the
        sorted values, and the first level is the reference. An empty dict gives the model
        without moderators (metafor's `mods = ~ 1`). Each moderator has a value per study, or one
        for every study given to `meta()`, including any it omitted.

    Returns
    -------
    MetaRegResult

    Examples
    --------
    Regress BCG log odds ratios on the absolute latitude of the trial site:

    ```{python}
    import pandas as pd
    import glassdelta as gd

    bcg = pd.DataFrame({
        "tpos": [4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27],
        "tneg": [119, 300, 228, 13536, 5036, 1361, 2537, 87886, 7470, 1699, 50448, 2493, 16886],
        "cpos": [11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29],
        "cneg": [128, 274, 209, 12619, 5761, 1079, 619, 87892, 7232, 1600, 27197, 2338, 17825],
        "ablat": [44, 55, 42, 52, 13, 44, 19, 13, 27, 42, 18, 33, 33],
    })
    es = gd.effect_size(bcg, measure="OR", ai="tpos", bi="tneg", ci="cpos", di="cneg")
    m = gd.meta(es, method="REML")
    gd.metareg(m, {"ablat": bcg["ablat"]})
    ```
    """
    es = _check_meta_result(result, "metareg").es
    yi = es.yi
    vi = es.vi
    k = es.k

    X, names = _build_design_matrix(moderators, k, result._keep)
    p = X.shape[1]

    if k <= p:
        raise ValueError(f"metareg requires k > p (k={k} studies, p={p} parameters).")
    df_res = k - p

    # Residual heterogeneity: Q_E with the fixed-effects weights, and the typical within-study
    # variance (k − p) / tr(P) for I² and H², as in metafor.
    wi_fe = 1.0 / vi
    _, cov_fe, resid_fe = _wls_fit(yi, X, wi_fe)
    q_residual = float(np.sum(wi_fe * resid_fe**2))
    q_residual_pval = float(chi2.sf(q_residual, df=df_res))
    tr_p = float(wi_fe.sum() - np.trace(cov_fe @ ((X.T * wi_fe**2) @ X)))
    vt = df_res / tr_p

    fe = result.method in _METHODS_FE
    tau2 = 0.0 if fe else _tau2_mixed(yi, vi, X, result.method)
    wi = 1.0 / (vi + tau2)
    beta, cov_beta, resid = _wls_fit(yi, X, wi)

    hk = result.hartung_knapp
    if hk:
        # Knapp & Hartung (2003): scale by the weighted residual sum of squares over k − p, which
        # metafor sets to 0 when it is ≤ machine epsilon.
        rss = float(np.sum(wi * resid**2))
        cov_beta = cov_beta * (rss / df_res if rss > np.finfo(float).eps else 0.0)
        df: int | None = df_res
    else:
        df = None

    alpha = 1.0 - result.conf_level
    if df is None:
        crit = float(norm.ppf(1.0 - alpha / 2.0))
    else:
        crit = float(t_dist.ppf(1.0 - alpha / 2.0, df=df))

    se_arr = np.sqrt(np.diag(cov_beta))
    with np.errstate(divide="ignore", invalid="ignore"):
        stat_arr = beta / se_arr
    if df is None:
        pval_arr = 2.0 * norm.sf(np.abs(stat_arr))
    else:
        pval_arr = 2.0 * t_dist.sf(np.abs(stat_arr), df=df)

    coef = {n: float(beta[j]) for j, n in enumerate(names)}
    se = {n: float(se_arr[j]) for j, n in enumerate(names)}
    stat = {n: float(stat_arr[j]) for j, n in enumerate(names)}
    pval = {n: float(pval_arr[j]) for j, n in enumerate(names)}
    ci_low_d = {n: float(beta[j] - crit * se_arr[j]) for j, n in enumerate(names)}
    ci_high_d = {n: float(beta[j] + crit * se_arr[j]) for j, n in enumerate(names)}

    # Omnibus Wald test of the moderators: χ²(m), or F(m, k − p) = Q_M / m under Hartung-Knapp.
    # Without moderators it tests the intercept, as metafor's default `btt` does.
    btt = slice(1, p) if p > 1 else slice(0, 1)
    q_model_df = max(p - 1, 1)
    if hk and not np.all(se_arr[btt] > 0.0):
        q_model, q_model_pval = float("nan"), float("nan")
    else:
        beta_mods = beta[btt]
        q_model = float(beta_mods @ np.linalg.solve(cov_beta[btt, btt], beta_mods))
        if df is None:
            q_model_pval = float(chi2.sf(q_model, df=q_model_df))
        else:
            q_model /= q_model_df
            q_model_pval = float(f_dist.sf(q_model, q_model_df, df))

    # I², H² and R², as in metafor. R² is the proportional reduction in τ² from the
    # intercept-only model with the same estimator (`result.tau2`); for fixed effects, it is the
    # adjusted R² of the weighted least-squares fit, 1 − (Q_E / (k − p)) / (Q / (k − 1)). Without
    # moderators there is nothing to explain, and R² is undefined (metafor: NULL).
    if fe:
        i2 = max(0.0, 100.0 * (q_residual - df_res) / q_residual) if q_residual > 0.0 else 0.0
        h2 = q_residual / df_res
        r2 = max(0.0, 1.0 - (q_residual / df_res) / (result.q / (k - 1))) if result.q > 0 else 0.0
    else:
        i2 = 100.0 * tau2 / (vt + tau2)
        h2 = tau2 / vt + 1.0
        r2 = max(0.0, (result.tau2 - tau2) / result.tau2) if result.tau2 > 0.0 else 0.0
    if p == 1:
        r2 = float("nan")

    return MetaRegResult(
        coef=coef,
        se=se,
        stat=stat,
        pval=pval,
        ci_low=ci_low_d,
        ci_high=ci_high_d,
        df=df,
        tau2=tau2,
        i2=i2,
        h2=h2,
        r2=r2,
        q_model=q_model,
        q_model_df=q_model_df,
        q_model_pval=q_model_pval,
        q_residual=q_residual,
        q_residual_df=df_res,
        q_residual_pval=q_residual_pval,
        k=k,
        p=p,
        method=result.method,
        conf_level=result.conf_level,
        hartung_knapp=hk,
        predictor_names=names,
        original=result,
        _X=X,
        _beta=beta,
    )


# ── Cumulative meta-analysis ──────────────────────────────────────────────────


class CumulativeResult(Result):
    """Results of a cumulative meta-analysis.

    Each step adds one study in the specified accumulation order and re-fits the model on the
    growing evidence base. The first step is the first study alone (τ² = 0, z test).

    Attributes
    ----------
    labels : list[str]
        Label of the study added at each step. Length k.
    estimates : ndarray, shape (k,)
        Pooled estimates after adding each study.
    ci_lows : ndarray, shape (k,)
        Lower CI bounds.
    ci_highs : ndarray, shape (k,)
        Upper CI bounds.
    ses : ndarray, shape (k,)
        Standard errors.
    pvals : ndarray, shape (k,)
        Two-sided p-values of the test of μ = 0 at each step.
    tau2s : ndarray, shape (k,)
        τ² estimates at each step.
    i2s : ndarray, shape (k,)
        I² values at each step.
    h2s : ndarray, shape (k,)
        H² values at each step.
    qs : ndarray, shape (k,)
        Cochran's Q at each step.
    order : list[int]
        Study indices in accumulation order.
    original : MetaResult
        Full-data pooled result.
    k : int
        Total number of studies.
    method : str
        Pooling method.
    conf_level : float
        Confidence level.
    hartung_knapp : bool
        Whether the Hartung-Knapp adjustment was applied.
    measure : str
        Effect-size measure.
    """

    def __init__(
        self,
        *,
        labels: list[str],
        estimates: NDArray[_F64],
        ci_lows: NDArray[_F64],
        ci_highs: NDArray[_F64],
        ses: NDArray[_F64],
        pvals: NDArray[_F64],
        tau2s: NDArray[_F64],
        i2s: NDArray[_F64],
        h2s: NDArray[_F64],
        qs: NDArray[_F64],
        order: list[int],
        original: MetaResult,
        k: int,
        method: str,
        conf_level: float,
        hartung_knapp: bool,
        measure: str,
    ) -> None:
        self.labels = labels
        self.estimates = estimates
        self.ci_lows = ci_lows
        self.ci_highs = ci_highs
        self.ses = ses
        self.pvals = pvals
        self.tau2s = tau2s
        self.i2s = i2s
        self.h2s = h2s
        self.qs = qs
        self.order = order
        self.original = original
        self.k = k
        self.method = method
        self.conf_level = conf_level
        self.hartung_knapp = hartung_knapp
        self.measure = measure

    def plot(
        self,
        *,
        x_label: str | None = None,
        back_transform: bool | None = None,
        width: int = 650,
    ) -> Any:
        """Render a cumulative meta-analysis plot. See `cumulative_plot()`.

        The compact summary chart: its 3 panels show the pooled estimate trend, τ², and I² as
        studies are added. For the forest-plot layout with per-step CI bars, use `forest()`.

        Parameters
        ----------
        x_label : str, optional
            X-axis label. Inferred from the measure when omitted.
        back_transform : bool, optional
            Exponentiate the x-axis for log-scale measures. Defaults to `True` for those measures.
        width : int
            Chart width in pixels. Default 650.

        Returns
        -------
        altair.Chart
        """
        from glassdelta._render_gt import cumulative_plot

        return cumulative_plot(
            self,
            x_label=x_label,
            back_transform=back_transform,
            width=width,
        )

    def forest(
        self,
        *,
        x_label: str | None = None,
        back_transform: bool | None = None,
        width: int = 700,
    ) -> Any:
        """Render a forest-style cumulative meta-analysis plot. See `cumulative_forest_plot()`.

        Each row shows the pooled estimate after adding the study named in that
        row, with CI bars and diamonds in a 4-panel layout (label | forest |
        statistics | k). For the 3-panel trend view (CI trend + τ² + I²), use
        `plot()` instead.

        Parameters
        ----------
        x_label : str, optional
            X-axis label. Inferred from the measure when omitted.
        back_transform : bool, optional
            Exponentiate the axis for log-scale measures (`OR`, `RR`, `PLO`, `IRR`).
            Defaults to `True` for those measures, `False` otherwise.
        width : int
            Total chart width in pixels. Default 700.

        Returns
        -------
        altair.HConcatChart
        """
        from glassdelta._render_gt import cumulative_forest_plot

        return cumulative_forest_plot(
            self,
            x_label=x_label,
            back_transform=back_transform,
            width=width,
        )

    def _columns(self) -> dict[str, Any]:
        return {
            "label": list(self.labels),
            "k": list(range(1, len(self.labels) + 1)),
            "estimate": self.estimates,
            "se": self.ses,
            "pval": self.pvals,
            "ci_low": self.ci_lows,
            "ci_high": self.ci_highs,
            "tau2": self.tau2s,
            "i2": self.i2s,
            "h2": self.h2s,
            "q": self.qs,
        }

    def _summary(self, fmt: _Format, back_transform: bool) -> Summary:
        columns: dict[str, list[str]] = {"Added": [str(label) for label in self.labels]}
        columns["k"] = [str(i) for i in range(1, len(self.labels) + 1)]
        columns |= _estimate_columns(
            fmt,
            self.measure,
            self.estimates,
            self.ses,
            self.ci_lows,
            self.ci_highs,
            self.conf_level,
            back_transform,
        )
        columns |= {
            "p-value": [fmt.p(p) for p in self.pvals],
            "τ²": [fmt.num(t) for t in self.tau2s],
            "I²": [fmt.pct(i) for i in self.i2s],
            "Q": [fmt.num(q) for q in self.qs],
        }
        method = f"{self.method}, Hartung-Knapp" if self.hartung_knapp else self.method
        return Summary(
            "Cumulative meta-analysis",
            subtitle=[f"method = {method}, k = {self.k}"],
            columns=columns,
        )

    def __repr__(self) -> str:
        level_pct = int(self.conf_level * 100)
        lines = [f"CumulativeResult(method={self.method!r}, k={self.k}, {level_pct}% CI)"]
        for i, lbl in enumerate(self.labels):
            est = self.estimates[i]
            lo = self.ci_lows[i]
            hi = self.ci_highs[i]
            lines.append(
                f"  +{lbl:<30s}  est={est:.4f} [{lo:.4f}, {hi:.4f}]  "
                f"tau2={self.tau2s[i]:.4f}  I2={self.i2s[i]:.1f}%"
            )
        return "\n".join(lines)


def cumulative(
    result: MetaResult,
    *,
    order: Any = None,
) -> CumulativeResult:
    """Run a cumulative meta-analysis.

    Re-fits the model on a growing evidence base, adding one study at a time in the specified order,
    as metafor's `cumul()` does. Each step shows the pooled estimate and CI for all studies
    accumulated so far. The first step is the first study alone: τ² is 0 and the z test is used
    even under the Hartung-Knapp adjustment (as `meta()` does for a single study).

    Parameters
    ----------
    result : MetaResult
        Original pooled result from `meta()`; provides the studies and the method, conf_level,
        hartung_knapp and pi_type settings.
    order : array-like of int, optional
        Indices defining the accumulation order. Must be a permutation of range(k). Defaults to the
        original study order (0, 1, …, k - 1). If `meta()` omitted studies, it may instead be a
        permutation of the indices of all the studies given to `meta()`; the omitted ones are
        skipped.

    Returns
    -------
    CumulativeResult

    Examples
    --------
    Accumulate BCG vaccine trials in their original order:

    ```{python}
    import pandas as pd
    import glassdelta as gd

    bcg = pd.DataFrame({
        "tpos": [4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27],
        "tneg": [119, 300, 228, 13536, 5036, 1361, 2537, 87886, 7470, 1699, 50448, 2493, 16886],
        "cpos": [11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29],
        "cneg": [128, 274, 209, 12619, 5761, 1079, 619, 87892, 7232, 1600, 27197, 2338, 17825],
    })
    es = gd.effect_size(bcg, measure="OR", ai="tpos", bi="tneg", ci="cpos", di="cneg")
    m = gd.meta(es, method="REML")
    gd.cumulative(m)
    ```
    """
    es = _check_meta_result(result, "cumulative").es
    keep = result._keep
    k = es.k
    if order is None:
        order_list: list[int] = list(range(k))
    else:
        order_list = [int(i) for i in order]
        if keep is not None and sorted(order_list) == list(range(keep.size)):
            # An order of all the studies given to meta(): renumber the complete ones.
            position = np.cumsum(keep) - 1
            order_list = [int(position[i]) for i in order_list if keep[i]]
        elif sorted(order_list) != list(range(k)):
            also = "" if keep is None else f", or of range({keep.size}) for all studies"
            raise ValueError(f"`order` must be a permutation of range({k}){also}.")
    yi = es.yi
    vi = es.vi

    default_labels = [f"Study {i + 1}" for i in range(k)]
    all_labels = es.labels if es.labels is not None else default_labels

    estimates_out: list[float] = []
    ci_lows_out: list[float] = []
    ci_highs_out: list[float] = []
    ses_out: list[float] = []
    pvals_out: list[float] = []
    tau2s_out: list[float] = []
    i2s_out: list[float] = []
    h2s_out: list[float] = []
    qs_out: list[float] = []

    for step in range(1, k + 1):
        idx = order_list[:step]
        labels_s = [all_labels[i] for i in idx]
        es_s = EffectSizeResult(yi=yi[idx], vi=vi[idx], measure=es.measure, labels=labels_s)
        m_s = meta(
            es_s,
            method=result.method,
            conf_level=result.conf_level,
            hartung_knapp=result.hartung_knapp and step > 1,  # z for one study, as metafor
            pi_type=result.pi_type,
        )
        estimates_out.append(m_s.estimate)
        ci_lows_out.append(m_s.ci_low)
        ci_highs_out.append(m_s.ci_high)
        ses_out.append(m_s.se)
        pvals_out.append(m_s.pval)
        tau2s_out.append(m_s.tau2)
        i2s_out.append(m_s.i2)
        h2s_out.append(m_s.h2)
        qs_out.append(m_s.q)

    step_labels = [all_labels[i] for i in order_list]

    return CumulativeResult(
        labels=step_labels,
        estimates=np.array(estimates_out),
        ci_lows=np.array(ci_lows_out),
        ci_highs=np.array(ci_highs_out),
        ses=np.array(ses_out),
        pvals=np.array(pvals_out),
        tau2s=np.array(tau2s_out),
        i2s=np.array(i2s_out),
        h2s=np.array(h2s_out),
        qs=np.array(qs_out),
        order=order_list,
        original=result,
        k=k,
        method=result.method,
        conf_level=result.conf_level,
        hartung_knapp=result.hartung_knapp,
        measure=es.measure,
    )


# ── Trim-and-fill ─────────────────────────────────────────────────────────────


_TF_ESTIMATORS: tuple[str, ...] = ("L0", "R0", "Q0")


def _tf_estimate_k0(yi_c: NDArray[_F64], estimator: str) -> tuple[float, float]:
    """Estimate k0 (missing studies) from centred effects; returns `(k0, se_k0)` unrounded.

    Duval & Tweedie (2000a, 2000b). `yi_c` must be sorted by the uncentred effect, with missing
    studies assumed on the left. Ties in |yi_c| are ranked in order of appearance, as in metafor.
    """
    k = len(yi_c)
    ranks = rankdata(np.abs(yi_c), method="ordinal")
    signed = np.sign(yi_c) * ranks
    if estimator == "R0":
        neg = -signed[signed < 0]
        k0 = (k - (float(neg.max()) if neg.size else 0.0)) - 1.0
        return k0, float(np.sqrt(2.0 * max(0.0, k0) + 2.0))
    s_r = float(signed[signed > 0].sum())
    if estimator == "L0":
        k0 = (4.0 * s_r - k * (k + 1)) / (2 * k - 1)
    else:  # Q0
        disc = 2.0 * k**2 - 4.0 * s_r + 0.25
        if disc < 0.0:
            raise RuntimeError(
                "The Q0 estimator of k0 is undefined for these data (negative discriminant); "
                "use estimator='L0' or 'R0'."
            )
        k0 = k - 0.5 - float(np.sqrt(disc))
    var_sr = (
        k * (k + 1) * (2 * k + 1)
        + 10 * k0**3
        + 27 * k0**2
        + 17 * k0
        - 18 * k * k0**2
        - 18 * k * k0
        + 6 * k**2 * k0
    ) / 24.0
    if var_sr < 0.0:
        # The variance approximation can go negative; the SE is then undefined (as in metafor).
        return k0, float("nan")
    if estimator == "L0":
        se = 4.0 * np.sqrt(var_sr) / (2 * k - 1)
    else:
        denom = (k - 0.5) ** 2 - k0 * (2 * k - k0 - 1)
        se = 2.0 * np.sqrt(var_sr) / np.sqrt(denom) if denom > 0 else float("nan")
    return k0, float(se)


class TrimFillResult(Result):
    """Results of a trim-and-fill publication-bias correction.

    Attributes
    ----------
    k0 : int
        Estimated number of missing studies.
    se_k0 : float
        Standard error of the k0 estimate (Duval & Tweedie, 2000a). `nan` when the variance
        approximation is negative.
    side : str
        Side on which studies are assumed missing (`"left"` or `"right"`), as given or as chosen
        automatically.
    estimator : str
        k0 estimator used (`"L0"`, `"R0"`, or `"Q0"`).
    adjusted : MetaResult
        Pooled result after imputing the k0 missing studies.
    original : MetaResult
        Original pooled result (unchanged).
    k : int
        Number of original studies.
    method : str
        Pooling method.
    conf_level : float
        Confidence level.
    hartung_knapp : bool
        Whether the Hartung-Knapp adjustment was applied.
    measure : str
        Effect-size measure.
    filled_yi : ndarray, shape (k0,)
        Effect-size estimates of the imputed studies.
    filled_vi : ndarray, shape (k0,)
        Sampling variances of the imputed studies.
    """

    def __init__(
        self,
        *,
        k0: int,
        se_k0: float,
        side: str,
        estimator: str,
        adjusted: MetaResult,
        original: MetaResult,
        k: int,
        method: str,
        conf_level: float,
        hartung_knapp: bool,
        measure: str,
        filled_yi: NDArray[_F64],
        filled_vi: NDArray[_F64],
    ) -> None:
        self.k0 = k0
        self.se_k0 = se_k0
        self.side = side
        self.estimator = estimator
        self.adjusted = adjusted
        self.original = original
        self.k = k
        self.method = method
        self.conf_level = conf_level
        self.hartung_knapp = hartung_knapp
        self.measure = measure
        self.filled_yi = filled_yi
        self.filled_vi = filled_vi

    def plot(
        self,
        *,
        back_transform: bool | None = None,
        width: int = 500,
    ) -> Any:
        """Render a trim-and-fill funnel plot.

        Parameters
        ----------
        back_transform : bool, optional
            Exponentiate the x-axis for log-scale measures. Defaults to `True` for OR, RR, PLO, IRR.
        width : int
            Chart width in pixels. Default 500.

        Returns
        -------
        altair.Chart
        """
        from glassdelta._render_gt import trimfill_plot

        return trimfill_plot(self, back_transform=back_transform, width=width)

    def _columns(self) -> dict[str, Any]:
        adjusted = self.adjusted
        return _row(
            k0=self.k0,
            se_k0=self.se_k0,
            side=self.side,
            estimator=self.estimator,
            estimate=adjusted.estimate,
            se=adjusted.se,
            zval=adjusted.zval,
            pval=adjusted.pval,
            ci_low=adjusted.ci_low,
            ci_high=adjusted.ci_high,
            tau2=adjusted.tau2,
            i2=adjusted.i2,
            k=self.k,
            method=self.method,
            measure=self.measure,
            conf_level=self.conf_level,
        )

    def _summary(self, fmt: _Format, back_transform: bool) -> Summary:
        def model_rows(result: MetaResult) -> list[tuple[str, str]]:
            rows = _estimate_rows(
                fmt,
                self.measure,
                result.estimate,
                result.ci_low,
                result.ci_high,
                self.conf_level,
                back_transform,
            )
            return rows + [
                ("SE", fmt.num(result.se)),
                ("p-value", fmt.p(result.pval)),
                ("τ²", fmt.num(result.tau2)),
                ("I²", fmt.pct(result.i2)),
            ]

        missing = [
            ("Estimator", self.estimator),
            ("Side", self.side),
            ("Imputed studies (k0)", str(self.k0)),
            ("SE of k0", fmt.num(self.se_k0)),
            ("k (with imputed)", str(self.k + self.k0)),
        ]
        method = f"{self.method}, Hartung-Knapp" if self.hartung_knapp else self.method
        return Summary(
            "Trim-and-fill",
            subtitle=[f"method = {method}, k = {self.k}"],
            sections=[
                ("Missing studies", missing),
                ("Original", model_rows(self.original)),
                ("Adjusted", model_rows(self.adjusted)),
            ],
        )

    def __repr__(self) -> str:
        level_pct = int(self.conf_level * 100)
        orig = self.original
        adj = self.adjusted
        return (
            f"TrimFillResult(method={self.method!r}, k={self.k}, "
            f"k0={self.k0}, side={self.side!r}, {level_pct}% CI)\n"
            f"  Original:  est={orig.estimate:.4f} "
            f"[{orig.ci_low:.4f}, {orig.ci_high:.4f}]  "
            f"tau2={orig.tau2:.4f}  I2={orig.i2:.1f}%\n"
            f"  Adjusted:  est={adj.estimate:.4f} "
            f"[{adj.ci_low:.4f}, {adj.ci_high:.4f}]  "
            f"tau2={adj.tau2:.4f}  I2={adj.i2:.1f}%  "
            f"(k={self.k} + {self.k0} imputed)"
        )


def _tf_side(yi: NDArray[_F64], vi: NDArray[_F64], method: str) -> str:
    """metafor's default trim-and-fill side: `"right"` if the slope of yᵢ on √vᵢ is negative."""
    if np.all(vi == vi[0]):
        raise ValueError(
            "trimfill() cannot choose `side` when all sampling variances are equal; "
            "pass side='left' or side='right'."
        )
    X = np.column_stack([np.ones_like(vi), np.sqrt(vi)])
    tau2 = 0.0 if method in _METHODS_FE else _tau2_mixed(yi, vi, X, method)
    beta, _, _ = _wls_fit(yi, X, 1.0 / (vi + tau2))
    return "right" if beta[1] < 0.0 else "left"


def trimfill(
    result: MetaResult,
    *,
    side: str | None = None,
    estimator: str = "L0",
    maxiter: int = 100,
) -> TrimFillResult:
    """Run the Duval-Tweedie trim-and-fill publication-bias correction.

    Iteratively estimates the number of missing studies (k0) on the specified side of the funnel,
    trims the most extreme studies from the opposite side to obtain a bias-corrected centre
    estimate, then imputes k0 mirror-image studies around that centre. Finally pools all original
    plus imputed studies to produce a bias-adjusted estimate.

    Requires k ≥ 3. Studies with equal effect sizes keep their input order, as in metafor, so
    when such studies have different sampling variances the result can depend on the order of
    the studies: which of them is trimmed first is decided by that order.

    Parameters
    ----------
    result : MetaResult
        Original pooled result from `meta()`; provides the studies and the method, conf_level,
        hartung_knapp and pi_type settings.
    side : str, optional
        Side of the funnel on which studies are assumed missing due to publication bias. `"left"`
        assumes that small studies with low effects are unpublished; `"right"` assumes the same
        for high effects. By default the side is chosen as in metafor: from the slope of a
        meta-regression of the effects on their standard errors √vᵢ (the Egger-type test), fitted
        with the result's τ² method. A negative slope (small studies with low effects in excess)
        gives `"right"`, otherwise `"left"`. The chosen side is stored on the result.
    estimator : str
        Estimator for k0: `"L0"` (default), `"R0"`, or `"Q0"` (Duval & Tweedie, 2000a, 2000b).
        Estimates are rounded to the nearest integer and truncated at zero.
    maxiter : int
        Maximum number of iterations. Default 100. A `RuntimeError` is raised if the k0 estimate
        has not stabilized by then.

    Returns
    -------
    TrimFillResult

    Examples
    --------
    Assess and correct for publication bias in the BCG vaccine meta-analysis:

    ```{python}
    import pandas as pd
    import glassdelta as gd

    bcg = pd.DataFrame({
        "tpos": [4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27],
        "tneg": [119, 300, 228, 13536, 5036, 1361, 2537, 87886, 7470, 1699, 50448, 2493, 16886],
        "cpos": [11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29],
        "cneg": [128, 274, 209, 12619, 5761, 1079, 619, 87892, 7232, 1600, 27197, 2338, 17825],
    })
    es = gd.effect_size(bcg, measure="OR", ai="tpos", bi="tneg", ci="cpos", di="cneg")
    m = gd.meta(es, method="REML")
    gd.trimfill(m)
    ```
    """
    es = _check_meta_result(result, "trimfill").es
    yi_orig = es.yi.copy()
    vi_orig = es.vi.copy()
    k = es.k

    if k < 3:
        raise ValueError("trimfill requires k >= 3 studies.")
    if side is not None:
        side = _check_choice("side", side, ("left", "right"))
    estimator = _check_choice("estimator", estimator, _TF_ESTIMATORS)
    if side is None:
        side = _tf_side(yi_orig, vi_orig, result.method)

    def _fit(yi_sub: NDArray[_F64], vi_sub: NDArray[_F64]) -> MetaResult:
        return meta(
            EffectSizeResult(yi=yi_sub, vi=vi_sub, measure=es.measure),
            method=result.method,
            conf_level=result.conf_level,
            hartung_knapp=result.hartung_knapp,
            pi_type=result.pi_type,
        )

    # Work with missing studies on the left: flip the data for side="right", then sort by
    # increasing effect so the studies to trim are always the last k0.
    yi = -yi_orig if side == "right" else yi_orig.copy()
    order = np.argsort(yi, kind="stable")
    yi = yi[order]
    vi = vi_orig[order]

    # The truncated data must still support the pooling model.
    max_k0 = k - (1 if result.method in _METHODS_FE and not result.hartung_knapp else 2)

    k0 = 0
    k0_prev = -1
    se_k0 = float("nan")
    mu = float("nan")
    iteration = 0
    truncated = False
    while k0 != k0_prev:
        k0_prev = k0
        iteration += 1
        if iteration > maxiter:
            raise RuntimeError(
                f"Trim-and-fill did not converge within maxiter={maxiter} iterations."
            )
        mu = _fit(yi[: k - k0], vi[: k - k0]).estimate
        k0_raw, se_k0 = _tf_estimate_k0(yi - mu, estimator)
        k0 = max(0, int(np.round(k0_raw)))
        truncated = k0 > max_k0  # only the final iteration's truncation matters
        k0 = min(k0, max_k0)

    if truncated:  # pragma: no cover - defensive; only Q0 can approach k
        warnings.warn(
            f"The {estimator} estimate of k0 exceeded the {max_k0} studies that can be trimmed "
            f"while still fitting the model and was truncated; the result is unreliable.",
            RuntimeWarning,
            stacklevel=2,
        )

    # Impute mirror images (about the trimmed centre) of the k0 largest effects, then flip back.
    yi_fill_internal = 2.0 * mu - yi[k - k0 :]
    vi_fill = vi[k - k0 :].copy()
    yi_fill = -yi_fill_internal if side == "right" else yi_fill_internal

    if k0 > 0:
        m_adj = _fit(np.concatenate([yi_orig, yi_fill]), np.concatenate([vi_orig, vi_fill]))
    else:
        m_adj = result

    return TrimFillResult(
        k0=k0,
        se_k0=se_k0,
        side=side,
        estimator=estimator,
        adjusted=m_adj,
        original=result,
        k=k,
        method=result.method,
        conf_level=result.conf_level,
        hartung_knapp=result.hartung_knapp,
        measure=es.measure,
        filled_yi=yi_fill,
        filled_vi=vi_fill,
    )


# ── Baujat plot ───────────────────────────────────────────────────────────────


class BaujatResult(Result):
    """Results for a Baujat diagnostic plot.

    Each study is characterised by two quantities, as in metafor's `baujat()`:

    - `heterogeneity`: its squared Pearson residual (y_i − μ̂)² / (v_i + τ²) under the fitted
    model. For fixed effects this is the study's contribution to Cochran's Q.
    - `influence`: the squared shift in the pooled estimate when the study is removed,
    standardized by the variance of the leave-one-out estimate, (μ̂_{(−i)} − μ̂)² / Var(μ̂_{(−i)}).

    Studies with large values on both axes exert a disproportionate effect on both the heterogeneity
    and the pooled estimate.

    Attributes
    ----------
    heterogeneity : ndarray, shape (k,)
        Squared Pearson residuals, (y_i − μ̂)² / (v_i + τ²), with the estimate and τ² of the
        original fit. They sum to Cochran's Q for fixed effects.
    influence : ndarray, shape (k,)
        Standardized squared leave-one-out shifts, (μ̂_{(−i)} − μ̂)² / SE(μ̂_{(−i)})². Each
        leave-one-out fit uses the method and settings of the original fit, so SE(μ̂_{(−i)}) is
        Hartung-Knapp adjusted when the original fit is.
    labels : list[str]
        Study labels.
    k : int
        Number of studies.
    method : str
        Pooling method.
    conf_level : float
        Confidence level.
    original : MetaResult
        Full-data pooled result.
    """

    def __init__(
        self,
        *,
        heterogeneity: NDArray[_F64],
        influence: NDArray[_F64],
        labels: list[str],
        k: int,
        method: str,
        conf_level: float,
        original: MetaResult,
    ) -> None:
        self.heterogeneity = heterogeneity
        self.influence = influence
        self.labels = labels
        self.k = k
        self.method = method
        self.conf_level = conf_level
        self.original = original

    def plot(self, *, width: int = 500, height: int = 400) -> Any:
        """Render the Baujat scatter plot.

        Parameters
        ----------
        width : int
            Chart width in pixels. Default 500.
        height : int
            Chart height in pixels. Default 400.

        Returns
        -------
        altair.Chart
        """
        from glassdelta._render_gt import baujat_plot

        return baujat_plot(self, width=width, height=height)

    def _columns(self) -> dict[str, Any]:
        return {
            "label": list(self.labels),
            "heterogeneity": self.heterogeneity,
            "influence": self.influence,
        }

    def _summary(self, fmt: _Format, back_transform: bool) -> Summary:
        columns = {
            "Study": [str(label) for label in self.labels],
            "Heterogeneity": [fmt.num(x) for x in self.heterogeneity],
            "Influence": [fmt.num(x) for x in self.influence],
        }
        max_het = int(np.argmax(self.heterogeneity))
        max_inf = int(np.argmax(self.influence))
        highest = (
            f"Highest heterogeneity: {self.labels[max_het]} "
            f"({fmt.num(self.heterogeneity[max_het])}). Highest influence: "
            f"{self.labels[max_inf]} ({fmt.num(self.influence[max_inf])})."
        )
        note = (
            "Heterogeneity: the study's contribution to Cochran's Q. Influence: the standardized "
            "squared change in the pooled estimate when the study is left out."
        )
        return Summary(
            "Baujat diagnostics",
            subtitle=[f"method = {self.method}, k = {self.k}"],
            columns=columns,
            notes=[highest, note],
        )

    def __repr__(self) -> str:
        lines = [f"BaujatResult(method={self.method!r}, k={self.k})"]
        max_het = int(np.argmax(self.heterogeneity))
        max_inf = int(np.argmax(self.influence))
        lines.append(
            f"  Highest heterogeneity: {self.labels[max_het]} ({self.heterogeneity[max_het]:.4f})"
        )
        lines.append(
            f"  Highest influence:     {self.labels[max_inf]} ({self.influence[max_inf]:.4f})"
        )
        return "\n".join(lines)


def baujat(result: MetaResult) -> BaujatResult:
    """Compute Baujat statistics for a diagnostic scatter plot.

    For each study, computes the two coordinates of metafor's `baujat()`:

    - its squared Pearson residual under the fitted model, (y_i − μ̂)² / (v_i + τ²). For fixed
    effects this is the study's contribution to Cochran's Q, as in Baujat et al. (2002).
    - the standardized squared shift in the pooled estimate when the study is removed,
    (μ̂_{(−i)} − μ̂)² / SE(μ̂_{(−i)})², with the leave-one-out fits using the same method and
    settings as `result`

    Requires k ≥ 3.

    Parameters
    ----------
    result : MetaResult
        Original pooled result from `meta()`; provides the studies and the method, conf_level,
        and hartung_knapp settings.

    Returns
    -------
    BaujatResult

    Examples
    --------
    ```{python}
    import pandas as pd
    import glassdelta as gd

    bcg = pd.DataFrame({
        "tpos": [4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27],
        "tneg": [119, 300, 228, 13536, 5036, 1361, 2537, 87886, 7470, 1699, 50448, 2493, 16886],
        "cpos": [11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29],
        "cneg": [128, 274, 209, 12619, 5761, 1079, 619, 87892, 7232, 1600, 27197, 2338, 17825],
    })
    es = gd.effect_size(bcg, measure="OR", ai="tpos", bi="tneg", ci="cpos", di="cneg")
    m = gd.meta(es, method="REML")
    gd.baujat(m)
    ```
    """
    es = _check_meta_result(result, "baujat").es
    k = es.k
    if k < 3:
        raise ValueError("baujat requires k >= 3 studies.")

    heterogeneity = (es.yi - result.estimate) ** 2 / (es.vi + result.tau2)

    loo_res = loo(result)
    # A Hartung-Knapp SE of 0 (a leave-one-out fit with no residual variation) gives inf or NaN.
    with np.errstate(divide="ignore", invalid="ignore"):
        influence = (loo_res.estimates - result.estimate) ** 2 / loo_res.ses**2

    default_labels = [f"Study {i + 1}" for i in range(k)]
    labels = es.labels if es.labels is not None else default_labels

    return BaujatResult(
        heterogeneity=heterogeneity,
        influence=influence,
        labels=labels,
        k=k,
        method=result.method,
        conf_level=result.conf_level,
        original=result,
    )


# ── Influence diagnostics ─────────────────────────────────────────────────────


class InfluenceResult(Result):
    """Per-study influence diagnostics for a meta-analysis.

    The diagnostics are those of metafor's `influence()`. Each study i is deleted in turn and the
    model refitted with the same method and settings; quantities subscripted (−i) come from that
    refit. Under the Hartung-Knapp adjustment, s²_{(−i)} is the refit's scale factor (the
    weighted residual sum of squares over k − 2); otherwise it is 1.

    Attributes
    ----------
    hat : ndarray, shape (k,)
        Leverage values: w_i / Σw_j, with the weights of the full fit.
    weight : ndarray, shape (k,)
        Weights of the full fit, in percent (100 × `hat`).
    rstudent : ndarray, shape (k,)
        Externally studentized residuals, (y_i − μ̂_{(−i)}) /
        sqrt(s²_{(−i)}(v_i + τ²_{(−i)}) + SE(μ̂_{(−i)})²). Values beyond ±1.96 suggest outliers.
    dffits : ndarray, shape (k,)
        DFFITS: (μ̂ − μ̂_{(−i)}) / sqrt(s²_{(−i)} h_i (τ²_{(−i)} + v_i)).
    cook_d : ndarray, shape (k,)
        Cook's distance: (μ̂ − μ̂_{(−i)})² / SE(μ̂)².
    cov_r : ndarray, shape (k,)
        Covariance ratio: SE(μ̂_{(−i)})² / SE(μ̂)². Values below 1 mean that deleting the study
        makes the estimate more precise.
    dfbetas : ndarray, shape (k,)
        DFBETAS: (μ̂ − μ̂_{(−i)}) / sqrt(s²_{(−i)} / Σ_j 1/(v_j + τ²_{(−i)})), the sum over all
        k studies.
    tau2_del : ndarray, shape (k,)
        τ² estimated after deleting each study.
    q_del : ndarray, shape (k,)
        Cochran's Q after deleting each study.
    is_influential : ndarray of bool, shape (k,)
        metafor's flag for an influential study: |DFFITS| > 3 sqrt(1/(k − 1)), the χ²(1) CDF of
        Cook's distance > 0.5, hat > 3/k, or |DFBETAS| > 1.
    labels : list[str]
        Study labels.
    k : int
        Number of studies.
    method : str
        Pooling method.
    conf_level : float
        Confidence level.
    original : MetaResult
        Full-data pooled result.
    """

    def __init__(
        self,
        *,
        hat: NDArray[_F64],
        weight: NDArray[_F64],
        rstudent: NDArray[_F64],
        dffits: NDArray[_F64],
        cook_d: NDArray[_F64],
        cov_r: NDArray[_F64],
        dfbetas: NDArray[_F64],
        tau2_del: NDArray[_F64],
        q_del: NDArray[_F64],
        is_influential: NDArray[np.bool_],
        labels: list[str],
        k: int,
        method: str,
        conf_level: float,
        original: MetaResult,
    ) -> None:
        self.hat = hat
        self.weight = weight
        self.rstudent = rstudent
        self.dffits = dffits
        self.cook_d = cook_d
        self.cov_r = cov_r
        self.dfbetas = dfbetas
        self.tau2_del = tau2_del
        self.q_del = q_del
        self.is_influential = is_influential
        self.labels = labels
        self.k = k
        self.method = method
        self.conf_level = conf_level
        self.original = original

    def plot(
        self,
        *,
        stat: str | None = None,
        width: int = 650,
        height: int = 40,
        threshold: float | None = None,
    ) -> Any:
        """Render the influence diagnostics. See `influence_plot()`.

        Parameters
        ----------
        stat : str, optional
            Statistic to plot on its own, such as `'cook_d'` or `'dffits'`. When `None`
            (default), a four-panel overview (hat, Cook's D, DFFITS, |rstudent|) is shown.
        width : int
            Total chart width in pixels. Default 650.
        height : int
            Per-study row height in pixels when `stat` is given. Default 40.
        threshold : float, optional
            Reference line when `stat` is given. Defaults to metafor's cutoff for the statistic.

        Returns
        -------
        altair.HConcatChart or altair.LayerChart
        """
        from glassdelta._render_gt import influence_plot

        return influence_plot(self, stat=stat, width=width, height=height, threshold=threshold)

    def _columns(self) -> dict[str, Any]:
        return {
            "label": list(self.labels),
            "rstudent": self.rstudent,
            "dffits": self.dffits,
            "cook_d": self.cook_d,
            "cov_r": self.cov_r,
            "tau2_del": self.tau2_del,
            "q_del": self.q_del,
            "hat": self.hat,
            "weight": self.weight,
            "dfbetas": self.dfbetas,
            "is_influential": [bool(x) for x in self.is_influential],
        }

    def _summary(self, fmt: _Format, back_transform: bool) -> Summary:
        columns = {
            "Study": [str(label) for label in self.labels],
            "rstudent": [fmt.num(x) for x in self.rstudent],
            "DFFITS": [fmt.num(x) for x in self.dffits],
            "Cook's D": [fmt.num(x) for x in self.cook_d],
            "COVRATIO": [fmt.num(x) for x in self.cov_r],
            "τ²(−i)": [fmt.num(x) for x in self.tau2_del],
            "Q(−i)": [fmt.num(x) for x in self.q_del],
            "hat": [fmt.num(x) for x in self.hat],
            "weight (%)": [fmt.num(x) for x in self.weight],
            "DFBETAS": [fmt.num(x) for x in self.dfbetas],
            "Influential": ["*" if x else "" for x in self.is_influential],
        }
        note = (
            "* Influential by metafor's criteria: |DFFITS| > 3√(1/(k − 1)), the χ²(1) CDF of "
            "Cook's D > 0.5, hat > 3/k, or |DFBETAS| > 1."
        )
        return Summary(
            "Influence diagnostics",
            subtitle=[f"method = {self.method}, k = {self.k}"],
            columns=columns,
            notes=[note],
        )

    def __repr__(self) -> str:
        k = self.k
        hat_cut, cook_cut, dffits_cut = _influence_cutoffs(k)

        rows = [
            ("Influential", self.is_influential),
            (f"High leverage (hat > {hat_cut:.3f})", self.hat > hat_cut),
            (f"High Cook's D (D > {cook_cut:.3f})", self.cook_d > cook_cut),
            (f"|DFFITS| > {dffits_cut:.3f}", np.abs(self.dffits) > dffits_cut),
            ("|DFBETAS| > 1", np.abs(self.dfbetas) > 1.0),
            ("|rstudent| > 1.96", np.abs(self.rstudent) > 1.96),
        ]
        width = max(len(name) for name, _ in rows) + 1
        lines = [f"InfluenceResult(method={self.method!r}, k={k})"]
        for name, mask in rows:
            studies = [self.labels[i] for i in range(k) if mask[i]] or "none"
            lines.append(f"  {name + ':':<{width}}  {studies}")
        return "\n".join(lines)


def _influence_cutoffs(k: int) -> tuple[float, float, float]:
    """metafor's cutoffs for an intercept-only model: hat, Cook's distance and |DFFITS|."""
    return 3.0 / k, float(chi2.ppf(0.5, df=1)), 3.0 * float(np.sqrt(1.0 / (k - 1)))


def influence(
    result: MetaResult,
) -> InfluenceResult:
    """Compute per-study influence diagnostics.

    For each study, computes the case-deletion diagnostics of metafor's `influence()`: leverage,
    weight, externally studentized residuals, DFFITS, Cook's distance, the covariance ratio,
    DFBETAS, and the τ² and Q values after that study is deleted. Each deletion refits the model
    with the same method and settings as `result`, including the Hartung-Knapp adjustment. A study
    is flagged as influential by metafor's criteria (see `InfluenceResult.is_influential`).
    Requires k ≥ 3.

    Parameters
    ----------
    result : MetaResult
        Original pooled result from `meta()`; provides the studies and the method, conf_level,
        and hartung_knapp settings.

    Returns
    -------
    InfluenceResult

    Examples
    --------
    ```{python}
    import pandas as pd
    import glassdelta as gd

    bcg = pd.DataFrame({
        "tpos": [4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27],
        "tneg": [119, 300, 228, 13536, 5036, 1361, 2537, 87886, 7470, 1699, 50448, 2493, 16886],
        "cpos": [11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29],
        "cneg": [128, 274, 209, 12619, 5761, 1079, 619, 87892, 7232, 1600, 27197, 2338, 17825],
    })
    es = gd.effect_size(bcg, measure="OR", ai="tpos", bi="tneg", ci="cpos", di="cneg")
    m = gd.meta(es, method="REML")
    gd.influence(m)
    ```
    """
    es = _check_meta_result(result, "influence").es
    k = es.k
    if k < 3:
        raise ValueError("influence requires k >= 3 studies.")

    yi = es.yi
    vi = es.vi

    # Leverage from the weights of the full fit
    wi = 1.0 / (vi + result.tau2)
    hat = wi / wi.sum()

    loo_res = loo(result)
    mu_del = loo_res.estimates
    var_del = loo_res.ses**2
    tau2_del = loo_res.tau2s

    # Cochran's Q (fixed-effects weights) and the Hartung-Knapp scale of each deletion fit. The
    # scale is recovered from Var(μ̂_{(−i)}) = s² / Σ_{j≠i} w_j.
    q_del = np.empty(k, dtype=float)
    s2w_del = np.ones(k, dtype=float)
    for i in range(k):
        mask = np.arange(k) != i
        _, _, q_del[i] = _pool(yi[mask], 1.0 / vi[mask])
        if result.hartung_knapp:
            s2w_del[i] = var_del[i] * np.sum(1.0 / (vi[mask] + tau2_del[i]))

    delta = result.estimate - mu_del
    resid = yi - mu_del
    resid[np.abs(resid) < 100.0 * np.finfo(float).eps] = 0.0
    # Var(μ̂) with all k studies but the τ² of each deletion fit, for DFBETAS
    vb_del = 1.0 / np.sum(1.0 / (vi[None, :] + tau2_del[:, None]), axis=1)
    # Hartung-Knapp scales of 0 (no residual variation) give inf or NaN, as in metafor.
    with np.errstate(divide="ignore", invalid="ignore"):
        rstudent = resid / np.sqrt(s2w_del * (vi + tau2_del) + var_del)
        dffits = delta / np.sqrt(s2w_del * hat * (tau2_del + vi))
        dfbetas = delta / np.sqrt(s2w_del * vb_del)
        cook_d = delta**2 / result.se**2
        cov_r = var_del / result.se**2

    hat_cut, cook_cut, dffits_cut = _influence_cutoffs(k)
    with np.errstate(invalid="ignore"):
        is_influential = (
            (np.abs(dffits) > dffits_cut)
            | (cook_d > cook_cut)
            | (hat > hat_cut)
            | (np.abs(dfbetas) > 1.0)
        )

    default_labels = [f"Study {i + 1}" for i in range(k)]
    labels = es.labels if es.labels is not None else default_labels

    return InfluenceResult(
        hat=hat,
        weight=100.0 * hat,
        rstudent=rstudent,
        dffits=dffits,
        cook_d=cook_d,
        cov_r=cov_r,
        dfbetas=dfbetas,
        tau2_del=tau2_del,
        q_del=q_del,
        is_influential=is_influential,
        labels=labels,
        k=k,
        method=result.method,
        conf_level=result.conf_level,
        original=result,
    )


# ── Doi plot ──────────────────────────────────────────────────────────────────


class DoiResult(Result):
    """Results of the Doi plot and LFK index for publication-bias assessment.

    Attributes
    ----------
    yi : ndarray, shape (k,)
        Effect sizes sorted ascending (stably, so tied studies keep their order).
    vi : ndarray, shape (k,)
        Sampling variances, sorted with `yi`.
    labels : list of str
        Study labels, sorted with `yi`.
    percentile : ndarray, shape (k,)
        Each study's cumulative percentile, from precision-weighted mid-ranks.
    zscore : ndarray, shape (k,)
        Normal quantile of `percentile`.
    abs_zscore : ndarray, shape (k,)
        `|zscore|`, the Doi plot's y-axis.
    anchor : float
        The effect size of the study with the smallest `|zscore|`, the tip of the plot.
    lfk : float
        LFK index. |LFK| ≤ 1 means no asymmetry, 1 < |LFK| ≤ 2 minor asymmetry, and
        |LFK| > 2 major asymmetry.
    k : int
        Number of studies.
    measure : str
        Effect-size measure code.
    original : MetaResult or None
        The pooled result passed to `doi()`, if any. The plot marks its estimate.
    """

    def __init__(
        self,
        *,
        yi: NDArray[_F64],
        vi: NDArray[_F64],
        labels: list[str],
        percentile: NDArray[_F64],
        zscore: NDArray[_F64],
        anchor: float,
        lfk: float,
        k: int,
        measure: str,
        original: MetaResult | None,
    ) -> None:
        self.yi = yi
        self.vi = vi
        self.labels = labels
        self.percentile = percentile
        self.zscore = zscore
        self.abs_zscore = np.abs(zscore)
        self.anchor = anchor
        self.lfk = lfk
        self.k = k
        self.measure = measure
        self.original = original

    @property
    def lfk_interpretation(self) -> str:
        """Verbal interpretation of the LFK index, with metasens's cut-offs."""
        a = abs(self.lfk)
        if a <= 1.0:
            return "no asymmetry"
        if a <= 2.0:
            return "minor asymmetry"
        return "major asymmetry"

    def plot(
        self,
        *,
        x_label: str | None = None,
        back_transform: bool | None = None,
        width: int = 500,
        height: int = 400,
    ) -> Any:
        """Render the Doi plot.

        Parameters
        ----------
        x_label : str, optional
            X-axis label.
        back_transform : bool, optional
            Exponentiate x for log-scale measures. Defaults to `True` for
            `OR`, `RR`, `PLO`, `IRR`, `IR`.
        width : int
            Chart width in pixels. Default 500.
        height : int
            Chart height in pixels. Default 400.

        Returns
        -------
        altair.Chart
        """
        from glassdelta._render_gt import doi_plot

        return doi_plot(
            self,
            x_label=x_label,
            back_transform=back_transform,
            width=width,
            height=height,
        )

    def _columns(self) -> dict[str, Any]:
        return {
            "label": list(self.labels),
            "yi": self.yi,
            "vi": self.vi,
            "percentile": self.percentile,
            "zscore": self.zscore,
            "abs_zscore": self.abs_zscore,
        }

    def _summary(self, fmt: _Format, back_transform: bool) -> Summary:
        bt_label, raw_label = _measure_labels(self.measure)
        if back_transform and self.measure in _BT_MEASURES:
            effect = {bt_label: [fmt.num(x) for x in _back_transform(self.yi, self.measure)]}
        else:
            effect = {raw_label: [fmt.num(x) for x in self.yi]}
        columns = {
            "Study": [str(label) for label in self.labels],
            **effect,
            "Percentile": [fmt.num(x) for x in self.percentile],
            "z": [fmt.num(x) for x in self.zscore],
        }
        return Summary(
            "Doi plot and LFK index",
            subtitle=[f"LFK index = {self.lfk:.2f} ({self.lfk_interpretation}), k = {self.k}"],
            columns=columns,
        )

    def __repr__(self) -> str:
        return (
            f"DoiResult(k={self.k})\n"
            f"  LFK index = {self.lfk:.2f}  ({self.lfk_interpretation})\n"
            + "\n".join(
                f"  {lbl:<30s}  yi={float(self.yi[i]):.4f}  |z|={float(self.abs_zscore[i]):.3f}"
                for i, lbl in enumerate(self.labels)
            )
        )


def doi(x: EffectSizeResult | MetaResult) -> DoiResult:
    """Compute the Doi plot and the LFK index for publication-bias assessment.

    The Doi plot (Furuya-Kanamori, Barendregt & Doi, 2018) places each study at its effect size
    and the |z-score| of its precision-weighted percentile. Without small-study effects it forms
    a symmetric mountain whose tip is the study at the median. The LFK index measures how
    unequal its two limbs are. This follows `lfkindex()` in the R package metasens and matches
    it numerically.

    Parameters
    ----------
    x : EffectSizeResult or MetaResult
        Effect sizes from `effect_size()`, or a pooled result from `meta()`. The LFK index only
        uses the effect sizes; given a pooled result, the plot also marks its estimate.

    Returns
    -------
    DoiResult

    Raises
    ------
    ValueError
        If there are fewer than two studies, the inputs are not finite, a sampling variance is
        not positive, or all effect sizes are equal.

    Notes
    -----
    The studies are sorted by effect size. Each gets n_i = 100·max(v)/v_i, which is proportional
    to its weight, and the mid-rank m_i = n_1 + … + n_(i−1) + n_i/2. Its percentile is
    (m_i − 0.5)/Σn and z_i = Φ⁻¹(percentile). With y_j the effect size of the study with the
    smallest |z_i|,

        LFK = 5/(2k) · Σ [z_i + (max z − min z)/(max d − min d) · d_i],   d_i = y_i − y_j.

    The cut-offs ±1 and ±2 are those of the paper; metasens counts exactly 1 or 2 in the lower
    category. The index is negative when the effect sizes trail out further below the tip than
    above it, and positive in the reverse case.

    Studies with equal effect sizes keep their input order, as in metasens, and their mid-ranks
    depend on that order. With tied effect sizes, then, the LFK index can change when the studies
    are reordered.

    References
    ----------
    Furuya-Kanamori, L., Barendregt, J. J., & Doi, S. A. R. (2018). A new improved graphical and
    quantitative method for detecting bias in meta-analysis. *International Journal of
    Evidence-Based Healthcare*, 16(4), 195–203.

    Examples
    --------
    ```{python}
    import pandas as pd
    import glassdelta as gd

    bcg = pd.DataFrame({
        "tpos": [4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27],
        "tneg": [119, 300, 228, 13536, 5036, 1361, 2537, 87886, 7470, 1699, 50448, 2493, 16886],
        "cpos": [11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29],
        "cneg": [128, 274, 209, 12619, 5761, 1079, 619, 87892, 7232, 1600, 27197, 2338, 17825],
    })
    es = gd.effect_size(bcg, measure="OR", ai="tpos", bi="tneg", ci="cpos", di="cneg")
    gd.doi(es)
    ```
    """
    es, result = _es_or_result(x, "doi")
    yi = np.asarray(es.yi, dtype=float)
    vi = np.asarray(es.vi, dtype=float)
    k = len(yi)
    if k < 2:
        raise ValueError("doi() needs at least two studies.")
    if np.all(yi == yi[0]):
        raise ValueError("The LFK index is undefined when all effect sizes are equal.")
    labels_raw = es.labels if es.labels is not None else [f"Study {i + 1}" for i in range(k)]

    order = np.argsort(yi, kind="stable")
    yi = yi[order]
    vi = vi[order]
    n = 100.0 * vi.max() / vi
    midrank = np.cumsum(n) - n / 2.0
    percentile = (midrank - 0.5) / n.sum()
    zscore = norm.ppf(percentile)
    anchor = float(yi[np.argmin(np.abs(zscore))])
    d = yi - anchor
    scale = (zscore.max() - zscore.min()) / (d.max() - d.min())
    lfk = float(5.0 / (2.0 * k) * np.sum(zscore + scale * d))

    result = DoiResult(
        yi=yi,
        vi=vi,
        labels=[labels_raw[i] for i in order],
        percentile=percentile,
        zscore=zscore,
        anchor=anchor,
        lfk=lfk,
        k=k,
        measure=es.measure,
        original=result,
    )
    return _with_backend(result, x)


# ── GOSH plot ─────────────────────────────────────────────────────────────────


def _compute_gosh_subset(
    yi: NDArray[_F64],
    vi: NDArray[_F64],
    idx: list[int],
    method: str,
) -> tuple[float, float, int]:
    """Compute (estimate, I², subset_size) for one subset of studies, with I² defined as in
    `meta()`."""
    yi_s = yi[idx]
    vi_s = vi[idx]
    k_s = len(idx)

    if k_s == 1:
        return float(yi_s[0]), 0.0, 1

    wi_fe = 1.0 / vi_s
    mu_fe = float((wi_fe * yi_s).sum() / wi_fe.sum())

    if method in _METHODS_FE:
        q = float((wi_fe * (yi_s - mu_fe) ** 2).sum())
        i2 = max(0.0, 100.0 * (q - (k_s - 1)) / q) if q > 0 else 0.0
        return mu_fe, i2, k_s

    # Per-subset estimator warnings are suppressed, as in metafor's `gosh()`.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        tau2 = _tau2(yi_s, vi_s, method)
    wi = 1.0 / (vi_s + tau2)
    mu = float((wi * yi_s).sum() / wi.sum())
    vt = (k_s - 1) / _tr_p1(wi_fe)
    return mu, float(100.0 * tau2 / (vt + tau2)), k_s


class GoshResult(Result):
    """Results of a GOSH (Generating Optimal Subsets Homogeneity) analysis.

    Attributes
    ----------
    estimates : ndarray, shape (n_subsets,)
        Pooled estimate for each subset (on the raw/log scale).
    i2s : ndarray, shape (n_subsets,)
        I² (%) for each subset, defined as in `meta()`: τ²-based for random-effects methods and
        Q-based for fixed effects. Single-study subsets have I² = 0.
    subset_sizes : ndarray, shape (n_subsets,)
        Number of studies in each subset.
    n_subsets : int
        Number of subsets actually computed.
    n_possible : int
        Total possible non-empty subsets (2^k − 1).
    sampled : bool
        `True` if subsets were randomly sampled (n_possible > max_subsets).
    k : int
        Number of studies.
    method : str
        Pooling method used.
    measure : str
        Effect-size measure code.
    original : MetaResult
        Full-data pooled result.
    """

    def __init__(
        self,
        *,
        estimates: NDArray[_F64],
        i2s: NDArray[_F64],
        subset_sizes: NDArray[_F64],
        n_subsets: int,
        n_possible: int,
        sampled: bool,
        k: int,
        method: str,
        measure: str,
        original: MetaResult,
    ) -> None:
        self.estimates = estimates
        self.i2s = i2s
        self.subset_sizes = subset_sizes
        self.n_subsets = n_subsets
        self.n_possible = n_possible
        self.sampled = sampled
        self.k = k
        self.method = method
        self.measure = measure
        self.original = original

    def plot(
        self,
        *,
        back_transform: bool | None = None,
        width: int = 500,
        height: int = 400,
    ) -> Any:
        """Render the GOSH scatter plot.

        Parameters
        ----------
        back_transform : bool, optional
            Exponentiate x for log-scale measures. Defaults to `True` for
            `OR`, `RR`, `PLO`, `IRR`, `IR`.
        width : int
            Chart width in pixels. Default 500.
        height : int
            Chart height in pixels. Default 400.

        Returns
        -------
        altair.Chart
        """
        from glassdelta._render_gt import gosh_plot

        return gosh_plot(self, back_transform=back_transform, width=width, height=height)

    def _columns(self) -> dict[str, Any]:
        return {"estimate": self.estimates, "i2": self.i2s, "k": self.subset_sizes}

    def _summary(self, fmt: _Format, back_transform: bool) -> Summary:
        subsets = [
            ("Fitted", fmt.count(self.n_subsets)),
            ("Possible", fmt.count(self.n_possible)),
            ("Selection", "random sample" if self.sampled else "all"),
        ]
        estimates = [
            ("Mean", fmt.num(self.estimates.mean())),
            ("Minimum", fmt.num(self.estimates.min())),
            ("Maximum", fmt.num(self.estimates.max())),
        ]
        i2s = [
            ("Mean", fmt.pct(self.i2s.mean())),
            ("Minimum", fmt.pct(self.i2s.min())),
            ("Maximum", fmt.pct(self.i2s.max())),
        ]
        return Summary(
            "GOSH analysis",
            subtitle=[f"method = {self.method}, k = {self.k}"],
            sections=[("Subsets", subsets), ("Estimate", estimates), ("I²", i2s)],
        )

    def __repr__(self) -> str:
        subset_note = "exhaustive" if not self.sampled else "sampled"
        return (
            f"GoshResult(method={self.method!r}, k={self.k}, "
            f"subsets={self.n_subsets}/{self.n_possible} [{subset_note}])\n"
            f"  estimate: mean={float(self.estimates.mean()):.4f}, "
            f"range=[{float(self.estimates.min()):.4f}, {float(self.estimates.max()):.4f}]\n"
            f"  I²: mean={float(self.i2s.mean()):.1f}%, "
            f"range=[{float(self.i2s.min()):.1f}%, {float(self.i2s.max()):.1f}%]"
        )


def gosh(
    result: MetaResult,
    *,
    max_subsets: int = 10_000,
    seed: int = 23,
) -> GoshResult:
    """Run a GOSH (Generating Optimal Subsets Homogeneity) analysis.

    Fits the pooled model on every possible non-empty subset of the k studies
    (or a random sample of `max_subsets` subsets when 2^k − 1 > `max_subsets`)
    and returns the distribution of pooled estimates and I² values. The
    resulting scatter reveals whether the overall estimate is stable across
    different study combinations and flags subsets that drive heterogeneity.

    Parameters
    ----------
    result : MetaResult
        Pooled result from `meta()`; provides the studies and the pooling method (a GOSH
        analysis has no test or CI, so `conf_level` and `hartung_knapp` play
        no part).
    max_subsets : int
        Maximum number of subsets to evaluate (at least 2). When 2^k − 1 ≤
        `max_subsets` all subsets are used; otherwise `max_subsets` random
        subsets are drawn as metafor's `gosh()` draws them: each study is
        included with probability 1/2, conditional on the subset not being
        empty. Default 10 000 (metafor's is 10^6, more points than an
        interactive plot can draw).
    seed : int
        Random seed for reproducible sampling. Default 23.

    Returns
    -------
    GoshResult

    Raises
    ------
    ValueError
        If k < 2 or `max_subsets` < 2.

    Notes
    -----
    Random-effects estimators (REML, ML, PM, EB, SJ) require a numerical
    optimisation per subset and can be slow for large `max_subsets` or large
    k. DL and FE methods are fast (closed-form).

    Examples
    --------
    ```{python}
    import pandas as pd
    import glassdelta as gd

    bcg = pd.DataFrame({
        "tpos": [4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27],
        "tneg": [119, 300, 228, 13536, 5036, 1361, 2537, 87886, 7470, 1699, 50448, 2493, 16886],
        "cpos": [11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29],
        "cneg": [128, 274, 209, 12619, 5761, 1079, 619, 87892, 7232, 1600, 27197, 2338, 17825],
    })
    es = gd.effect_size(bcg, measure="OR", ai="tpos", bi="tneg", ci="cpos", di="cneg")
    m = gd.meta(es, method="DL")
    gr = gd.gosh(m)
    gr
    ```
    """
    es = _check_meta_result(result, "gosh").es
    k = es.k
    yi = es.yi
    vi = es.vi
    method = result.method
    if k < 2:
        raise ValueError(f"gosh() needs at least 2 studies; got {k}.")
    if max_subsets < 2:
        raise ValueError(f"`max_subsets` must be at least 2; got {max_subsets}.")

    n_possible = (1 << k) - 1

    if n_possible <= max_subsets:
        subsets = [[i for i in range(k) if mask & (1 << i)] for mask in range(1, 1 << k)]
        sampled = False
    else:
        # As metafor: the subset size is Binomial(k, 1/2) truncated to ≥ 1, and the studies are a
        # random subset of that size, so each study is in with probability 1/2.
        rng = np.random.default_rng(seed)
        sizes = np.arange(1, k + 1)
        probs = binom.pmf(sizes, k, 0.5)
        drawn = rng.choice(sizes, size=max_subsets, p=probs / probs.sum())
        subsets = [sorted(rng.choice(k, size=int(m), replace=False).tolist()) for m in drawn]
        sampled = True

    estimates_list: list[float] = []
    i2s_list: list[float] = []
    sizes_list: list[int] = []

    for idx in subsets:
        mu_s, i2_s, k_s = _compute_gosh_subset(yi, vi, idx, method)
        estimates_list.append(mu_s)
        i2s_list.append(i2_s)
        sizes_list.append(k_s)

    return GoshResult(
        estimates=np.array(estimates_list, dtype=np.float64),
        i2s=np.array(i2s_list, dtype=np.float64),
        subset_sizes=np.array(sizes_list, dtype=np.float64),
        n_subsets=len(subsets),
        n_possible=n_possible,
        sampled=sampled,
        k=k,
        method=method,
        measure=es.measure,
        original=result,
    )


# ── Fail-safe N ───────────────────────────────────────────────────────────────


def _round_fsn(n: float) -> int | float:
    """Round a fail-safe N up to a whole number of studies, as metafor's `fsn()` does: values
    within √eps of an integer are rounded to it, and `inf` is kept."""
    if not np.isfinite(n):
        return float(n)
    if abs(n - round(n)) >= np.sqrt(np.finfo(float).eps):
        return int(np.ceil(n))
    return int(round(n))


class FailsafeResult(Result):
    """Results of the Rosenthal, Orwin and Rosenberg fail-safe N calculations.

    Attributes
    ----------
    n_rosenthal : int
        Rosenthal's fail-safe N: the number of studies with z = 0 that would make the Stouffer
        combined test of all studies non-significant at one-sided level `alpha`.
    rosenthal_pval : float
        One-sided p-value of the Stouffer test |Σz_i| / √k of the observed studies.
    n_orwin : int or float
        Orwin's fail-safe N: the number of studies with effect `d_missing` that would bring the
        mean effect down to `d_target`. `inf` if the target can't be reached.
    orwin_estimate : float
        The mean effect that Orwin's N starts from: inverse-variance weighted, or unweighted
        if `weighted=False`.
    d_target : float
        Orwin's target effect, with the sign of `orwin_estimate`.
    d_missing : float
        Effect size assumed for the missing studies in Orwin's N.
    weighted : bool
        Whether Orwin's mean is inverse-variance weighted.
    n_rosenberg : int
        Rosenberg's fail-safe N: the number of studies with effect 0 and average weight that
        would make the fixed-effect z test non-significant at two-sided level `alpha`.
    rosenberg_pval : float
        Two-sided p-value of the fixed-effect z test of the observed studies.
    k : int
        Number of studies.
    alpha : float
        Significance level of Rosenthal's (one-sided) and Rosenberg's (two-sided) N.
    measure : str
        Effect-size measure code.
    original : MetaResult or None
        The `result` passed to `failsafe()`, if any.
    """

    def __init__(
        self,
        *,
        n_rosenthal: int,
        rosenthal_pval: float,
        n_orwin: int | float,
        orwin_estimate: float,
        d_target: float,
        d_missing: float,
        weighted: bool,
        n_rosenberg: int,
        rosenberg_pval: float,
        k: int,
        alpha: float,
        measure: str,
        original: MetaResult | None,
    ) -> None:
        self.n_rosenthal = n_rosenthal
        self.rosenthal_pval = rosenthal_pval
        self.n_orwin = n_orwin
        self.orwin_estimate = orwin_estimate
        self.d_target = d_target
        self.d_missing = d_missing
        self.weighted = weighted
        self.n_rosenberg = n_rosenberg
        self.rosenberg_pval = rosenberg_pval
        self.k = k
        self.alpha = alpha
        self.measure = measure
        self.original = original

    def _columns(self) -> dict[str, Any]:
        return _row(
            n_rosenthal=self.n_rosenthal,
            rosenthal_pval=self.rosenthal_pval,
            n_orwin=self.n_orwin,
            orwin_estimate=self.orwin_estimate,
            d_target=self.d_target,
            d_missing=self.d_missing,
            weighted=self.weighted,
            n_rosenberg=self.n_rosenberg,
            rosenberg_pval=self.rosenberg_pval,
            k=self.k,
            alpha=self.alpha,
            measure=self.measure,
        )

    def _summary(self, fmt: _Format, back_transform: bool) -> Summary:
        mean = "Weighted" if self.weighted else "Unweighted"
        sections = [
            (
                "Rosenthal",
                [
                    ("N", fmt.count(self.n_rosenthal)),
                    ("p-value (Stouffer, one-sided)", fmt.p(self.rosenthal_pval)),
                ],
            ),
            (
                "Orwin",
                [
                    ("N", fmt.count(self.n_orwin)),
                    (f"{mean} mean effect", fmt.num(self.orwin_estimate)),
                    ("Target effect", fmt.num(self.d_target)),
                    ("Missing studies' effect", fmt.num(self.d_missing)),
                ],
            ),
            (
                "Rosenberg",
                [
                    ("N", fmt.count(self.n_rosenberg)),
                    ("p-value (fixed-effect z, two-sided)", fmt.p(self.rosenberg_pval)),
                ],
            ),
        ]
        return Summary(
            "Fail-safe N", subtitle=[f"k = {self.k}, α = {self.alpha:g}"], sections=sections
        )

    def __repr__(self) -> str:
        def fmt_n(n: int | float) -> str:
            return "inf" if not np.isfinite(n) else f"{int(n):,}"

        def fmt_p(p: float) -> str:
            return f"{p:.4f}" if p >= 0.0001 else "<0.0001"

        mean = "weighted" if self.weighted else "unweighted"
        return (
            f"FailsafeResult(k={self.k}, alpha={self.alpha})\n"
            f"  Rosenthal's N = {fmt_n(self.n_rosenthal)}  "
            f"(Stouffer test, one-sided p={fmt_p(self.rosenthal_pval)})\n"
            f"  Orwin's N     = {fmt_n(self.n_orwin)}  "
            f"({mean} mean {self.orwin_estimate:.4f} to target {self.d_target:.4f}; "
            f"missing studies' effect = {self.d_missing:.4f})\n"
            f"  Rosenberg's N = {fmt_n(self.n_rosenberg)}  "
            f"(fixed-effect z test, two-sided p={fmt_p(self.rosenberg_pval)})"
        )


def failsafe(
    x: EffectSizeResult | MetaResult,
    *,
    alpha: float = 0.05,
    d_target: float | None = None,
    d_missing: float = 0.0,
    weighted: bool = True,
) -> FailsafeResult:
    """Compute the Rosenthal, Orwin and Rosenberg fail-safe N statistics.

    Each statistic asks how many unpublished studies with null or trivial results would have to
    exist to overturn the finding. They follow `fsn()` in the R package metafor (types
    `"Rosenthal"`, `"Orwin"` and `"Rosenberg"`) and match it numerically.

    Parameters
    ----------
    x : EffectSizeResult or MetaResult
        Effect sizes from `effect_size()`, or a pooled result from `meta()`. All three statistics
        are computed from the effect sizes alone, as in metafor; a pooled result is only stored
        on the returned object.
    alpha : float
        Significance level. Default 0.05. Rosenthal's N uses it one-sided, and Rosenberg's N
        two-sided, as in metafor.
    d_target : float, optional
        Orwin's target effect. Defaults to half of Orwin's mean effect. Its sign is taken from
        that mean, so only its magnitude matters.
    d_missing : float
        Effect size of the missing studies in Orwin's N. Default 0.0. metafor's `fsn()` has
        no such option and always uses 0.
    weighted : bool
        Whether Orwin's N starts from the inverse-variance weighted mean (default, as in
        metafor) or from the unweighted mean (Orwin's original formulation).

    Returns
    -------
    FailsafeResult

    Raises
    ------
    ValueError
        If there are fewer than two studies, the inputs are not finite, a sampling variance is
        not positive, `alpha` is not in (0, 1), or `d_target` or `d_missing` is not finite.

    Notes
    -----
    With z_i = y_i / √v_i, Rosenthal's N is (Σz_i)² / z_α² − k, where z_α is the one-sided
    critical value.

    Orwin's N is k(ȳ − d_target) / (d_target − d_missing), where ȳ is the mean effect. It
    assumes the missing studies have the average weight. It is 0 when |ȳ| is already at or
    below |d_target|. It is `inf` unless `d_missing` lies past the target (further from ȳ than
    the target is), because no number of such studies can reach it; a target of 0 with null
    missing studies is an example.

    Rosenberg's N, ((Σw_i y_i / z_{α/2})² − Σw_i) · k / Σw_i, adds studies with effect 0 and
    average weight w = 1/v to the fixed-effect model.

    Every N is rounded up to a whole number of studies. None of them corrects the pooled
    estimate; for that, see `trimfill()` or `selection_model()`.

    Examples
    --------
    ```{python}
    import pandas as pd
    import glassdelta as gd

    bcg = pd.DataFrame({
        "tpos": [4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27],
        "tneg": [119, 300, 228, 13536, 5036, 1361, 2537, 87886, 7470, 1699, 50448, 2493, 16886],
        "cpos": [11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29],
        "cneg": [128, 274, 209, 12619, 5761, 1079, 619, 87892, 7232, 1600, 27197, 2338, 17825],
    })
    es = gd.effect_size(bcg, measure="OR", ai="tpos", bi="tneg", ci="cpos", di="cneg")
    gd.failsafe(es)
    ```
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("`alpha` must be in (0, 1).")
    if d_target is not None and not np.isfinite(d_target):
        raise ValueError("`d_target` must be finite.")
    if not np.isfinite(d_missing):
        raise ValueError("`d_missing` must be finite.")
    es, result = _es_or_result(x, "failsafe")
    yi = np.asarray(es.yi, dtype=float)
    vi = np.asarray(es.vi, dtype=float)
    k = len(yi)
    if k < 2:
        raise ValueError("failsafe() needs at least two studies.")

    # Rosenthal: Stouffer's combined z, one-sided.
    sum_z = float(np.sum(yi / np.sqrt(vi)))
    z_alpha = float(norm.isf(alpha))
    rosenthal_pval = float(norm.sf(abs(sum_z) / np.sqrt(k)))
    n_rosenthal = int(_round_fsn(max(0.0, sum_z**2 / z_alpha**2 - k)))

    # Orwin: the mean effect, diluted by studies with effect d_missing and the average weight.
    w = 1.0 / vi
    w_orwin = w if weighted else np.ones(k)
    est = float(np.sum(w_orwin * yi) / np.sum(w_orwin))
    target = est / 2.0 if d_target is None else float(d_target)
    if target != 0.0 and np.sign(target) != np.sign(est):
        target = -target
    if abs(est) <= abs(target):
        n_orwin: int | float = 0
    elif (target - d_missing) * np.sign(est) <= 0.0:
        n_orwin = float("inf")
    else:
        n_orwin = _round_fsn(k * (est - target) / (target - d_missing))

    # Rosenberg: the fixed-effect z test, two-sided.
    sum_w = float(np.sum(w))
    sum_wy = float(np.sum(w * yi))
    rosenberg_pval = float(2.0 * norm.sf(abs(sum_wy) / np.sqrt(sum_w)))
    z_half = float(norm.isf(alpha / 2.0))
    n_rosenberg = int(_round_fsn(max(0.0, ((sum_wy / z_half) ** 2 - sum_w) * k / sum_w)))

    result = FailsafeResult(
        n_rosenthal=n_rosenthal,
        rosenthal_pval=rosenthal_pval,
        n_orwin=n_orwin,
        orwin_estimate=est,
        d_target=target,
        d_missing=float(d_missing),
        weighted=weighted,
        n_rosenberg=n_rosenberg,
        rosenberg_pval=rosenberg_pval,
        k=k,
        alpha=alpha,
        measure=es.measure,
        original=result,
    )
    return _with_backend(result, x)


# ── 3-level meta-analysis ─────────────────────────────────────────────────────


def _meta3_blocks(
    yi: NDArray[_F64],
    vi: NDArray[_F64],
    groups: list[NDArray[np.intp]],
    tau2_b: float,
    tau2_w: float,
) -> tuple[list[NDArray[_F64]], float, float, list[NDArray[_F64]], float]:
    """Per-cluster inverses of M = diag(vᵢ + τ²_w) + τ²_b·J and the GLS fit of μ.

    Returns the inverse blocks, Σ 1ᵀM⁻¹1, μ̂, the blocks of M⁻¹(y − μ̂) and log det M.
    """
    m_inv: list[NDArray[_F64]] = []
    log_det = 0.0
    sw = 0.0
    swy = 0.0
    for idx in groups:
        block = np.diag(vi[idx] + tau2_w) + tau2_b
        inv = np.linalg.inv(block)
        log_det += float(np.linalg.slogdet(block)[1])
        u = inv.sum(axis=1)
        sw += float(u.sum())
        swy += float(u @ yi[idx])
        m_inv.append(inv)
    mu = swy / sw
    resid = [inv @ (yi[idx] - mu) for inv, idx in zip(m_inv, groups, strict=True)]
    return m_inv, sw, mu, resid, log_det


def _meta3_loglik(
    yi: NDArray[_F64],
    vi: NDArray[_F64],
    groups: list[NDArray[np.intp]],
    theta: NDArray[_F64],
    reml: bool,
) -> float:
    """(Restricted) log-likelihood of the 3-level model at θ = (τ²_b, τ²_w), up to a constant."""
    _, sw, mu, resid, log_det = _meta3_blocks(yi, vi, groups, float(theta[0]), float(theta[1]))
    rss = sum(float((yi[idx] - mu) @ q) for idx, q in zip(groups, resid, strict=True))
    ll = -0.5 * (log_det + rss)
    return ll - 0.5 * float(np.log(sw)) if reml else ll


def _meta3_fit(
    yi: NDArray[_F64],
    vi: NDArray[_F64],
    groups: list[NDArray[np.intp]],
    reml: bool,
    fixed: tuple[bool, bool],
    maxiter: int = 1000,
) -> tuple[NDArray[_F64], bool]:
    """REML/ML estimates of θ = (τ²_b, τ²_w) by Fisher scoring, projected onto θ ≥ 0.

    A component at 0 whose score points below 0 is held there. `fixed` holds a component at 0
    when it is not identified (one cluster, or one effect size per cluster).
    """
    start = max(float(np.var(yi, ddof=1)) - float(np.mean(vi)), 0.1 * float(np.var(yi, ddof=1)))
    theta = np.array([0.0 if fixed[0] else start / 2, 0.0 if fixed[1] else start / 2])
    ll = _meta3_loglik(yi, vi, groups, theta, reml)
    for _ in range(maxiter):
        m_inv, sw, _, resid, _ = _meta3_blocks(yi, vi, groups, float(theta[0]), float(theta[1]))
        s = np.array([float(b.sum()) for b in m_inv])  # 1ᵀM_j⁻¹1
        u = [b.sum(axis=1) for b in m_inv]  # M_j⁻¹1
        uu = np.array([float(x @ x) for x in u])
        # tr(M⁻¹D), u'Du and the information terms for D_b = J (block ones) and D_w = I.
        tr_b, tr_w = float(s.sum()), float(sum(np.trace(b) for b in m_inv))
        info = 0.5 * np.array(
            [
                [float(np.sum(s**2)), float(uu.sum())],
                [float(uu.sum()), float(sum(np.sum(b * b) for b in m_inv))],
            ]
        )
        if reml:
            ud = np.array([float(np.sum(s**2)), float(uu.sum())])  # u'D_b u, u'D_w u
            cross = np.array(
                [
                    [float(np.sum(s**3)), float(np.sum(s * uu))],
                    [
                        float(np.sum(s * uu)),
                        float(sum(float(x @ b @ x) for x, b in zip(u, m_inv, strict=True))),
                    ],
                ]
            )
            info += 0.5 * (-2.0 * cross / sw + np.outer(ud, ud) / sw**2)
            tr_b -= ud[0] / sw
            tr_w -= ud[1] / sw
        score = np.array(
            [
                -0.5 * tr_b + 0.5 * sum(float(q.sum()) ** 2 for q in resid),
                -0.5 * tr_w + 0.5 * sum(float(q @ q) for q in resid),
            ]
        )
        free = np.array([not fixed[j] and (theta[j] > 0.0 or score[j] > 0.0) for j in range(2)])
        if not free.any():
            return theta, True
        step = np.zeros(2)
        step[free] = np.linalg.solve(info[np.ix_(free, free)], score[free])
        new = np.maximum(theta + step, 0.0)
        new_ll = _meta3_loglik(yi, vi, groups, new, reml)
        halvings = 0
        while new_ll < ll - 1e-12 * abs(ll) and halvings < 50:
            step /= 2.0
            new = np.maximum(theta + step, 0.0)
            new_ll = _meta3_loglik(yi, vi, groups, new, reml)
            halvings += 1
        change = float(np.max(np.abs(new - theta)))
        theta, ll = new, new_ll
        if change <= 1e-12 * max(1.0, float(np.max(theta))):
            return theta, True
    return theta, False


class Meta3Result(Result):
    """Results of a 3-level (multilevel) meta-analysis.

    Attributes
    ----------
    estimate : float
        Pooled estimate (μ̂) on the effect-size scale.
    se : float
        Standard error of the pooled estimate (scaled under Hartung-Knapp).
    ci_low : float
        Lower confidence-interval bound.
    ci_high : float
        Upper confidence-interval bound.
    zval : float
        Test statistic for μ = 0: z, or t on k − 1 df under Hartung-Knapp.
    pval : float
        Two-sided p-value of `zval`.
    tau2_within : float
        Within-cluster variance (τ²_w).
    tau2_between : float
        Between-cluster variance (τ²_b).
    i2_within : float
        Share of the total variance due to within-cluster heterogeneity (%).
    i2_between : float
        Share of the total variance due to between-cluster heterogeneity (%).
    q : float
        Cochran's Q test for heterogeneity (fixed-effects weights), as in metafor.
    q_df : int
        Degrees of freedom for Q (k − 1).
    q_pval : float
        p-value for Q.
    k : int
        Total number of effect sizes.
    n_clusters : int
        Number of clusters.
    method : str
        Estimation method (`'REML'` or `'ML'`).
    hartung_knapp : bool
        Whether the Hartung-Knapp adjustment was applied.
    measure : str
        Effect-size measure code.
    conf_level : float
        Confidence level used.
    converged : bool
        Whether the variance components converged.
    """

    def __init__(
        self,
        *,
        estimate: float,
        se: float,
        ci_low: float,
        ci_high: float,
        zval: float,
        pval: float,
        tau2_within: float,
        tau2_between: float,
        i2_within: float,
        i2_between: float,
        q: float,
        q_df: int,
        q_pval: float,
        k: int,
        n_clusters: int,
        method: str,
        hartung_knapp: bool,
        measure: str,
        conf_level: float,
        converged: bool,
    ) -> None:
        self.estimate = estimate
        self.se = se
        self.ci_low = ci_low
        self.ci_high = ci_high
        self.zval = zval
        self.pval = pval
        self.tau2_within = tau2_within
        self.tau2_between = tau2_between
        self.i2_within = i2_within
        self.i2_between = i2_between
        self.q = q
        self.q_df = q_df
        self.q_pval = q_pval
        self.k = k
        self.n_clusters = n_clusters
        self.method = method
        self.hartung_knapp = hartung_knapp
        self.measure = measure
        self.conf_level = conf_level
        self.converged = converged

    def _columns(self) -> dict[str, Any]:
        return _row(
            estimate=self.estimate,
            se=self.se,
            zval=self.zval,
            pval=self.pval,
            ci_low=self.ci_low,
            ci_high=self.ci_high,
            tau2_within=self.tau2_within,
            tau2_between=self.tau2_between,
            i2_within=self.i2_within,
            i2_between=self.i2_between,
            q=self.q,
            q_df=self.q_df,
            q_pval=self.q_pval,
            k=self.k,
            n_clusters=self.n_clusters,
            method=self.method,
            measure=self.measure,
            conf_level=self.conf_level,
            hartung_knapp=self.hartung_knapp,
            converged=self.converged,
        )

    def _summary(self, fmt: _Format, back_transform: bool) -> Summary:
        method = f"{self.method} (Hartung-Knapp)" if self.hartung_knapp else self.method
        pooled = [
            ("Method", method),
            ("k (effect sizes)", str(self.k)),
            ("Clusters", str(self.n_clusters)),
        ]
        pooled += _estimate_rows(
            fmt,
            self.measure,
            self.estimate,
            self.ci_low,
            self.ci_high,
            self.conf_level,
            back_transform,
        )
        stat = f"t({self.k - 1})" if self.hartung_knapp else "z"
        pooled += [
            ("SE", fmt.num(self.se)),
            (stat, fmt.num(self.zval)),
            ("p-value", fmt.p(self.pval)),
        ]
        heterogeneity = [
            ("Q", fmt.num(self.q)),
            ("df", str(self.q_df)),
            ("p(Q)", fmt.p(self.q_pval)),
            ("τ² (within clusters)", fmt.num(self.tau2_within)),
            ("τ² (between clusters)", fmt.num(self.tau2_between)),
            ("I² (within clusters)", fmt.pct(self.i2_within)),
            ("I² (between clusters)", fmt.pct(self.i2_between)),
        ]
        notes = [] if self.converged else ["The optimizer did not converge."]
        return Summary(
            "Three-level meta-analysis",
            subtitle=[f"measure = {self.measure}"],
            sections=[("Pooled estimate", pooled), ("Heterogeneity", heterogeneity)],
            notes=notes,
        )

    def __repr__(self) -> str:
        pct = int(self.conf_level * 100)
        conv = "" if self.converged else " [did not converge]"
        hk = ", HK" if self.hartung_knapp else ""
        stat = f"t({self.k - 1})" if self.hartung_knapp else "z"
        p_str = "< 0.0001" if self.pval < 0.0001 else f"{self.pval:.4f}"
        q_p_str = "< 0.0001" if self.q_pval < 0.0001 else f"{self.q_pval:.4f}"
        return (
            f"Meta3Result(method={self.method!r}{hk}, k={self.k}, "
            f"clusters={self.n_clusters}){conv}\n"
            f"  estimate = {self.estimate:.4f}  "
            f"{pct}% CI [{self.ci_low:.4f}, {self.ci_high:.4f}]\n"
            f"  {stat} = {self.zval:.4f}  p = {p_str}\n"
            f"  τ²_within = {self.tau2_within:.4f}  "
            f"τ²_between = {self.tau2_between:.4f}\n"
            f"  I²_within = {self.i2_within:.1f}%  "
            f"I²_between = {self.i2_between:.1f}%\n"
            f"  Q({self.q_df}) = {self.q:.4f}  p(Q) = {q_p_str}"
        )


def meta3(
    es: EffectSizeResult,
    cluster: Any,
    *,
    method: str = "REML",
    conf_level: float = 0.95,
    hartung_knapp: bool = False,
) -> Meta3Result:
    """Fit a 3-level (multilevel) meta-analysis model.

    The 3-level model extends standard random-effects meta-analysis to handle
    clustered data, such as multiple outcomes reported per study or studies
    nested within research groups. It partitions heterogeneity into
    within-cluster (τ²_w) and between-cluster (τ²_b) components. It is the
    model of metafor's `rma.mv(yi, vi, random = ~ 1 | cluster/effect)`.

    Parameters
    ----------
    es : EffectSizeResult
        Effect sizes and sampling variances from `effect_size()`.
    cluster : array-like
        Cluster membership labels, one per effect size (same order as `es`).
        Can be strings or integers.
    method : str
        Estimation method. `'REML'` (default) or `'ML'`.
    conf_level : float
        Confidence level for the pooled estimate CI. Default 0.95.
    hartung_knapp : bool
        Apply the Hartung-Knapp adjustment, as metafor's `test="knha"`: the standard error is
        scaled by √(RSS/(k − 1)), where RSS is the weighted residual sum of squares of the fitted
        model, and the test and CI use t on k − 1 df. Default `False`.

    Returns
    -------
    Meta3Result

    Notes
    -----
    The variance components are estimated by Fisher scoring on the (restricted)
    log-likelihood, constrained to be ≥ 0, so a component can be exactly zero.
    With a single cluster τ²_b is not identified and is set to 0; with one
    effect size per cluster τ²_w is set to 0. The I² values are Viechtbauer's
    multilevel I²: each component's share of the components plus the typical
    sampling variance (k − 1)/tr(P), where P = W − W1(1ᵀW1)⁻¹1ᵀW and W = diag(1/vᵢ).

    Examples
    --------
    ```{python}
    import pandas as pd
    import glassdelta as gd

    dat = pd.DataFrame({
        "yi":      [-0.33, -0.55, 0.40, -0.60, -0.12, -0.60, -0.25,
                    -0.76, -0.17, -0.22, -0.30, -0.14, -0.45],
        "vi":      [ 0.05,  0.08, 0.09,  0.07,  0.10,  0.09,  0.12,
                     0.08,  0.06,  0.05,  0.07,  0.09,  0.10],
        "cluster": [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 5, 5],
    })
    es = gd.EffectSizeResult(
        yi=dat["yi"].to_numpy(),
        vi=dat["vi"].to_numpy(),
        measure="SMD",
    )
    gd.meta3(es, cluster=dat["cluster"])
    ```
    """
    method = _check_choice("method", method, ("REML", "ML"))
    _check_conf_level(conf_level)
    cluster_arr = np.asarray(cluster)
    if len(cluster_arr) != es.k:
        raise ValueError(
            f"`cluster` needs one label per effect size ({es.k}); got {len(cluster_arr)}."
        )
    es, keep = _omit_missing(es, "meta3")
    cluster_arr = _keep_rows(cluster_arr, keep)
    yi = np.asarray(es.yi, dtype=np.float64)
    vi = np.asarray(es.vi, dtype=np.float64)
    k = es.k
    if k < 2:
        raise ValueError(f"meta3() needs at least 2 effect sizes; got {k}.")

    _, cluster_ids = np.unique(cluster_arr, return_inverse=True)
    groups = [np.flatnonzero(cluster_ids == j) for j in range(int(cluster_ids.max()) + 1)]
    n_clusters = len(groups)

    theta, converged = _meta3_fit(
        yi, vi, groups, method == "REML", fixed=(n_clusters == 1, n_clusters == k)
    )
    if not converged:
        warnings.warn(
            f"Fisher scoring for the {method} variance components did not converge; treat the "
            "results with caution.",
            RuntimeWarning,
            stacklevel=2,
        )
    tau2_b, tau2_w = float(theta[0]), float(theta[1])
    _, sw, mu, resid, _ = _meta3_blocks(yi, vi, groups, tau2_b, tau2_w)
    se = 1.0 / np.sqrt(sw)

    if hartung_knapp:
        rss = sum(float((yi[idx] - mu) @ q) for idx, q in zip(groups, resid, strict=True))
        s2w = 0.0 if rss <= np.finfo(float).eps else rss / (k - 1)
        se = se * np.sqrt(s2w)
        crit = float(t_dist.ppf((1.0 + conf_level) / 2.0, df=k - 1))
    else:
        crit = float(norm.ppf((1.0 + conf_level) / 2.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        zval = float(mu / se)
    if hartung_knapp:
        pval = float(2.0 * t_dist.sf(abs(zval), df=k - 1))
    else:
        pval = float(2.0 * norm.sf(abs(zval)))

    wi_fe = 1.0 / vi
    mu_fe = float(np.sum(wi_fe * yi) / np.sum(wi_fe))
    q_stat = float(np.sum(wi_fe * (yi - mu_fe) ** 2))
    q_df = k - 1
    q_pval = float(chi2.sf(q_stat, df=q_df)) if q_df > 0 else 1.0
    # Viechtbauer's multilevel I²: the typical sampling variance is (k − 1)/tr(P).
    tr_p = _tr_p1(wi_fe)
    denom = tau2_w + tau2_b + (k - 1) / tr_p
    i2_within = 100.0 * tau2_w / denom
    i2_between = 100.0 * tau2_b / denom

    result = Meta3Result(
        estimate=float(mu),
        se=float(se),
        ci_low=float(mu - crit * se),
        ci_high=float(mu + crit * se),
        zval=zval,
        pval=pval,
        tau2_within=tau2_w,
        tau2_between=tau2_b,
        i2_within=float(i2_within),
        i2_between=float(i2_between),
        q=q_stat,
        q_df=q_df,
        q_pval=q_pval,
        k=k,
        n_clusters=n_clusters,
        method=method,
        hartung_knapp=hartung_knapp,
        measure=es.measure,
        conf_level=conf_level,
        converged=converged,
    )
    return _with_backend(result, es)


# ── Selection model (step function) ───────────────────────────────────────────

_SEL_ALTERNATIVES = ("greater", "less", "two.sided")
_SEL_DELTA_MAX = 100.0  # metafor's default upper bound for the step-function weights


def _sel_pvalues(yi: NDArray[_F64], vi: NDArray[_F64], alternative: str) -> NDArray[_F64]:
    """P-values of the individual studies, one- or two-sided, as in metafor `selmodel()`."""
    zi = yi / np.sqrt(vi)
    if alternative == "two.sided":
        return 2.0 * norm.sf(np.abs(zi))
    if alternative == "less":
        return norm.cdf(zi)
    return norm.sf(zi)


def _sel_ranges(
    vi: NDArray[_F64], steps: NDArray[_F64], alternative: str
) -> tuple[NDArray[_F64], NDArray[_F64]]:
    """Effect-size ranges whose p-values fall in each interval `(steps[j-1], steps[j]]`.

    Returns `(lo, hi)`, each of shape `(r, k, len(steps))`. Interval `j` of study `i` is the union
    over the first axis of `[lo, hi]`: one range for one-sided p-values, two for two-sided ones.
    """
    sd = np.sqrt(vi)[:, None]
    s_hi = steps[None, :]
    s_lo = np.concatenate([[0.0], steps[:-1]])[None, :]
    if alternative == "greater":
        return (sd * norm.isf(s_hi))[None], (sd * norm.isf(s_lo))[None]
    if alternative == "less":
        return (sd * norm.ppf(s_lo))[None], (sd * norm.ppf(s_hi))[None]
    a_lo, a_hi = sd * norm.isf(s_hi / 2.0), sd * norm.isf(s_lo / 2.0)
    return np.stack([a_lo, -a_hi]), np.stack([a_hi, -a_lo])


def _norm_mass(ua: NDArray[_F64], ub: NDArray[_F64]) -> NDArray[_F64]:
    """Φ(ub) − Φ(ua), taken in the upper tail when `ua > 0` to avoid cancellation."""
    return np.where(ua > 0.0, norm.sf(ua) - norm.sf(ub), norm.cdf(ub) - norm.cdf(ua))


def _sel_negll(
    x: NDArray[_F64],
    yi: NDArray[_F64],
    vi: NDArray[_F64],
    lo: NDArray[_F64],
    hi: NDArray[_F64],
    grp: NDArray[np.intp],
    counts: NDArray[np.intp],
    tau2_fixed: float | None,
) -> tuple[float, NDArray[_F64]]:
    """Negative log-likelihood of the step-function selection model, and its gradient.

    `x` is `(mu, tau2, delta_2, ..., delta_n)`, without `tau2` when `tau2_fixed` is given; the
    weight of the first interval is fixed at 1. The likelihood is metafor's
    `.selmodel.ll.stepfun`: study `i`, whose p-value falls in interval `g_i`, contributes
    `log(delta[g_i]) + log N(y_i; mu, v_i + tau2) - log(A_i)`, where `A_i` is the sum over
    intervals of `delta_j` times the probability that the study's p-value falls in interval `j`.
    """
    mu = float(x[0])
    if tau2_fixed is None:
        tau2, delta_free = float(x[1]), x[2:]
    else:
        tau2, delta_free = tau2_fixed, x[1:]
    delta = np.concatenate([[1.0], delta_free])
    s2 = vi + tau2
    s = np.sqrt(s2)[:, None]
    ua = (lo - mu) / s
    ub = (hi - mu) / s
    prob = _norm_mass(ua, ub).sum(axis=0)  # (k, n): P(p-value of study i in interval j)
    a = prob @ delta
    r = yi - mu
    ll = float(
        np.sum(np.log(delta[grp]) - 0.5 * np.log(2.0 * np.pi * s2) - r**2 / (2.0 * s2) - np.log(a))
    )

    # d/dθ Φ((b − mu)/s): −φ/s for mu and −φ·u/(2s²) for tau2 (zero at infinite bounds).
    pa, pb = norm.pdf(ua), norm.pdf(ub)
    ua_f = np.where(np.isfinite(ua), ua, 0.0)
    ub_f = np.where(np.isfinite(ub), ub, 0.0)
    d_mu = ((pa - pb) / s).sum(axis=0) @ delta
    grad = [float(np.sum(r / s2 - d_mu / a))]
    if tau2_fixed is None:
        d_tau2 = ((pa * ua_f - pb * ub_f) / (2.0 * s**2)).sum(axis=0) @ delta
        grad.append(float(np.sum(-0.5 / s2 + r**2 / (2.0 * s2**2) - d_tau2 / a)))
    n_j = counts[1:].astype(float)
    g_delta = np.divide(n_j, delta_free, out=np.zeros_like(n_j), where=n_j > 0)
    g_delta -= (prob[:, 1:] / a[:, None]).sum(axis=0)
    return -ll, -np.concatenate([grad, g_delta])


def _sel_hessian(x: NDArray[_F64], free: NDArray[np.bool_], args: tuple) -> NDArray[_F64]:
    """Hessian of `_sel_negll` over the parameters in `free`, by central differences of the
    analytic gradient."""
    idx = np.flatnonzero(free)
    hess = np.empty((idx.size, idx.size))
    for col, i in enumerate(idx):
        h = 1e-6 * max(abs(float(x[i])), 1.0)
        xp, xm = x.copy(), x.copy()
        xp[i] += h
        xm[i] -= h
        hess[:, col] = (_sel_negll(xp, *args)[1][idx] - _sel_negll(xm, *args)[1][idx]) / (2.0 * h)
    return (hess + hess.T) / 2.0


def _sel_optimize(
    x0: NDArray[_F64], bounds: list, args: tuple
) -> tuple[NDArray[_F64], float, bool]:
    """Maximize the selection-model likelihood; returns `(x, loglik, converged)`."""
    from scipy.optimize import minimize

    res = minimize(
        _sel_negll,
        x0,
        args=args,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 10000, "ftol": 1e-15, "gtol": 1e-10},
    )
    x = np.asarray(res.x, dtype=float)
    # L-BFGS-B can stop on a failed line search once it is within rounding of the optimum, so
    # judge convergence by the projected gradient rather than by `res.success`.
    _, g = _sel_negll(x, *args)
    lower = np.array([-np.inf if b[0] is None else b[0] for b in bounds])
    upper = np.array([np.inf if b[1] is None else b[1] for b in bounds])
    pg = np.where(((x <= lower) & (g > 0)) | ((x >= upper) & (g < 0)), 0.0, g)
    converged = bool(res.success) or float(np.max(np.abs(pg))) < 1e-6
    return x, -float(res.fun), converged


def _norm_loglik(yi: NDArray[_F64], vi: NDArray[_F64], mu: float, tau2: float) -> float:
    """Log-likelihood of the normal random-effects model at `(mu, tau2)`."""
    s2 = vi + tau2
    return float(-0.5 * np.sum(np.log(2.0 * np.pi * s2) + (yi - mu) ** 2 / s2))


class SelectionResult(Result):
    """Results of the step-function selection model.

    Attributes
    ----------
    estimate : float
        Pooled estimate adjusted for selection (the MLE of μ under the selection model).
    se : float
        Standard error of the adjusted estimate.
    zval : float
        Wald z statistic for the adjusted estimate.
    pval : float
        Two-sided p-value for the adjusted estimate.
    ci_low : float
        Lower confidence-interval bound.
    ci_high : float
        Upper confidence-interval bound.
    tau2 : float
        Between-study variance under the selection model (0 for fixed-effects input).
    se_tau2 : float
        Standard error of `tau2`; `nan` when τ² is fixed or estimated as (nearly) zero.
    weights : ndarray
        Estimated selection weights, one per p-value interval. The first is fixed at 1; a weight
        below 1 means studies with p-values in that interval are less likely to be published
        than those in the first.
    weights_se : ndarray
        Standard errors of the weights (`nan` for the fixed first weight, and for weights
        estimated as (nearly) zero).
    weights_ci_low : ndarray
        Lower confidence bounds of the weights, truncated at 0.
    weights_ci_high : ndarray
        Upper confidence bounds of the weights, truncated at 100.
    weights_pval : ndarray
        Two-sided p-values of Wald tests that each weight equals 1.
    n_per_interval : ndarray
        Number of studies whose p-value falls in each interval.
    cuts : tuple of float
        Upper bounds of the p-value intervals; the last is 1.
    alternative : str
        Direction of the p-values used for selection: `"greater"`, `"less"` or `"two.sided"`.
    loglik : float
        Log-likelihood of the selection model.
    loglik0 : float
        Log-likelihood of the model without selection, fitted by ML.
    lrt : float
        Likelihood-ratio statistic for selection (all weights equal to 1).
    lrt_df : int
        Degrees of freedom of `lrt`.
    lrt_pval : float
        P-value of `lrt`.
    lrt_tau2 : float or None
        Likelihood-ratio statistic for τ² = 0 under the selection model; `None` for
        fixed-effects input.
    lrt_tau2_pval : float or None
        P-value of `lrt_tau2`.
    k : int
        Number of studies.
    measure : str
        Effect-size measure code.
    conf_level : float
        Confidence level.
    converged : bool
        Whether the optimizer converged.
    original : MetaResult
        The unadjusted pooled result passed in.
    """

    def __init__(
        self,
        *,
        estimate,
        se,
        zval,
        pval,
        ci_low,
        ci_high,
        tau2,
        se_tau2,
        weights,
        weights_se,
        weights_ci_low,
        weights_ci_high,
        weights_pval,
        n_per_interval,
        cuts,
        alternative,
        loglik,
        loglik0,
        lrt,
        lrt_df,
        lrt_pval,
        lrt_tau2,
        lrt_tau2_pval,
        k,
        measure,
        conf_level,
        converged,
        original,
    ):
        self.estimate = estimate
        self.se = se
        self.zval = zval
        self.pval = pval
        self.ci_low = ci_low
        self.ci_high = ci_high
        self.tau2 = tau2
        self.se_tau2 = se_tau2
        self.weights = weights
        self.weights_se = weights_se
        self.weights_ci_low = weights_ci_low
        self.weights_ci_high = weights_ci_high
        self.weights_pval = weights_pval
        self.n_per_interval = n_per_interval
        self.cuts = cuts
        self.alternative = alternative
        self.loglik = loglik
        self.loglik0 = loglik0
        self.lrt = lrt
        self.lrt_df = lrt_df
        self.lrt_pval = lrt_pval
        self.lrt_tau2 = lrt_tau2
        self.lrt_tau2_pval = lrt_tau2_pval
        self.k = k
        self.measure = measure
        self.conf_level = conf_level
        self.converged = converged
        self.original = original

    def _columns(self) -> dict[str, Any]:
        cuts = [float(c) for c in self.cuts]
        return {
            "p_low": [0.0, *cuts[:-1]],
            "p_high": cuts,
            "k": [int(n) for n in self.n_per_interval],
            "weight": self.weights,
            "se": self.weights_se,
            "ci_low": self.weights_ci_low,
            "ci_high": self.weights_ci_high,
            "pval": self.weights_pval,
        }

    def _summary(self, fmt: _Format, back_transform: bool) -> Summary:
        adjusted = [("Unadjusted estimate", fmt.num(self.original.estimate))]
        adjusted += _estimate_rows(
            fmt,
            self.measure,
            self.estimate,
            self.ci_low,
            self.ci_high,
            self.conf_level,
            back_transform,
        )
        adjusted += [
            ("SE", fmt.num(self.se)),
            ("z", fmt.num(self.zval)),
            ("p-value", fmt.p(self.pval)),
            ("τ²", fmt.num(self.tau2)),
        ]
        cuts = [float(c) for c in self.cuts]
        weights = []
        for j, (high, n) in enumerate(zip(cuts, self.n_per_interval, strict=True)):
            interval = f"p ≤ {high:g}" if j == 0 else f"{cuts[j - 1]:g} < p ≤ {high:g}"
            if j == 0:
                value = f"1 (reference), k = {int(n)}"
            else:
                ci = fmt.ci(self.weights_ci_low[j], self.weights_ci_high[j])
                value = f"{fmt.num(self.weights[j])} {ci}, k = {int(n)}"
            weights.append((interval, value))
        tests = [
            (f"Selection: χ²({self.lrt_df})", f"{fmt.num(self.lrt)}, {fmt.p_eq(self.lrt_pval)}")
        ]
        if self.lrt_tau2 is not None and self.lrt_tau2_pval is not None:
            tests.append(
                ("τ² = 0: χ²(1)", f"{fmt.num(self.lrt_tau2)}, {fmt.p_eq(self.lrt_tau2_pval)}")
            )
        notes = [] if self.converged else ["The optimizer did not converge."]
        return Summary(
            "Selection model",
            subtitle=[f"step function, alternative = {self.alternative}, k = {self.k}"],
            sections=[
                ("Adjusted estimate", adjusted),
                ("Selection weights", weights),
                ("Likelihood-ratio tests", tests),
            ],
            notes=notes,
        )

    def __repr__(self) -> str:
        pct = int(self.conf_level * 100)
        conv = "" if self.converged else " [did not converge]"
        w_str = "  ".join(f"{w:.3f}" for w in self.weights)
        n_str = "  ".join(str(int(n)) for n in self.n_per_interval)
        unadj = float(self.original.estimate)
        return (
            f"SelectionResult(alternative={self.alternative!r}, k={self.k}){conv}\n"
            f"  unadjusted  = {unadj:.4f}\n"
            f"  adjusted    = {self.estimate:.4f}  "
            f"{pct}% CI [{self.ci_low:.4f}, {self.ci_high:.4f}]\n"
            f"  τ²          = {self.tau2:.4f}\n"
            f"  weights     = [{w_str}]  (p-value cuts: {self.cuts})\n"
            f"  studies     = [{n_str}]\n"
            f"  LRT         = {self.lrt:.4f}  df = {self.lrt_df}  p = {self.lrt_pval:.4f}"
        )


def selection_model(
    result: MetaResult,
    *,
    cuts: float | tuple[float, ...] = _DEFAULT_CUTS,
    alternative: str = "greater",
    conf_level: float = 0.95,
) -> SelectionResult:
    """Fit a step-function selection model (Hedges, 1992; Vevea and Hedges, 1995).

    Models publication bias as a step function of the study p-value: the probability that a
    study is published is taken to be constant within each p-value interval, and relative to the
    first (most significant) interval. The model jointly estimates the pooled effect, the
    between-study variance and the selection weights by maximum likelihood. It follows metafor's
    `selmodel(type="stepfun")`.

    Parameters
    ----------
    result : MetaResult
        Unadjusted pooled result from `meta()`, which provides the studies. Fixed-effects input
        (`"FE"`/`"CE"`) fixes τ² at 0; otherwise τ² is estimated. The model without selection is
        refitted by ML for the likelihood-ratio test, as metafor does.
    cuts : float or tuple of float
        Upper bounds of the p-value intervals, in (0, 1]; 1 is appended if missing. The default
        `(0.025, 1.0)` is the three-parameter selection model, which separates studies that are
        significant at the one-sided 0.025 level (two-sided 0.05) from the rest.
    alternative : str
        Direction of the p-values. `"greater"` (default, as in metafor) assumes that significant
        positive effects are favoured, and `"less"` that significant negative effects are. With
        `"two.sided"`, selection depends only on significance, not on direction.
    conf_level : float
        Confidence level for the Wald intervals. Default 0.95.

    Returns
    -------
    SelectionResult

    Raises
    ------
    ValueError
        If `cuts` or `alternative` is invalid, a sampling variance is not positive, or there
        are fewer studies than model parameters.

    Warns
    -----
    RuntimeWarning
        If an interval contains no p-values, a weight ends at its bound (0 or 100), the
        optimizer does not converge, or the Hessian cannot be inverted. These match metafor's
        warnings and errors.

    Notes
    -----
    The weights are bounded to [0, 100]. Standard errors come from the inverse Hessian of the
    log-likelihood with respect to μ, τ² and the weights. As in metafor, τ² is held fixed in the
    Hessian when it is below `min(min(vi)/10, 1e-4)`, and so is any weight below 1e-4. Inference
    on μ uses the normal distribution (any Hartung-Knapp adjustment of `result` is not carried
    over).

    Examples
    --------
    In the BCG trials, vaccination lowers the risk of tuberculosis (negative log risk ratios), so
    `alternative="less"` places significant benefits in the first interval:

    ```{python}
    import pandas as pd
    import glassdelta as gd

    bcg = pd.DataFrame({
        "tpos": [4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27],
        "tneg": [119, 300, 228, 13536, 5036, 1361, 2537, 87886, 7470, 1699, 50448, 2493, 16886],
        "cpos": [11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29],
        "cneg": [128, 274, 209, 12619, 5761, 1079, 619, 87892, 7232, 1600, 27197, 2338, 17825],
    })
    es = gd.effect_size(bcg, measure="RR", ai="tpos", bi="tneg", ci="cpos", di="cneg")
    m = gd.meta(es)
    gd.selection_model(m, alternative="less")
    ```
    """
    es = _check_meta_result(result, "selection_model").es
    alternative = _check_choice("alternative", alternative, _SEL_ALTERNATIVES)
    _check_conf_level(conf_level)
    steps = np.unique(np.atleast_1d(np.asarray(cuts, dtype=float)))
    if steps.size == 0 or not np.all(np.isfinite(steps)) or steps[0] <= 0.0 or steps[-1] > 1.0:
        raise ValueError("`cuts` must be p-values in (0, 1].")
    if steps[-1] != 1.0:
        steps = np.append(steps, 1.0)
    n_int = steps.size
    if n_int < 2:
        raise ValueError("`cuts` needs at least one cutpoint below 1.")

    yi = np.asarray(es.yi, dtype=float)
    vi = np.asarray(es.vi, dtype=float)
    k = es.k
    fe = result.method.upper() in _METHODS_FE
    n_par = 1 + (0 if fe else 1) + (n_int - 1)
    if k < n_par:
        raise ValueError(
            f"Too few studies (k={k}) to fit a selection model with {n_par} parameters."
        )

    grp = np.searchsorted(steps, _sel_pvalues(yi, vi, alternative), side="left")
    counts = np.bincount(grp, minlength=n_int)
    if np.any(counts == 0):
        warnings.warn(
            "One or more p-value intervals contain no studies; the weights of empty intervals "
            "are not identified.",
            RuntimeWarning,
            stacklevel=2,
        )

    # The model without selection, fitted by ML.
    tau2_ml = 0.0 if fe else _tau2(yi, vi, "ML")
    mu_ml, _, _ = _pool(yi, 1.0 / (vi + tau2_ml))
    loglik0 = _norm_loglik(yi, vi, mu_ml, tau2_ml)

    lo, hi = _sel_ranges(vi, steps, alternative)
    # Starting values and bounds as in metafor; a weight is kept off 0 if its interval is used.
    delta0 = list(np.linspace(1.0, 0.8, n_int)[1:])
    delta_bounds = [(0.0 if c == 0 else 1e-10, _SEL_DELTA_MAX) for c in counts[1:]]
    tau2_fixed = 0.0 if fe else None
    args = (yi, vi, lo, hi, grp, counts, tau2_fixed)
    if fe:
        x0 = np.array([mu_ml, *delta0])
        bounds = [(None, None), *delta_bounds]
    else:
        x0 = np.array([mu_ml, tau2_ml + 0.001, *delta0])
        bounds = [(None, None), (0.0, None), *delta_bounds]
    x, loglik, converged = _sel_optimize(x0, bounds, args)
    if not converged:
        warnings.warn(
            "selection_model() did not converge; treat the results with caution.",
            RuntimeWarning,
            stacklevel=2,
        )

    mu_hat = float(x[0])
    tau2_hat = 0.0 if fe else float(x[1])
    n_fixed = 1 if fe else 2
    delta_hat = np.concatenate([[1.0], x[n_fixed:]])
    near = np.finfo(float).eps ** 0.25
    if np.any(delta_hat[1:] <= near) or np.any(delta_hat[1:] >= _SEL_DELTA_MAX - 100.0 * near):
        warnings.warn(
            f"One or more selection weights are at (or near) their bound of 0 or "
            f"{_SEL_DELTA_MAX:g}; treat the results with caution.",
            RuntimeWarning,
            stacklevel=2,
        )

    # Hessian over the parameters that are not (nearly) zero, as in metafor.
    tau2_tol = min(float(np.min(vi)) / 10.0, 1e-4)
    free = np.concatenate(
        [[True], [] if fe else [tau2_hat >= tau2_tol], delta_hat[1:] >= 1e-4]
    ).astype(bool)
    cov = np.full((x.size, x.size), np.nan)
    try:
        hess = _sel_hessian(x, free, args)
        chol = np.linalg.cholesky(hess)
        inv_chol = np.linalg.inv(chol)
        cov[np.ix_(free, free)] = inv_chol.T @ inv_chol
    except np.linalg.LinAlgError:
        warnings.warn(
            "Could not invert the Hessian of the selection model; standard errors are not "
            "available.",
            RuntimeWarning,
            stacklevel=2,
        )
    var = np.diag(cov)
    se_mu = float(np.sqrt(var[0]))
    se_tau2 = float("nan") if fe else float(np.sqrt(var[1]))
    weights_se = np.concatenate([[np.nan], np.sqrt(var[n_fixed:])])

    z_crit = float(norm.ppf((1.0 + conf_level) / 2.0))
    zval = mu_hat / se_mu
    with np.errstate(invalid="ignore"):
        weights_pval = 2.0 * norm.sf(np.abs((delta_hat - 1.0) / weights_se))
    weights_ci_low = np.maximum(delta_hat - z_crit * weights_se, 0.0)
    weights_ci_high = np.minimum(delta_hat + z_crit * weights_se, _SEL_DELTA_MAX)

    lrt = max(0.0, 2.0 * (loglik - loglik0))
    lrt_df = n_int - 1
    lrt_tau2: float | None = None
    lrt_tau2_pval: float | None = None
    if not fe:
        args0 = (yi, vi, lo, hi, grp, counts, 0.0)
        _, loglik_tau0, _ = _sel_optimize(
            np.array([mu_ml, *delta0]), [(None, None), *delta_bounds], args0
        )
        lrt_tau2 = max(0.0, 2.0 * (loglik - loglik_tau0))
        lrt_tau2_pval = float(chi2.sf(lrt_tau2, df=1))

    return SelectionResult(
        estimate=mu_hat,
        se=se_mu,
        zval=float(zval),
        pval=float(2.0 * norm.sf(abs(zval))),
        ci_low=mu_hat - z_crit * se_mu,
        ci_high=mu_hat + z_crit * se_mu,
        tau2=tau2_hat,
        se_tau2=se_tau2,
        weights=delta_hat,
        weights_se=weights_se,
        weights_ci_low=weights_ci_low,
        weights_ci_high=weights_ci_high,
        weights_pval=weights_pval,
        n_per_interval=counts,
        cuts=tuple(float(c) for c in steps),
        alternative=alternative,
        loglik=loglik,
        loglik0=loglik0,
        lrt=lrt,
        lrt_df=lrt_df,
        lrt_pval=float(chi2.sf(lrt, df=lrt_df)),
        lrt_tau2=lrt_tau2,
        lrt_tau2_pval=lrt_tau2_pval,
        k=k,
        measure=es.measure,
        conf_level=conf_level,
        converged=converged,
        original=result,
    )


# ── Multivariate meta-analysis ────────────────────────────────────────────────


def _mvmeta_negll(
    theta: NDArray[_F64], yi: NDArray[_F64], S: NDArray[_F64], reml: bool
) -> tuple[float, NDArray[_F64]]:
    """Negative (restricted) log-likelihood of `mvmeta` and its gradient, up to a constant.

    `theta` is the lower triangle of a Cholesky factor L of T = LLᵀ with an unconstrained
    diagonal, so T can be singular: a boundary solution (a τ² of 0, or ρ = ±1) is an interior
    optimum in L.
    """
    k, p = yi.shape
    lower = np.tril_indices(p)
    L = np.zeros((p, p))
    L[lower] = theta
    V = S + L @ L.T
    sign, logdet = np.linalg.slogdet(V)
    if np.any(sign <= 0):
        return 1e15, np.zeros_like(theta)
    V_inv = np.linalg.inv(V)
    W = V_inv.sum(axis=0)
    mu = np.linalg.solve(W, np.einsum("kab,kb->a", V_inv, yi))
    Vr = np.einsum("kab,kb->ka", V_inv, yi - mu)
    ll = -0.5 * float(logdet.sum()) - 0.5 * float(np.einsum("ka,ka->", yi - mu, Vr))
    # dℓ/dT, with μ̂ profiled out (its own derivative is zero at μ̂).
    grad_T = -0.5 * (W - Vr.T @ Vr)
    if reml:
        ll -= 0.5 * float(np.linalg.slogdet(W)[1])
        grad_T += 0.5 * np.einsum("kab,bc,kcd->ad", V_inv, np.linalg.inv(W), V_inv)
    return -ll, -(2.0 * grad_T @ L)[lower]


class MvmetaResult(Result):
    """Results of a multivariate (multi-outcome) meta-analysis.

    Attributes
    ----------
    estimates : ndarray, shape (p,)
        Pooled effects for each outcome.
    se : ndarray, shape (p,)
        Standard errors of the pooled estimates.
    ci_low : ndarray, shape (p,)
        Lower confidence-interval bounds.
    ci_high : ndarray, shape (p,)
        Upper confidence-interval bounds.
    zval : ndarray, shape (p,)
        z statistics for each pooled effect being 0.
    pval : ndarray, shape (p,)
        Two-sided p-values of `zval`.
    T : ndarray, shape (p, p)
        Estimated between-study covariance matrix.
    tau2 : ndarray, shape (p,)
        Between-study variances for each outcome (the diagonal of `T`).
    rho : ndarray, shape (p, p)
        Between-study correlations implied by `T`, with ones on the diagonal. An entry is NaN
        when either outcome's τ² is 0.
    cov_mu : ndarray, shape (p, p)
        Covariance matrix of the pooled estimates.
    q : float
        Test for residual heterogeneity: the weighted residual sum of squares of the
        fixed-effects fit (T = 0), as metafor's QE.
    q_df : int
        Degrees of freedom for `q` (kp − p).
    q_pval : float
        p-value for `q`.
    qm : float
        Omnibus Wald test that all p pooled effects are 0, as metafor's QM.
    qm_df : int
        Degrees of freedom for `qm` (p).
    qm_pval : float
        p-value for `qm`.
    loglik : float
        Log-likelihood (restricted for REML), on metafor's scale.
    p : int
        Number of outcomes.
    k : int
        Number of studies.
    method : str
        Estimation method (`'REML'` or `'ML'`).
    conf_level : float
        Confidence level.
    converged : bool
        Whether the optimizer converged.
    outcomes : list[str]
        Outcome names, in the order of `estimates`: the `yi` columns of a data frame, or
        `"outcome 1"`, `"outcome 2"`, … by default.
    labels : list[str] or None
        Study labels, if given.
    """

    def __init__(
        self,
        *,
        estimates: NDArray[_F64],
        se: NDArray[_F64],
        ci_low: NDArray[_F64],
        ci_high: NDArray[_F64],
        zval: NDArray[_F64],
        pval: NDArray[_F64],
        T: NDArray[_F64],
        tau2: NDArray[_F64],
        rho: NDArray[_F64],
        cov_mu: NDArray[_F64],
        q: float,
        q_df: int,
        q_pval: float,
        qm: float,
        qm_df: int,
        qm_pval: float,
        loglik: float,
        p: int,
        k: int,
        method: str,
        conf_level: float,
        converged: bool,
        outcomes: list[str],
        labels: list[str] | None = None,
    ) -> None:
        self.estimates = estimates
        self.se = se
        self.ci_low = ci_low
        self.ci_high = ci_high
        self.zval = zval
        self.pval = pval
        self.T = T
        self.tau2 = tau2
        self.rho = rho
        self.cov_mu = cov_mu
        self.q = q
        self.q_df = q_df
        self.q_pval = q_pval
        self.qm = qm
        self.qm_df = qm_df
        self.qm_pval = qm_pval
        self.loglik = loglik
        self.p = p
        self.k = k
        self.method = method
        self.conf_level = conf_level
        self.converged = converged
        self.outcomes = outcomes
        self.labels = labels

    def _columns(self) -> dict[str, Any]:
        return {
            "outcome": [str(o) for o in self.outcomes],
            "estimate": self.estimates,
            "se": self.se,
            "zval": self.zval,
            "pval": self.pval,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "tau2": self.tau2,
        }

    def _summary(self, fmt: _Format, back_transform: bool) -> Summary:
        level = fmt.level(self.conf_level)
        columns = {
            "Outcome": [str(o) for o in self.outcomes],
            "Estimate": [fmt.num(x) for x in self.estimates],
            "SE": [fmt.num(x) for x in self.se],
            "z": [fmt.num(x) for x in self.zval],
            "p-value": [fmt.p(x) for x in self.pval],
            f"{level} CI": [fmt.ci(a, b) for a, b in zip(self.ci_low, self.ci_high, strict=True)],
            "τ²": [fmt.num(x) for x in self.tau2],
        }
        notes = []
        if self.p > 1:
            pairs = [
                f"{self.outcomes[i]}–{self.outcomes[j]} {self.rho[i, j]:.3f}"
                for i in range(self.p)
                for j in range(i + 1, self.p)
            ]
            notes.append("Between-study correlations ρ: " + "; ".join(pairs) + ".")
        notes += [
            f"Residual heterogeneity: Q({self.q_df}) = {fmt.num(self.q)}, {fmt.p_eq(self.q_pval)}.",
            f"Test of all effects: QM({self.qm_df}) = {fmt.num(self.qm)}, "
            f"{fmt.p_eq(self.qm_pval)}.",
        ]
        if not self.converged:
            notes.append("The optimizer did not converge.")
        return Summary(
            "Multivariate meta-analysis",
            subtitle=[f"method = {self.method}, k = {self.k}, outcomes = {self.p}"],
            columns=columns,
            notes=notes,
        )

    def __repr__(self) -> str:
        def fmt_p(pv: float) -> str:
            return "< 0.0001" if pv < 0.0001 else f"= {pv:.4f}"

        pct = int(self.conf_level * 100)
        conv = "" if self.converged else " [did not converge]"
        lines = [f"MvmetaResult(method={self.method!r}, k={self.k}, p={self.p}){conv}"]
        for j in range(self.p):
            lines.append(
                f"  {self.outcomes[j]}: est={self.estimates[j]:.4f}  "
                f"{pct}% CI [{self.ci_low[j]:.4f}, {self.ci_high[j]:.4f}]  "
                f"SE={self.se[j]:.4f}  z={self.zval[j]:.4f}  p {fmt_p(float(self.pval[j]))}"
            )
        lines.append("  τ² (per outcome): " + "  ".join(f"{v:.4f}" for v in self.tau2))
        if self.p > 1:
            rho = self.rho[np.tril_indices(self.p, -1)]
            lines.append("  ρ (between-study): " + "  ".join(f"{v:.3f}" for v in rho))
        lines.append(f"  Q({self.q_df}) = {self.q:.4f}  p {fmt_p(self.q_pval)}")
        lines.append(f"  QM({self.qm_df}) = {self.qm:.4f}  p {fmt_p(self.qm_pval)}")
        return "\n".join(lines)


def mvmeta(
    data: Any,
    S: Any = None,
    *,
    yi: Sequence[str] | None = None,
    vi: Sequence[str] | None = None,
    cov: Sequence[str] | None = None,
    rho: float | str | Sequence[float | str] | None = None,
    labels: str | Sequence[str] | None = None,
    outcomes: Sequence[str] | None = None,
    method: str = "REML",
    conf_level: float = 0.95,
) -> MvmetaResult:
    """Fit a multivariate (multi-outcome) meta-analysis model.

    Jointly pools p correlated outcomes across k studies, accounting for
    within-study correlations via user-supplied covariance matrices and
    estimating the between-study covariance matrix T. It is the model of metafor's
    `rma.mv(yi, V, mods = ~ outcome - 1, random = ~ outcome | study, struct = "UN")`.

    The effects are given either as arrays, `mvmeta(yi, S)`, or as columns of a data frame with
    one row per study, `mvmeta(df, yi=[...], vi=[...], rho=...)`, from which the within-study
    covariance matrices are built.

    Parameters
    ----------
    data : array-like, shape (k, p), or DataFrame-like
        Observed effect sizes, k studies by p outcomes, with `S`. Or a data frame (pandas,
        polars, PyArrow, or any Narwhals-compatible frame, lazy frames included) with the columns
        named by `yi`, `vi` and `cov` or `rho`.
    S : array-like, shape (k, p, p) or list of k arrays (p, p)
        Within-study covariance matrices (symmetric and positive definite), with an array of
        effects. If you only have standard errors (not correlations), pass diagonal matrices:
        `[np.diag(vi[i]) for i in range(k)]`.
    yi : list of str
        With a data frame: the columns of the p effects, which name the outcomes.
    vi : list of str
        With a data frame: the columns of their sampling variances, in the same order.
    cov : list of str
        With a data frame: the columns of the within-study covariances of each pair of outcomes,
        in the order (1, 2), (1, 3), …, (1, p), (2, 3), …, (p − 1, p). Give this or `rho` when
        p > 1.
    rho : float, str, or list of float or str
        With a data frame: the within-study correlations, from which the covariances are
        ρ √(v₁ v₂). One value for every pair and study, or a column name, or one of either per
        pair in the order of `cov`.
    labels : str or list of str, optional
        Study labels: a column name of the data frame, or one label per study.
    outcomes : list of str, optional
        Outcome names. Default: the `yi` columns, or `"outcome 1"`, `"outcome 2"`, … with an
        array of effects.
    method : str
        `'REML'` (default) or `'ML'`.
    conf_level : float
        Confidence level for CIs. Default 0.95.

    Returns
    -------
    MvmetaResult

    Notes
    -----
    All k ≥ 2 studies must report all p outcomes (complete data). T is unstructured and is
    estimated by maximizing the (restricted) log-likelihood over its Cholesky factor, with an
    analytic gradient. The factor's diagonal is unconstrained, so T can be singular: a τ² of 0
    or a between-study correlation of ±1 is reached when that is the optimum (metafor gets within
    its optimizer's tolerance of such boundaries). A τ² below 1e-10 times the median sampling
    variance is set to 0, and its correlations are NaN. The pooled effects are the GLS
    estimates given T, with z tests and CIs, as metafor's default `test="z"`.

    Examples
    --------
    ```{python}
    import numpy as np
    import glassdelta as gd

    # 8 studies, 2 outcomes each
    yi = np.array([
        [ 0.10,  0.25], [-0.15,  0.05], [ 0.30,  0.45], [ 0.00,  0.20],
        [ 0.25,  0.35], [-0.05,  0.10], [ 0.40,  0.55], [ 0.15,  0.30],
    ])
    # Within-study covariance matrices (diagonal for independent outcomes)
    vi = np.array([
        [0.02, 0.03], [0.04, 0.05], [0.03, 0.04], [0.05, 0.06],
        [0.02, 0.03], [0.04, 0.05], [0.03, 0.04], [0.02, 0.03],
    ])
    S = [np.diag(vi[i]) for i in range(len(vi))]
    gd.mvmeta(yi, S)
    ```

    The same studies as a data frame, here with a within-study correlation of 0.5 between the
    two outcomes:

    ```{python}
    import pandas as pd

    df = pd.DataFrame({"y1": yi[:, 0], "y2": yi[:, 1], "v1": vi[:, 0], "v2": vi[:, 1]})
    gd.mvmeta(df, yi=["y1", "y2"], vi=["v1", "v2"], rho=0.5)
    ```
    """
    method = _check_choice("method", method, ("REML", "ML"))
    _check_conf_level(conf_level)
    frame = None
    if yi is not None:
        frame = _to_frame(data)
        if S is not None:
            raise ValueError("mvmeta() takes `S` with an array of effects, not with `yi` columns.")
        yi_mat, S = _mvmeta_frame(frame, yi, vi, cov, rho)
    else:
        if vi is not None or cov is not None or rho is not None:
            raise ValueError(
                "`vi`, `cov` and `rho` name columns of a data frame, which needs `yi` as well."
            )
        if S is None:
            raise ValueError(
                "mvmeta() needs `S` with an array of effects, or `yi` and `vi` columns of a data "
                "frame."
            )
        yi_mat = np.asarray(data, dtype=np.float64)
    if yi_mat.ndim != 2:
        raise ValueError("`yi` must be 2-D (k studies × p outcomes).")
    k, p = yi_mat.shape
    if k < 2 or p < 1:
        raise ValueError(f"mvmeta() needs at least 2 studies and 1 outcome; got k={k}, p={p}.")
    if not np.all(np.isfinite(yi_mat)):
        raise ValueError("`yi` must be finite; mvmeta() needs complete data.")
    if outcomes is None:
        outcomes = list(yi) if yi is not None else [f"outcome {j + 1}" for j in range(p)]
    outcomes = [str(name) for name in outcomes]
    if len(outcomes) != p:
        raise ValueError(f"`outcomes` must name each of the {p} outcomes; got {len(outcomes)}.")
    study_labels: list[str] | None = None
    if isinstance(labels, str):
        if frame is None:
            raise ValueError("`labels` names a column only with a data frame; pass a list.")
        study_labels = [str(v) for v in frame[labels]]
    elif labels is not None:
        study_labels = [str(v) for v in labels]
        if len(study_labels) != k:
            raise ValueError(
                f"`labels` must have one entry per study ({k}); got {len(study_labels)}."
            )
    S_arr = np.asarray(S, dtype=np.float64)
    if S_arr.shape != (k, p, p):
        raise ValueError(
            f"`S` must hold one {p} × {p} covariance matrix per study, shape ({k}, {p}, {p}); "
            f"got shape {S_arr.shape}."
        )
    if not np.all(np.isfinite(S_arr)):
        raise ValueError("`S` must be finite.")
    if not np.allclose(S_arr, S_arr.transpose(0, 2, 1), rtol=1e-10, atol=0.0):
        raise ValueError("Each within-study covariance matrix in `S` must be symmetric.")
    try:
        np.linalg.cholesky(S_arr)
    except np.linalg.LinAlgError:
        raise ValueError(
            "Each within-study covariance matrix in `S` must be positive definite."
        ) from None

    # Fit on a unit scale, so the optimizer's tolerances do not depend on the data's units.
    scale = float(np.sqrt(np.median(np.diagonal(S_arr, axis1=1, axis2=2))))
    y_s = yi_mat / scale
    S_s = S_arr / scale**2
    reml = method == "REML"
    lower = np.tril_indices(p)
    start = np.diag(np.maximum(y_s.var(axis=0, ddof=1), 0.1 * S_s.diagonal(0, 1, 2).mean(0)))
    res = minimize(
        _mvmeta_negll,
        np.linalg.cholesky(start)[lower],
        args=(y_s, S_s, reml),
        jac=True,
        method="BFGS",
        options={"gtol": 1e-10, "maxiter": 10_000},
    )
    # BFGS often stops with a precision-loss message at the optimum; judge by the gradient.
    _, grad = _mvmeta_negll(res.x, y_s, S_s, reml)
    converged = bool(np.isfinite(res.fun) and np.max(np.abs(grad)) <= 1e-6)
    if not converged:
        warnings.warn(
            f"The {method} optimization for mvmeta() did not converge; treat the results with "
            "caution.",
            RuntimeWarning,
            stacklevel=2,
        )
    L = np.zeros((p, p))
    L[lower] = res.x
    # The optimizer approaches a τ² of 0 only to ~1e-18; set such an outcome's row of T to 0.
    T_s = L @ L.T
    L[np.diag(T_s) < 1e-10] = 0.0
    T = (L @ L.T) * scale**2

    V_inv = np.linalg.inv(S_arr + T)
    W = V_inv.sum(axis=0)
    cov_mu = np.linalg.inv(W)
    mu = cov_mu @ np.einsum("kab,kb->a", V_inv, yi_mat)
    se = np.sqrt(np.diag(cov_mu))
    zval = mu / se
    z_crit = float(norm.ppf((1.0 + conf_level) / 2.0))

    tau2 = np.diag(T).copy()
    tau = np.sqrt(tau2)
    with np.errstate(divide="ignore", invalid="ignore"):
        rho_mat = np.where(np.outer(tau, tau) > 0.0, T / np.outer(tau, tau), np.nan)
    np.fill_diagonal(rho_mat, 1.0)

    # Log-likelihood with metafor's constants (for REML, metafor adds ½ log|XᵀX| = ½ p log k).
    r = yi_mat - mu
    n_obs = k * p
    loglik = -0.5 * float(np.linalg.slogdet(S_arr + T)[1].sum()) - 0.5 * float(
        np.einsum("ka,kab,kb->", r, V_inv, r)
    )
    if reml:
        loglik += -0.5 * (n_obs - p) * np.log(2.0 * np.pi) + 0.5 * p * np.log(k)
        loglik -= 0.5 * float(np.linalg.slogdet(W)[1])
    else:
        loglik -= 0.5 * n_obs * np.log(2.0 * np.pi)

    # Heterogeneity test: the fixed-effects (T = 0) fit.
    S_inv = np.linalg.inv(S_arr)
    mu_fe = np.linalg.solve(S_inv.sum(axis=0), np.einsum("kab,kb->a", S_inv, yi_mat))
    r_fe = yi_mat - mu_fe
    q = float(np.einsum("ka,kab,kb->", r_fe, S_inv, r_fe))
    q_df = n_obs - p
    qm = float(mu @ W @ mu)

    result = MvmetaResult(
        estimates=mu,
        se=se,
        ci_low=mu - z_crit * se,
        ci_high=mu + z_crit * se,
        zval=zval,
        pval=2.0 * norm.sf(np.abs(zval)),
        T=T,
        tau2=tau2,
        rho=rho_mat,
        cov_mu=cov_mu,
        q=q,
        q_df=q_df,
        q_pval=float(chi2.sf(q, df=q_df)) if q_df > 0 else float("nan"),
        qm=qm,
        qm_df=p,
        qm_pval=float(chi2.sf(qm, df=p)),
        loglik=float(loglik),
        p=p,
        k=k,
        method=method,
        conf_level=conf_level,
        converged=converged,
        outcomes=outcomes,
        labels=study_labels,
    )
    return _with_backend(result, frame)


def _mvmeta_frame(
    frame: Any,
    yi: Sequence[str],
    vi: Sequence[str] | None,
    cov: Sequence[str] | None,
    rho: float | str | Sequence[float | str] | None,
) -> tuple[NDArray[_F64], NDArray[_F64]]:
    """The effects (k, p) and within-study covariance matrices (k, p, p) in `frame`'s columns."""
    if isinstance(yi, str) or isinstance(vi, str):
        raise ValueError("`yi` and `vi` take a list of column names, one per outcome.")
    if vi is None or len(vi) != len(yi):
        raise ValueError("mvmeta() needs a `vi` column for each `yi` column.")
    p = len(yi)
    y = np.column_stack([np.asarray(frame[col], dtype=_F64) for col in yi])
    v = np.column_stack([np.asarray(frame[col], dtype=_F64) for col in vi])
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(v))):
        raise ValueError("The `yi` and `vi` columns must be finite; mvmeta() needs complete data.")
    if np.any(v <= 0):
        raise ValueError("The `vi` columns must be positive.")
    k = len(y)
    S = np.zeros((k, p, p))
    S[:, range(p), range(p)] = v
    pairs = [(i, j) for i in range(p) for j in range(i + 1, p)]
    if cov is not None and rho is not None:
        raise ValueError("Give the within-study covariances `cov` or correlations `rho`, not both.")
    if pairs and cov is None and rho is None:
        raise ValueError(
            f"With {p} outcomes, mvmeta() needs the within-study covariances `cov` or "
            "correlations `rho`."
        )
    if cov is not None:
        if isinstance(cov, str) or len(cov) != len(pairs):
            raise ValueError(
                f"`cov` must name {len(pairs)} column(s), one per pair of outcomes; got {cov!r}."
            )
        for (i, j), col in zip(pairs, cov, strict=True):
            S[:, i, j] = S[:, j, i] = np.asarray(frame[col], dtype=_F64)
    elif rho is not None:
        rhos: list[float | str] = (
            [rho] * len(pairs) if isinstance(rho, (str, int, float)) else list(rho)
        )
        if len(rhos) != len(pairs):
            raise ValueError(
                f"`rho` must have one value or column per pair of outcomes ({len(pairs)}); got "
                f"{len(rhos)}."
            )
        for (i, j), r in zip(pairs, rhos, strict=True):
            r_ij = np.asarray(frame[r], dtype=_F64) if isinstance(r, str) else float(r)
            if np.any(np.abs(r_ij) > 1):
                raise ValueError("Within-study correlations `rho` must be in [-1, 1].")
            S[:, i, j] = S[:, j, i] = r_ij * np.sqrt(v[:, i] * v[:, j])
    return y, S


# ── Power analysis ────────────────────────────────────────────────────────────


class MetaPowerResult(Result):
    """Results of a meta-analytic power analysis.

    Attributes
    ----------
    power : float
        Expected power of the pooled test at the given k (or the power
        achieved at the minimum k that meets `target_power`).
    k : int
        Number of studies (input or solved).
    avg_vi : float
        Average sampling variance per study.
    mu : float
        Hypothesized true effect size.
    tau2 : float
        Between-study variance.
    alpha : float
        Significance level.
    two_tailed : bool
        Whether a two-tailed test was used.
    hartung_knapp : bool
        Whether the power is for the Hartung-Knapp test.
    ncp : float
        Noncentrality parameter μ/√((`avg_vi` + τ²)/k).
    target_power : float or None
        The target power that was solved for, if applicable.
    """

    def __init__(
        self,
        *,
        power: float,
        k: int,
        avg_vi: float,
        mu: float,
        tau2: float,
        alpha: float,
        two_tailed: bool,
        hartung_knapp: bool,
        ncp: float,
        target_power: float | None,
    ) -> None:
        self.power = power
        self.k = k
        self.avg_vi = avg_vi
        self.mu = mu
        self.tau2 = tau2
        self.alpha = alpha
        self.two_tailed = two_tailed
        self.hartung_knapp = hartung_knapp
        self.ncp = ncp
        self.target_power = target_power

    def _columns(self) -> dict[str, Any]:
        return _row(
            power=self.power,
            k=self.k,
            avg_vi=self.avg_vi,
            mu=self.mu,
            tau2=self.tau2,
            alpha=self.alpha,
            two_tailed=self.two_tailed,
            hartung_knapp=self.hartung_knapp,
            ncp=self.ncp,
            target_power=self.target_power,
        )

    def _summary(self, fmt: _Format, back_transform: bool) -> Summary:
        test = "two-tailed" if self.two_tailed else "one-tailed"
        if self.hartung_knapp:
            test += ", Hartung-Knapp"
        design = [
            ("k (studies)", str(self.k)),
            ("μ (true effect)", fmt.num(self.mu)),
            ("τ²", fmt.num(self.tau2)),
            ("Average vᵢ", fmt.num(self.avg_vi)),
            ("α", f"{self.alpha:g}"),
            ("Test", test),
        ]
        notes = []
        if self.target_power is not None:
            design.append(("Target power", fmt.pct(100 * self.target_power)))
            notes.append("k is the smallest number of studies that reaches the target power.")
        power = [
            ("Noncentrality", fmt.num(self.ncp)),
            ("Power", f"{fmt.num(self.power)} ({fmt.pct(100 * self.power)})"),
        ]
        return Summary(
            "Power analysis", sections=[("Design", design), ("Power", power)], notes=notes
        )

    def __repr__(self) -> str:
        tail_str = "two-tailed" if self.two_tailed else "one-tailed"
        hk_str = ", HK" if self.hartung_knapp else ""
        solved = ""
        if self.target_power is not None:
            solved = f"  (minimum k for target power {self.target_power:.0%})\n"
        return (
            f"MetaPowerResult(k={self.k}, μ={self.mu:.4f}, "
            f"τ²={self.tau2:.4f}, α={self.alpha}, {tail_str}{hk_str})\n"
            f"{solved}"
            f"  power = {self.power:.4f} ({self.power:.1%})"
        )


def meta_power(
    *,
    avg_vi: float,
    mu: float,
    tau2: float = 0.0,
    alpha: float = 0.05,
    two_tailed: bool = True,
    hartung_knapp: bool = False,
    k: int | None = None,
    target_power: float | None = None,
    k_max: int = 5000,
) -> MetaPowerResult:
    """Compute power for a meta-analysis, or find the k required for target power.

    Calculates the expected power of the pooled test under a hypothesized true
    effect `mu` and between-study variance `tau2`, given `k` studies each with
    average sampling variance `avg_vi` (Hedges & Pigott, 2001). The pooled
    estimate has standard error √((`avg_vi` + τ²)/k), so the test statistic has
    noncentrality λ = μ/√((`avg_vi` + τ²)/k). The z test has power
    1 − Φ(c − λ) + Φ(−c − λ) (two-tailed) or 1 − Φ(c − λ) (one-tailed, testing
    μ > 0), as metapower's `mpower()` computes its fixed-effects power. τ² is
    treated as known.

    Parameters
    ----------
    avg_vi : float
        Average sampling variance per study (e.g. the mean of `es.vi`).
    mu : float
        Hypothesized true effect size under the alternative hypothesis.
    tau2 : float
        Between-study variance. Use 0.0 for fixed-effect power. Default 0.0.
    alpha : float
        Significance level. Default 0.05.
    two_tailed : bool
        Use a two-tailed test. Default `True`. The one-tailed test is of μ > 0.
    hartung_knapp : bool
        Power of the Hartung-Knapp test, as `meta(hartung_knapp=True)` runs it:
        the statistic follows a noncentral t with k − 1 df and noncentrality λ,
        which is exact for studies with equal variances and known τ². Needs
        k ≥ 2. Default `False`.
    k : int, optional
        Number of studies. Provide either `k` or `target_power`, not both.
    target_power : float, optional
        Desired power (e.g. 0.80). The function returns the minimum integer
        k in [1, `k_max`] (in [2, `k_max`] under Hartung-Knapp) that achieves
        at least this power.
    k_max : int
        Maximum k to search when solving for `target_power`. Default 5000.

    Returns
    -------
    MetaPowerResult

    Raises
    ------
    ValueError
        If neither or both of `k` and `target_power` are provided, or if an
        argument is out of range (including k < 2 under Hartung-Knapp).
    ValueError
        If `target_power` is not achievable within `k_max` studies.

    Examples
    --------
    ```{python}
    import glassdelta as gd

    # Power for k=20 studies, avg SE²=0.05, true OR of exp(0.5) ≈ 1.65
    result = gd.meta_power(k=20, avg_vi=0.05, mu=0.5, tau2=0.02)
    result
    ```

    ```{python}
    # Minimum k for 80% power
    result = gd.meta_power(avg_vi=0.05, mu=0.5, tau2=0.02, target_power=0.80)
    result
    ```
    """
    if k is None and target_power is None:
        raise ValueError("Provide either `k` or `target_power`.")
    if k is not None and target_power is not None:
        raise ValueError("Provide either `k` or `target_power`, not both.")
    if not avg_vi > 0:
        raise ValueError(f"`avg_vi` must be positive; got {avg_vi}.")
    if not tau2 >= 0:
        raise ValueError(f"`tau2` must be non-negative; got {tau2}.")
    if not 0 < alpha < 1:
        raise ValueError(f"`alpha` must be in (0, 1); got {alpha}.")
    k_min = 2 if hartung_knapp else 1
    if k is not None and k < k_min:
        hk_note = " under Hartung-Knapp (it needs k − 1 ≥ 1 df)" if hartung_knapp else ""
        raise ValueError(f"`k` must be at least {k_min}{hk_note}; got {k}.")
    if target_power is not None and not 0 < target_power < 1:
        raise ValueError(f"`target_power` must be in (0, 1); got {target_power}.")

    def _ncp(k_val: int) -> float:
        return float(mu / np.sqrt((avg_vi + tau2) / k_val))

    def _power_for_k(k_val: int) -> float:
        ncp = _ncp(k_val)
        if hartung_knapp:
            df = k_val - 1
            if two_tailed:
                crit = float(t_dist.ppf(1.0 - alpha / 2.0, df=df))
                return float(nct.sf(crit, df, ncp) + nct.cdf(-crit, df, ncp))
            crit = float(t_dist.ppf(1.0 - alpha, df=df))
            return float(nct.sf(crit, df, ncp))
        if two_tailed:
            crit = float(norm.ppf(1.0 - alpha / 2.0))
            return float(norm.sf(crit - ncp) + norm.cdf(-crit - ncp))
        crit = float(norm.ppf(1.0 - alpha))
        return float(norm.sf(crit - ncp))

    def _result(k_val: int, pwr: float) -> MetaPowerResult:
        return MetaPowerResult(
            power=pwr,
            k=k_val,
            avg_vi=avg_vi,
            mu=mu,
            tau2=tau2,
            alpha=alpha,
            two_tailed=two_tailed,
            hartung_knapp=hartung_knapp,
            ncp=_ncp(k_val),
            target_power=target_power,
        )

    if k is not None:
        return _result(k, _power_for_k(k))

    target = float(target_power)  # type: ignore[arg-type]  # set when k is not
    for k_try in range(k_min, k_max + 1):
        pwr = _power_for_k(k_try)
        if pwr >= target:
            return _result(k_try, pwr)
    raise ValueError(
        f"Target power {target_power:.0%} not achievable within k_max={k_max} studies."
    )


# ── p-uniform ─────────────────────────────────────────────────────────────────

_PU_METHODS = ("P", "LNP", "LN1MINP", "ML")
_PU_SIDES = ("right", "left")


def _log_norm_interval(a: NDArray[_F64], b: NDArray[_F64]) -> NDArray[_F64]:
    """log(Φ(b) − Φ(a)) for a < b, taken in whichever tail avoids cancellation."""
    upper = a > 0.0
    lsa, lsb = norm.logsf(a), norm.logsf(b)
    lca, lcb = norm.logcdf(a), norm.logcdf(b)
    with np.errstate(divide="ignore"):
        return np.where(
            upper, lsa + np.log1p(-np.exp(lsb - lsa)), lcb + np.log1p(-np.exp(lca - lcb))
        )


def _pu_logq(
    d: float, zi: NDArray[_F64], si: NDArray[_F64], zcv: float
) -> tuple[NDArray[_F64], NDArray[_F64]]:
    """Logs of the conditional p-values q_i(d) and of 1 − q_i(d).

    q_i is the probability that a study with true effect `d` has a z-value above `z_i`, given that
    it is significant (above `zcv`). Both logs are computed from log tail probabilities, so they
    stay exact where puniform switches to an asymptotic approximation.
    """
    zd = d / si
    log_marg = norm.logsf(zcv - zd)
    return norm.logsf(zi - zd) - log_marg, _log_norm_interval(zcv - zd, zi - zd) - log_marg


def _pu_stat(d: float, zi: NDArray[_F64], si: NDArray[_F64], zcv: float, method: str) -> float:
    """The p-uniform statistic at `d`: Σq (P), Σ−log q (LNP) or Σ−log(1−q) (LN1MINP)."""
    log_q, log_1mq = _pu_logq(d, zi, si, zcv)
    if method == "P":
        return float(np.sum(np.exp(log_q)))
    if method == "LNP":
        return float(-np.sum(log_q))
    return float(-np.sum(log_1mq))


def _pu_loglik(d: float, zi: NDArray[_F64], si: NDArray[_F64], zcv: float) -> float:
    """Log-likelihood of `d` given the significant studies (normal truncated at `zcv`)."""
    zd = d / si
    return float(np.sum(norm.logpdf(zi - zd) - norm.logsf(zcv - zd)))


def _pu_score(d: float, zi: NDArray[_F64], si: NDArray[_F64], zcv: float) -> float:
    """Derivative of `_pu_loglik` with respect to `d` (decreasing in `d`)."""
    zd = d / si
    u = zcv - zd
    mills = np.exp(norm.logpdf(u) - norm.logsf(u))
    return float(np.sum((zi - zd - mills) / si))


def _irwin_hall_ppf(p: float, k: int) -> float:
    """Quantile of the sum of `k` independent uniforms, as puniform uses for method "P".

    Exact for k ≤ 100 (puniform tabulates these values to 8 digits for p = 0.025); beyond that,
    puniform's normal approximation.
    """
    if k > 100:
        return float(norm.ppf(p, loc=k / 2.0, scale=np.sqrt(k / 12.0)))
    from fractions import Fraction
    from math import comb, factorial, floor

    def cdf(x: float) -> float:
        xf = Fraction(x)
        terms = ((-1) ** j * comb(k, j) * (xf - j) ** k for j in range(min(k, floor(x)) + 1))
        return float(sum(terms) / factorial(k))

    return float(brentq(lambda x: cdf(x) - p, 0.0, float(k), xtol=1e-14))


def _pu_expand_root(g: Any, x0: float, step: float, direction: float) -> float:
    """Root of the monotone `g` on the `direction` side of `x0`, widening the search until it
    brackets one; `nan` if none is found."""
    g0 = g(x0)
    if g0 == 0.0:
        return x0
    for _ in range(64):
        x1 = x0 + direction * step
        g1 = g(x1)
        if np.sign(g1) != np.sign(g0):
            lo, hi = sorted((x0, x1))
            return float(brentq(g, lo, hi, xtol=1e-14, maxiter=1000))
        step *= 2.0
    return float("nan")


def _pu_solve(g: Any, x0: float, step: float, increasing: bool) -> float:
    """Root of the monotone `g`, searching from `x0` in the direction of the sign change."""
    direction = 1.0 if (g(x0) < 0.0) == increasing else -1.0
    return _pu_expand_root(g, x0, step, direction)


class PuniformResult(Result):
    """Results of a p-uniform publication-bias correction.

    Attributes
    ----------
    estimate : float
        Bias-corrected estimate of the (fixed) true effect.
    ci_low : float
        Lower confidence-interval bound (`nan` if it could not be found).
    ci_high : float
        Upper confidence-interval bound (`nan` if it could not be found).
    effect_stat : float
        Statistic of the test of no effect (H0: the true effect is 0), puniform's `L.0`.
    effect_pval : float
        One-sided p-value of the test of no effect (likelihood-ratio for method `"ML"`).
    bias_stat : float
        Statistic of the publication-bias test, puniform's `L.pb`: the conditional p-values are
        evaluated at the fixed-effect estimate of all studies.
    bias_pval : float
        One-sided p-value of the publication-bias test (likelihood-ratio for method `"ML"`).
    fe_estimate : float
        Fixed-effect estimate from all studies, which the bias test uses.
    fe_se : float
        Standard error of `fe_estimate`.
    fe_ci_low : float
        Lower confidence bound of `fe_estimate`.
    fe_ci_high : float
        Upper confidence bound of `fe_estimate`.
    k_sig : int
        Number of significant studies on the chosen side, which the estimate is based on.
    k : int
        Total number of studies.
    method : str
        Estimator: `"P"`, `"LNP"`, `"LN1MINP"` or `"ML"`.
    side : str
        Side on which studies are taken to be selected: `"right"` or `"left"`.
    alpha : float
        Two-sided significance level; studies are significant if their one-sided p-value on
        `side` is below `alpha / 2`.
    conf_level : float
        Confidence level for the CIs.
    original : MetaResult
        Unadjusted pooled result (for comparison).
    """

    def __init__(
        self,
        *,
        estimate: float,
        ci_low: float,
        ci_high: float,
        effect_stat: float,
        effect_pval: float,
        bias_stat: float,
        bias_pval: float,
        fe_estimate: float,
        fe_se: float,
        fe_ci_low: float,
        fe_ci_high: float,
        k_sig: int,
        k: int,
        method: str,
        side: str,
        alpha: float,
        conf_level: float,
        original: MetaResult,
    ) -> None:
        self.estimate = estimate
        self.ci_low = ci_low
        self.ci_high = ci_high
        self.effect_stat = effect_stat
        self.effect_pval = effect_pval
        self.bias_stat = bias_stat
        self.bias_pval = bias_pval
        self.fe_estimate = fe_estimate
        self.fe_se = fe_se
        self.fe_ci_low = fe_ci_low
        self.fe_ci_high = fe_ci_high
        self.k_sig = k_sig
        self.k = k
        self.method = method
        self.side = side
        self.alpha = alpha
        self.conf_level = conf_level
        self.original = original

    def _columns(self) -> dict[str, Any]:
        return _row(
            estimate=self.estimate,
            ci_low=self.ci_low,
            ci_high=self.ci_high,
            effect_stat=self.effect_stat,
            effect_pval=self.effect_pval,
            bias_stat=self.bias_stat,
            bias_pval=self.bias_pval,
            fe_estimate=self.fe_estimate,
            fe_se=self.fe_se,
            fe_ci_low=self.fe_ci_low,
            fe_ci_high=self.fe_ci_high,
            k_sig=self.k_sig,
            k=self.k,
            method=self.method,
            side=self.side,
            alpha=self.alpha,
            conf_level=self.conf_level,
        )

    def _summary(self, fmt: _Format, back_transform: bool) -> Summary:
        level = fmt.level(self.conf_level)
        measure = self._measure()
        adjusted = [
            ("Method", self.method),
            ("Significant studies", f"{self.k_sig} of {self.k}"),
            ("Unadjusted estimate", fmt.num(self.original.estimate)),
        ]
        adjusted += _estimate_rows(
            fmt, measure, self.estimate, self.ci_low, self.ci_high, self.conf_level, back_transform
        )
        sections = [
            ("Adjusted estimate", adjusted),
            (
                "Test of no effect",
                [("Statistic", fmt.num(self.effect_stat)), ("p-value", fmt.p(self.effect_pval))],
            ),
            (
                "Publication bias test",
                [("Statistic", fmt.num(self.bias_stat)), ("p-value", fmt.p(self.bias_pval))],
            ),
            (
                "Fixed effect (all studies)",
                [
                    ("Estimate", fmt.num(self.fe_estimate)),
                    ("SE", fmt.num(self.fe_se)),
                    (f"{level} CI", fmt.ci(self.fe_ci_low, self.fe_ci_high)),
                ],
            ),
        ]
        return Summary(
            "p-uniform",
            subtitle=[f"side = {self.side}, α = {self.alpha:g}"],
            sections=sections,
        )

    def __repr__(self) -> str:
        pct = int(self.conf_level * 100)
        unadj = float(self.original.estimate)

        def fmt_p(p: float) -> str:
            return f"p={p:.4f}" if p >= 0.0001 else "p<0.0001"

        return (
            f"PuniformResult(method={self.method!r}, side={self.side!r}, k={self.k}, "
            f"k_sig={self.k_sig}, α={self.alpha})\n"
            f"  unadjusted  = {unadj:.4f}\n"
            f"  fixed effect= {self.fe_estimate:.4f}\n"
            f"  adjusted    = {self.estimate:.4f}  "
            f"{pct}% CI [{self.ci_low:.4f}, {self.ci_high:.4f}]\n"
            f"  effect test = {self.effect_stat:.4f}  {fmt_p(self.effect_pval)}\n"
            f"  bias test   = {self.bias_stat:.4f}  {fmt_p(self.bias_pval)}"
        )


def puniform(
    result: MetaResult,
    *,
    side: str | None = None,
    method: str = "P",
    alpha: float = 0.05,
    conf_level: float = 0.95,
) -> PuniformResult:
    """Apply the p-uniform method to correct for publication bias (van Assen et al., 2015).

    p-uniform assumes that only statistically significant studies on one side are selected for
    publication, and that the studies share one true effect. Given the true effect, the
    conditional p-values of the significant studies (their p-values divided by the
    significance threshold) are uniform. The estimate is the effect at which they look most
    uniform. It follows `puniform()` in the R package puniform, for effect sizes given as `yi`
    and `vi`.

    Parameters
    ----------
    result : MetaResult
        Unadjusted pooled result from `meta()`. It provides the studies, is kept for
        comparison, and is used to choose `side` when it is not given.
    side : str or None
        `"right"` if significant positive effects are taken to be selected, `"left"` for
        negative ones. The R package has no default; here the default `None` takes the sign of
        the unadjusted estimate.
    method : str
        How uniformity is measured: `"P"` (default, as in puniform) sets the sum of the
        conditional p-values to its expectation; `"LNP"` and `"LN1MINP"` use the sums of
        −log q and −log(1 − q) (gamma distributed); `"ML"` maximizes the likelihood of the
        significant studies, truncated at the significance threshold.
    alpha : float
        Two-sided significance level; a study is significant if its one-sided p-value on `side`
        is below `alpha / 2`. Default 0.05.
    conf_level : float
        Confidence level for the CIs. Default 0.95 (fixed at 0.95 in puniform).

    Returns
    -------
    PuniformResult

    Raises
    ------
    ValueError
        If `side`, `method`, `alpha` or `conf_level` is invalid, a sampling variance is not
        positive, or no study is significant on `side`.

    Warns
    -----
    RuntimeWarning
        If the estimate or a confidence bound cannot be found; it is then `nan`.

    Notes
    -----
    The CI inverts the same statistic: the Irwin-Hall distribution of a sum of uniforms for
    `"P"`, the gamma distribution for `"LNP"` and `"LN1MINP"`, and a likelihood-ratio test
    for `"ML"`. The test of no effect evaluates the statistic at 0. The publication-bias test
    evaluates it at the fixed-effect estimate of all studies: if that estimate is inflated by
    selection, the conditional p-values there are too large. For `"ML"` both tests are
    likelihood-ratio tests, and so two-sided.

    Tail probabilities are computed on the log scale throughout. Where puniform switches to an
    asymptotic approximation (a study more than 38 standard errors beyond the true effect),
    glassdelta's results are exact, and can differ slightly from puniform's.

    Examples
    --------
    In the BCG trials the vaccine lowers the risk of tuberculosis (negative log risk ratios),
    so `side` is taken as `"left"`:

    ```{python}
    import pandas as pd
    import glassdelta as gd

    bcg = pd.DataFrame({
        "tpos": [4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27],
        "tneg": [119, 300, 228, 13536, 5036, 1361, 2537, 87886, 7470, 1699, 50448, 2493, 16886],
        "cpos": [11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29],
        "cneg": [128, 274, 209, 12619, 5761, 1079, 619, 87892, 7232, 1600, 27197, 2338, 17825],
    })
    es = gd.effect_size(bcg, measure="RR", ai="tpos", bi="tneg", ci="cpos", di="cneg")
    m = gd.meta(es)
    gd.puniform(m)
    ```
    """
    es = _check_meta_result(result, "puniform").es
    if side is None:
        side = "right" if result.estimate >= 0.0 else "left"
    side = _check_choice("side", side, _PU_SIDES)
    method = _check_choice("method", method, _PU_METHODS)
    if not 0.0 < alpha < 1.0:
        raise ValueError("`alpha` must be in (0, 1).")
    _check_conf_level(conf_level)

    vi = np.asarray(es.vi, dtype=float)
    # Work on the right-hand side, as puniform does: flip left-sided effects.
    sgn = -1.0 if side == "left" else 1.0
    yi = sgn * np.asarray(es.yi, dtype=float)
    k = es.k

    # Fixed-effect estimate of all studies.
    wi = 1.0 / vi
    fe_est = float(np.sum(wi * yi) / np.sum(wi))
    fe_se = float(np.sqrt(1.0 / np.sum(wi)))
    z_crit = float(norm.ppf((1.0 + conf_level) / 2.0))

    zcv = float(norm.isf(alpha / 2.0))
    si_all = np.sqrt(vi)
    sig = norm.sf(yi / si_all) < alpha / 2.0
    k_sig = int(sig.sum())
    if k_sig == 0:
        raise ValueError(f"No study is significant on the {side} side.")
    si = si_all[sig]
    zi = yi[sig] / si
    x0 = float(np.mean(yi[sig]))
    step = float(np.max(si))
    tail = (1.0 - conf_level) / 2.0

    if method == "ML":

        def lr(d: float) -> float:
            return 2.0 * (_pu_loglik(est, zi, si, zcv) - _pu_loglik(d, zi, si, zcv))

        est = _pu_solve(lambda d: _pu_score(d, zi, si, zcv), x0, step, increasing=False)
        if np.isfinite(est):
            crit = float(chi2.ppf(conf_level, df=1))
            ci_lo = _pu_expand_root(lambda d: lr(d) - crit, est, step, -1.0)
            ci_hi = _pu_expand_root(lambda d: lr(d) - crit, est, step, 1.0)
            effect_stat, bias_stat = lr(0.0), lr(fe_est)
        else:
            ci_lo = ci_hi = effect_stat = bias_stat = float("nan")
        effect_pval = float(chi2.sf(effect_stat, df=1))
        bias_pval = float(chi2.sf(bias_stat, df=1))
    else:
        from scipy.stats import gamma

        def stat(d: float) -> float:
            return _pu_stat(d, zi, si, zcv, method)

        increasing = method != "LNP"  # Σq and Σ−log(1−q) rise with d; Σ−log q falls
        if method == "P":
            target = k_sig / 2.0
            t_lo, t_hi = _irwin_hall_ppf(tail, k_sig), _irwin_hall_ppf(1.0 - tail, k_sig)
        else:
            target = float(k_sig)
            t_lo, t_hi = gamma.ppf(tail, k_sig), gamma.ppf(1.0 - tail, k_sig)
            if method == "LNP":
                t_lo, t_hi = t_hi, t_lo
        est = _pu_solve(lambda d: stat(d) - target, x0, step, increasing)
        start = est if np.isfinite(est) else x0
        ci_lo = _pu_solve(lambda d: stat(d) - t_lo, start, step, increasing)
        ci_hi = _pu_solve(lambda d: stat(d) - t_hi, start, step, increasing)

        s0, s_fe = stat(0.0), stat(fe_est)
        if method == "P":
            scale = np.sqrt(k_sig / 12.0)
            effect_stat, bias_stat = (s0 - target) / scale, (s_fe - target) / scale
            effect_pval, bias_pval = float(norm.cdf(effect_stat)), float(norm.sf(bias_stat))
        elif method == "LNP":
            effect_stat, bias_stat = s0, s_fe
            effect_pval, bias_pval = float(gamma.sf(s0, k_sig)), float(gamma.cdf(s_fe, k_sig))
        else:
            effect_stat, bias_stat = s0, s_fe
            effect_pval, bias_pval = float(gamma.cdf(s0, k_sig)), float(gamma.sf(s_fe, k_sig))

    if not np.isfinite(est):
        warnings.warn(
            "puniform() could not find the estimate; it is returned as nan.",
            RuntimeWarning,
            stacklevel=2,
        )
    elif not (np.isfinite(ci_lo) and np.isfinite(ci_hi)):
        warnings.warn(
            "puniform() could not find a confidence bound; it is returned as nan.",
            RuntimeWarning,
            stacklevel=2,
        )

    # Back to the original direction.
    lo, hi = (ci_lo, ci_hi) if side == "right" else (-ci_hi, -ci_lo)
    fe_lo, fe_hi = fe_est - z_crit * fe_se, fe_est + z_crit * fe_se
    if side == "left":
        fe_lo, fe_hi = -fe_hi, -fe_lo
    return PuniformResult(
        estimate=float(sgn * est),
        ci_low=float(lo),
        ci_high=float(hi),
        effect_stat=float(effect_stat),
        effect_pval=effect_pval,
        bias_stat=float(bias_stat),
        bias_pval=bias_pval,
        fe_estimate=sgn * fe_est,
        fe_se=fe_se,
        fe_ci_low=fe_lo,
        fe_ci_high=fe_hi,
        k_sig=k_sig,
        k=k,
        method=method,
        side=side,
        alpha=alpha,
        conf_level=conf_level,
        original=result,
    )


# ── Robust variance estimation ────────────────────────────────────────────────

_RVE_MODELS = ("CORR", "HIER")


def _rve_moments_corr(
    X: NDArray[_F64],
    e: NDArray[_F64],
    w: NDArray[_F64],
    codes: NDArray[np.intp],
    n_clusters: int,
    k_obs: NDArray[_F64],
    rho: float,
) -> tuple[float, float]:
    """robumeta's moment estimator of τ² for correlated effects, and its I² (%).

    `w` are the initial weights 1/(k_j · mean(v_j)), and `e` the residuals of the fit with them.
    """
    Q = np.linalg.inv(X.T @ (w[:, None] * X))
    s = np.zeros((n_clusters, X.shape[1]))
    np.add.at(s, codes, w[:, None] * X)  # Σ_i w_i x_i per cluster
    t = np.zeros((n_clusters, X.shape[1]))
    np.add.at(t, codes, X)  # Σ_i x_i per cluster
    c = w / k_obs  # constant within a cluster
    c_j = np.zeros(n_clusters)
    c_j[codes] = c
    q_e = float(np.sum(w * e**2))
    denom = float(np.sum(w)) - float(np.trace(Q @ (s.T @ s)))
    term_a = float(np.trace(Q @ (X.T @ (c[:, None] * X))))
    term_b = float(np.trace(Q @ ((c_j[:, None] * t).T @ t - X.T @ (c[:, None] * X))))
    tau2 = max(0.0, (q_e - n_clusters + term_a) / denom + rho * term_b / denom)
    df = n_clusters - term_a - rho * term_b
    # robumeta's (Q_E − df)/Q_E is −Inf for identical effects (Q_E = 0), which it truncates to 0.
    i2 = max(0.0, (q_e - df) / q_e * 100.0) if q_e > 0.0 else 0.0
    return tau2, i2


def _rve_moments_hier(
    X: NDArray[_F64],
    e: NDArray[_F64],
    vi: NDArray[_F64],
    codes: NDArray[np.intp],
    n_clusters: int,
    k_obs: NDArray[_F64],
) -> tuple[float, float]:
    """robumeta's moment estimators of τ² (between studies) and ω² (between effects within a
    study) for hierarchical effects, from the fit with weights 1/v."""
    w = 1.0 / vi
    m, p = X.shape
    Q = np.linalg.inv(X.T @ (w[:, None] * X))
    s = np.zeros((n_clusters, p))
    np.add.at(s, codes, w[:, None] * X)
    t = np.zeros((n_clusters, p))
    np.add.at(t, codes, X)
    k_j = np.bincount(codes, minlength=n_clusters).astype(float)
    xjx = t.T @ t
    xwjx = s.T @ t  # Σ X_j' W_j J X_j
    xwjwx = s.T @ s
    xwwx = X.T @ ((w**2)[:, None] * X)
    xwjjx = (k_j[:, None] * s).T @ t  # J J = k_j J

    def tr(a: NDArray[_F64]) -> float:
        return float(np.trace(Q @ a))

    q_e = float(np.sum(w * e**2))
    q_a = float(np.sum(np.bincount(codes, weights=e, minlength=n_clusters) ** 2))
    sum_w = float(np.sum(w))
    a1 = float(np.sum(k_j**2)) - tr(xwjjx.T) - tr(xwjjx) + float(np.trace(Q @ xjx @ Q @ xwjwx))
    b1 = m - tr(xwjx) - tr(xwjx.T) + float(np.trace(Q @ xjx @ Q @ xwwx))
    c1 = float(np.sum(vi)) - tr(xjx)
    a2 = sum_w - tr(xwjwx)
    b2 = sum_w - tr(xwwx)
    c2 = m - p
    omega2 = max(0.0, ((q_a - c1) * a2 - (q_e - c2) * a1) / (b1 * a2 - b2 * a1))
    tau2 = max(0.0, (q_e - c2) / a2 - omega2 * b2 / a2)
    return tau2, omega2


class RveResult(Result):
    """Results of a robust variance estimation (RVE) analysis.

    Attributes
    ----------
    coef : ndarray, shape (p,)
        Regression coefficients, in the order of the columns of `X`.
    se : ndarray, shape (p,)
        Robust standard errors.
    ci_low : ndarray, shape (p,)
        Lower CI bounds.
    ci_high : ndarray, shape (p,)
        Upper CI bounds.
    stat : ndarray, shape (p,)
        t-statistics (coef / se).
    pval : ndarray, shape (p,)
        Two-sided p-values from t(df).
    df : ndarray, shape (p,)
        Degrees of freedom of each coefficient's t test: Satterthwaite with the small-sample
        correction, otherwise `n_clusters - p`.
    V_robust : ndarray, shape (p, p)
        Robust variance-covariance matrix of the coefficients.
    weights : ndarray, shape (k,)
        Weights of the final fit.
    tau2 : float
        Between-study variance in the weights (estimated, unless it was given).
    omega2 : float
        Variance between effects within a study (`"HIER"` only; `nan` otherwise).
    i2 : float
        I² (%) of the correlated-effects model (`"CORR"` only; `nan` otherwise).
    k : int
        Total number of effect sizes.
    n_clusters : int
        Number of clusters.
    model : str
        Working model for the weights: `"CORR"` or `"HIER"`.
    rho : float
        Assumed within-cluster correlation (used for τ² under `"CORR"`).
    small_sample : bool
        Whether the CR2 small-sample correction and Satterthwaite df were used.
    conf_level : float
        Confidence level.
    predictor_names : list of str
        Names of the coefficients.
    """

    def __init__(
        self,
        *,
        coef: NDArray[_F64],
        se: NDArray[_F64],
        ci_low: NDArray[_F64],
        ci_high: NDArray[_F64],
        stat: NDArray[_F64],
        pval: NDArray[_F64],
        df: NDArray[_F64],
        V_robust: NDArray[_F64],
        weights: NDArray[_F64],
        tau2: float,
        omega2: float,
        i2: float,
        k: int,
        n_clusters: int,
        model: str,
        rho: float,
        small_sample: bool,
        conf_level: float,
        predictor_names: list[str],
    ) -> None:
        self.coef = coef
        self.se = se
        self.ci_low = ci_low
        self.ci_high = ci_high
        self.stat = stat
        self.pval = pval
        self.df = df
        self.V_robust = V_robust
        self.weights = weights
        self.tau2 = tau2
        self.omega2 = omega2
        self.i2 = i2
        self.k = k
        self.n_clusters = n_clusters
        self.model = model
        self.rho = rho
        self.small_sample = small_sample
        self.conf_level = conf_level
        self.predictor_names = predictor_names

    def _columns(self) -> dict[str, Any]:
        return {
            "term": list(self.predictor_names),
            "coef": self.coef,
            "se": self.se,
            "stat": self.stat,
            "df": self.df,
            "pval": self.pval,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
        }

    def _summary(self, fmt: _Format, back_transform: bool) -> Summary:
        level = fmt.level(self.conf_level)
        columns = {
            "Term": list(self.predictor_names),
            "Estimate": [fmt.num(x) for x in self.coef],
            "SE": [fmt.num(x) for x in self.se],
            "t": [fmt.num(x) for x in self.stat],
            "df": [f"{x:.2f}" for x in self.df],
            "p-value": [fmt.p(x) for x in self.pval],
            f"{level} CI": [fmt.ci(a, b) for a, b in zip(self.ci_low, self.ci_high, strict=True)],
        }
        correction = "CR2" if self.small_sample else "CR1p"
        if self.model == "CORR":
            fit = f"τ² = {fmt.num(self.tau2)}, I² = {fmt.pct(self.i2)} (ρ = {self.rho:g})"
        else:
            fit = f"τ² = {fmt.num(self.tau2)}, ω² = {fmt.num(self.omega2)}"
        notes = []
        if self.small_sample and np.any(self.df < 4.0):
            notes.append("df < 4 for some coefficients; their tests are unreliable.")
        return Summary(
            "Robust variance estimation",
            subtitle=[
                f"model = {self.model}, k = {self.k}, clusters = {self.n_clusters}, {correction}",
                fit,
            ],
            columns=columns,
            notes=notes,
        )

    def __repr__(self) -> str:
        pct = int(self.conf_level * 100)
        corr = "CR2" if self.small_sample else "CR1p"
        lines = [f"RveResult(model={self.model!r}, k={self.k}, clusters={self.n_clusters}, {corr})"]
        if self.model == "CORR":
            lines.append(f"  τ²={self.tau2:.4f}  I²={self.i2:.2f}%  (rho={self.rho})")
        else:
            lines.append(f"  τ²={self.tau2:.4f}  ω²={self.omega2:.4f}")
        for j, name in enumerate(self.predictor_names):
            p = self.pval[j]
            p_str = f"{p:.4f}" if p >= 0.0001 else "<0.0001"
            lines.append(
                f"  {name:<20s}  est={self.coef[j]:.4f}  "
                f"SE={self.se[j]:.4f}  df={self.df[j]:.2f}  "
                f"{pct}%CI[{self.ci_low[j]:.4f},{self.ci_high[j]:.4f}]  "
                f"p={p_str}"
            )
        if self.small_sample and np.any(self.df < 4.0):
            lines.append("  Note: df < 4 for some coefficients; their tests are unreliable.")
        return "\n".join(lines)


def rve(
    es: EffectSizeResult,
    cluster: Any,
    *,
    X: Any = None,
    model: str = "CORR",
    rho: float = 0.8,
    tau2: float | None = None,
    small_sample: bool = True,
    conf_level: float = 0.95,
    predictor_names: list[str] | None = None,
) -> RveResult:
    """Apply robust variance estimation (RVE) for dependent effect sizes.

    Fits a pooled estimate or a meta-regression with cluster-robust (sandwich) standard errors,
    for studies (clusters) that contribute several dependent effect sizes whose covariances are
    unknown (Hedges, Tipton & Johnson, 2010). It follows `robu()` in the R package robumeta,
    whose small-sample results agree with clubSandwich's CR2 and Satterthwaite tests.

    Parameters
    ----------
    es : EffectSizeResult
        Effect sizes and sampling variances from `effect_size()`.
    cluster : array-like
        Cluster (study) label of each effect size, in the order of `es`.
    X : array-like, shape (k, p), or DataFrame-like, optional
        Design matrix, including the intercept column: an array or a data frame (pandas, polars,
        PyArrow, or any Narwhals-compatible frame, lazy frames included). If `None`, a column of
        ones (an intercept-only model, the pooled estimate).
    model : str
        Working model for the weights. `"CORR"` (correlated effects, the default, as in
        robumeta) gives effect i in study j the weight 1/(k_j(v̄_j + τ²)), where k_j is the
        study's number of effects and v̄_j their mean variance. `"HIER"` (hierarchical effects)
        uses 1/(v_i + τ² + ω²).
    rho : float
        Assumed correlation between effects in a study, in [0, 1]. Default 0.8. It enters only
        the τ² estimate of the `"CORR"` model.
    tau2 : float, optional
        Fix τ² of the `"CORR"` weights instead of estimating it. By default, the variance
        components are estimated by robumeta's method of moments.
    small_sample : bool
        Use the CR2 bias-reduced sandwich estimator with Satterthwaite degrees of freedom
        (Tipton, 2015). Default `True`. With `False`, the sandwich estimator is scaled by
        N/(N − p) and the t tests use N − p df, where N is the number of clusters. This is
        robumeta's `small = FALSE`, and clubSandwich's CR1p with `test = "naive-tp"`.
    conf_level : float
        Confidence level for the coefficient CIs. Default 0.95.
    predictor_names : list of str, optional
        Names for the coefficients. Defaults to the column names of a data frame `X`, and
        otherwise to `['intercept', 'x1', ...]`.

    Returns
    -------
    RveResult

    Raises
    ------
    ValueError
        If the inputs are not finite or don't match in length, a sampling variance is not
        positive, `X` is not of full column rank, there are no more clusters than
        coefficients, `model="HIER"` has only one effect size per cluster, or `model`, `rho`,
        `tau2` or `conf_level` is invalid.

    Warns
    -----
    RuntimeWarning
        If a cluster's CR2 adjustment needs a generalized inverse. This happens when a
        covariate is nonzero in that cluster only, which leaves the cluster with full leverage.

    Notes
    -----
    The point estimates are weighted least squares with the weights of `model`; only the
    standard errors are robust. They remain valid even if the working model is wrong. Under
    CR2, each coefficient has its own df, and Tipton (2015) advises not to trust a t test with
    df below 4.

    Examples
    --------
    ```{python}
    import numpy as np
    import glassdelta as gd

    rng = np.random.default_rng(23)
    k = 20
    yi = rng.normal(0.3, 0.4, k)
    vi = rng.uniform(0.02, 0.08, k)
    cluster = np.repeat(np.arange(1, 6), 4)  # 5 clusters of 4
    es = gd.EffectSizeResult(yi=yi, vi=vi, measure="SMD")
    gd.rve(es, cluster)
    ```
    """
    model = _check_choice("model", model, _RVE_MODELS)
    if not 0.0 <= rho <= 1.0:
        raise ValueError("`rho` must be in [0, 1].")
    if tau2 is not None:
        if model != "CORR":
            raise ValueError('`tau2` can only be fixed for model="CORR".')
        if not (np.isfinite(tau2) and tau2 >= 0.0):
            raise ValueError("`tau2` must be non-negative.")
    _check_conf_level(conf_level)

    k = es.k
    cluster_arr = np.asarray(cluster)
    if cluster_arr.shape != (k,):
        raise ValueError(f"`cluster` must have one label per effect size ({k}).")
    frame = None
    if X is None:
        X_mat = np.ones((k, 1))
    else:
        if isinstance(nw.from_native(X, pass_through=True), (nw.DataFrame, nw.LazyFrame)):
            frame = _to_frame(X)
            if predictor_names is None:
                predictor_names = list(frame.columns)
            X = frame.to_numpy()
        X_mat = np.asarray(X, dtype=float)
        if X_mat.ndim == 1:
            X_mat = X_mat.reshape(-1, 1)
        if X_mat.ndim != 2 or X_mat.shape[0] != k:
            raise ValueError(f"`X` must have one row per effect size ({k}).")
        if not np.all(np.isfinite(X_mat)):
            raise ValueError("`X` must be finite.")

    es, keep = _omit_missing(es, "rve")
    cluster_arr = _keep_rows(cluster_arr, keep)
    X_mat = _keep_rows(X_mat, keep)
    yi = np.asarray(es.yi, dtype=float)
    vi = np.asarray(es.vi, dtype=float)
    k = es.k
    p = X_mat.shape[1]
    if np.linalg.matrix_rank(X_mat) < p:
        raise ValueError("`X` is not of full column rank.")
    if predictor_names is None:
        predictor_names = ["intercept"] + [f"x{j}" for j in range(1, p)]
    elif len(predictor_names) != p:
        raise ValueError(f"`predictor_names` must have {p} names.")

    _, codes = np.unique(cluster_arr, return_inverse=True)
    codes = codes.reshape(-1)
    n_clusters = int(codes.max()) + 1
    if n_clusters <= p:
        raise ValueError(f"rve() needs more clusters ({n_clusters}) than coefficients ({p}).")
    counts = np.bincount(codes).astype(float)
    if model == "HIER" and counts.max() == 1.0:
        # ω² is then not identified (robumeta stops with a singular matrix).
        raise ValueError(
            'model="HIER" needs at least one cluster with more than one effect size; '
            "with one effect size per cluster, use meta() instead."
        )
    k_obs = counts[codes]
    vbar = (np.bincount(codes, weights=vi) / counts)[codes]

    def wls(w: NDArray[_F64]) -> tuple[NDArray[_F64], NDArray[_F64], NDArray[_F64]]:
        Q = np.linalg.inv(X_mat.T @ (w[:, None] * X_mat))
        b = Q @ (X_mat.T @ (w * yi))
        return b, Q, yi - X_mat @ b

    # Variance components, from a first fit with the weights at τ² = ω² = 0.
    omega2 = i2 = float("nan")
    if model == "CORR":
        w0 = 1.0 / (k_obs * vbar)
        _, _, e0 = wls(w0)
        tau2_est, i2 = _rve_moments_corr(X_mat, e0, w0, codes, n_clusters, k_obs, rho)
        tau2_val = tau2_est if tau2 is None else float(tau2)
        w = 1.0 / (k_obs * (vbar + tau2_val))
    else:
        _, _, e0 = wls(1.0 / vi)
        tau2_val, omega2 = _rve_moments_hier(X_mat, e0, vi, codes, n_clusters, k_obs)
        w = 1.0 / (vi + tau2_val + omega2)

    beta, Q, resid = wls(w)

    if not small_sample:
        g = np.zeros((n_clusters, p))
        np.add.at(g, codes, (w * resid)[:, None] * X_mat)
        V_robust = Q @ (g.T @ g) @ Q * (n_clusters / (n_clusters - p))
        df_arr = np.full(p, float(n_clusters - p))
    else:
        # CR2: e_j is replaced by A_j e_j, with A_j = Φ^½ [Φ^½ (Φ − X_j Q X_j') Φ^½]^(−½) Φ^½ and
        # the working covariance Φ_j = diag(1 / w_j). Under "CORR", w is constant in a cluster
        # and A_j reduces to (I − H_jj)^(−½).
        meat = np.zeros((p, p))
        P_list = []
        singular = []
        for j in range(n_clusters):
            idx = np.flatnonzero(codes == j)
            X_j = X_mat[idx]
            phi_h = 1.0 / np.sqrt(w[idx])
            inner = phi_h[:, None] * (np.diag(phi_h**2) - X_j @ Q @ X_j.T) * phi_h[None, :]
            lam, U = np.linalg.eigh(inner)
            keep = lam > 1e-10 * float(np.max(phi_h)) ** 4
            if not keep.all():
                singular.append(j)
            inv_sqrt = np.where(keep, 1.0 / np.sqrt(np.where(keep, lam, 1.0)), 0.0)
            A_j = phi_h[:, None] * (U * inv_sqrt) @ U.T * phi_h[None, :]
            g_j = X_j.T @ (w[idx] * (A_j @ resid[idx]))
            meat += np.outer(g_j, g_j)
            P_list.append((idx, A_j @ (w[idx][:, None] * X_j) @ Q))
        V_robust = Q @ meat @ Q

        # Satterthwaite df (Bell & McCaffrey, 2002), with Φ = W⁻¹: for coefficient i,
        # C = diag(a_j' Φ_j a_j) − B Q B', with a_j = A_j W_j X_j Q e_i and b_j = X_j' a_j.
        df_arr = np.empty(p)
        for i in range(p):
            d = np.empty(n_clusters)
            B = np.empty((n_clusters, p))
            for j, (idx, P_j) in enumerate(P_list):
                a_j = P_j[:, i]
                d[j] = float(np.sum(a_j**2 / w[idx]))
                B[j] = X_mat[idx].T @ a_j
            C = np.diag(d) - B @ Q @ B.T
            df_arr[i] = float(np.trace(C) ** 2 / np.sum(C * C))

        if singular:
            labels = np.unique(cluster_arr)[singular]
            warnings.warn(
                f"The CR2 adjustment of cluster(s) {', '.join(map(str, labels))} needs a "
                "generalized inverse: a covariate is nonzero in those clusters only.",
                RuntimeWarning,
                stacklevel=2,
            )

    se_arr = np.sqrt(np.diag(V_robust))
    with np.errstate(divide="ignore", invalid="ignore"):  # se = 0 for identical effects
        stat = beta / se_arr
    t_crit = t_dist.ppf((1.0 + conf_level) / 2.0, df=df_arr)
    pval = 2.0 * t_dist.sf(np.abs(stat), df=df_arr)

    result = RveResult(
        coef=beta,
        se=se_arr,
        ci_low=beta - t_crit * se_arr,
        ci_high=beta + t_crit * se_arr,
        stat=stat,
        pval=pval,
        df=df_arr,
        V_robust=V_robust,
        weights=w,
        tau2=tau2_val,
        omega2=omega2,
        i2=i2,
        k=k,
        n_clusters=n_clusters,
        model=model,
        rho=rho,
        small_sample=small_sample,
        conf_level=conf_level,
        predictor_names=list(predictor_names),
    )
    return _with_backend(result, frame if frame is not None else es)


# ── Mantel-Haenszel pooling ───────────────────────────────────────────────────


class MetaMHResult(Result):
    """Results of a Mantel-Haenszel meta-analysis for 2×2 table data.

    Attributes
    ----------
    estimate : float
        MH pooled estimate on the analysis scale: the log odds ratio or log risk ratio, or the
        risk difference, as metafor's `rma.mh()` reports it (and as `MetaResult` does). Use
        `np.exp()` for the OR or RR. nan when it is undefined (no events in one group across
        all studies, for OR and RR), as in metafor.
    ci_low : float
        Lower CI bound, on the same scale.
    ci_high : float
        Upper CI bound, on the same scale.
    se : float
        Standard error of `estimate`.
    zval : float
        z-statistic.
    pval : float
        Two-tailed p-value.
    q : float
        Cochran's Q test for heterogeneity: the per-study estimates around the MH estimate, with
        inverse-variance weights.
    q_df : int
        Degrees of freedom for Q: the number of studies with a per-study estimate, minus 1.
    q_pval : float
        p-value for Q.
    i2 : float
        I² heterogeneity statistic (%).
    h2 : float
        H² heterogeneity statistic, Q / q_df.
    cmh : float
        Cochran-Mantel-Haenszel test statistic of no association, on 1 df (`"OR"` only; nan
        otherwise).
    cmh_pval : float
        p-value for the CMH test.
    tarone : float
        Tarone's test for heterogeneity of the odds ratios (`"OR"` only; nan otherwise).
    tarone_df : int
        Degrees of freedom for Tarone's test: the number of informative tables, minus 1.
    tarone_pval : float
        p-value for Tarone's test (nan with fewer than two informative tables).
    k : int
        Number of studies.
    measure : str
        Effect-size measure: `'OR'`, `'RR'`, or `'RD'`.
    conf_level : float
        Confidence level.
    es : EffectSizeResult
        The per-study effects behind Q, with the counts (`es.inputs`) and labels of the k
        studies. As metafor's, `yi` and `vi` are NaN for a study left out of Q: one whose effect
        is undefined, or that has no events (or only events) in both groups, with `drop00`.
    """

    def __init__(
        self,
        *,
        es: EffectSizeResult,
        estimate: float,
        ci_low: float,
        ci_high: float,
        se: float,
        zval: float,
        pval: float,
        q: float,
        q_df: int,
        q_pval: float,
        i2: float,
        h2: float,
        cmh: float,
        cmh_pval: float,
        tarone: float,
        tarone_df: int,
        tarone_pval: float,
        k: int,
        measure: str,
        conf_level: float,
    ) -> None:
        self.es = es
        self.estimate = estimate
        self.ci_low = ci_low
        self.ci_high = ci_high
        self.se = se
        self.zval = zval
        self.pval = pval
        self.q = q
        self.q_df = q_df
        self.q_pval = q_pval
        self.i2 = i2
        self.h2 = h2
        self.cmh = cmh
        self.cmh_pval = cmh_pval
        self.tarone = tarone
        self.tarone_df = tarone_df
        self.tarone_pval = tarone_pval
        self.k = k
        self.measure = measure
        self.conf_level = conf_level

    def _columns(self) -> dict[str, Any]:
        return _row(
            estimate=self.estimate,
            se=self.se,
            zval=self.zval,
            pval=self.pval,
            ci_low=self.ci_low,
            ci_high=self.ci_high,
            q=self.q,
            q_df=self.q_df,
            q_pval=self.q_pval,
            i2=self.i2,
            h2=self.h2,
            cmh=self.cmh,
            cmh_pval=self.cmh_pval,
            tarone=self.tarone,
            tarone_df=self.tarone_df,
            tarone_pval=self.tarone_pval,
            k=self.k,
            measure=self.measure,
            conf_level=self.conf_level,
        )

    def _summary(self, fmt: _Format, back_transform: bool) -> Summary:
        pooled = [("Method", "Mantel-Haenszel"), ("k (studies)", str(self.k))]
        pooled += _estimate_rows(
            fmt,
            self.measure,
            self.estimate,
            self.ci_low,
            self.ci_high,
            self.conf_level,
            back_transform,
        )
        pooled += [
            ("SE", fmt.num(self.se)),
            ("z", fmt.num(self.zval)),
            ("p-value", fmt.p(self.pval)),
        ]
        heterogeneity = [
            ("Q", fmt.num(self.q)),
            ("df", str(self.q_df)),
            ("p(Q)", fmt.p(self.q_pval)),
            ("I²", fmt.pct(self.i2)),
            ("H²", fmt.num(self.h2)),
        ]
        sections = [("Pooled estimate", pooled), ("Heterogeneity", heterogeneity)]
        if self.measure == "OR":
            tests = [
                ("Cochran-Mantel-Haenszel", fmt.num(self.cmh)),
                ("p (CMH)", fmt.p(self.cmh_pval)),
                (f"Tarone, df = {self.tarone_df}", fmt.num(self.tarone)),
                ("p (Tarone)", fmt.p(self.tarone_pval)),
            ]
            sections.append(("Odds-ratio tests", tests))
        return Summary(
            "Mantel-Haenszel meta-analysis",
            subtitle=[f"measure = {self.measure}"],
            sections=sections,
        )

    def __repr__(self) -> str:
        def fmt_p(p: float) -> str:
            return "< 0.0001" if p < 0.0001 else f"{p:.4f}"

        pct = int(self.conf_level * 100)
        scale = "" if self.measure == "RD" else f" (log {self.measure})"
        lines = [
            f"MetaMHResult(measure={self.measure!r}, k={self.k})",
            f"  MH estimate{scale} = {self.estimate:.4f}  SE = {self.se:.4f}  "
            f"{pct}% CI [{self.ci_low:.4f}, {self.ci_high:.4f}]",
        ]
        if self.measure != "RD":
            lines.append(
                f"  {self.measure} = {np.exp(self.estimate):.4f}  "
                f"{pct}% CI [{np.exp(self.ci_low):.4f}, {np.exp(self.ci_high):.4f}]"
            )
        lines += [
            f"  z = {self.zval:.4f}  p = {fmt_p(self.pval)}",
            f"  Q({self.q_df}) = {self.q:.4f}  p(Q) = {fmt_p(self.q_pval)}  "
            f"I² = {self.i2:.1f}%  H² = {self.h2:.4f}",
        ]
        if self.measure == "OR":
            lines.append(f"  CMH = {self.cmh:.4f}  p = {fmt_p(self.cmh_pval)}")
            lines.append(
                f"  Tarone({self.tarone_df}) = {self.tarone:.4f}  p = {fmt_p(self.tarone_pval)}"
            )
        return "\n".join(lines)

    def labbe(
        self,
        *,
        back_transform: bool = False,
        ci: bool = False,
        pi: bool = False,
        width: int = 400,
        height: int = 400,
    ) -> Any:
        """Render a L'Abbé plot of this model.

        See `labbe_plot()`.

        Parameters
        ----------
        back_transform : bool
            Show probabilities or risks instead of the log scale. Default `False`.
        ci : bool
            Shade the confidence band of the effect line. Default `False`.
        pi : bool
            Shade the prediction band of the effect line, which for this fixed-effects model is
            the confidence band. Default `False`.
        width : int
            Chart width in pixels. Default 400.
        height : int
            Chart height in pixels. Default 400.

        Returns
        -------
        altair.Chart
        """
        from glassdelta._render_gt import labbe_plot

        return labbe_plot(
            self, back_transform=back_transform, ci=ci, pi=pi, width=width, height=height
        )


def meta_mh(
    data: Any,
    *,
    ai: str | None = None,
    bi: str | None = None,
    ci: str | None = None,
    di: str | None = None,
    measure: str | None = None,
    cc: float | None = 0.5,
    drop00: bool = True,
    correct: bool = True,
    conf_level: float = 0.95,
    labels: str | list[str] | None = None,
) -> MetaMHResult:
    """Pool 2×2 table studies using the Mantel-Haenszel method.

    The MH estimator is more stable than inverse-variance pooling for sparse data and rare events.
    It pools the raw cell counts directly, without first computing per-study log-odds ratios or
    risk ratios, so it needs no continuity correction. This follows metafor's `rma.mh()`: the
    variance is Robins, Breslow and Greenland's for OR, Greenland and Robins's for RR, and Sato,
    Greenland and Robins's for RD. For OR, the result also has the Cochran-Mantel-Haenszel test and
    Tarone's test for heterogeneity.

    The per-study estimates are used only for Cochran's Q (and I², H²), which is taken around the
    MH estimate. The estimate and its CI are on the analysis scale (the log OR or log RR, or the
    RD), as in `meta()` and metafor.

    Parameters
    ----------
    data : DataFrame-like or EffectSizeResult
        Study-level data with one row per study. Accepts pandas, polars, PyArrow, or any
        Narwhals-compatible frame, lazy frames included. Or the effect sizes `effect_size()`
        computed from 2×2 tables, whose counts, labels and measure are used (and then `ai`, `bi`,
        `ci`, `di` and `labels` are not given). Studies with a missing (NaN) count are omitted with a warning, as in
        metafor.
    ai : str
        Column name for events in group 1 (e.g. treatment). Required with a data frame.
    bi : str
        Column name for non-events in group 1. Required with a data frame.
    ci : str
        Column name for events in group 2 (e.g. control). Required with a data frame.
    di : str
        Column name for non-events in group 2. Required with a data frame.
    measure : str, optional
        Effect-size measure: `'OR'`, `'RR'`, or `'RD'`. Defaults to `'OR'` with a data frame, and
        to the measure of an `EffectSizeResult`.
    cc : float or None
        Continuity correction added to all four cells of a study with a zero cell, for the
        per-study estimates behind Q only (metafor's `add=1/2, to="only0"`). The MH estimate
        always uses the raw counts. Default 0.5. With `None`, studies with a zero cell have no
        per-study estimate and drop out of Q.
    drop00 : bool
        Leave studies with no events (or only events) in both groups out of Q. Default `True`,
        as in metafor. They still count in the MH estimate, to which they add nothing for OR and
        RR.
    correct : bool
        Apply the continuity correction of 1/2 in the CMH test. Default `True`.
    conf_level : float
        Confidence level. Default 0.95.
    labels : str or list of str, optional
        Study labels: a column name in `data`, or one label per row.

    Returns
    -------
    MetaMHResult

    Examples
    --------
    ```{python}
    import pandas as pd
    import glassdelta as gd

    bcg = pd.DataFrame({
        "tpos": [4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27],
        "tneg": [119, 300, 228, 13536, 5036, 1361, 2537, 87886, 7470, 1699, 50448, 2493, 16886],
        "cpos": [11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29],
        "cneg": [128, 274, 209, 12619, 5761, 1079, 619, 87892, 7232, 1600, 27197, 2338, 17825],
    })
    gd.meta_mh(bcg, ai="tpos", bi="tneg", ci="cpos", di="cneg", measure="OR")
    ```

    The effect sizes of the same tables give the same result:

    ```{python}
    es = gd.effect_size(bcg, measure="OR", ai="tpos", bi="tneg", ci="cpos", di="cneg")
    gd.meta_mh(es)
    ```
    """
    columns = {"ai": ai, "bi": bi, "ci": ci, "di": di}
    names: list[str] | None
    frame = None
    if isinstance(data, EffectSizeResult):
        if any(col is not None for col in columns.values()) or labels is not None:
            raise ValueError(
                "meta_mh() takes the counts and labels of an EffectSizeResult from it; don't "
                "pass `ai`, `bi`, `ci`, `di` or `labels` as well."
            )
        if data.inputs is None or any(key not in data.inputs for key in columns):
            raise ValueError(
                f"meta_mh() needs 2×2 counts, which this EffectSizeResult (measure "
                f"{data.measure!r}) doesn't have; compute it with effect_size() from ai, bi, ci "
                "and di."
            )
        if measure is None:
            measure = data.measure
        a, b, c, d = (data.inputs[key] for key in columns)
        names = data.labels
    else:
        absent = [key for key, col in columns.items() if col is None]
        if absent:
            raise ValueError(
                f"meta_mh() needs the column argument(s) {', '.join(absent)} with a data frame "
                "(or an EffectSizeResult with the counts)."
            )
        if measure is None:
            measure = "OR"
        frame = _to_frame(data)
        a, b, c, d = (
            np.asarray(frame[col].to_numpy(), dtype=np.float64)
            for col in columns.values()
            if col is not None
        )
        if labels is None:
            names = None
        else:
            names = [str(v) for v in (frame[labels] if isinstance(labels, str) else labels)]
            if len(names) != len(a):
                raise ValueError(
                    f"`labels` must have one entry per study ({len(a)}); got {len(names)}."
                )
    measure = _check_choice("measure", measure, ("OR", "RR", "RD"))
    _check_conf_level(conf_level)

    missing = np.isnan(a) | np.isnan(b) | np.isnan(c) | np.isnan(d)
    if missing.any():  # metafor omits these studies, with a warning
        shown = names if names is not None else [f"Study {i + 1}" for i in range(len(a))]
        dropped = np.flatnonzero(missing)
        n_dropped = len(dropped)
        warnings.warn(
            f"{n_dropped} {'study' if n_dropped == 1 else 'studies'} with NaN counts omitted "
            f"from meta_mh(): {', '.join(shown[i] for i in dropped)}.",
            stacklevel=2,
        )
        if n_dropped == len(a):
            raise ValueError("meta_mh() needs at least one study without NaN counts.")
        a, b, c, d = a[~missing], b[~missing], c[~missing], d[~missing]
        names = [shown[i] for i in np.flatnonzero(~missing)]

    # The per-study estimates behind Q (escalc's, with `drop00` and Inf/NaN as NA).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # undefined estimates are left out of Q below
        es = _compute_effects(
            measure, {"ai": a, "bi": b, "ci": c, "di": d}, names, cc, stacklevel=2
        )
    _with_backend(es, data if isinstance(data, EffectSizeResult) else frame)
    keep = np.isfinite(es.yi) & np.isfinite(es.vi)
    if drop00:
        keep &= ~(((a == 0) & (c == 0)) | ((b == 0) & (d == 0)))
    es.yi = np.where(keep, es.yi, np.nan)
    es.vi = np.where(keep, es.vi, np.nan)
    k = len(a)
    n1 = a + b
    n2 = c + d
    n = n1 + n2
    z_crit = float(norm.ppf((1.0 + conf_level) / 2.0))
    nan = float("nan")
    cmh = cmh_p = tarone = tarone_p = nan
    tarone_df = 0

    with np.errstate(divide="ignore", invalid="ignore"):
        if measure == "OR":
            r = a * d / n
            s = b * c / n
            r_sum, s_sum = float(r.sum()), float(s.sum())
            if r_sum == 0 or s_sum == 0:
                beta = se = nan
            else:
                beta = float(np.log(r_sum / s_sum))
                p_i = (a + d) / n
                q_i = (b + c) / n
                se = float(
                    np.sqrt(
                        0.5
                        * (
                            np.sum(p_i * r) / r_sum**2
                            + np.sum(p_i * s + q_i * r) / (r_sum * s_sum)
                            + np.sum(q_i * s) / s_sum**2
                        )
                    )
                )
            # Cochran-Mantel-Haenszel test, from the margins.
            xt = a + c
            yt = b + d
            if xt.sum() > 0 and yt.sum() > 0:
                dev = abs(float(np.sum(a - n1 / n * xt))) - (0.5 if correct else 0.0)
                cmh = dev**2 / float(np.sum(n1 / n * (n2 / n) * (xt * (yt / (n - 1)))))
                cmh_p = float(chi2.sf(cmh, 1))
            # Tarone's test, from the cell counts expected under the MH odds ratio.
            if np.isfinite(beta):
                psi = r_sum / s_sum
                if psi == 1:
                    n11 = n1 / n * xt
                else:
                    big_a = psi * (n1 + xt) + (n2 - xt)
                    big_b = np.sqrt(big_a**2 - 4.0 * n1 * xt * psi * (psi - 1.0))
                    n11 = (big_a - big_b) / (2.0 * (psi - 1.0))
                pos = (n11 > 0) & (xt > 0) & (yt > 0)
                e11 = n11[pos]
                e12 = n1[pos] - e11
                e21 = xt[pos] - e11
                e22 = e11 - n1[pos] - xt[pos] + n[pos]
                v = 1.0 / (1.0 / e11 + 1.0 / e12 + 1.0 / e21 + 1.0 / e22)
                resid = a[pos] - e11
                breslow_day = max(0.0, float(np.sum(resid**2 / v)))
                tarone = max(0.0, breslow_day - float(np.sum(resid)) ** 2 / float(np.sum(v)))
                tarone_df = int(pos.sum()) - 1
                if tarone_df > 0:
                    tarone_p = float(chi2.sf(tarone, tarone_df))
        elif measure == "RR":
            r_sum = float(np.sum(a * (n2 / n)))
            s_sum = float(np.sum(c * (n1 / n)))
            if a.sum() == 0 or c.sum() == 0:
                beta = se = nan
            else:
                beta = float(np.log(r_sum / s_sum))
                se = float(
                    np.sqrt(np.sum(n1 / n * (n2 / n) * (a + c) - a / n * c) / (r_sum * s_sum))
                )
        else:  # RD
            w_sum = float(np.sum(n1 * (n2 / n)))
            beta = float(np.sum(a * (n2 / n) - c * (n1 / n))) / w_sum
            se = float(
                np.sqrt(
                    (
                        beta
                        * float(
                            np.sum(
                                c * (n1 / n) ** 2
                                - a * (n2 / n) ** 2
                                + n1 / n * (n2 / n) * (n2 - n1) / 2
                            )
                        )
                        + float(np.sum(a * (n2 - c) / n + c * (n1 - a) / n)) / 2
                    )
                    / w_sum**2
                )
            )

    if not np.isfinite(beta):
        z_stat = nan
    elif se == 0.0:  # e.g. an RD with no events in any study: z = 0/0 = NaN, as in metafor
        z_stat = float(np.sign(beta) * np.inf) if beta != 0.0 else nan
    else:
        z_stat = beta / se
    p_val = float(2.0 * norm.sf(abs(z_stat))) if not np.isnan(z_stat) else nan

    # Heterogeneity, around the MH estimate.
    yi, vi = es.yi[keep], es.vi[keep]
    k_yi = len(yi)
    if k_yi > 1:
        q_stat = max(0.0, float(np.sum((yi - beta) ** 2 / vi))) if np.isfinite(beta) else nan
        q_df = k_yi - 1
        q_pval = float(chi2.sf(q_stat, df=q_df)) if np.isfinite(q_stat) else nan
        i2 = max(0.0, 100.0 * (q_stat - q_df) / q_stat) if np.isfinite(q_stat) else nan
        h2 = q_stat / q_df
    else:
        q_stat, q_df, q_pval, i2, h2 = 0.0, 0, 1.0, 0.0, 1.0

    return MetaMHResult(
        es=es,
        estimate=beta,
        ci_low=beta - z_crit * se,
        ci_high=beta + z_crit * se,
        se=se,
        zval=z_stat,
        pval=p_val,
        q=q_stat,
        q_df=q_df,
        q_pval=q_pval,
        i2=i2,
        h2=h2,
        cmh=cmh,
        cmh_pval=cmh_p,
        tarone=tarone,
        tarone_df=tarone_df,
        tarone_pval=tarone_p,
        k=k,
        measure=measure,
        conf_level=conf_level,
    )


# ── Equivalence testing (TOST) ────────────────────────────────────────────────


class EquivResult(Result):
    """Results of a TOST (Two One-Sided Tests) equivalence analysis.

    Attributes
    ----------
    estimate : float
        Pooled estimate.
    se : float
        Standard error of the pooled estimate (Hartung-Knapp adjusted, if the result is).
    df : int or None
        Degrees of freedom of the t reference distribution, k − 1, when the result uses the
        Hartung-Knapp adjustment. `None` for the standard normal.
    lower : float
        Lower equivalence bound.
    upper : float
        Upper equivalence bound.
    stat_lower : float
        Test statistic (estimate − lower) / se for H₀: θ ≤ lower.
    stat_upper : float
        Test statistic (estimate − upper) / se for H₀: θ ≥ upper.
    pval_lower : float
        One-sided p-value for the lower bound test.
    pval_upper : float
        One-sided p-value for the upper bound test.
    pval : float
        Combined TOST p-value: max(pval_lower, pval_upper).
    alpha : float
        Significance level of each one-sided test.
    equivalent : bool
        `True` when `pval < alpha` (equivalence established).
    ci_low : float
        Lower bound of the `(1 − 2*alpha)*100%` CI used for the CI-based
        equivalence decision.
    ci_high : float
        Upper bound of the `(1 − 2*alpha)*100%` CI.
    conf_level : float
        Confidence level of the interval used (= 1 − 2*alpha).
    original : MetaResult
        The underlying pooled result.
    """

    def __init__(
        self,
        *,
        estimate: float,
        se: float,
        df: int | None,
        lower: float,
        upper: float,
        stat_lower: float,
        stat_upper: float,
        pval_lower: float,
        pval_upper: float,
        pval: float,
        alpha: float,
        equivalent: bool,
        ci_low: float,
        ci_high: float,
        conf_level: float,
        original: MetaResult,
    ) -> None:
        self.estimate = estimate
        self.se = se
        self.df = df
        self.lower = lower
        self.upper = upper
        self.stat_lower = stat_lower
        self.stat_upper = stat_upper
        self.pval_lower = pval_lower
        self.pval_upper = pval_upper
        self.pval = pval
        self.alpha = alpha
        self.equivalent = equivalent
        self.ci_low = ci_low
        self.ci_high = ci_high
        self.conf_level = conf_level
        self.original = original

    def _columns(self) -> dict[str, Any]:
        return _row(
            estimate=self.estimate,
            se=self.se,
            df=self.df,
            lower=self.lower,
            upper=self.upper,
            stat_lower=self.stat_lower,
            stat_upper=self.stat_upper,
            pval_lower=self.pval_lower,
            pval_upper=self.pval_upper,
            pval=self.pval,
            alpha=self.alpha,
            equivalent=self.equivalent,
            ci_low=self.ci_low,
            ci_high=self.ci_high,
            conf_level=self.conf_level,
        )

    def _summary(self, fmt: _Format, back_transform: bool) -> Summary:
        level = fmt.level(self.conf_level)
        estimate = [
            ("Estimate", fmt.num(self.estimate)),
            ("SE", fmt.num(self.se)),
            (f"{level} CI", fmt.ci(self.ci_low, self.ci_high)),
            ("Reference distribution", "normal" if self.df is None else f"t({self.df})"),
        ]
        tests = [
            ("Statistic (lower bound)", fmt.num(self.stat_lower)),
            ("p (lower bound)", fmt.p(self.pval_lower)),
            ("Statistic (upper bound)", fmt.num(self.stat_upper)),
            ("p (upper bound)", fmt.p(self.pval_upper)),
            ("p (TOST)", fmt.p(self.pval)),
            ("Conclusion", "equivalent" if self.equivalent else "equivalence not established"),
        ]
        bounds = fmt.ci(self.lower, self.upper)
        return Summary(
            "Equivalence test (TOST)",
            subtitle=[f"bounds = {bounds}, α = {self.alpha:g}"],
            sections=[("Estimate", estimate), ("Two one-sided tests", tests)],
        )

    def __repr__(self) -> str:
        verdict = "EQUIVALENT" if self.equivalent else "not established"
        p_str = "< 0.0001" if self.pval < 0.0001 else f"{self.pval:.4f}"
        ref = "z" if self.df is None else f"t, df = {self.df}"
        bounds = f"[{self.lower:.4f}, {self.upper:.4f}]"
        return (
            f"EquivResult(bounds={bounds}, α={self.alpha})\n"
            f"  estimate = {self.estimate:.4f}  SE = {self.se:.4f}  ({ref})\n"
            f"  p (lower) = {self.pval_lower:.4f}  p (upper) = {self.pval_upper:.4f}\n"
            f"  p (TOST)  = {p_str}  →  {verdict}\n"
            f"  {100 * self.conf_level:g}% CI [{self.ci_low:.4f}, {self.ci_high:.4f}]  "
            f"bounds {bounds}"
        )


def equiv_test(
    result: MetaResult,
    *,
    lower: float,
    upper: float,
    alpha: float = 0.05,
) -> EquivResult:
    """Test whether the pooled effect falls within an equivalence region.

    Uses the Two One-Sided Tests (TOST) procedure: equivalence is established
    when both one-sided tests of H₀₁: θ ≤ lower and H₀₂: θ ≥ upper are
    rejected at level `alpha`. Equivalently, when the `(1 − 2*alpha)*100%`
    confidence interval lies entirely within [lower, upper].

    Parameters
    ----------
    result : MetaResult
        Pooled result from `meta()`. The tests use its pooled estimate and SE.
    lower : float
        Lower equivalence bound. Must be less than `upper`.
    upper : float
        Upper equivalence bound.
    alpha : float
        One-sided significance level for each TOST component, in (0, 0.5). Default 0.05,
        giving a 90% CI for the CI-based decision rule.

    Returns
    -------
    EquivResult

    Raises
    ------
    ValueError
        If `lower` or `upper` is not finite, `lower >= upper`, or `alpha` is not in (0, 0.5).

    Notes
    -----
    The tests use the reference distribution of `result`: the standard normal, or t with
    k − 1 degrees of freedom when `result` uses the Hartung-Knapp adjustment (as metafor's
    `rma(test="knha")` does), for fixed- and random-effects models alike. The CI is then the
    one `meta()` would report at level
    1 − 2·alpha, and matches metafor's `rma(level=100*(1-2*alpha))`.

    For log-scale measures (OR, RR, etc.) the bounds should be provided on
    the *log* scale (e.g., lower=log(0.8), upper=log(1.25) for a ±25%
    margin). Back-transform the estimate yourself before specifying bounds if
    you prefer working on the natural scale.

    Examples
    --------
    ```{python}
    import pandas as pd
    import numpy as np
    import glassdelta as gd

    bcg = pd.DataFrame({
        "tpos": [4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27],
        "tneg": [119, 300, 228, 13536, 5036, 1361, 2537, 87886, 7470, 1699, 50448, 2493, 16886],
        "cpos": [11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29],
        "cneg": [128, 274, 209, 12619, 5761, 1079, 619, 87892, 7232, 1600, 27197, 2338, 17825],
    })
    es = gd.effect_size(bcg, measure="OR", ai="tpos", bi="tneg", ci="cpos", di="cneg")
    m = gd.meta(es)
    # Test equivalence on log scale with ±log(2) bounds
    gd.equiv_test(m, lower=-np.log(2), upper=np.log(2))
    ```
    """
    _check_meta_result(result, "equiv_test")
    if not (np.isfinite(lower) and np.isfinite(upper)):
        raise ValueError("`lower` and `upper` must be finite.")
    if not lower < upper:
        raise ValueError(f"`lower` must be less than `upper`; got lower={lower}, upper={upper}.")
    if not 0.0 < alpha < 0.5:
        raise ValueError("`alpha` must be in (0, 0.5).")

    mu = float(result.estimate)
    se = float(result.se)
    stat_lo = (mu - lower) / se
    stat_hi = (mu - upper) / se

    df: int | None = None
    if result.hartung_knapp:
        df = result.k - 1
        p_lo = float(t_dist.sf(stat_lo, df))
        p_hi = float(t_dist.cdf(stat_hi, df))
        crit = float(t_dist.isf(alpha, df))
    else:
        p_lo = float(norm.sf(stat_lo))
        p_hi = float(norm.cdf(stat_hi))
        crit = float(norm.isf(alpha))
    pval = max(p_lo, p_hi)

    return EquivResult(
        estimate=mu,
        se=se,
        df=df,
        lower=float(lower),
        upper=float(upper),
        stat_lower=stat_lo,
        stat_upper=stat_hi,
        pval_lower=p_lo,
        pval_upper=p_hi,
        pval=pval,
        alpha=alpha,
        equivalent=pval < alpha,
        ci_low=mu - crit * se,
        ci_high=mu + crit * se,
        conf_level=1.0 - 2.0 * alpha,
        original=result,
    )


# ── Profile likelihood CI ─────────────────────────────────────────────────────


def _ml_profile_loglik(mu: float, yi: NDArray[_F64], vi: NDArray[_F64]) -> float:
    """The random-effects ML log-likelihood at a fixed μ, maximized over τ².

    The maximum lies in [0, max (yᵢ − μ)²], since the score in τ² is negative beyond it. The
    likelihood in τ² can be multimodal, so a grid uniform in τ finds the global maximum, and
    bounded Brent refines it.
    """
    r2 = (yi - mu) ** 2

    def ll(tau2: NDArray[_F64]) -> NDArray[_F64]:
        v = vi + tau2[:, None]
        return -0.5 * np.sum(np.log(2.0 * np.pi * v) + r2 / v, axis=1)

    r2_max = float(r2.max())
    grid = r2_max * np.linspace(0.0, 1.0, 101) ** 2
    vals = ll(grid)
    i = int(np.argmax(vals))
    best = float(vals[i])
    if r2_max == 0.0:
        return best
    res = minimize_scalar(
        lambda t: -float(ll(np.array([t]))[0]),
        bounds=(float(grid[max(i - 1, 0)]), float(grid[min(i + 1, 100)])),
        method="bounded",
        options={"xatol": 1e-14 * r2_max},
    )
    return max(best, -float(res.fun))


def _profile_limit(f: Any, start: float, direction: float, step: float) -> float:
    """The root of `f` (positive at `start`) in `direction` from `start`, bracketed by doubling."""
    h = step
    for _ in range(100):
        edge = start + direction * h
        if f(edge) < 0.0:
            a, b = sorted((start, edge))
            return float(brentq(f, a, b, xtol=1e-13 * step, maxiter=1000))
        h *= 2.0
    raise RuntimeError("profile_ci() could not bracket a confidence limit.")


class ProfileCIResult(Result):
    """Results of a profile likelihood confidence interval for μ.

    Attributes
    ----------
    ci_low : float
        Lower profile likelihood CI bound.
    ci_high : float
        Upper profile likelihood CI bound.
    wald_ci_low : float
        Wald CI lower bound of the profiled model, estimate − z·se (for comparison).
    wald_ci_high : float
        Wald CI upper bound of the profiled model.
    estimate : float
        Maximum likelihood estimate of μ: the maximum of the profile.
    se : float
        Standard error of `estimate`, 1 / √Σwᵢ with wᵢ = 1 / (vᵢ + τ²).
    tau2 : float
        Maximum likelihood estimate of τ² (0 for FE/CE results).
    loglik : float
        Maximized log-likelihood, including the constant, as metafor's `logLik()` reports it.
    conf_level : float
        Confidence level.
    method : str
        The model whose likelihood is profiled: `"ML"` (random effects) or `"FE"`.
    k : int
        Number of studies.
    symmetric : bool
        `True` when the profile CI is within 0.001·se of the Wald CI (always for FE/CE).
    original : MetaResult
        The result passed to `profile_ci()`.
    """

    def __init__(
        self,
        *,
        ci_low: float,
        ci_high: float,
        wald_ci_low: float,
        wald_ci_high: float,
        estimate: float,
        se: float,
        tau2: float,
        loglik: float,
        conf_level: float,
        method: str,
        k: int,
        symmetric: bool,
        original: MetaResult,
    ) -> None:
        self.ci_low = ci_low
        self.ci_high = ci_high
        self.wald_ci_low = wald_ci_low
        self.wald_ci_high = wald_ci_high
        self.estimate = estimate
        self.se = se
        self.tau2 = tau2
        self.loglik = loglik
        self.conf_level = conf_level
        self.method = method
        self.k = k
        self.symmetric = symmetric
        self.original = original

    def _columns(self) -> dict[str, Any]:
        return _row(
            estimate=self.estimate,
            se=self.se,
            tau2=self.tau2,
            ci_low=self.ci_low,
            ci_high=self.ci_high,
            wald_ci_low=self.wald_ci_low,
            wald_ci_high=self.wald_ci_high,
            loglik=self.loglik,
            method=self.method,
            k=self.k,
            symmetric=self.symmetric,
            conf_level=self.conf_level,
        )

    def _summary(self, fmt: _Format, back_transform: bool) -> Summary:
        level = fmt.level(self.conf_level)
        measure = self._measure()
        bt_label, raw_label = _measure_labels(measure)
        rows = [
            (f"Estimate ({raw_label})", fmt.num(self.estimate)),
            (f"{level} profile CI", fmt.ci(self.ci_low, self.ci_high)),
            (f"{level} Wald CI", fmt.ci(self.wald_ci_low, self.wald_ci_high)),
        ]
        if back_transform and measure in _BT_MEASURES:
            est, low, high = (
                float(_back_transform(x, measure))
                for x in (self.estimate, self.ci_low, self.ci_high)
            )
            rows += [
                (f"Estimate ({bt_label})", fmt.num(est)),
                (f"{level} profile CI (back-transformed)", fmt.ci(low, high)),
            ]
        rows += [
            ("SE", fmt.num(self.se)),
            ("τ²", fmt.num(self.tau2)),
            ("Log-likelihood", fmt.num(self.loglik)),
        ]
        notes = []
        if self.method == "ML" and self.original.method != "ML":
            notes.append(
                f"The profile is of the ML likelihood; the {self.original.method} estimate is "
                f"{fmt.num(self.original.estimate)}."
            )
        return Summary(
            "Profile likelihood CI",
            subtitle=[f"method = {self.method}, k = {self.k}"],
            sections=[("Estimate", rows)],
            notes=notes,
        )

    def __repr__(self) -> str:
        sym = " (≈ Wald)" if self.symmetric else ""
        lines = [
            f"ProfileCIResult(method={self.method!r}, k={self.k}){sym}",
            f"  estimate   = {self.estimate:.4f}  (τ² = {self.tau2:.4f})",
            f"  profile CI = [{self.ci_low:.4f}, {self.ci_high:.4f}]  ({100 * self.conf_level:g}%)",
            f"  Wald CI    = [{self.wald_ci_low:.4f}, {self.wald_ci_high:.4f}]",
        ]
        if self.method == "ML" and self.original.method != "ML":
            lines.append(
                f"  (ML profile; the {self.original.method} estimate is "
                f"{self.original.estimate:.4f})"
            )
        return "\n".join(lines)


def profile_ci(
    result: MetaResult,
    *,
    conf_level: float | None = None,
) -> ProfileCIResult:
    """Compute a profile likelihood confidence interval for the pooled effect.

    Unlike the Wald CI (μ̂ ± z·SE), the profile CI re-estimates τ² at each
    candidate μ value, producing more accurate and potentially asymmetric
    intervals. This is especially useful for small k or high heterogeneity.

    The profile is that of the random-effects maximum likelihood (Hardy & Thompson, 1996),
    whatever τ² estimator `result` used: the restricted likelihood of REML does not involve
    μ, and DL, PM, EB and SJ have no likelihood. The interval is therefore centred on the ML
    estimate, which can differ from `result.estimate`. For FE/CE results the profile is that
    of the fixed-effect model, which gives the Wald CI exactly.

    Parameters
    ----------
    result : MetaResult
        Pooled result from `meta()`. It provides the studies, and sets the model (random or
        fixed effects) and the default confidence level; the Hartung-Knapp adjustment does not
        apply.
    conf_level : float, optional
        Confidence level, in (0, 1). Defaults to `result.conf_level`.

    Returns
    -------
    ProfileCIResult

    Raises
    ------
    ValueError
        If `conf_level` is not in (0, 1).
    RuntimeError
        If a confidence limit can't be bracketed.

    Notes
    -----
    The profile log-likelihood is ℓ_p(μ) = max over τ² ≥ 0 of the ML log-likelihood
    ℓ(μ, τ²). The CI holds the μ values where ℓ_p(μ) is within χ²₁(conf_level)/2 of its
    maximum, ℓ_p at the ML estimate of μ. metafor has no profile CI for μ. The results match
    an independent R implementation anchored at metafor's `rma(method="ML")` fit.

    References
    ----------
    Hardy, R. J., & Thompson, S. G. (1996). A likelihood approach to meta-analysis with random
    effects. *Statistics in Medicine*, 15(6), 619–629.

    Examples
    --------
    ```{python}
    import pandas as pd
    import glassdelta as gd

    bcg = pd.DataFrame({
        "tpos": [4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27],
        "tneg": [119, 300, 228, 13536, 5036, 1361, 2537, 87886, 7470, 1699, 50448, 2493, 16886],
        "cpos": [11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29],
        "cneg": [128, 274, 209, 12619, 5761, 1079, 619, 87892, 7232, 1600, 27197, 2338, 17825],
    })
    es = gd.effect_size(bcg, measure="OR", ai="tpos", bi="tneg", ci="cpos", di="cneg")
    m = gd.meta(es, method="ML")
    gd.profile_ci(m)
    ```
    """
    es = _check_meta_result(result, "profile_ci").es
    if conf_level is None:
        conf_level = result.conf_level
    _check_conf_level(conf_level)
    yi = np.asarray(es.yi, dtype=float)
    vi = np.asarray(es.vi, dtype=float)

    is_fe = result.method in _METHODS_FE
    tau2 = 0.0 if is_fe else _tau2(yi, vi, "ML")
    wi = 1.0 / (vi + tau2)
    mu_hat = float(np.sum(wi * yi) / np.sum(wi))
    se = float(np.sqrt(1.0 / np.sum(wi)))
    z = float(norm.isf((1.0 - conf_level) / 2.0))
    wald_lo = mu_hat - z * se
    wald_hi = mu_hat + z * se

    if is_fe:
        # With τ² fixed at 0 the log-likelihood is quadratic in μ, so the profile CI is Wald.
        loglik = -0.5 * float(np.sum(np.log(2.0 * np.pi * vi) + (yi - mu_hat) ** 2 / vi))
        ci_lo, ci_hi = wald_lo, wald_hi
    else:
        loglik = _ml_profile_loglik(mu_hat, yi, vi)
        target = loglik - float(chi2.ppf(conf_level, df=1)) / 2.0

        def _f(mu: float) -> float:
            return _ml_profile_loglik(mu, yi, vi) - target

        ci_lo = _profile_limit(_f, mu_hat, -1.0, z * se)
        ci_hi = _profile_limit(_f, mu_hat, 1.0, z * se)

    sym_tol = 1e-3 * se
    symmetric = abs(ci_lo - wald_lo) < sym_tol and abs(ci_hi - wald_hi) < sym_tol

    return ProfileCIResult(
        ci_low=ci_lo,
        ci_high=ci_hi,
        wald_ci_low=wald_lo,
        wald_ci_high=wald_hi,
        estimate=mu_hat,
        se=se,
        tau2=tau2,
        loglik=loglik,
        conf_level=conf_level,
        method="FE" if is_fe else "ML",
        k=es.k,
        symmetric=symmetric,
        original=result,
    )
