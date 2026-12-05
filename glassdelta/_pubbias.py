"""Publication bias: Egger's and Begg's tests, trim-and-fill, the Doi plot, fail-safe N,
selection models and p-uniform.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray
from scipy.stats import chi2, norm, rankdata
from scipy.stats import kendalltau as _kendalltau
from scipy.stats import t as t_dist

from glassdelta._effect_sizes import EffectSizeResult
from glassdelta._heterogeneity import (
    _F64,
    _METHODS_ALL,
    _METHODS_FE,
    _brentq,
    _tau2,
    _tau2_mixed,
    _wls_fit,
)
from glassdelta._models import (
    _DEFAULT_CUTS,
    MetaResult,
    _check_choice,
    _check_conf_level,
    _check_meta_result,
    _es_or_result,
    _omit_missing,
    _pool,
    _with_backend,
    meta,
)
from glassdelta._result import (
    _BT_MEASURES,
    Result,
    Summary,
    _back_transform,
    _estimate_rows,
    _Format,
    _measure_labels,
    _row,
)

__all__ = [
    "BeggResult",
    "DoiResult",
    "EggerResult",
    "FailsafeResult",
    "PuniformResult",
    "SelectionResult",
    "TrimFillResult",
    "begg_test",
    "doi",
    "egger_test",
    "failsafe",
    "puniform",
    "selection_model",
    "trimfill",
]
# Predictors of egger_test(), as in metafor's regtest().
_EGGER_PREDICTORS: tuple[str, ...] = ("sei", "vi", "ni", "ninv", "sqrtni", "sqrtninv")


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
    x: EffectSizeResult | MetaResult,
    *,
    model: str = "rma",
    predictor: str = "sei",
    ni: Any = None,
    method: str | None = None,
    hartung_knapp: bool | None = None,
    conf_level: float | None = None,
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
    x : EffectSizeResult or MetaResult
        Effect sizes from `effect_size()`, or a pooled result from `meta()`. Given a pooled result,
        the test uses the studies it was fitted to, and `method`, `hartung_knapp` and
        `conf_level` default to its settings, as metafor's `regtest()` on a fitted model does.
    model : str
        `"rma"` (default) or `"lm"`. See above.
    predictor : str
        `"sei"` (default), `"vi"`, `"ni"`, `"ninv"`, `"sqrtni"`, or `"sqrtninv"`. See above.
    ni : array-like, optional
        Sample sizes for the sample-size predictors, one per study (or, for a pooled result, one
        for every study given to `meta()`). Defaults to the `ni` of the effect sizes, which
        `effect_size()` fills in for every measure it computes.
    method : str, optional
        τ² estimator for `model="rma"`: `"REML"`, `"ML"`, `"DL"`, `"PM"`, `"EB"`, `"SJ"`, or
        `"FE"` / `"CE"` (τ² = 0). Defaults to the pooled result's, or `"REML"`. Ignored when
        `model="lm"`.
    hartung_knapp : bool, optional
        Use the Knapp-Hartung adjustment and a t(k - 2) reference distribution for
        `model="rma"`. Defaults to the pooled result's, or `False` (z-test). Ignored when
        `model="lm"`.
    conf_level : float, optional
        Confidence level for the limit-estimate interval. Defaults to the pooled result's, or
        0.95.

    Returns
    -------
    EggerResult

    References
    ----------
    Egger, M., Davey Smith, G., Schneider, M., & Minder, C. (1997). Bias in meta-analysis detected
    by a simple, graphical test. *BMJ*, 315(7109), 629–634.

    Sterne, J. A. C., & Egger, M. (2005). Regression methods to detect publication and other bias in
    meta-analysis. In H. R. Rothstein, A. J. Sutton, & M. Borenstein (Eds.), *Publication bias in
    meta-analysis: Prevention, assessment and adjustments* (pp. 99–110). Wiley.

    Examples
    --------
    Test for funnel asymmetry in BCG-trial log odds ratios:

    ```{python}
    import glassdelta as gd

    bcg = gd.dat_bcg()
    es = gd.effect_size(bcg, measure="OR", ai="tpos", bi="tneg", ci="cpos", di="cneg")
    gd.egger_test(es)
    ```

    The classic Egger regression:

    ```{python}
    gd.egger_test(es, model="lm")
    ```

    Given a pooled result, the test takes its τ² method and Knapp-Hartung setting:

    ```{python}
    gd.egger_test(gd.meta(es, method="DL", hartung_knapp=True))
    ```
    """
    if isinstance(x, MetaResult):
        es, keep = x.es, x._keep
        method = x.method if method is None else method
        hartung_knapp = x.hartung_knapp if hartung_knapp is None else hartung_knapp
        conf_level = x.conf_level if conf_level is None else conf_level
    elif isinstance(x, EffectSizeResult):
        es, keep = _omit_missing(x, "egger_test")
    else:
        raise TypeError(
            f"egger_test() needs an EffectSizeResult or a MetaResult; got {type(x).__name__}."
        )
    method = "REML" if method is None else method
    hartung_knapp = bool(hartung_knapp)
    conf_level = 0.95 if conf_level is None else conf_level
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
        pred = np.sqrt(vi)
    elif predictor == "vi":
        pred = vi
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
        pred = {"ni": n, "ninv": 1.0 / n, "sqrtni": np.sqrt(n), "sqrtninv": 1.0 / np.sqrt(n)}[
            predictor
        ]
    X = np.column_stack([np.ones(k), pred])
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
    with np.errstate(divide="ignore", invalid="ignore"):
        stat = float(np.divide(bias, se_bias))  # NaN for a perfect fit, as in metafor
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


def begg_test(x: EffectSizeResult | MetaResult) -> BeggResult:
    """Begg & Mazumdar's rank correlation test for funnel-plot asymmetry.

    Computes Kendall's tau between the standardized deviations from the fixed-effects estimate,
    `(y_i − μ̂) / sqrt(v_i − Var(μ̂))`, and the sampling variances, as metafor's `ranktest()`
    does. Under publication bias, larger studies tend to appear near the true effect and small
    studies with unfavorable results are missing, producing a non-zero correlation. Requires
    k ≥ 2.

    Parameters
    ----------
    x : EffectSizeResult or MetaResult
        Effect sizes from `effect_size()`, or a pooled result from `meta()`, whose studies are
        used. The test uses the fixed-effects estimate whatever the result's settings, as metafor's
        `ranktest()` does on a fitted model.

    Returns
    -------
    BeggResult

    References
    ----------
    Begg, C. B., & Mazumdar, M. (1994). Operating characteristics of a rank correlation test for
    publication bias. *Biometrics*, 50(4), 1088–1101.

    Examples
    --------
    Test for funnel asymmetry in BCG-trial log odds ratios:

    ```{python}
    import glassdelta as gd

    bcg = gd.dat_bcg()
    es = gd.effect_size(bcg, measure="OR", ai="tpos", bi="tneg", ci="cpos", di="cneg")
    gd.begg_test(es)
    ```
    """
    es, _ = _es_or_result(x, "begg_test")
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
    kendall = _kendalltau(z_std, vi, method="asymptotic" if ties else "exact")
    tau_val, pval = cast("tuple[float, float]", kendall)
    tau_val = float(tau_val)
    pval = min(1.0, float(pval))

    # Approximate z-statistic (Kendall SE formula)
    se_tau = float(np.sqrt(2.0 * (2 * k + 5) / (9.0 * k * (k - 1))))
    z_stat = tau_val / se_tau

    return _with_backend(BeggResult(tau=tau_val, zval=z_stat, pval=pval, k=k), es)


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
            Show effects back-transformed to the original scale: exponentiated for log-scale
            measures (`OR`, `RR`, `IRR`, `IRLN`, `ROM`, `PETO`, `CVR`, `VR`), through the inverse
            logit for `PLO`, `tanh` for `ZCOR` and the inverse arcsine for `PFT`. Defaults to `True`
            for these measures and `False` otherwise.
        width : int
            Chart width in pixels. Default 500.

        Returns
        -------
        altair.Chart
        """
        from glassdelta._render import trimfill_plot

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

    References
    ----------
    Duval, S., & Tweedie, R. (2000a). A nonparametric "trim and fill" method of accounting for
    publication bias in meta-analysis. *Journal of the American Statistical Association*, 95(449),
    89–98.

    Duval, S., & Tweedie, R. (2000b). Trim and fill: A simple funnel-plot-based method of testing
    and adjusting for publication bias in meta-analysis. *Biometrics*, 56(2), 455–463.

    Examples
    --------
    Assess and correct for publication bias in the BCG vaccine meta-analysis:

    ```{python}
    import glassdelta as gd

    bcg = gd.dat_bcg()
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
            Show effects back-transformed to the original scale: exponentiated for log-scale
            measures (`OR`, `RR`, `IRR`, `IRLN`, `ROM`, `PETO`, `CVR`, `VR`), through the inverse
            logit for `PLO`, `tanh` for `ZCOR` and the inverse arcsine for `PFT`. Defaults to `True`
            for these measures and `False` otherwise.
        width : int
            Chart width in pixels. Default 500.
        height : int
            Chart height in pixels. Default 400.

        Returns
        -------
        altair.Chart
        """
        from glassdelta._render import doi_plot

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
    import glassdelta as gd

    bcg = gd.dat_bcg()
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

    References
    ----------
    Orwin, R. G. (1983). A fail-safe N for effect size in meta-analysis. *Journal of Educational
    Statistics*, 8(2), 157–159.

    Rosenberg, M. S. (2005). The file-drawer problem revisited: A general weighted method for
    calculating fail-safe numbers in meta-analysis. *Evolution*, 59(2), 464–468.

    Rosenthal, R. (1979). The file drawer problem and tolerance for null results. *Psychological
    Bulletin*, 86(3), 638–641.

    Examples
    --------
    ```{python}
    import glassdelta as gd

    bcg = gd.dat_bcg()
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


def _sel_hessian(x: NDArray[_F64], free: NDArray[np.bool_], args: tuple[Any, ...]) -> NDArray[_F64]:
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
    x0: NDArray[_F64], bounds: Sequence[tuple[float | None, float | None]], args: tuple[Any, ...]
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
        estimate: float,
        se: float,
        zval: float,
        pval: float,
        ci_low: float,
        ci_high: float,
        tau2: float,
        se_tau2: float,
        weights: NDArray[_F64],
        weights_se: NDArray[_F64],
        weights_ci_low: NDArray[_F64],
        weights_ci_high: NDArray[_F64],
        weights_pval: NDArray[_F64],
        n_per_interval: NDArray[np.intp],
        cuts: tuple[float, ...],
        alternative: str,
        loglik: float,
        loglik0: float,
        lrt: float,
        lrt_df: int,
        lrt_pval: float,
        lrt_tau2: float | None,
        lrt_tau2_pval: float | None,
        k: int,
        measure: str,
        conf_level: float,
        converged: bool,
        original: MetaResult,
    ) -> None:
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

    References
    ----------
    Hedges, L. V. (1992). Modeling publication selection effects in meta-analysis. *Statistical
    Science*, 7(2), 246–255.

    Vevea, J. L., & Hedges, L. V. (1995). A general linear model for estimating effect size in the
    presence of publication bias. *Psychometrika*, 60(3), 419–435.

    Examples
    --------
    In the BCG trials, vaccination lowers the risk of tuberculosis (negative log risk ratios), so
    `alternative="less"` places significant benefits in the first interval:

    ```{python}
    import glassdelta as gd

    bcg = gd.dat_bcg()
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

    return _brentq(lambda x: cdf(x) - p, 0.0, float(k), xtol=1e-14)


def _pu_expand_root(g: Callable[[float], float], x0: float, step: float, direction: float) -> float:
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
            return _brentq(g, lo, hi, xtol=1e-14, maxiter=1000)
        step *= 2.0
    return float("nan")


def _pu_solve(g: Callable[[float], float], x0: float, step: float, increasing: bool) -> float:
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

    References
    ----------
    van Aert, R. C. M., Wicherts, J. M., & van Assen, M. A. L. M. (2016). Conducting meta-analyses
    based on *p* values: Reservations and recommendations for applying *p*-uniform and *p*-curve.
    *Perspectives on Psychological Science*, 11(5), 713–729.

    van Assen, M. A. L. M., van Aert, R. C. M., & Wicherts, J. M. (2015). Meta-analysis using effect
    size distributions of only statistically significant studies. *Psychological Methods*, 20(3),
    293–309.

    Examples
    --------
    In the BCG trials the vaccine lowers the risk of tuberculosis (negative log risk ratios),
    so `side` is taken as `"left"`:

    ```{python}
    import glassdelta as gd

    bcg = gd.dat_bcg()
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
            t_lo, t_hi = float(gamma.ppf(tail, k_sig)), float(gamma.ppf(1.0 - tail, k_sig))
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
