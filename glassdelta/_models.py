"""Inverse-variance pooling: `meta()` and `MetaResult`, and the helpers the analyses share.

All formulae follow Viechtbauer (2010; metafor) and Borenstein et al. (2009).
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any, TypeVar

import numpy as np
from numpy.typing import NDArray
from scipy.stats import chi2, norm
from scipy.stats import t as t_dist

from glassdelta._effect_sizes import EffectSizeResult
from glassdelta._heterogeneity import (
    _F64,
    _METHODS_ALL,
    _METHODS_FE,
    _tau2,
    _tau2_ci_qprofile,
    _tr_p1,
)
from glassdelta._result import (
    _BT_MEASURES,
    Result,
    Summary,
    _back_transform,
    _estimate_rows,
    _Format,
    _frame_library,
    _row,
)

__all__ = [
    "MetaResult",
    "meta",
]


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
            Show effects back-transformed to the original scale: exponentiated for log-scale
            measures (`OR`, `RR`, `IRR`, `IR`, `ROM`, `PETO`, `CVR`, `VR`), through the inverse
            logit for `PLO`, `tanh` for `ZCOR` and the inverse arcsine for `PFT`. Defaults to `True`
            for these measures and `False` otherwise.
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
        from glassdelta._render import forest_plot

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
            Show effects back-transformed to the original scale: exponentiated for log-scale
            measures (`OR`, `RR`, `IRR`, `IR`, `ROM`, `PETO`, `CVR`, `VR`), through the inverse
            logit for `PLO`, `tanh` for `ZCOR` and the inverse arcsine for `PFT`. Defaults to
            `False`, as the transformed scale is conventional for funnel plots.
        add_contours : bool
            Overlay significance contour lines at p = 0.10, 0.05, and 0.01.
            Default `True`.
        width : int
            Total chart width in pixels. Default 500.

        Returns
        -------
        altair.Chart
        """
        from glassdelta._render import funnel_plot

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
        from glassdelta._influence import loo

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
        from glassdelta._metareg import subgroup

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
        from glassdelta._metareg import metareg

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
        from glassdelta._influence import cumulative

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
        from glassdelta._pubbias import egger_test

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
        from glassdelta._pubbias import begg_test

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
        from glassdelta._pubbias import trimfill

        return trimfill(self, side=side, estimator=estimator, maxiter=maxiter)

    def baujat(self) -> Any:
        """Compute Baujat statistics for a diagnostic scatter plot.

        Returns
        -------
        BaujatResult
        """
        from glassdelta._influence import baujat

        return baujat(self)

    def influence(self) -> Any:
        """Compute per-study influence diagnostics.

        Returns
        -------
        InfluenceResult
        """
        from glassdelta._influence import influence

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
        from glassdelta._render import radial_plot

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
        from glassdelta._render import labbe_plot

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
        from glassdelta._pubbias import doi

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
        from glassdelta._influence import gosh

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
        from glassdelta._pubbias import failsafe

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
        from glassdelta._pubbias import selection_model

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
        from glassdelta._pubbias import puniform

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
        from glassdelta._inference import equiv_test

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
        from glassdelta._inference import profile_ci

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

    References
    ----------
    DerSimonian, R., & Laird, N. (1986). Meta-analysis in clinical trials. *Controlled Clinical
    Trials*, 7(3), 177–188.

    Hartung, J., & Knapp, G. (2001). On tests of the overall treatment effect in meta-analysis with
    normally distributed responses. *Statistics in Medicine*, 20(12), 1771–1782.

    Higgins, J. P. T., & Thompson, S. G. (2002). Quantifying heterogeneity in a meta-analysis.
    *Statistics in Medicine*, 21(11), 1539–1558.

    Higgins, J. P. T., Thompson, S. G., & Spiegelhalter, D. J. (2009). A re-evaluation of
    random-effects meta-analysis. *Journal of the Royal Statistical Society: Series A*, 172(1),
    137–159.

    Morris, C. N. (1983). Parametric empirical Bayes inference: Theory and applications. *Journal of
    the American Statistical Association*, 78(381), 47–55.

    Paule, R. C., & Mandel, J. (1982). Consensus values and weighting factors. *Journal of Research
    of the National Bureau of Standards*, 87(5), 377–385.

    Riley, R. D., Higgins, J. P. T., & Deeks, J. J. (2011). Interpretation of random effects
    meta-analyses. *BMJ*, 342, d549.

    Sidik, K., & Jonkman, J. N. (2005). Simple heterogeneity variance estimation for meta-analysis.
    *Journal of the Royal Statistical Society: Series C*, 54(2), 367–384.

    Viechtbauer, W. (2005). Bias and efficiency of meta-analytic variance estimators in the
    random-effects model. *Journal of Educational and Behavioral Statistics*, 30(3), 261–293.

    Viechtbauer, W. (2007). Confidence intervals for the amount of heterogeneity in meta-analysis.
    *Statistics in Medicine*, 26(1), 37–52.

    Viechtbauer, W. (2010). Conducting meta-analyses in R with the metafor package. *Journal of
    Statistical Software*, 36(3), 1–48.

    Examples
    --------
    Pool log odds ratios from BCG-trial data using REML random effects:

    ```{python}
    import glassdelta as gd

    bcg = gd.dat_bcg()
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
