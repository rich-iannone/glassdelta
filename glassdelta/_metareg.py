"""Subgroup analysis and meta-regression."""

from __future__ import annotations

from typing import Any

import narwhals as nw
import numpy as np
from numpy.typing import NDArray
from scipy.stats import chi2, norm
from scipy.stats import f as f_dist
from scipy.stats import t as t_dist

from glassdelta._effect_sizes import EffectSizeResult
from glassdelta._heterogeneity import _F64, _METHODS_FE, _tau2_mixed, _wls_fit
from glassdelta._models import MetaResult, _check_meta_result, _keep_rows, _pool, meta
from glassdelta._result import Result, Summary, _estimate_columns, _Format

__all__ = [
    "MetaRegResult",
    "SubgroupResult",
    "metareg",
    "subgroup",
]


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
            Show effects back-transformed to the original scale: exponentiated for log-scale
            measures (`OR`, `RR`, `IRR`, `IRLN`, `ROM`, `PETO`, `CVR`, `VR`), through the inverse
            logit for `PLO`, `tanh` for `ZCOR` and the inverse arcsine for `PFT`. Defaults to `True`
            for these measures and `False` otherwise.
        add_overall : bool
            Append an overall pooled summary row. Default `True`.
        width : int
            Total chart width in pixels. Default 700.

        Returns
        -------
        altair.Chart
        """
        from glassdelta._render import grouped_forest_plot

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
            Show effects back-transformed to the original scale: exponentiated for log-scale
            measures (`OR`, `RR`, `IRR`, `IRLN`, `ROM`, `PETO`, `CVR`, `VR`), through the inverse
            logit for `PLO`, `tanh` for `ZCOR` and the inverse arcsine for `PFT`. Defaults to `True`
            for these measures and `False` otherwise.
        width : int
            Chart width in pixels. Default 600.

        Returns
        -------
        altair.Chart
        """
        from glassdelta._render import subgroup_plot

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

    References
    ----------
    Borenstein, M., Hedges, L. V., Higgins, J. P. T., & Rothstein, H. R. (2009). *Introduction to
    meta-analysis*. Wiley.

    Examples
    --------
    Compare BCG vaccine trials by latitude band:

    ```{python}
    import glassdelta as gd

    bcg = gd.dat_bcg()
    bcg["latitude"] = ["High" if lat > 30 else "Low" for lat in bcg["ablat"]]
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
            # narwhals' `cat.get_categories()` now gives the levels present, not the declared ones
            declared = [str(level) for level in series.to_native().cat.categories]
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
        from glassdelta._render import metareg_plot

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
        from glassdelta._render import bubble_plot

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
        from glassdelta._render import residual_plot

        return residual_plot(self, width=width, height=height)

    def qq_plot(
        self,
        *,
        envelope: bool = True,
        conf_level: float | None = None,
        reps: int = 1000,
        seed: int = 23,
        width: int = 400,
        height: int = 400,
    ) -> Any:
        """Normal Q-Q plot of standardized residuals for this regression fit.

        Parameters
        ----------
        envelope : bool
            Draw the simulated envelope. Default `True`, as in metafor.
        conf_level : float, optional
            Coverage of the envelope. Defaults to this fit's `conf_level`.
        reps : int
            Number of simulated vectors for the envelope. Default 1000.
        seed : int
            Seed for the simulation. Default 23.
        width : int
            Chart width. Default 400.
        height : int
            Chart height. Default 400.

        Returns
        -------
        altair.Chart
        """
        from glassdelta._render import qq_plot

        return qq_plot(
            self,
            envelope=envelope,
            conf_level=conf_level,
            reps=reps,
            seed=seed,
            width=width,
            height=height,
        )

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

    References
    ----------
    Knapp, G., & Hartung, J. (2003). Improved tests for a random effects meta-regression with a
    single covariate. *Statistics in Medicine*, 22(17), 2693–2710.

    Thompson, S. G., & Higgins, J. P. T. (2002). How should meta-regression analyses be undertaken
    and interpreted? *Statistics in Medicine*, 21(11), 1559–1573.

    Examples
    --------
    Regress BCG log odds ratios on the absolute latitude of the trial site:

    ```{python}
    import glassdelta as gd

    bcg = gd.dat_bcg()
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


def _residual_projection(reg: MetaRegResult) -> tuple[NDArray[_F64], NDArray[_F64]]:
    """I − H and M = vᵢ + τ² for a meta-regression, where H = X (XᵀWX)⁻¹ XᵀW and W = M⁻¹."""
    assert reg._X is not None
    X = reg._X
    m = reg.original.es.vi + reg.tau2
    xw = X.T / m
    return np.eye(X.shape[0]) - X @ np.linalg.solve(xw @ X, xw), m


def _rstandard(reg: MetaRegResult) -> tuple[NDArray[_F64], NDArray[_F64]]:
    """The fitted values and the standardized residuals of a meta-regression.

    As metafor's `fitted()` and `rstandard()`: the residual eᵢ = yᵢ − xᵢᵀβ is divided by its
    standard error, the square root of the i-th diagonal element of (I − H) M (I − H)ᵀ (see
    `_residual_projection()`). Residuals within 100 machine epsilons of 0 are set to 0, as in
    metafor, so a study that the model fits exactly (leverage 1) has a standardized residual of 0,
    or NaN if its variance is exactly 0.
    """
    assert reg._X is not None and reg._beta is not None
    imh, m = _residual_projection(reg)
    fitted = reg._X @ reg._beta
    ei = reg.original.es.yi - fitted
    ei[np.abs(ei) < 100.0 * np.finfo(float).eps] = 0.0
    ve = np.einsum("ij,j,ij->i", imh, m, imh)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = ei / np.sqrt(np.maximum(ve, 0.0))
    return fitted, z
