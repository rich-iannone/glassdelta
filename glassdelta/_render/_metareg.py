"""Meta-regression plots: the coefficient and bubble plots, and the residual and normal Q-Q
plots.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.stats import norm

from glassdelta._render._common import _check_result, _inline
from glassdelta._result import (
    _BT_MEASURES,
    _MEASURE_LABELS,
    _back_transform,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from glassdelta._metareg import MetaRegResult


__all__ = [
    "bubble_plot",
    "metareg_plot",
    "qq_plot",
    "residual_plot",
]


# ── Meta-regression coefficient plot ─────────────────────────────────────────


def metareg_plot(
    result: MetaRegResult,
    *,
    exclude_intercept: bool = True,
    width: int = 550,
) -> Any:
    """Render a meta-regression coefficient plot.

    Each non-intercept predictor is shown as one row: point estimate and
    confidence interval. A vertical reference line is drawn at x = 0.

    Parameters
    ----------
    result : MetaRegResult
        Output of `metareg()`.
    exclude_intercept : bool
        Omit the intercept row. Default `True`.
    width : int
        Chart width in pixels. Default 550.

    Returns
    -------
    altair.Chart

    Examples
    --------
    Plot the coefficients of a regression of the BCG log risk ratios on latitude and year:

    ```{python}
    import glassdelta as gd

    bcg = gd.dat_bcg()
    es = gd.effect_size(
        bcg, measure="RR", ai="tpos", bi="tneg", ci="cpos", di="cneg", labels="author"
    )
    reg = gd.metareg(gd.meta(es), {"ablat": bcg["ablat"], "year": bcg["year"]})
    gd.metareg_plot(reg)
    ```
    """
    import altair as alt

    names = result.predictor_names
    if exclude_intercept:
        names = [n for n in names if n != "intercept"]

    rows = [
        {
            "predictor": n,
            "coef": result.coef[n],
            "ci_low": result.ci_low[n],
            "ci_high": result.ci_high[n],
            "pval": result.pval[n],
        }
        for n in names
    ]

    level_pct = int(result.conf_level * 100)
    x_label = "Coefficient"

    base = alt.Chart(alt.Data(values=rows))

    error_bars = base.mark_rule(color="#555", strokeWidth=1.5).encode(
        x=alt.X("ci_low:Q", title=x_label),
        x2=alt.X2("ci_high:Q"),
        y=alt.Y("predictor:N", sort=names, title=None),
    )

    points = base.mark_point(filled=True, size=80, color="#1e6091").encode(
        x=alt.X("coef:Q"),
        y=alt.Y("predictor:N", sort=names),
        tooltip=[
            alt.Tooltip("predictor:N", title="Predictor"),
            alt.Tooltip("coef:Q", title="Coef", format=".4f"),
            alt.Tooltip("ci_low:Q", title=f"CI low ({level_pct}%)", format=".4f"),
            alt.Tooltip("ci_high:Q", title=f"CI high ({level_pct}%)", format=".4f"),
            alt.Tooltip("pval:Q", title="p-value", format=".4f"),
        ],
    )

    ref_line = (
        alt.Chart(alt.Data(values=[{"x": 0}]))
        .mark_rule(color="orange", strokeDash=[4, 3], strokeWidth=1.5)
        .encode(x=alt.X("x:Q"))
    )

    def p_str(p: float) -> str:
        return f"p={p:.4f}" if p >= 0.0001 else "p<0.0001"

    footer_parts = [
        f"Meta-regression: k={result.k}, p={result.p}, τ²={result.tau2:.4f}, R²={result.r2:.1%}",
        f"{result._q_model_label()}={result.q_model:.3f} {p_str(result.q_model_pval)}  "
        f"Q_res({result.q_residual_df})={result.q_residual:.3f} {p_str(result.q_residual_pval)}",
    ]
    footer = "  |  ".join(footer_parts)

    chart = (
        (ref_line + error_bars + points)
        .properties(
            width=width,
            title=alt.TitleParams(text=footer, anchor="start", fontSize=10, color="#666"),
        )
        .configure_view(strokeWidth=0)
        .configure_axis(grid=False)
    )
    return chart


# ── Bubble plot for meta-regression ──────────────────────────────────────────


def bubble_plot(
    reg_result: MetaRegResult,
    *,
    moderator: str | int | None = None,
    x_label: str | None = None,
    y_label: str | None = None,
    back_transform: bool | None = None,
    width: int = 500,
    height: int = 400,
) -> Any:
    """Render a bubble plot for a meta-regression with a single continuous moderator.

    Each study is plotted as a circle at (moderator value, effect size) with
    area proportional to precision (1/vi). A weighted regression line from the
    fitted `MetaRegResult` is overlaid.

    Parameters
    ----------
    reg_result : MetaRegResult
        Output of `metareg()`, which keeps the studies in `reg_result.original.es`.
    moderator : str or int, optional
        Which moderator to plot on the x-axis. Defaults to the first
        non-intercept column. Pass a string to match by predictor name or
        an int to select by index (0 = first non-intercept column).
    x_label : str, optional
        X-axis label. Defaults to the moderator name.
    y_label : str, optional
        Y-axis label. Inferred from the measure when omitted.
    back_transform : bool, optional
        Show effects back-transformed to the original scale: exponentiated for log-scale measures
        (`OR`, `RR`, `IRR`, `IRLN`, `ROM`, `PETO`, `CVR`, `VR`), through the inverse logit for
        `PLO`, `tanh` for `ZCOR` and the inverse arcsine for `PFT`. Defaults to `True` for these
        measures and `False` otherwise.
    width : int
        Chart width in pixels. Default 500.
    height : int
        Chart height in pixels. Default 400.

    Returns
    -------
    altair.LayerChart

    Raises
    ------
    TypeError
        If `reg_result` is not a `MetaRegResult`.
    ValueError
        If `reg_result` doesn't hold the design matrix (it wasn't returned by `metareg()`), has
        no moderators, or `moderator` doesn't name or index one of them.

    References
    ----------
    Thompson, S. G., & Higgins, J. P. T. (2002). How should meta-regression analyses be undertaken
    and interpreted? *Statistics in Medicine*, 21(11), 1559–1573.

    Examples
    --------
    Plot the BCG risk ratios against the absolute latitude of the trial site, with the fitted line:

    ```{python}
    import glassdelta as gd

    bcg = gd.dat_bcg()
    es = gd.effect_size(
        bcg, measure="RR", ai="tpos", bi="tneg", ci="cpos", di="cneg", labels="author"
    )
    reg = gd.metareg(gd.meta(es), {"ablat": bcg["ablat"]})
    gd.bubble_plot(reg)
    ```
    """
    import altair as alt

    _check_result(reg_result, "MetaRegResult", "bubble_plot", "metareg()")
    es = reg_result.original.es
    if reg_result._X is None or reg_result._beta is None:
        raise ValueError("bubble_plot() needs the design matrix that metareg() stores.")

    X = reg_result._X
    beta = reg_result._beta
    names = reg_result.predictor_names

    non_intercept = [n for n in names if n != "intercept"]
    if len(non_intercept) == 0:
        raise ValueError("bubble_plot requires at least one non-intercept moderator.")

    if moderator is None:
        if len(non_intercept) > 1:
            raise ValueError(
                f"Multiple moderators present ({non_intercept}). "
                "Specify `moderator` by name or index."
            )
        mod_name = non_intercept[0]
    elif isinstance(moderator, str):
        if moderator not in non_intercept:
            raise ValueError(f"Moderator {moderator!r} not found. Available: {non_intercept}.")
        mod_name = moderator
    else:
        idx_int = int(moderator)
        if idx_int < 0 or idx_int >= len(non_intercept):
            raise ValueError(
                f"Moderator index {idx_int} out of range (0..{len(non_intercept) - 1})."
            )
        mod_name = non_intercept[idx_int]

    col_idx = names.index(mod_name)
    x_vals = X[:, col_idx]

    measure = es.measure
    do_bt = measure in _BT_MEASURES if back_transform is None else back_transform

    if y_label is None:
        bt_label, raw_label = _MEASURE_LABELS.get(measure, ("Effect Size", "Effect Size"))
        y_label = bt_label if do_bt else raw_label

    if x_label is None:
        x_label = mod_name

    yi = es.yi.copy()
    vi = es.vi.copy()
    k = es.k
    default_labels = [f"Study {i + 1}" for i in range(k)]
    labels = es.labels if es.labels is not None else default_labels

    yi_plot = _back_transform(yi, measure) if do_bt else yi
    sizes = 1.0 / vi
    sizes_norm = sizes / sizes.max() * 800.0 + 30.0

    rows = [
        {
            "label": str(labels[i]),
            "x": float(x_vals[i]),
            "y": float(yi_plot[i]),
            "size": float(sizes_norm[i]),
            "yi_raw": float(yi[i]),
            "vi": float(vi[i]),
        }
        for i in range(k)
    ]

    x_grid = np.linspace(float(x_vals.min()), float(x_vals.max()), 100)
    X_pred = np.tile(X.mean(axis=0), (100, 1))
    X_pred[:, col_idx] = x_grid
    y_line = X_pred @ beta
    if do_bt:
        y_line = _back_transform(y_line, measure)

    line_rows = [{"x": float(x_grid[i]), "y_line": float(y_line[i])} for i in range(100)]

    pts = (
        alt.Chart(alt.Data(values=rows))
        .mark_point(filled=True, opacity=0.7, color="#1e6091")
        .encode(
            x=alt.X("x:Q", title=x_label, axis=alt.Axis(titleFontSize=11, labelFontSize=10)),
            y=alt.Y("y:Q", title=y_label, axis=alt.Axis(titleFontSize=11, labelFontSize=10)),
            size=alt.Size("size:Q", legend=None),
            tooltip=[
                alt.Tooltip("label:N", title="Study"),
                alt.Tooltip("x:Q", title=x_label, format=".3f"),
                alt.Tooltip("y:Q", title=y_label, format=".4f"),
                alt.Tooltip("vi:Q", title="Sampling variance", format=".4f"),
            ],
        )
    )

    line = (
        alt.Chart(alt.Data(values=line_rows))
        .mark_line(color="#e07020", strokeWidth=2)
        .encode(
            x=alt.X("x:Q"),
            y=alt.Y("y_line:Q"),
        )
    )

    coef_val = reg_result.coef[mod_name]
    se_val = reg_result.se[mod_name]
    pval_val = reg_result.pval[mod_name]
    p_str = f"p={pval_val:.4f}" if pval_val >= 0.0001 else "p<0.0001"
    footer = (
        f"Meta-regression bubble plot  |  moderator: {mod_name}  |  "
        f"coef={coef_val:+.4f}, SE={se_val:.4f}, {p_str}  |  "
        f"bubble area ∝ precision (1/vi)"
    )

    return (
        alt.layer(pts, line)
        .properties(
            width=width,
            height=height,
            title=alt.TitleParams(text=footer, anchor="start", fontSize=10, color="#666"),
        )
        .configure_view(strokeWidth=0)
        .configure_axis(grid=False)
    )


def _standardized_residuals(
    reg_result: MetaRegResult, name: str
) -> tuple[NDArray[np.float64], NDArray[np.float64], list[str]]:
    """The fitted values, standardized residuals and labels of the studies with finite residuals."""
    _check_result(reg_result, "MetaRegResult", name, "metareg()")
    if reg_result._X is None or reg_result._beta is None:
        raise ValueError(f"{name}() needs the design matrix that metareg() stores.")
    from glassdelta._metareg import _rstandard

    es = reg_result.original.es
    labels = es.labels if es.labels is not None else [f"Study {i + 1}" for i in range(es.k)]
    fitted, z = _rstandard(reg_result)
    keep = np.isfinite(z)
    return fitted[keep], z[keep], [label for label, kept in zip(labels, keep, strict=True) if kept]


def _normal_quantiles(n: int) -> NDArray[np.float64]:
    """Standard normal quantiles at R's `ppoints(n)`, the positions `qqnorm()` plots at."""
    a = 3.0 / 8.0 if n <= 10 else 0.5
    return norm.ppf((np.arange(1, n + 1) - a) / (n + 1 - 2 * a))


def _qq_envelope(
    reg_result: MetaRegResult, conf_level: float, reps: int, seed: int
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """The simulated pointwise envelope of a Q-Q plot, as metafor's `qqnorm.rma.uni()`.

    Each of `reps` vectors of k standard normal deviates is projected onto the residual space
    (multiplied by I − H) and sorted; the bounds are the `(1 − conf_level) / 2` quantiles at each
    rank. Returns the theoretical quantiles and the lower and upper bounds.
    """
    from glassdelta._metareg import _residual_projection

    imh, _ = _residual_projection(reg_result)
    k = imh.shape[0]
    rng = np.random.default_rng(seed)
    ei = np.sort(imh @ rng.standard_normal((k, reps)), axis=0)
    alpha = 1.0 - conf_level
    lb = np.quantile(ei, alpha / 2.0, axis=1)
    ub = np.quantile(ei, 1.0 - alpha / 2.0, axis=1)
    return _normal_quantiles(k), lb, ub


def residual_plot(
    reg_result: MetaRegResult,
    *,
    width: int = 450,
    height: int = 350,
) -> Any:
    """Residual plot for a meta-regression model.

    Plots each study's standardized residual against its fitted value, as the residual panel of
    metafor's `plot.rma.uni()` does. The residuals are metafor's `rstandard()`: each residual
    yᵢ − ŷᵢ divided by its own standard error, which allows for the uncertainty in the fitted
    coefficients (the leverage of the study). The dashed line at 0 is the expectation under the
    model, and the dotted lines at ±1.96 bound about 95% of the residuals if the model holds.
    Points outside them, or a trend, suggest misfit or influential studies. A residual that
    can't be standardized (0 with a variance of 0) is left out.

    Parameters
    ----------
    reg_result : MetaRegResult
        Fitted meta-regression from `metareg()`, which keeps the studies in
        `reg_result.original.es`.
    width : int
        Chart width in pixels. Default 450.
    height : int
        Chart height in pixels. Default 350.

    Returns
    -------
    altair.Chart

    Raises
    ------
    TypeError
        If `reg_result` is not a `MetaRegResult`.
    ValueError
        If `reg_result` doesn't hold the design matrix (it wasn't returned by `metareg()`).

    References
    ----------
    Viechtbauer, W., & Cheung, M. W.-L. (2010). Outlier and influence diagnostics for meta-analysis.
    *Research Synthesis Methods*, 1(2), 112–125.

    Examples
    --------
    Regress the BCG log risk ratios on the absolute latitude of the trial site:

    ```{python}
    import glassdelta as gd

    bcg = gd.dat_bcg()
    es = gd.effect_size(
        bcg, measure="RR", ai="tpos", bi="tneg", ci="cpos", di="cneg", labels="author"
    )
    reg = gd.metareg(gd.meta(es), {"ablat": bcg["ablat"]})
    gd.residual_plot(reg)
    ```
    """
    fitted, z, labels = _standardized_residuals(reg_result, "residual_plot")
    import altair as alt

    df = _inline(
        {
            "fitted": fitted,
            "std_resid": z,
            "label": labels,
        }
    )

    pts = (
        alt.Chart(df)
        .mark_point(filled=True, color="#1f77b4", size=60, opacity=0.8)
        .encode(
            x=alt.X(
                "fitted:Q", axis=alt.Axis(title="Fitted value", titleFontSize=11, labelFontSize=10)
            ),
            y=alt.Y(
                "std_resid:Q",
                axis=alt.Axis(title="Standardized residual", titleFontSize=11, labelFontSize=10),
            ),
            tooltip=[
                alt.Tooltip("label:N", title="Study"),
                alt.Tooltip("fitted:Q", title="Fitted", format=".3f"),
                alt.Tooltip("std_resid:Q", title="Std. residual", format=".3f"),
            ],
        )
    )

    zero = (
        alt.Chart(_inline({"y": [0.0]}))
        .mark_rule(strokeDash=[4, 3], color="#aaa", strokeWidth=1.0)
        .encode(y=alt.Y("y:Q"))
    )
    z975 = float(norm.ppf(0.975))
    bounds = (
        alt.Chart(_inline({"y": [-z975, z975]}))
        .mark_rule(strokeDash=[1, 2], color="#aaa", strokeWidth=1.0)
        .encode(y=alt.Y("y:Q"))
    )

    return (
        alt.layer(zero, bounds, pts)
        .properties(
            width=width,
            height=height,
            title=alt.TitleParams(
                text="Meta-regression residual plot — standardized residuals vs. fitted values",
                anchor="start",
                fontSize=10,
                color="#666",
            ),
        )
        .configure_view(strokeWidth=0)
        .configure_axis(grid=False)
    )


def qq_plot(
    reg_result: MetaRegResult,
    *,
    envelope: bool = True,
    conf_level: float | None = None,
    reps: int = 1000,
    seed: int = 23,
    width: int = 400,
    height: int = 400,
) -> Any:
    """Normal Q-Q plot of meta-regression standardized residuals.

    Plots the standardized residuals (metafor's `rstandard()`, as in `residual_plot()`) against
    the standard normal quantiles, as metafor's `qqnorm.rma.uni()` does. The quantiles are at R's
    `ppoints()`, as R's `qqnorm()` places them. Points off the diagonal suggest that the
    residuals aren't normal, or outliers.

    The shaded band is a pointwise envelope, simulated as metafor does: `reps` vectors of
    standard normal deviates are projected onto the residual space of the model and sorted, and
    the band holds the middle `conf_level` of the simulated values at each rank. metafor smooths
    the band's edges (with `supsmu()`); glassdelta draws them as simulated, so they are a little
    ragged. The simulation is random, so the band differs from metafor's in detail.

    Parameters
    ----------
    reg_result : MetaRegResult
        Fitted meta-regression from `metareg()`, which keeps the studies in
        `reg_result.original.es`.
    envelope : bool
        Draw the simulated envelope. Default `True`, as in metafor.
    conf_level : float, optional
        Coverage of the envelope. Defaults to `reg_result.conf_level`, as metafor uses the
        model's `level`.
    reps : int
        Number of simulated vectors for the envelope. Default 1000, as in metafor.
    seed : int
        Seed for the simulation. Default 23.
    width : int
        Chart width in pixels. Default 400.
    height : int
        Chart height in pixels. Default 400.

    Returns
    -------
    altair.Chart

    Raises
    ------
    TypeError
        If `reg_result` is not a `MetaRegResult`.
    ValueError
        If `reg_result` doesn't hold the design matrix (it wasn't returned by `metareg()`), if
        `conf_level` isn't between 0 and 1, or if `reps` is less than 1.

    References
    ----------
    Wang, M. C., & Bushman, B. J. (1998). Using the normal quantile plot to explore meta-analytic
    data sets. *Psychological Methods*, 3(1), 46–54.

    Examples
    --------
    Regress the BCG log risk ratios on the absolute latitude of the trial site:

    ```{python}
    import glassdelta as gd

    bcg = gd.dat_bcg()
    es = gd.effect_size(
        bcg, measure="RR", ai="tpos", bi="tneg", ci="cpos", di="cneg", labels="author"
    )
    reg = gd.metareg(gd.meta(es), {"ablat": bcg["ablat"]})
    gd.qq_plot(reg)
    ```
    """
    _, z, labels = _standardized_residuals(reg_result, "qq_plot")
    level = reg_result.conf_level if conf_level is None else conf_level
    if not 0.0 < level < 1.0:
        raise ValueError(f"conf_level must be between 0 and 1 (got {level}).")
    if reps < 1:
        raise ValueError(f"reps must be at least 1 (got {reps}).")
    import altair as alt

    order = np.argsort(z, kind="stable")
    observed = z[order]
    theoretical = _normal_quantiles(len(z))
    sorted_labels = [labels[i] for i in order]

    values = [theoretical, observed]
    layers: list[Any] = []
    if envelope:
        env_x, lb, ub = _qq_envelope(reg_result, level, reps, seed)
        values += [env_x, lb, ub]
        env_df = _inline({"x": env_x, "lb": lb, "ub": ub})
        band = alt.Chart(env_df).encode(x=alt.X("x:Q"))
        layers += [
            band.mark_area(color="#ddd", opacity=0.6).encode(y=alt.Y("lb:Q"), y2="ub:Q"),
            band.mark_line(color="#999", strokeDash=[1, 2], strokeWidth=1.0).encode(
                y=alt.Y("lb:Q")
            ),
            band.mark_line(color="#999", strokeDash=[1, 2], strokeWidth=1.0).encode(
                y=alt.Y("ub:Q")
            ),
        ]

    xy_min = min(float(v.min()) for v in values) - 0.3
    xy_max = max(float(v.max()) for v in values) + 0.3

    df = _inline(
        {
            "theoretical": theoretical,
            "observed": observed,
            "label": sorted_labels,
        }
    )

    pts = (
        alt.Chart(df)
        .mark_point(filled=True, color="#1f77b4", size=60, opacity=0.8)
        .encode(
            x=alt.X(
                "theoretical:Q",
                scale=alt.Scale(domain=[xy_min, xy_max]),
                axis=alt.Axis(title="Theoretical quantile", titleFontSize=11, labelFontSize=10),
            ),
            y=alt.Y(
                "observed:Q",
                scale=alt.Scale(domain=[xy_min, xy_max]),
                axis=alt.Axis(
                    title="Sample quantile (std. residual)", titleFontSize=11, labelFontSize=10
                ),
            ),
            tooltip=[
                alt.Tooltip("label:N", title="Study"),
                alt.Tooltip("theoretical:Q", title="Theoretical", format=".3f"),
                alt.Tooltip("observed:Q", title="Observed", format=".3f"),
            ],
        )
    )

    diag_df = _inline({"x": [xy_min, xy_max], "y": [xy_min, xy_max]})
    diag = (
        alt.Chart(diag_df)
        .mark_line(color="#888", strokeWidth=1.0)
        .encode(x=alt.X("x:Q"), y=alt.Y("y:Q"))
    )

    return (
        alt.layer(*layers, diag, pts)
        .properties(
            width=width,
            height=height,
            title=alt.TitleParams(
                text="Normal Q-Q plot of standardized residuals",
                anchor="start",
                fontSize=10,
                color="#666",
            ),
        )
        .configure_view(strokeWidth=0)
        .configure_axis(grid=False)
    )
