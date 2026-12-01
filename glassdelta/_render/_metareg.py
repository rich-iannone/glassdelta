"""Meta-regression plots: the coefficient and bubble plots, and the residual and normal Q-Q
plots.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.stats import norm

from glassdelta._render._common import _check_result, _inline
from glassdelta._result import (
    _ASIN2_MEASURES,
    _LOG_MEASURES,
    _MEASURE_LABELS,
    _TANH_MEASURES,
    _back_transform,
)

if TYPE_CHECKING:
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

    footer_parts = [
        f"Meta-regression: k={result.k}, p={result.p}, τ²={result.tau2:.4f}, R²={result.r2:.1%}",
        f"{result._q_model_label()}={result.q_model:.3f} p={result.q_model_pval:.4f}  "
        f"Q_res({result.q_residual_df})={result.q_residual:.3f} p={result.q_residual_pval:.4f}",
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
        Exponentiate y for log-scale measures. Defaults to `True` for
        OR, RR, PLO, IRR, IR and `False` otherwise.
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
    do_bt = (
        (measure in _LOG_MEASURES or measure in _TANH_MEASURES or measure in _ASIN2_MEASURES)
        if back_transform is None
        else back_transform
    )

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
    p_str = f"{pval_val:.4f}" if pval_val >= 0.0001 else "<0.0001"
    footer = (
        f"Meta-regression bubble plot  |  moderator: {mod_name}  |  "
        f"coef={coef_val:+.4f}, SE={se_val:.4f}, p={p_str}  |  "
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


def residual_plot(
    reg_result: MetaRegResult,
    *,
    width: int = 450,
    height: int = 350,
) -> Any:
    """Residual plot for a meta-regression model.

    Plots the standardized residual for each study against its fitted value
    (predicted effect). A horizontal reference line at zero marks the
    expectation under the model. Departures suggest model misfit or
    influential studies.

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

    Examples
    --------
    ```{python}
    import numpy as np
    import pandas as pd
    import glassdelta as gd

    rng = np.random.default_rng(0)
    k = 15
    year = rng.integers(1990, 2010, k).astype(float)
    yi = -0.03 * (year - 2000) + rng.normal(0, 0.2, k)
    vi = rng.uniform(0.02, 0.08, k)
    es = gd.EffectSizeResult(yi=yi, vi=vi, measure="SMD")
    m = gd.meta(es)
    reg = gd.metareg(m, moderators={"year": year})
    gd.residual_plot(reg)
    ```
    """
    _check_result(reg_result, "MetaRegResult", "residual_plot", "metareg()")
    es = reg_result.original.es
    try:
        import altair as alt
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Altair is required for residual_plot.") from exc

    yi_arr = es.yi
    vi_arr = es.vi
    labels = es.labels if es.labels is not None else [f"Study {i + 1}" for i in range(es.k)]

    X = getattr(reg_result, "_X", None)
    beta = getattr(reg_result, "_beta", None)
    tau2 = float(getattr(reg_result, "tau2", 0.0) or 0.0)

    if X is None or beta is None:
        raise ValueError("residual_plot() needs the design matrix that metareg() stores.")

    fitted = (X @ beta).astype(float)
    resid = yi_arr - fitted
    sigma = np.sqrt(vi_arr + tau2)
    std_resid = resid / sigma

    df = _inline(
        {
            "fitted": fitted,
            "std_resid": std_resid,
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

    ref_df = _inline({"y": [0.0]})
    ref = (
        alt.Chart(ref_df)
        .mark_rule(strokeDash=[4, 3], color="#aaa", strokeWidth=1.0)
        .encode(y=alt.Y("y:Q"))
    )

    return (
        alt.layer(ref, pts)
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
    width: int = 400,
    height: int = 400,
) -> Any:
    """Normal Q-Q plot of meta-regression standardized residuals.

    Plots standardized residuals against the theoretical quantiles of the
    standard normal distribution. Substantial departures from the diagonal
    suggest non-normality of the random effects or outliers.

    Parameters
    ----------
    reg_result : MetaRegResult
        Fitted meta-regression from `metareg()`, which keeps the studies in
        `reg_result.original.es`.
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
        If `reg_result` doesn't hold the design matrix (it wasn't returned by `metareg()`).

    Examples
    --------
    ```{python}
    import numpy as np
    import glassdelta as gd

    rng = np.random.default_rng(0)
    k = 15
    year = rng.integers(1990, 2010, k).astype(float)
    yi = -0.03 * (year - 2000) + rng.normal(0, 0.2, k)
    vi = rng.uniform(0.02, 0.08, k)
    es = gd.EffectSizeResult(yi=yi, vi=vi, measure="SMD")
    m = gd.meta(es)
    reg = gd.metareg(m, moderators={"year": year})
    gd.qq_plot(reg)
    ```
    """
    _check_result(reg_result, "MetaRegResult", "qq_plot", "metareg()")
    es = reg_result.original.es
    try:
        import altair as alt
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Altair is required for qq_plot.") from exc

    yi_arr = es.yi
    vi_arr = es.vi
    labels = es.labels if es.labels is not None else [f"Study {i + 1}" for i in range(es.k)]

    X = getattr(reg_result, "_X", None)
    beta = getattr(reg_result, "_beta", None)
    tau2 = float(getattr(reg_result, "tau2", 0.0) or 0.0)

    if X is None or beta is None:
        raise ValueError("qq_plot() needs the design matrix that metareg() stores.")

    fitted = (X @ beta).astype(float)
    resid = yi_arr - fitted
    sigma = np.sqrt(vi_arr + tau2)
    std_resid = resid / sigma

    k = es.k
    sort_idx = np.argsort(std_resid)
    sorted_resid = std_resid[sort_idx]
    sorted_labels = [labels[i] for i in sort_idx]
    ranks = np.arange(1, k + 1, dtype=np.float64)
    theoretical = np.array([float(norm.ppf(r / (k + 1))) for r in ranks])

    xy_min = min(float(theoretical.min()), float(sorted_resid.min())) - 0.3
    xy_max = max(float(theoretical.max()), float(sorted_resid.max())) + 0.3

    df = _inline(
        {
            "theoretical": theoretical,
            "observed": sorted_resid,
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
        .mark_line(color="#aaa", strokeDash=[4, 3], strokeWidth=1.0)
        .encode(x=alt.X("x:Q"), y=alt.Y("y:Q"))
    )

    return (
        alt.layer(diag, pts)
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
