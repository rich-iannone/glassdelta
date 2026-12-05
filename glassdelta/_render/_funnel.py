"""Funnel plots and their relatives: the trim-and-fill, radial (Galbraith) and Doi plots."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.stats import norm

from glassdelta._render._common import _back_transformer, _check_result, _fmt_ci, _inline, _p_eq
from glassdelta._result import (
    _BT_MEASURES,
    _MEASURE_LABELS,
    _back_transform,
)

if TYPE_CHECKING:
    from glassdelta._models import MetaResult
    from glassdelta._pubbias import DoiResult, TrimFillResult


__all__ = [
    "doi_plot",
    "funnel_plot",
    "radial_plot",
    "trimfill_plot",
]


def funnel_plot(
    result: MetaResult,
    *,
    x_label: str | None = None,
    back_transform: bool | None = None,
    add_contours: bool = False,
    width: int = 500,
) -> Any:
    """Render a funnel plot for visual assessment of publication bias.

    Parameters
    ----------
    result : MetaResult
        Pooled estimate from `meta()`, with the studies it was fitted to.
    x_label : str, optional
        X-axis label. Defaults to the measure-appropriate label.
    back_transform : bool, optional
        Show effects back-transformed to the original scale: exponentiated for log-scale measures
        (`OR`, `RR`, `IRR`, `IRLN`, `ROM`, `PETO`, `CVR`, `VR`), through the inverse logit for
        `PLO`, `tanh` for `ZCOR` and the inverse arcsine for `PFT`. Defaults to `False`, as the
        transformed scale is conventional for funnel plots.
    add_contours : bool
        Overlay significance contour lines at p = 0.10, 0.05, and 0.01 relative to the null (0, or
        its back-transform), as metafor's `funnel(level=c(90, 95, 99), refline=0)` does. Defaults
        to `False`, as in metafor.
    width : int
        Chart width in pixels. Default 500.

    Returns
    -------
    altair.Chart

    References
    ----------
    Light, R. J., & Pillemer, D. B. (1984). *Summing up: The science of reviewing research*. Harvard
    University Press.

    Peters, J. L., Sutton, A. J., Jones, D. R., Abrams, K. R., & Rushton, L. (2008).
    Contour-enhanced meta-analysis funnel plots help distinguish publication bias from other causes
    of asymmetry. *Journal of Clinical Epidemiology*, 61(10), 991–996.

    Sterne, J. A. C., & Egger, M. (2001). Funnel plots for detecting bias in meta-analysis:
    Guidelines on choice of axis. *Journal of Clinical Epidemiology*, 54(10), 1046–1055.

    Examples
    --------
    Draw a funnel plot for BCG-trial log odds ratios:

    ```{python}
    import glassdelta as gd

    bcg = gd.dat_bcg()
    es = gd.effect_size(bcg, measure="OR", ai="tpos", bi="tneg", ci="cpos", di="cneg")
    m = gd.meta(es, method="REML")
    m.funnel()
    ```
    """
    _check_result(result, "MetaResult", "funnel_plot", "meta()")
    es = result.es
    import altair as alt

    # ── Back-transform and axis label ─────────────────────────────────────────

    measure = es.measure
    if back_transform is None:
        back_transform = False  # the transformed scale is conventional for funnel plots

    if x_label is None:
        _, raw_label = _MEASURE_LABELS.get(measure, ("Effect Size", "Effect Size"))
        bt_label = _MEASURE_LABELS.get(measure, ("Effect Size", "Effect Size"))[0]
        x_label = bt_label if back_transform else raw_label

    yi = es.yi.copy()
    sei = es.sei.copy()
    conf_z = float(norm.ppf(1.0 - (1.0 - result.conf_level) / 2.0))
    estimate = result.estimate

    if back_transform:
        yi_show = _back_transform(yi, measure)
        est_show = float(_back_transform(estimate, measure))
    else:
        yi_show = yi.copy()
        est_show = estimate

    # ── Funnel boundary lines ─────────────────────────────────────────────────
    # Draw the ±z*SE funnel as a filled region from SE=0 down to max_se.

    max_se = float(sei.max()) * 1.05
    n_pts = 60
    se_vals = np.linspace(0.0, max_se, n_pts)

    if back_transform:
        funnel_lo = _back_transform(estimate - conf_z * se_vals, measure)
        funnel_hi = _back_transform(estimate + conf_z * se_vals, measure)
    else:
        funnel_lo = estimate - conf_z * se_vals
        funnel_hi = estimate + conf_z * se_vals

    funnel_df = _inline(
        {
            "se": np.concatenate([se_vals, se_vals[::-1]]),
            "x": np.concatenate([funnel_hi, funnel_lo[::-1]]),
        }
    )

    # ── Study points ─────────────────────────────────────────────────────────

    study_df = _inline({"yi": yi_show, "sei": sei})

    # ── Reference line (pooled estimate) ──────────────────────────────────────

    ref_df = _inline({"x": [est_show]})

    # ── Significance contour lines ────────────────────────────────────────────
    # Centered on the null value (0, or its back-transform).
    # Lines at z = 1.645 (p=0.10), 1.960 (p=0.05), 2.576 (p=0.01).

    _z_contour_defs = [
        (float(norm.ppf(0.95)), "#aaaaaa", [2, 2], "p = 0.10"),
        (float(norm.ppf(0.975)), "#666666", [4, 2], "p = 0.05"),
        (float(norm.ppf(0.995)), "#333333", [5, 2], "p = 0.01"),
    ]

    contour_layers: list[Any] = []
    contour_x_vals: list[float] = []
    if add_contours:
        for z_crit, color, dash, _label in _z_contour_defs:
            if back_transform:
                c_lo = _back_transform(-z_crit * se_vals, measure)
                c_hi = _back_transform(z_crit * se_vals, measure)
            else:
                c_lo = 0.0 - z_crit * se_vals  # the null is 0; this keeps -0.0 out of the spec
                c_hi = 0.0 + z_crit * se_vals
            contour_x_vals.extend([float(c_lo.min()), float(c_hi.max())])
            for c_vals in [c_lo, c_hi]:
                contour_layers.append(
                    alt.Chart(_inline({"se": se_vals, "x": c_vals}))
                    .mark_line(color=color, strokeDash=dash, strokeWidth=1, opacity=0.85)
                    .encode(
                        x=alt.X("x:Q"),
                        y=alt.Y("se:Q"),
                    )
                )

    # ── X / Y scale ──────────────────────────────────────────────────────────

    all_x_vals = list(yi_show) + list(funnel_lo) + list(funnel_hi) + contour_x_vals
    all_x = np.array(all_x_vals)
    x_range = float(all_x.max()) - float(all_x.min())
    x_pad = max(x_range * 0.06, 1e-6)
    x_min = float(all_x.min()) - x_pad
    x_max = float(all_x.max()) + x_pad
    x_scale = alt.Scale(domain=[x_min, x_max])

    # Y-axis: 0 at top, max_se at bottom (inverted)
    y_scale = alt.Scale(domain=[max_se, 0.0])

    x_ax = alt.Axis(title=x_label, titleFontSize=11, labelFontSize=10)
    y_ax = alt.Axis(title="Standard error", titleFontSize=11, labelFontSize=10)

    height = min(400, max(280, width - 80))

    # ── Layers ────────────────────────────────────────────────────────────────

    funnel_area = (
        alt.Chart(funnel_df)
        .mark_area(opacity=0.12, color="#1f77b4")
        .encode(
            x=alt.X("x:Q", scale=x_scale, axis=x_ax),
            y=alt.Y("se:Q", scale=y_scale, axis=y_ax),
        )
    )

    funnel_border_lo = (
        alt.Chart(_inline({"se": se_vals, "x": funnel_lo}))
        .mark_line(strokeDash=[4, 3], color="#1f77b4", strokeWidth=1, opacity=0.6)
        .encode(
            x=alt.X("x:Q", scale=x_scale),
            y=alt.Y("se:Q", scale=y_scale),
        )
    )

    funnel_border_hi = (
        alt.Chart(_inline({"se": se_vals, "x": funnel_hi}))
        .mark_line(strokeDash=[4, 3], color="#1f77b4", strokeWidth=1, opacity=0.6)
        .encode(
            x=alt.X("x:Q", scale=x_scale),
            y=alt.Y("se:Q", scale=y_scale),
        )
    )

    points = (
        alt.Chart(study_df)
        .mark_point(filled=True, color="#1f77b4", size=60, opacity=0.85)
        .encode(
            x=alt.X("yi:Q", scale=x_scale),
            y=alt.Y("sei:Q", scale=y_scale),
        )
    )

    ref_line = (
        alt.Chart(ref_df)
        .mark_rule(color="#333", strokeWidth=1, strokeDash=[2, 2])
        .encode(x=alt.X("x:Q", scale=x_scale))
    )

    # ── Footer (Egger + Begg) ─────────────────────────────────────────────────

    k = es.k
    if k >= 3:
        from glassdelta._pubbias import begg_test, egger_test

        # Use the fitted model's settings, as metafor's `regtest(res)` does.
        eg = egger_test(es, method=result.method, hartung_knapp=result.hartung_knapp)
        bg = begg_test(es)
        footer = (
            f"Egger: bias = {eg.bias:.4f} (SE {eg.se:.4f}), "
            f"{eg.stat_label} = {eg.stat:.3f}, {_p_eq(eg.pval)}  |  "
            f"Begg: τ = {bg.tau:.4f}, z = {bg.zval:.3f}, {_p_eq(bg.pval)}"
        )
    else:
        footer = f"k = {k} (asymmetry tests require k ≥ 3)"

    chart = (
        alt.layer(
            funnel_area,
            *contour_layers,
            funnel_border_lo,
            funnel_border_hi,
            ref_line,
            points,
        )
        .properties(
            width=width,
            height=height,
            title=alt.TitleParams(
                text=footer,
                anchor="start",
                fontSize=10,
                color="#666",
            ),
        )
        .configure_view(strokeWidth=0)
        .configure_axis(grid=False)
    )

    return chart


# ── Trim-and-fill funnel plot ─────────────────────────────────────────────────


def trimfill_plot(
    result: TrimFillResult,
    *,
    back_transform: bool | None = None,
    width: int = 500,
) -> Any:
    """Render a trim-and-fill funnel plot.

    Observed studies are shown as filled circles; imputed studies as hollow triangles. Solid
    vertical line = original estimate; dashed orange line = adjusted estimate.

    Parameters
    ----------
    result : TrimFillResult
        Output of `trimfill()`. The observed studies are those of `result.original.es`.
    back_transform : bool, optional
        Show effects back-transformed to the original scale: exponentiated for log-scale measures
        (`OR`, `RR`, `IRR`, `IRLN`, `ROM`, `PETO`, `CVR`, `VR`), through the inverse logit for
        `PLO`, `tanh` for `ZCOR` and the inverse arcsine for `PFT`. Defaults to `False`, as the
        transformed scale is conventional for funnel plots.
    width : int
        Chart width in pixels. Default 500.

    Returns
    -------
    altair.Chart

    References
    ----------
    Duval, S., & Tweedie, R. (2000a). A nonparametric "trim and fill" method of accounting for
    publication bias in meta-analysis. *Journal of the American Statistical Association*, 95(449),
    89–98.

    Duval, S., & Tweedie, R. (2000b). Trim and fill: A simple funnel-plot-based method of testing
    and adjusting for publication bias in meta-analysis. *Biometrics*, 56(2), 455–463.

    Examples
    --------
    Show the studies that trim-and-fill imputes for the BCG trials:

    ```{python}
    import glassdelta as gd

    bcg = gd.dat_bcg()
    es = gd.effect_size(
        bcg, measure="RR", ai="tpos", bi="tneg", ci="cpos", di="cneg", labels="author"
    )
    gd.trimfill_plot(gd.trimfill(gd.meta(es)))
    ```
    """
    _check_result(result, "TrimFillResult", "trimfill_plot", "trimfill()")
    es = result.original.es

    import altair as alt

    measure = result.measure
    do_bt = bool(back_transform)  # the transformed scale is conventional for funnel plots

    bt_label, raw_label = _MEASURE_LABELS.get(measure, ("Effect Size", "Effect Size"))
    x_label = bt_label if do_bt else raw_label

    # Build rows for observed studies
    yi_obs = es.yi
    sei_obs = es.sei

    obs_rows = [
        {
            "x": float(_back_transform(yi_obs[i], measure) if do_bt else yi_obs[i]),
            "sei": float(sei_obs[i]),
            "type": "Observed",
        }
        for i in range(es.k)
    ]

    # Build rows for imputed studies
    yi_fill = result.filled_yi
    vi_fill = result.filled_vi
    sei_fill = np.sqrt(vi_fill) if len(vi_fill) > 0 else np.array([])

    fill_rows = [
        {
            "x": float(_back_transform(yi_fill[i], measure) if do_bt else yi_fill[i]),
            "sei": float(sei_fill[i]),
            "type": "Imputed",
        }
        for i in range(result.k0)
    ]

    all_rows = obs_rows + fill_rows

    # Reference values
    orig_est_raw = result.original.estimate
    adj_est = result.adjusted.estimate
    x_orig = float(_back_transform(orig_est_raw, measure) if do_bt else orig_est_raw)
    x_adj = float(_back_transform(adj_est, measure) if do_bt else adj_est)

    # ── Funnel boundary lines centered on the original estimate ───────────────

    max_se = float(sei_obs.max()) * 1.05
    n_pts = 60
    se_vals = np.linspace(0.0, max_se, n_pts)

    if do_bt:
        funnel_lo = _back_transform(orig_est_raw - 1.96 * se_vals, measure)
        funnel_hi = _back_transform(orig_est_raw + 1.96 * se_vals, measure)
    else:
        funnel_lo = orig_est_raw - 1.96 * se_vals
        funnel_hi = orig_est_raw + 1.96 * se_vals

    funnel_df = _inline(
        {
            "se": np.concatenate([se_vals, se_vals[::-1]]),
            "x": np.concatenate([funnel_hi, funnel_lo[::-1]]),
        }
    )
    funnel_lo_df = _inline({"se": se_vals, "x": funnel_lo})
    funnel_hi_df = _inline({"se": se_vals, "x": funnel_hi})

    # ── Scales ────────────────────────────────────────────────────────────────

    all_x_vals = [r["x"] for r in all_rows] + [float(funnel_lo.min()), float(funnel_hi.max())]
    all_x = np.array(all_x_vals, dtype=float)
    x_range = float(all_x.max()) - float(all_x.min())
    x_pad = max(x_range * 0.06, 1e-6)
    x_min = float(all_x.min()) - x_pad
    x_max = float(all_x.max()) + x_pad
    x_scale = alt.Scale(domain=[x_min, x_max])
    y_scale = alt.Scale(reverse=True, zero=True, domain=[0, max_se])

    x_ax = alt.Axis(title=x_label, titleFontSize=11, labelFontSize=10)
    y_ax = alt.Axis(title="Standard Error", titleFontSize=11, labelFontSize=10)

    # ── Funnel layers ─────────────────────────────────────────────────────────

    funnel_area = (
        alt.Chart(funnel_df)
        .mark_area(opacity=0.08, color="#1f77b4")
        .encode(
            x=alt.X("x:Q", scale=x_scale, axis=x_ax),
            y=alt.Y("se:Q", scale=y_scale, axis=y_ax),
        )
    )
    funnel_border_lo = (
        alt.Chart(funnel_lo_df)
        .mark_line(strokeDash=[4, 3], color="#1f77b4", strokeWidth=1, opacity=0.5)
        .encode(
            x=alt.X("x:Q", scale=x_scale),
            y=alt.Y("se:Q", scale=y_scale),
        )
    )
    funnel_border_hi = (
        alt.Chart(funnel_hi_df)
        .mark_line(strokeDash=[4, 3], color="#1f77b4", strokeWidth=1, opacity=0.5)
        .encode(
            x=alt.X("x:Q", scale=x_scale),
            y=alt.Y("se:Q", scale=y_scale),
        )
    )

    # ── Reference lines ───────────────────────────────────────────────────────

    orig_line = (
        alt.Chart(alt.Data(values=[{"x": x_orig}]))
        .mark_rule(color="#333", strokeWidth=1.5)
        .encode(x=alt.X("x:Q", scale=x_scale))
    )
    adj_line = (
        alt.Chart(alt.Data(values=[{"x": x_adj}]))
        .mark_rule(color="orange", strokeWidth=1.5, strokeDash=[4, 3])
        .encode(x=alt.X("x:Q", scale=x_scale))
    )

    # ── Study points ──────────────────────────────────────────────────────────

    base = alt.Chart(alt.Data(values=all_rows))

    points = base.mark_point(filled=True, size=60).encode(
        x=alt.X("x:Q", title=x_label, scale=x_scale),
        y=alt.Y("sei:Q", title="Standard Error", scale=y_scale),
        color=alt.Color(
            "type:N",
            scale=alt.Scale(domain=["Observed", "Imputed"], range=["#1e6091", "#c0392b"]),
            legend=alt.Legend(title=None),
        ),
        shape=alt.Shape(
            "type:N",
            scale=alt.Scale(domain=["Observed", "Imputed"], range=["circle", "triangle-up"]),
        ),
        tooltip=[
            alt.Tooltip("type:N", title="Type"),
            alt.Tooltip("x:Q", title=x_label, format=".4f"),
            alt.Tooltip("sei:Q", title="SE", format=".4f"),
        ],
    )

    level_pct = int(result.conf_level * 100)
    _bt = _back_transformer(measure, do_bt)
    orig, adj = result.original, result.adjusted
    footer_parts = [
        f"Trim-and-fill ({result.estimator}, side={result.side!r}): k0={result.k0} imputed studies",
        f"Original: {_fmt_ci(x_orig, _bt(orig.ci_low), _bt(orig.ci_high))}  "
        f"Adjusted: {_fmt_ci(x_adj, _bt(adj.ci_low), _bt(adj.ci_high))}  ({level_pct}% CI)",
    ]
    footer = "  |  ".join(footer_parts)

    chart = (
        (funnel_area + funnel_border_lo + funnel_border_hi + orig_line + adj_line + points)
        .properties(
            width=width,
            title=alt.TitleParams(
                text=footer,
                anchor="start",
                fontSize=10,
                color="#666",
            ),
        )
        .configure_view(strokeWidth=0)
        .configure_axis(grid=False)
    )
    return chart


# ── Radial (Galbraith) plot ───────────────────────────────────────────────────


def radial_plot(
    result: MetaResult,
    *,
    width: int = 500,
    height: int = 400,
) -> Any:
    """Render a Galbraith radial plot for a pooled meta-analysis.

    Each study is plotted at (1/SE_i, y_i/SE_i). A main line y = μ̂·x passes through the origin with
    slope equal to the pooled estimate. Dashed parallel lines at y = μ̂·x ± 1.96 form a 95% reference
    band. Studies outside the band are potentially heterogeneous and their standardized effect is
    incompatible with the pooled estimate at the 5% level.

    Parameters
    ----------
    result : MetaResult
        Pooled result from `meta()`, with the studies it was fitted to.
    width : int
        Chart width in pixels. Default 500.
    height : int
        Chart height in pixels. Default 400.

    Returns
    -------
    altair.Chart

    References
    ----------
    Galbraith, R. F. (1988). A note on graphical presentation of estimated odds ratios from several
    clinical trials. *Statistics in Medicine*, 7(8), 889–894.

    Examples
    --------
    Radial plot for the BCG vaccine trials:

    ```{python}
    import glassdelta as gd

    bcg = gd.dat_bcg()
    es = gd.effect_size(
        bcg, measure="OR",
        ai="tpos", bi="tneg", ci="cpos", di="cneg",
        labels="author",
    )
    m = gd.meta(es)
    m.radial()
    ```
    """
    _check_result(result, "MetaResult", "radial_plot", "meta()")
    es = result.es
    import altair as alt

    k = es.k
    sei = es.sei
    prec = 1.0 / sei
    z_vals = es.yi / sei
    mu = float(result.estimate)
    study_labels = es.labels if es.labels else [f"Study {i + 1}" for i in range(k)]

    scatter_df = _inline({"x": prec, "y": z_vals, "label": study_labels})

    x_max = float(prec.max()) * 1.15
    line_x = [0.0, x_max]
    main_df = _inline({"x": line_x, "y": [mu * v for v in line_x]})
    upper_df = _inline({"x": line_x, "y": [mu * v + 1.96 for v in line_x]})
    lower_df = _inline({"x": line_x, "y": [mu * v - 1.96 for v in line_x]})

    x_scale = alt.Scale(domain=[0.0, x_max], zero=True)
    x_enc = alt.X(
        "x:Q",
        scale=x_scale,
        axis=alt.Axis(title="Precision (1/SE)", titleFontSize=11, labelFontSize=10),
    )
    y_enc = alt.Y(
        "y:Q",
        axis=alt.Axis(title="Standardized Effect (y/SE)", titleFontSize=11, labelFontSize=10),
    )

    main_line = (
        alt.Chart(main_df).mark_line(color="#1f77b4", strokeWidth=1.5).encode(x=x_enc, y=y_enc)
    )
    upper_line = (
        alt.Chart(upper_df)
        .mark_line(color="#999", strokeDash=[4, 3], strokeWidth=1)
        .encode(x=x_enc, y="y:Q")
    )
    lower_line = (
        alt.Chart(lower_df)
        .mark_line(color="#999", strokeDash=[4, 3], strokeWidth=1)
        .encode(x=x_enc, y="y:Q")
    )

    pts = (
        alt.Chart(scatter_df)
        .mark_point(filled=True, color="#1f77b4", size=60)
        .encode(
            x=alt.X("x:Q", scale=x_scale),
            y="y:Q",
            tooltip=[
                alt.Tooltip("label:N", title="Study"),
                alt.Tooltip("x:Q", title="Precision (1/SE)", format=".3f"),
                alt.Tooltip("y:Q", title="z (y/SE)", format=".3f"),
            ],
        )
    )
    txt = (
        alt.Chart(scatter_df)
        .mark_text(align="left", dx=6, dy=-4, fontSize=10, color="#444")
        .encode(x=alt.X("x:Q", scale=x_scale), y="y:Q", text="label:N")
    )

    measure_note = f"  ({result.measure})" if result.measure else ""
    footer = (
        f"Radial plot — method: {result.method}{measure_note};  "
        f"slope = pooled estimate ({mu:.4f});  "
        f"dashed lines: ±1.96"
    )

    return (
        alt.layer(main_line, upper_line, lower_line, pts, txt)
        .properties(
            width=width,
            height=height,
            title=alt.TitleParams(
                text=footer,
                anchor="start",
                fontSize=10,
                color="#666",
            ),
        )
        .configure_view(strokeWidth=0)
        .configure_axis(grid=False)
    )


def doi_plot(
    doi_result: DoiResult,
    *,
    x_label: str | None = None,
    back_transform: bool | None = None,
    width: int = 500,
    height: int = 400,
) -> Any:
    """Render a Doi plot for publication-bias assessment.

    Studies are plotted at (effect size, |z-score|) and joined in order of effect size, with
    |z| = 0 at the top, as in metasens's `doiplot()`. Without small-study effects the plot is a
    symmetric mountain. The LFK index in the title measures its asymmetry. When `doi()` was
    given a pooled result, an orange dashed line marks its estimate.

    Parameters
    ----------
    doi_result : DoiResult
        Output of `doi()`.
    x_label : str, optional
        X-axis label. Inferred from the measure when omitted.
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
    altair.Chart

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
    m = gd.meta(es)
    d = gd.doi(m)
    d.plot()
    ```
    """
    import altair as alt

    measure = doi_result.measure
    if back_transform is None:
        back_transform = measure in _BT_MEASURES

    if x_label is None:
        bt_label, raw_label = _MEASURE_LABELS.get(measure, ("Effect Size", "Effect Size"))
        x_label = bt_label if back_transform else raw_label

    yi = doi_result.yi.copy()
    if back_transform:
        yi = _back_transform(yi, measure)

    wi_fe = 1.0 / doi_result.vi
    size_norm = np.sqrt(wi_fe / wi_fe.max()) * 200 + 20

    df = _inline(
        {
            "x": yi,
            "y": doi_result.abs_zscore,
            "label": doi_result.labels,
            "size": size_norm,
            "order": np.arange(doi_result.k),
        }
    )

    x_pad = max((float(yi.max()) - float(yi.min())) * 0.08, 1e-6)
    x_scale = alt.Scale(domain=[float(yi.min()) - x_pad, float(yi.max()) + x_pad])
    y_scale = alt.Scale(
        domain=[0.0, float(doi_result.abs_zscore.max()) * 1.1], zero=True, reverse=True
    )

    x_enc = alt.X(
        "x:Q", scale=x_scale, axis=alt.Axis(title=x_label, titleFontSize=11, labelFontSize=10)
    )
    y_enc = alt.Y(
        "y:Q",
        scale=y_scale,
        axis=alt.Axis(title="|Z-score|", titleFontSize=11, labelFontSize=10),
    )

    line = (
        alt.Chart(df)
        .mark_line(color="#1f77b4", strokeWidth=1.2, opacity=0.6)
        .encode(x=x_enc, y=y_enc, order="order:Q")
    )
    pts = (
        alt.Chart(df)
        .mark_point(filled=True, color="#1f77b4", opacity=0.8)
        .encode(
            x=x_enc,
            y=y_enc,
            size=alt.Size("size:Q", legend=None, scale=alt.Scale(range=[20, 220])),
            tooltip=[
                alt.Tooltip("label:N", title="Study"),
                alt.Tooltip("x:Q", title=x_label, format=".3f"),
                alt.Tooltip("y:Q", title="|z|", format=".3f"),
            ],
        )
    )
    txt = (
        alt.Chart(df)
        .mark_text(align="left", dx=6, dy=-4, fontSize=10, color="#444")
        .encode(x=alt.X("x:Q", scale=x_scale), y=alt.Y("y:Q", scale=y_scale), text="label:N")
    )
    layers = [line, pts, txt]

    interp = doi_result.lfk_interpretation
    footer = f"Doi plot — LFK index = {doi_result.lfk:.2f} [{interp}];  "
    original = doi_result.original
    if original is not None:
        orig_est = float(original.estimate)
        if back_transform:
            orig_est = float(_back_transform(orig_est, measure))
        ref_line = (
            alt.Chart(_inline({"x": [orig_est]}))
            .mark_rule(strokeDash=[4, 3], color="#e07020", strokeWidth=1.5)
            .encode(x=alt.X("x:Q", scale=x_scale))
        )
        layers.insert(0, ref_line)
        footer += f"orange line = pooled estimate ({original.method});  "
    footer += "point area ∝ precision"

    return (
        alt.layer(*layers)
        .properties(
            width=width,
            height=height,
            title=alt.TitleParams(text=footer, anchor="start", fontSize=10, color="#666"),
        )
        .configure_view(strokeWidth=0)
        .configure_axis(grid=False)
    )
