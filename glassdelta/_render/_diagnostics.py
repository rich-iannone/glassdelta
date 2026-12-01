"""Diagnostic plots: the Baujat, influence, L'Abbé and GOSH plots."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from glassdelta._render._common import _check_result, _inline, _records
from glassdelta._result import (
    _ASIN2_MEASURES,
    _LOG_MEASURES,
    _MEASURE_LABELS,
    _TANH_MEASURES,
    _back_transform,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from glassdelta._inference import MetaMHResult
    from glassdelta._influence import BaujatResult, GoshResult, InfluenceResult
    from glassdelta._models import MetaResult


__all__ = [
    "baujat_plot",
    "gosh_plot",
    "influence_plot",
    "labbe_plot",
]


# ── Baujat plot ───────────────────────────────────────────────────────────────


def baujat_plot(
    result: BaujatResult,
    *,
    width: int = 500,
    height: int = 400,
) -> Any:
    """Render a Baujat diagnostic scatter plot.

    Each study is plotted as a point, as in metafor's `baujat()`:

    - x-axis: the squared Pearson residual (y_i − μ̂)² / (v_i + τ²), which for fixed effects is
      the study's contribution to Cochran's Q
    - y-axis: the standardized squared shift in the pooled estimate under leave-one-out,
      (μ̂_{(−i)} − μ̂)² / SE(μ̂_{(−i)})²

    Dashed reference lines at the mean of each axis divide the plot into four
    quadrants. Studies in the top-right quadrant drive both heterogeneity and
    the pooled estimate; studies in the top-left are influential but
    homogeneous; those in the bottom-right add heterogeneity without shifting the
    estimate much.

    Parameters
    ----------
    result : BaujatResult
        Output of `baujat()`.
    width : int
        Chart width in pixels. Default 500.
    height : int
        Chart height in pixels. Default 400.

    Returns
    -------
    altair.Chart
    """
    import altair as alt

    rows = [
        {
            "label": result.labels[i],
            "heterogeneity": float(result.heterogeneity[i]),
            "influence": float(result.influence[i]),
        }
        for i in range(result.k)
    ]

    mean_het = float(result.heterogeneity.mean())
    mean_inf = float(result.influence.mean())

    # metafor's axis titles
    x_title = (
        "Contribution to overall heterogeneity"
        if result.method in ("FE", "EE", "CE")
        else "Squared Pearson residual"
    )
    y_title = "Influence on overall result"

    base = alt.Chart(alt.Data(values=rows))

    points = base.mark_point(filled=True, size=70, color="#1e6091").encode(
        x=alt.X(
            "heterogeneity:Q",
            title=x_title,
            scale=alt.Scale(zero=True),
        ),
        y=alt.Y(
            "influence:Q",
            title=y_title,
            scale=alt.Scale(zero=True),
        ),
        tooltip=[
            alt.Tooltip("label:N", title="Study"),
            alt.Tooltip("heterogeneity:Q", title=x_title, format=".4f"),
            alt.Tooltip("influence:Q", title=y_title, format=".4f"),
        ],
    )

    labels = base.mark_text(align="left", dx=6, dy=-4, fontSize=10, color="#444").encode(
        x=alt.X("heterogeneity:Q"),
        y=alt.Y("influence:Q"),
        text=alt.Text("label:N"),
    )

    ref_q = (
        alt.Chart(alt.Data(values=[{"x": mean_het}]))
        .mark_rule(color="#aaa", strokeDash=[3, 3], strokeWidth=1)
        .encode(x=alt.X("x:Q"))
    )
    ref_inf = (
        alt.Chart(alt.Data(values=[{"y": mean_inf}]))
        .mark_rule(color="#aaa", strokeDash=[3, 3], strokeWidth=1)
        .encode(y=alt.Y("y:Q"))
    )

    footer = f"Baujat plot: {result.method}, k={result.k}  |  Dashed lines at column means"

    chart = (
        (ref_q + ref_inf + points + labels)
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


# ── Influence diagnostic plot ─────────────────────────────────────────────────


_STAT_ATTRS: dict[str, str] = {
    "cook_d": "cook_d",
    "dffits": "dffits",
    "dfbetas": "dfbetas",
    "cov_r": "cov_r",
    "leverage": "hat",
    "weight": "weight",
    "rstudent": "rstudent",
    "tau2_del": "tau2_del",
    "q_del": "q_del",
}

_STAT_LABELS: dict[str, str] = {
    "cook_d": "Cook's D",
    "dffits": "DFFITS",
    "dfbetas": "DFBETAS",
    "cov_r": "Covariance ratio",
    "leverage": "Leverage (hat)",
    "weight": "Weight (%)",
    "rstudent": "Ext. studentized residual",
    "tau2_del": "LOO τ²",
    "q_del": "LOO Q",
}


def _influence_stat_plot(
    result: InfluenceResult,
    *,
    stat: str,
    width: int,
    height: int,
    threshold: float | None,
) -> Any:
    """Single-statistic lollipop influence plot."""
    import altair as alt

    from glassdelta._influence import _influence_cutoffs
    from glassdelta._models import _check_choice

    stat = _check_choice("stat", stat, tuple(_STAT_ATTRS))

    values = getattr(result, _STAT_ATTRS[stat])
    k = result.k

    if threshold is None:
        hat_cut, cook_cut, dffits_cut = _influence_cutoffs(k)
        threshold = {
            "cook_d": cook_cut,
            "dffits": dffits_cut,
            "dfbetas": 1.0,
            "cov_r": 1.0,
            "leverage": hat_cut,
            "rstudent": 1.96,
        }.get(stat)

    total_height = k * height

    rows = [{"label": result.labels[i], "value": float(values[i])} for i in range(k)]
    sort_order = [r["label"] for r in rows]

    df = _inline(rows)
    base = alt.Chart(df)

    zero_df = _inline(
        {"x0": [0.0] * k, "x1": [r["value"] for r in rows], "label": [r["label"] for r in rows]}
    )
    sticks = (
        alt.Chart(zero_df)
        .mark_rule(color="#999", strokeWidth=1.5)
        .encode(
            x=alt.X("x0:Q", title=None),
            x2=alt.X2("x1:Q"),
            y=alt.Y("label:N", sort=sort_order, title=None),
        )
    )

    dots = base.mark_point(filled=True, color="#1f77b4", size=70, opacity=0.9).encode(
        x=alt.X("value:Q", title=_STAT_LABELS.get(stat, stat)),
        y=alt.Y("label:N", sort=sort_order, title=None),
        tooltip=[
            alt.Tooltip("label:N", title="Study"),
            alt.Tooltip("value:Q", title=_STAT_LABELS.get(stat, stat), format=".4f"),
        ],
    )

    layers = [sticks, dots]

    if threshold is not None:
        ref_df = _inline({"x": [threshold]})
        ref = (
            alt.Chart(ref_df)
            .mark_rule(color="orange", strokeDash=[4, 3], strokeWidth=1.0)
            .encode(x=alt.X("x:Q"))
        )
        layers.append(ref)

    title_text = f"Influence: {_STAT_LABELS.get(stat, stat)} — {result.method}, k={k}"

    return (
        alt.layer(*layers)
        .properties(
            width=width,
            height=total_height,
            title=alt.TitleParams(
                text=title_text,
                anchor="start",
                fontSize=10,
                color="#666",
            ),
        )
        .configure_view(strokeWidth=0)
        .configure_axis(grid=False)
    )


def influence_plot(
    result: InfluenceResult,
    *,
    stat: str | None = None,
    width: int = 650,
    height: int = 40,
    threshold: float | None = None,
) -> Any:
    """Render an influence diagnostic plot.

    When `stat` is `None` (default), renders a four-panel overview chart
    (Hat, Cook's D, DFFITS, |rstudent|). When `stat` is a string, renders a
    single-statistic horizontal lollipop chart with an optional threshold line.

    Parameters
    ----------
    result : InfluenceResult
        Output of `influence()`.
    stat : str, optional
        Statistic to plot in single-stat mode. One of `'cook_d'`, `'dffits'`,
        `'dfbetas'`, `'cov_r'`, `'leverage'`, `'weight'`, `'rstudent'`, `'tau2_del'`,
        `'q_del'`. When `None` (default), the four-panel overview is shown.
    width : int
        Total chart width in pixels. Default 650.
    height : int
        Per-study row height in pixels for single-stat mode (ignored for
        overview). Default 40.
    threshold : float, optional
        Reference line for single-stat mode. The defaults are metafor's cutoffs:
        the χ²(1) median (0.455) for `'cook_d'`, `3*sqrt(1/(k-1))` for `'dffits'`,
        1 for `'dfbetas'`, `3/k` for `'leverage'`, and the reference values 1 for
        `'cov_r'` and 1.96 for `'rstudent'`. The other statistics have no default.

    Returns
    -------
    altair.HConcatChart or altair.LayerChart

    Raises
    ------
    TypeError
        If `result` is not an `InfluenceResult`.
    ValueError
        If `stat` is not one of the statistics above.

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
    m = gd.meta(es)
    inf = gd.influence(m)
    gd.influence_plot(inf, stat="cook_d")
    ```
    """
    _check_result(result, "InfluenceResult", "influence_plot", "influence()")
    if stat is not None:
        return _influence_stat_plot(
            result, stat=stat, width=width, height=height, threshold=threshold
        )

    import altair as alt

    from glassdelta._influence import _influence_cutoffs

    k = result.k
    panel_w = max(80, width // 4)
    hat_cut, cook_cut, dffits_cut = _influence_cutoffs(k)

    rows = [
        {
            "label": result.labels[i],
            "hat": float(result.hat[i]),
            "cook_d": float(result.cook_d[i]),
            "dffits": float(result.dffits[i]),
            "abs_rs": float(abs(result.rstudent[i])),
        }
        for i in range(k)
    ]

    sort_order = [r["label"] for r in rows]

    base = alt.Chart(alt.Data(values=rows))

    def _bar(field: str, title: str, color: str) -> Any:
        return (
            base.mark_bar(size=10, color=color)
            .encode(
                x=alt.X(f"{field}:Q", title=title),
                y=alt.Y("label:N", sort=sort_order, title=None),
                tooltip=[
                    alt.Tooltip("label:N", title="Study"),
                    alt.Tooltip(f"{field}:Q", title=title, format=".4f"),
                ],
            )
            .properties(width=panel_w)
        )

    hat_panel = _bar("hat", "Hat (leverage)", "#5b9bd5")
    cookd_panel = _bar("cook_d", "Cook's D", "#ed7d31")
    dffits_data = [{"label": result.labels[i], "dffits": float(result.dffits[i])} for i in range(k)]
    dffits_panel = (
        alt.Chart(alt.Data(values=dffits_data))
        .mark_bar(size=10)
        .encode(
            x=alt.X("dffits:Q", title="DFFITS"),
            y=alt.Y("label:N", sort=sort_order, title=None, axis=None),
            color=alt.condition(
                "datum.dffits >= 0",
                alt.value("#70ad47"),
                alt.value("#c00000"),
            ),
            tooltip=[
                alt.Tooltip("label:N", title="Study"),
                alt.Tooltip("dffits:Q", title="DFFITS", format=".4f"),
            ],
        )
        .properties(width=panel_w)
    )
    rs_panel = _bar("abs_rs", "|rstudent|", "#7030a0")

    # Threshold reference lines
    hat_ref = (
        alt.Chart(alt.Data(values=[{"x": hat_cut}]))
        .mark_rule(color="orange", strokeDash=[3, 3], strokeWidth=1)
        .encode(x=alt.X("x:Q"))
    )
    cookd_ref = (
        alt.Chart(alt.Data(values=[{"x": cook_cut}]))
        .mark_rule(color="orange", strokeDash=[3, 3], strokeWidth=1)
        .encode(x=alt.X("x:Q"))
    )
    dffits_ref_pos = (
        alt.Chart(alt.Data(values=[{"x": dffits_cut}]))
        .mark_rule(color="orange", strokeDash=[3, 3], strokeWidth=1)
        .encode(x=alt.X("x:Q"))
    )
    dffits_ref_neg = (
        alt.Chart(alt.Data(values=[{"x": -dffits_cut}]))
        .mark_rule(color="orange", strokeDash=[3, 3], strokeWidth=1)
        .encode(x=alt.X("x:Q"))
    )
    rs_ref = (
        alt.Chart(alt.Data(values=[{"x": 1.96}]))
        .mark_rule(color="orange", strokeDash=[3, 3], strokeWidth=1)
        .encode(x=alt.X("x:Q"))
    )

    footer = (
        f"Influence diagnostics: {result.method}, k={result.k}  |  "
        f"Orange lines: hat > 3/k={hat_cut:.3f},  Cook's D > {cook_cut:.3f},  "
        f"|DFFITS| > {dffits_cut:.3f},  |rstudent| > 1.96"
    )

    chart = (
        alt.hconcat(
            (hat_ref + hat_panel).properties(width=panel_w),
            (cookd_ref + cookd_panel).properties(width=panel_w),
            (dffits_ref_neg + dffits_ref_pos + dffits_panel).properties(width=panel_w),
            (rs_ref + rs_panel).properties(width=panel_w),
        )
        .resolve_scale(y="shared")
        .properties(
            title=alt.TitleParams(
                text=footer,
                anchor="start",
                fontSize=10,
                color="#666",
            )
        )
        .configure_view(strokeWidth=0)
        .configure_axis(grid=False)
    )
    return chart


# ── L'Abbé plot ───────────────────────────────────────────────────────────────

# The arm-level outcome of each measure's L'Abbé plot (metafor's PLO, PLN, PR and IRLN), on the
# analysis scale and back-transformed.
_LABBE_ARMS: dict[str, tuple[str, str]] = {
    "OR": ("Log Odds", "Probability"),
    "RR": ("Log Risk", "Risk"),
    "RD": ("Risk", "Risk"),
    "IRR": ("Log Rate", "Rate"),
}


def _labbe_arm(
    x: NDArray[np.float64], m: NDArray[np.float64], measure: str, add: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """One group's outcomes and variances from its events `x` and non-events (or person-time) `m`.

    As metafor's `labbe()` computes them with `escalc()`, adding `add` to `x` and `m` when either
    is 0 (to `x` alone when it is 0, for person-time), as `to="only0"`.
    """
    if add:
        if measure == "IRR":
            x = np.where(x == 0, x + add, x)
        else:
            zero = (x == 0) | (m == 0)
            x = np.where(zero, x + add, x)
            m = np.where(zero, m + add, m)
    with np.errstate(divide="ignore", invalid="ignore"):
        if measure == "OR":
            return np.log(x / m), 1.0 / x + 1.0 / m
        if measure == "RR":
            return np.log(x / (x + m)), 1.0 / x - 1.0 / (x + m)
        if measure == "RD":
            p = x / (x + m)
            return p, p * (1.0 - p) / (x + m)
        return np.log(x / m), 1.0 / x


def _labbe_data(result: MetaResult | MetaMHResult) -> dict[str, Any]:
    """The points and lines of a L'Abbé plot on the analysis scale, as metafor's `labbe()`.

    Returns the arm-level outcomes `x` (group 2) and `y` (group 1) of the studies plotted, their
    point sizes `cex` (metafor's, from 0.5 to 3.5), their indices `ids` in `result.es`, and the
    range `x_vals` of the effect line y = estimate + x.
    """
    es = result.es
    measure = es.measure
    if measure not in _LABBE_ARMS:
        raise ValueError(
            f'labbe_plot() needs a measure of "OR", "RR", "RD" or "IRR"; got {measure!r}.'
        )
    keys = ("x1i", "t1i", "x2i", "t2i") if measure == "IRR" else ("ai", "bi", "ci", "di")
    if es.inputs is None or any(key not in es.inputs for key in keys):
        raise ValueError(
            "labbe_plot() needs the study counts, which an EffectSizeResult keeps when "
            f"effect_size() computes the effects from {', '.join(keys)}."
        )
    if not np.isfinite(result.estimate):
        raise ValueError("labbe_plot() needs a finite pooled estimate.")
    add = es.cc or 0.0
    y, vy = _labbe_arm(es.inputs[keys[0]], es.inputs[keys[1]], measure, add)
    x, vx = _labbe_arm(es.inputs[keys[2]], es.inputs[keys[3]], measure, add)
    vi = vx + vy
    ok = ~np.isnan(es.yi) & np.isfinite(x) & np.isfinite(y) & np.isfinite(vi)
    if not ok.any():
        raise ValueError("labbe_plot() has no study with arm-level outcomes to plot.")
    x, y, vi = x[ok], y[ok], vi[ok]

    with np.errstate(divide="ignore", invalid="ignore"):
        wi = np.sqrt(1.0 / vi)
        rng = float(wi.max() - wi.min())
        if not np.isfinite(rng) or rng <= np.sqrt(np.finfo(np.float64).eps):
            cex = np.ones(len(wi))
        else:
            cex = (wi - wi.min()) / rng * 3.0 + 0.5

    b = float(result.estimate)
    lo = float(min(x.min(), y.min()))
    hi = float(max(x.max(), y.max()))
    span = hi - lo
    if measure == "RD":
        x_vals = (0.0 if b > 0 else -b, 1.0 - b if b > 0 else 1.0)
    elif measure == "OR":
        x_vals = (lo - span, hi + span)
    else:  # RR, IRR
        x_vals = (lo - span, -b if b > 0 else 0.0)
    return {"x": x, "y": y, "cex": cex, "ids": np.flatnonzero(ok), "x_vals": x_vals}


def labbe_plot(
    result: MetaResult | MetaMHResult,
    *,
    back_transform: bool = False,
    ci: bool = False,
    pi: bool = False,
    width: int = 400,
    height: int = 400,
) -> Any:
    """Render a L'Abbé plot of a meta-analysis of 2×2 tables or incidence rates.

    Each study is a point at its outcome in group 2 (x) and in group 1 (y): the log odds of an
    event for an odds-ratio analysis, the log risk for a risk ratio, the risk for a risk
    difference, or the log incidence rate for an incidence rate ratio. The solid diagonal y = x
    is no effect, and the dashed line y = estimate + x is the pooled effect, so that studies far
    from it suggest heterogeneity. Points are sized by precision (1 / √(v₁ + v₂), the inverse
    standard error of the difference of the two outcomes) and drawn largest first. This follows
    metafor's `labbe()`, with the same continuity correction for zero counts as the effect
    sizes (`effect_size(cc=)` or `meta_mh(cc=)`). Studies without both outcomes are left out.

    Parameters
    ----------
    result : MetaResult or MetaMHResult
        A model from `meta()` or `meta_mh()`, of effect sizes that `effect_size()` computed from
        counts with measure `"OR"`, `"RR"`, `"RD"` or `"IRR"`.
    back_transform : bool
        Show the outcomes as probabilities, risks or rates instead of on the log scale (metafor's
        `transf=`). The effect line is then a curve. Default `False`, as in metafor.
    ci : bool
        Shade the confidence band of the effect line. Default `False`.
    pi : bool
        Shade the prediction band of the effect line (the confidence band for a fixed-effects or
        Mantel-Haenszel model). Default `False`.
    width : int
        Chart width in pixels. Default 400.
    height : int
        Chart height in pixels. Default 400.

    Returns
    -------
    altair.Chart

    Examples
    --------
    L'Abbé plot for the BCG vaccine trials:

    ```{python}
    import pandas as pd
    import glassdelta as gd

    bcg = pd.DataFrame({
        "author": [
            "Aronson", "Ferguson & Simes", "Rosenthal et al",
            "Hart & Sutherland", "Frimodt-Moller et al", "Stein & Aronson",
            "Vandiviere et al", "TPT Madras", "Coetzee & Berjak",
            "Rosenthal et al", "Comstock et al", "Comstock & Webster",
            "Comstock et al",
        ],
        "tpos": [4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27],
        "tneg": [119, 300, 228, 13536, 5036, 1361, 2537, 87886, 7470, 1699, 50448, 2493, 16886],
        "cpos": [11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29],
        "cneg": [128, 274, 209, 12619, 5761, 1079, 619, 87892, 7232, 1600, 27197, 2338, 17825],
    })
    es = gd.effect_size(
        bcg, measure="RR",
        ai="tpos", bi="tneg", ci="cpos", di="cneg",
        labels="author",
    )
    gd.labbe_plot(gd.meta(es), ci=True)
    ```
    """
    try:
        import altair as alt  # pyright: ignore[reportMissingImports]
    except ImportError as exc:  # pragma: no cover
        raise ImportError(  # pragma: no cover
            "Altair is required for labbe_plot. Install it with `pip install altair`."
        ) from exc

    from glassdelta._inference import MetaMHResult
    from glassdelta._models import MetaResult

    if not isinstance(result, (MetaResult, MetaMHResult)):
        raise TypeError(
            "labbe_plot() needs a MetaResult from meta() or a MetaMHResult from meta_mh(); got "
            f"{type(result).__name__}."
        )
    data = _labbe_data(result)
    es = result.es
    measure = es.measure
    raw_label, bt_label = _LABBE_ARMS[measure]
    curved = back_transform and measure != "RD"

    def transf(v: Any) -> NDArray[np.float64]:
        v = np.asarray(v, dtype=np.float64)
        if not curved:
            return v
        return 1.0 / (1.0 + np.exp(-v)) if measure == "OR" else np.exp(v)

    label = bt_label if back_transform else raw_label

    b = float(result.estimate)
    x_lo, x_hi = data["x_vals"]
    xs = np.linspace(x_lo, x_hi, 101 if curved else 2)
    labels = es.labels or [f"Study {i + 1}" for i in range(es.k)]
    order = np.argsort(-data["cex"], kind="stable")  # largest first, as metafor draws them
    px, py = transf(data["x"])[order], transf(data["y"])[order]
    points_df = _inline(
        {
            "x": px,
            "y": py,
            "size": (7.0 * data["cex"][order]) ** 2,
            "label": [labels[i] for i in data["ids"][order]],
        }
    )
    lo = float(min(px.min(), py.min()))
    hi = float(max(px.max(), py.max()))
    pad = 0.04 * (hi - lo) if hi > lo else 0.04 * max(abs(hi), 1.0)  # R's default axis padding
    scale = alt.Scale(domain=[lo - pad, hi + pad], nice=False, zero=False)
    x_enc = alt.X("x:Q", scale=scale, axis=alt.Axis(title=f"{label} (Group 2)"))
    y_enc = alt.Y("y:Q", scale=scale, axis=alt.Axis(title=f"{label} (Group 1)"))

    layers = []
    bands = []
    if pi:
        pi_low = getattr(result, "pred_low", None)
        pi_high = getattr(result, "pred_high", None)
        if pi_low is None or pi_high is None:
            pi_low, pi_high = result.ci_low, result.ci_high
        bands.append((pi_low, pi_high, 0.08))
    if ci:
        bands.append((result.ci_low, result.ci_high, 0.18))
    for band_low, band_high, opacity in bands:
        band_df = _inline(
            {"x": transf(xs), "y": transf(band_low + xs), "y2": transf(band_high + xs)}
        )
        layers.append(
            alt.Chart(band_df)
            .mark_area(color="#e07020", opacity=opacity, clip=True)
            .encode(x=x_enc, y=y_enc, y2="y2:Q")
        )
    ends = transf(np.array(data["x_vals"]))
    layers.append(
        alt.Chart(_inline({"x": ends, "y": ends}))
        .mark_line(color="#333", strokeWidth=1, clip=True)
        .encode(x=x_enc, y=y_enc)
    )
    layers.append(
        alt.Chart(_inline({"x": transf(xs), "y": transf(b + xs)}))
        .mark_line(color="#e07020", strokeDash=[4, 3], strokeWidth=1.5, clip=True)
        .encode(x=x_enc, y=y_enc)
    )
    layers.append(
        alt.Chart(points_df)
        .mark_circle(color="#1f77b4", opacity=0.75, stroke="white", strokeWidth=0.5)
        .encode(
            x=x_enc,
            y=y_enc,
            size=alt.Size("size:Q", scale=None, legend=None),
            order=alt.Order("size:Q", sort="descending"),
            tooltip=[
                alt.Tooltip("label:N", title="Study"),
                alt.Tooltip("x:Q", title=f"{label} (Group 2)", format=".4f"),
                alt.Tooltip("y:Q", title=f"{label} (Group 1)", format=".4f"),
            ],
        )
    )

    title = (
        f"L'Abbé plot ({measure});  k={len(px)};  solid = no effect, "
        f"dashed = pooled effect;  point size ∝ precision"
    )
    return (
        alt.layer(*layers)
        .properties(
            width=width,
            height=height,
            title=alt.TitleParams(text=title, anchor="start", fontSize=10, color="#666"),
        )
        .configure_view(strokeWidth=0)
        .configure_axis(grid=False, titleFontSize=11, labelFontSize=10)
    )


def gosh_plot(
    gosh_result: GoshResult,
    *,
    back_transform: bool | None = None,
    width: int = 500,
    height: int = 400,
) -> Any:
    """Render a GOSH (Generating Optimal Subsets Homogeneity) scatter plot.

    Each point is a subset of studies; x is the pooled estimate for that
    subset, y is the I² (%). Points are coloured by subset size (light = few
    studies, dark = many). The orange dashed line marks the full-data pooled
    estimate.

    Parameters
    ----------
    gosh_result : GoshResult
        Output of `gosh()`.
    back_transform : bool, optional
        Exponentiate the x-axis for log-scale measures.
    width : int
        Chart width in pixels. Default 500.
    height : int
        Chart height in pixels. Default 400.

    Returns
    -------
    altair.Chart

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
    gr.plot()
    ```
    """
    try:
        import altair as alt
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Altair is required for gosh_plot.") from exc

    measure = gosh_result.measure
    if back_transform is None:
        back_transform = (
            measure in _LOG_MEASURES or measure in _TANH_MEASURES or measure in _ASIN2_MEASURES
        )

    bt_label, raw_label = _MEASURE_LABELS.get(measure, ("Effect Size", "Effect Size"))
    x_label = bt_label if back_transform else raw_label

    estimates = gosh_result.estimates.copy()
    orig_est = float(gosh_result.original.estimate)
    if back_transform:
        estimates = _back_transform(estimates, measure)
        orig_est = float(_back_transform(orig_est, measure))

    rows = _records(
        {
            "x": estimates,
            "y": gosh_result.i2s,
            "size": gosh_result.subset_sizes,
        }
    )

    x_pad = max((float(estimates.max()) - float(estimates.min())) * 0.05, 1e-6)
    x_scale = alt.Scale(domain=[float(estimates.min()) - x_pad, float(estimates.max()) + x_pad])
    y_scale = alt.Scale(domain=[0.0, 100.0], zero=True)

    # Inline the points: Altair's default data transformer refuses more than 5000 rows, and an
    # exhaustive GOSH analysis of k = 13 studies already has 8191.
    pts = (
        alt.Chart(alt.Data(values=rows))
        .mark_point(filled=True, size=8, opacity=0.3)
        .encode(
            x=alt.X(
                "x:Q",
                scale=x_scale,
                axis=alt.Axis(title=x_label, titleFontSize=11, labelFontSize=10),
            ),
            y=alt.Y(
                "y:Q",
                scale=y_scale,
                axis=alt.Axis(title="I² (%)", titleFontSize=11, labelFontSize=10),
            ),
            color=alt.Color(
                "size:Q",
                legend=None,
                scale=alt.Scale(scheme="blues", domain=[1, int(gosh_result.k)]),
            ),
            tooltip=[
                alt.Tooltip("x:Q", title=x_label, format=".4f"),
                alt.Tooltip("y:Q", title="I²", format=".1f"),
                alt.Tooltip("size:Q", title="Studies in subset", format=".0f"),
            ],
        )
    )

    ref_df = _inline({"x": [orig_est]})
    ref_line = (
        alt.Chart(ref_df)
        .mark_rule(strokeDash=[4, 3], color="#e07020", strokeWidth=1.5)
        .encode(x=alt.X("x:Q", scale=x_scale))
    )

    subset_note = (
        "all subsets" if not gosh_result.sampled else f"{gosh_result.n_subsets:,} random subsets"
    )
    footer = (
        f"GOSH plot — method: {gosh_result.method};  "
        f"k={gosh_result.k};  {subset_note};  "
        f"color: light = few studies, dark = many;  orange line = full-data estimate"
    )

    return (
        alt.layer(ref_line, pts)
        .properties(
            width=width,
            height=height,
            title=alt.TitleParams(text=footer, anchor="start", fontSize=10, color="#666"),
        )
        .configure_view(strokeWidth=0)
        .configure_axis(grid=False)
    )
