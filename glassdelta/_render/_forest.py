"""Forest plots of a pooled result and of leave-one-out, subgroup and cumulative analyses.

The forest plots use Altair for the visual forest panel and a multi-panel `hconcat` layout to
produce publication-ready plots.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.stats import norm

from glassdelta._render._common import (
    _back_transformer,
    _check_result,
    _fmt_ci,
    _hidden_axis,
    _inline,
    _records,
    _row_encoders,
)
from glassdelta._result import (
    _ASIN2_MEASURES,
    _LOG_MEASURES,
    _MEASURE_LABELS,
    _TANH_MEASURES,
    _back_transform,
)

if TYPE_CHECKING:
    from glassdelta._influence import CumulativeResult, LooResult
    from glassdelta._metareg import SubgroupResult
    from glassdelta._models import MetaResult


__all__ = [
    "cumulative_forest_plot",
    "cumulative_plot",
    "forest_plot",
    "grouped_forest_plot",
    "loo_forest_plot",
    "loo_plot",
    "subgroup_plot",
]


def forest_plot(
    result: MetaResult,
    *,
    x_label: str | None = None,
    back_transform: bool | None = None,
    add_pi: bool = True,
    sort_by: str | None = None,
    sort_ascending: bool = False,
    width: int = 700,
) -> Any:
    """Render a publication-ready forest plot for a meta-analytic result.

    Parameters
    ----------
    result : MetaResult
        Pooled estimate from `meta()`, with the studies it was fitted to.
    x_label : str, optional
        X-axis label. Defaults to the measure-appropriate label.
    back_transform : bool, optional
        Exponentiate the x-axis and statistics (for `OR`, `RR`, `PLO`, `IRR`).
        Defaults to `True` when the measure is on the log scale.
    add_pi : bool
        Overlay the prediction interval as a dashed line at the summary row.
        Shown only for random-effects models with k ≥ 3. Default `True`.
    sort_by : {"weight", "estimate", "label"} or None
        Sort studies before plotting. `"weight"` sorts by RE weight,
        `"estimate"` by effect size, `"label"` alphabetically. `None` keeps
        the original order (default).
    sort_ascending : bool
        Sort direction. Default `False` (descending). Ignored when `sort_by`
        is `None`.
    width : int
        Total chart width in pixels. Default 700.

    Returns
    -------
    altair.Chart
        A layered / concatenated Altair chart that displays inline in notebooks
        or can be saved with `.save()`.

    Examples
    --------
    Draw a forest plot for BCG-trial log odds ratios pooled with REML:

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
    m.forest()
    ```
    """
    _check_result(result, "MetaResult", "forest_plot", "meta()")
    es = result.es
    try:
        import altair as alt  # pyright: ignore[reportMissingImports]
    except ImportError as exc:  # pragma: no cover
        raise ImportError(  # pragma: no cover
            "Altair is required for forest_plot. Install it with `pip install altair`."
        ) from exc

    # ── Back-transform and axis label ─────────────────────────────────────────

    measure = es.measure
    if back_transform is None:
        back_transform = (
            measure in _LOG_MEASURES or measure in _TANH_MEASURES or measure in _ASIN2_MEASURES
        )

    if x_label is None:
        bt_label, raw_label = _MEASURE_LABELS.get(measure, ("Effect Size", "Effect Size"))
        x_label = bt_label if back_transform else raw_label

    k = es.k
    yi = es.yi.copy()
    sei = es.sei.copy()
    weights = result.weights.copy()
    conf_z = float(norm.ppf(1.0 - (1.0 - result.conf_level) / 2.0))

    labels = list(es.labels if es.labels is not None else [f"Study {i + 1}" for i in range(k)])

    # ── Optional study sort ────────────────────────────────────────────────────

    if sort_by is not None:
        from glassdelta._models import _check_choice

        sort_by = _check_choice("sort_by", sort_by, ("weight", "estimate", "label"))
        if sort_by == "weight":
            sort_key = weights
        elif sort_by == "estimate":
            sort_key = yi
        else:
            sort_key = np.array([str(lb) for lb in labels])
        idx = np.argsort(sort_key)
        if not sort_ascending:
            idx = idx[::-1]
        yi = yi[idx]
        sei = sei[idx]
        weights = weights[idx]
        labels = [labels[i] for i in idx]

    ci_low_arr = yi - conf_z * sei
    ci_high_arr = yi + conf_z * sei

    if back_transform:
        yi_show = _back_transform(yi, measure)
        ci_low_arr = _back_transform(ci_low_arr, measure)
        ci_high_arr = _back_transform(ci_high_arr, measure)
        est_show = float(_back_transform(result.estimate, measure))
        sum_ci_low = float(_back_transform(result.ci_low, measure))
        sum_ci_high = float(_back_transform(result.ci_high, measure))
        ref_x = float(_back_transform(0.0, measure))
    else:
        yi_show = yi.copy()
        est_show = result.estimate
        sum_ci_low = result.ci_low
        sum_ci_high = result.ci_high
        ref_x = 0.0

    # ── Formatted text columns ────────────────────────────────────────────────

    level_pct = int(result.conf_level * 100)

    stat_strs = [
        _fmt_ci(float(yi_show[i]), float(ci_low_arr[i]), float(ci_high_arr[i])) for i in range(k)
    ]
    sum_stat = _fmt_ci(est_show, sum_ci_low, sum_ci_high)
    weight_strs = [f"{w:.1f}%" for w in weights]

    # ── Row numbering ─────────────────────────────────────────────────────────
    # Row 0: column headers; rows 1..k: studies; row k+2: summary (k+1 is the gap)

    study_rows = list(range(1, k + 1))
    sum_row = k + 2

    # ── Chart data ────────────────────────────────────────────────────────────

    study_cols = {
        "row": study_rows,
        "label": labels,
        "yi": yi_show,
        "ci_low": ci_low_arr,
        "ci_high": ci_high_arr,
        "weight": weights,
        "stat_str": stat_strs,
        "weight_str": weight_strs,
        "is_summary": [0] * k,
    }

    sum_cols = {
        "row": [sum_row],
        "label": ["Summary"],
        "yi": [est_show],
        "ci_low": [sum_ci_low],
        "ci_high": [sum_ci_high],
        "weight": [100.0],
        "stat_str": [sum_stat],
        "weight_str": [""],
        "is_summary": [1],
    }

    # Header row used for text panels only
    hdr_cols = {
        "row": [0.0],
        "label": ["Study"],
        "yi": [float("nan")],
        "ci_low": [float("nan")],
        "ci_high": [float("nan")],
        "weight": [float("nan")],
        "stat_str": [f"Estimate [{level_pct}% CI]"],
        "weight_str": ["Weight"],
        "is_summary": [2],
    }

    study_df = _inline(study_cols)
    sum_df = _inline(sum_cols)
    all_rows = _records({c: [*hdr_cols[c], *study_cols[c], *sum_cols[c]] for c in study_cols})
    regular_df = _inline([r for r in all_rows if r["is_summary"] == 0])
    bold_df = _inline([r for r in all_rows if r["is_summary"] != 0])

    # ── Prediction interval display values ───────────────────────────────────

    show_pi = add_pi and result.pred_low is not None and result.pred_high is not None
    if show_pi:
        pi_lo_show = (
            float(_back_transform(result.pred_low, measure))  # type: ignore[arg-type]
            if back_transform
            else float(result.pred_low)  # type: ignore[arg-type]
        )
        pi_hi_show = (
            float(_back_transform(result.pred_high, measure))  # type: ignore[arg-type]
            if back_transform
            else float(result.pred_high)  # type: ignore[arg-type]
        )
    else:
        pi_lo_show = pi_hi_show = None

    # ── X scale ───────────────────────────────────────────────────────────────

    all_x_vals = [float(v) for v in list(ci_low_arr) + list(ci_high_arr)] + [
        sum_ci_low,
        sum_ci_high,
    ]
    if show_pi:
        all_x_vals += [pi_lo_show, pi_hi_show]  # type: ignore[list-item]
    all_x = np.array(all_x_vals)
    x_range = float(all_x.max()) - float(all_x.min())
    x_pad = max(x_range * 0.08, 1e-6)
    x_min = float(all_x.min()) - x_pad
    x_max = float(all_x.max()) + x_pad
    x_scale = alt.Scale(domain=[x_min, x_max])

    # ── Y scale (reversed: row 0 at top) ─────────────────────────────────────

    y_top = -0.7
    y_bot = sum_row + 0.7
    y_scale = alt.Scale(domain=[y_bot, y_top])

    row_px = 22
    height = int((sum_row + 2) * row_px)

    # ── Panel widths ──────────────────────────────────────────────────────────

    LABEL_W = 175
    STATS_W = 160
    WEIGHT_W = 60
    PLOT_W = max(180, width - LABEL_W - STATS_W - WEIGHT_W)

    # ── Encodings ─────────────────────────────────────────────────────────────

    _x, _y = _row_encoders(x_scale, y_scale, x_label)
    _y_hidden = _hidden_axis()

    # ── Label panel ───────────────────────────────────────────────────────────

    label_regular = (
        alt.Chart(regular_df)
        .mark_text(align="right", baseline="middle", fontSize=11, color="#222")
        .encode(x=alt.value(LABEL_W - 6), y=_y(_y_hidden), text="label:N")
    )
    label_bold = (
        alt.Chart(bold_df)
        .mark_text(align="right", baseline="middle", fontSize=11, fontWeight="bold", color="#222")
        .encode(x=alt.value(LABEL_W - 6), y=_y(), text="label:N")
    )
    label_panel = alt.layer(label_regular, label_bold).properties(width=LABEL_W, height=height)

    # ── Forest panel ──────────────────────────────────────────────────────────

    # CI bars for individual studies
    ci_bars = (
        alt.Chart(study_df)
        .mark_rule(strokeWidth=1.5, color="#1f77b4")
        .encode(x=_x("ci_low"), x2="ci_high:Q", y=_y(_y_hidden))
    )

    # Weighted squares for individual studies
    pts = (
        alt.Chart(study_df)
        .mark_point(filled=True, shape="square", color="#1f77b4")
        .encode(
            x=_x("yi"),
            y=_y(_y_hidden),
            size=alt.Size(
                "weight:Q",
                scale=alt.Scale(range=[25, 280]),
                legend=None,
            ),
        )
    )

    # Summary CI bar (thicker)
    sum_ci_bar = (
        alt.Chart(sum_df)
        .mark_rule(strokeWidth=2, color="#1f77b4")
        .encode(x=_x("ci_low"), x2="ci_high:Q", y=_y(_y_hidden))
    )

    # Summary diamond
    diamond = (
        alt.Chart(sum_df)
        .mark_point(filled=True, shape="diamond", color="#1f77b4", size=160)
        .encode(x=_x("yi"), y=_y(_y_hidden))
    )

    # Reference line (dashed, at 0 or 1)
    ref_df = _inline({"x": [ref_x]})
    ref_line = (
        alt.Chart(ref_df)
        .mark_rule(strokeDash=[4, 3], color="#999", strokeWidth=1)
        .encode(x=alt.X("x:Q", scale=x_scale))
    )

    # Separator line between studies and summary
    sep_df = _inline({"y": [k + 1.5]})
    sep_line = (
        alt.Chart(sep_df)
        .mark_rule(color="#ccc", strokeWidth=0.8)
        .encode(y=alt.Y("y:Q", scale=y_scale))
    )

    # PI dashed line at summary row (shown when add_pi and RE model with k ≥ 3)
    pi_layers: list[Any] = []
    if show_pi:
        pi_df = _inline({"pi_lo": [pi_lo_show], "pi_hi": [pi_hi_show], "row": [sum_row]})
        pi_rule = (
            alt.Chart(pi_df)
            .mark_rule(strokeDash=[5, 3], strokeWidth=1.5, color="#1f77b4", opacity=0.65)
            .encode(x=alt.X("pi_lo:Q", scale=x_scale), x2="pi_hi:Q", y=_y(_y_hidden))
        )
        pi_tick_lo = (
            alt.Chart(pi_df)
            .mark_tick(thickness=1.5, size=9, color="#1f77b4", opacity=0.65)
            .encode(x=alt.X("pi_lo:Q", scale=x_scale), y=_y(_y_hidden))
        )
        pi_tick_hi = (
            alt.Chart(pi_df)
            .mark_tick(thickness=1.5, size=9, color="#1f77b4", opacity=0.65)
            .encode(x=alt.X("pi_hi:Q", scale=x_scale), y=_y(_y_hidden))
        )
        pi_layers = [pi_rule, pi_tick_lo, pi_tick_hi]

    forest_panel = alt.layer(
        ref_line, ci_bars, pts, *pi_layers, sum_ci_bar, diamond, sep_line
    ).properties(width=PLOT_W, height=height)

    # ── Statistics text panel ─────────────────────────────────────────────────

    stats_regular = (
        alt.Chart(regular_df)
        .mark_text(align="left", baseline="middle", fontSize=11, color="#222")
        .encode(x=alt.value(6), y=_y(_y_hidden), text="stat_str:N")
    )
    stats_bold = (
        alt.Chart(bold_df)
        .mark_text(align="left", baseline="middle", fontSize=11, fontWeight="bold", color="#222")
        .encode(x=alt.value(6), y=_y(), text="stat_str:N")
    )
    stats_panel = alt.layer(stats_regular, stats_bold).properties(width=STATS_W, height=height)

    # ── Weight text panel ─────────────────────────────────────────────────────

    weight_regular = (
        alt.Chart(regular_df)
        .mark_text(align="right", baseline="middle", fontSize=11, color="#555")
        .encode(x=alt.value(WEIGHT_W - 4), y=_y(_y_hidden), text="weight_str:N")
    )
    weight_bold = (
        alt.Chart(bold_df)
        .mark_text(align="right", baseline="middle", fontSize=11, fontWeight="bold", color="#555")
        .encode(x=alt.value(WEIGHT_W - 4), y=_y(), text="weight_str:N")
    )
    weight_panel = alt.layer(weight_regular, weight_bold).properties(width=WEIGHT_W, height=height)

    # ── Heterogeneity footer (as chart title/subtitle) ────────────────────────

    hk_note = ", HK-adjusted" if result.hartung_knapp else ""
    if result.method in {"FE", "CE"}:
        tau2_str = "τ² = 0 (fixed effects)"
    else:
        tau2_ci_note = ""
        if result.tau2_ci_low is not None and result.tau2_ci_high is not None:
            tau2_ci_note = f" [{result.tau2_ci_low:.4f}, {result.tau2_ci_high:.4f}]"
        tau2_str = f"τ² = {result.tau2:.4f}{tau2_ci_note}  (method: {result.method}{hk_note})"

    if result.pred_low is not None and result.pred_high is not None:
        if back_transform:
            pi_lo = float(_back_transform(result.pred_low, measure))
            pi_hi = float(_back_transform(result.pred_high, measure))
        else:
            pi_lo = result.pred_low
            pi_hi = result.pred_high
        pi_str = f";  PI = [{pi_lo:.3f}, {pi_hi:.3f}]"
    else:
        pi_str = ""

    i2_ci_note = ""
    if result.i2_ci_low is not None and result.i2_ci_high is not None:
        i2_ci_note = f" [{result.i2_ci_low:.1f}%, {result.i2_ci_high:.1f}%]"

    footer = (
        f"{tau2_str};  I² = {result.i2:.1f}%{i2_ci_note};  "
        f"Q({result.q_df}) = {result.q:.2f}, p = {result.q_pval:.3f}{pi_str}"
    )

    # ── Assemble ──────────────────────────────────────────────────────────────

    chart = (
        alt.hconcat(label_panel, forest_panel, stats_panel, weight_panel, spacing=0)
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


def loo_plot(
    loo_result: LooResult,
    *,
    x_label: str | None = None,
    back_transform: bool | None = None,
    width: int = 600,
) -> Any:
    """Render a leave-one-out sensitivity plot.

    Parameters
    ----------
    loo_result : LooResult
        Output of `loo()`.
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

    Examples
    --------
    Plot leave-one-out sensitivity for BCG-trial log odds ratios:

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
    loo_result = gd.loo(m)
    loo_result.plot()
    ```
    """
    try:
        import altair as alt  # pyright: ignore[reportMissingImports]
    except ImportError as exc:  # pragma: no cover
        raise ImportError(  # pragma: no cover
            "Altair is required for loo_plot. Install it with `pip install altair`."
        ) from exc

    # -- Back-transform --------------------------------------------------------

    measure = loo_result.measure
    if back_transform is None:
        back_transform = (
            measure in _LOG_MEASURES or measure in _TANH_MEASURES or measure in _ASIN2_MEASURES
        )

    if x_label is None:
        bt_label, raw_label = _MEASURE_LABELS.get(measure, ("Effect Size", "Effect Size"))
        x_label = bt_label if back_transform else raw_label

    k = loo_result.k
    estimates = loo_result.estimates.copy()
    ci_lows = loo_result.ci_lows.copy()
    ci_highs = loo_result.ci_highs.copy()
    orig_est = loo_result.original.estimate
    orig_ci_low = loo_result.original.ci_low
    orig_ci_high = loo_result.original.ci_high

    if back_transform:
        estimates = _back_transform(estimates, measure)
        ci_lows = _back_transform(ci_lows, measure)
        ci_highs = _back_transform(ci_highs, measure)
        orig_est = float(_back_transform(orig_est, measure))
        orig_ci_low = float(_back_transform(orig_ci_low, measure))
        orig_ci_high = float(_back_transform(orig_ci_high, measure))

    level_pct = int(loo_result.conf_level * 100)

    stat_strs = [
        _fmt_ci(float(estimates[i]), float(ci_lows[i]), float(ci_highs[i])) for i in range(k)
    ]

    # Row ordering: first study at top
    rows = list(range(k, 0, -1))

    df = _inline(
        {
            "row": rows,
            "label": loo_result.labels,
            "est": estimates,
            "ci_low": ci_lows,
            "ci_high": ci_highs,
            "stat_str": stat_strs,
        }
    )

    # -- Scales ----------------------------------------------------------------

    all_x = np.concatenate([ci_lows, ci_highs, [orig_ci_low, orig_ci_high]])
    x_range = float(all_x.max()) - float(all_x.min())
    x_pad = max(x_range * 0.08, 1e-6)
    x_min = float(all_x.min()) - x_pad
    x_max = float(all_x.max()) + x_pad
    x_scale = alt.Scale(domain=[x_min, x_max])

    y_scale = alt.Scale(domain=[0, k + 1])
    y_hidden = _hidden_axis()

    row_px = 22
    height = int((k + 2) * row_px)

    LABEL_W = 185
    STATS_W = 165
    PLOT_W = max(180, width - LABEL_W - STATS_W)

    _x, _y = _row_encoders(x_scale, y_scale, x_label)

    # -- Label panel -----------------------------------------------------------

    label_panel = (
        alt.Chart(df)
        .mark_text(align="right", baseline="middle", fontSize=11, color="#222")
        .encode(x=alt.value(LABEL_W - 6), y=_y(y_hidden), text="label:N")
        .properties(width=LABEL_W, height=height)
    )

    # -- Forest panel ----------------------------------------------------------

    ci_bars = (
        alt.Chart(df)
        .mark_rule(strokeWidth=1.5, color="#1f77b4")
        .encode(x=_x("ci_low"), x2="ci_high:Q", y=_y(y_hidden))
    )

    pts = (
        alt.Chart(df)
        .mark_point(filled=True, shape="circle", color="#1f77b4", size=50)
        .encode(x=_x("est"), y=_y(y_hidden))
    )

    ref_df_loo = _inline({"x": [orig_est]})
    ref_line = (
        alt.Chart(ref_df_loo)
        .mark_rule(strokeDash=[4, 3], color="#e07020", strokeWidth=1.5)
        .encode(x=alt.X("x:Q", scale=x_scale))
    )

    forest_panel = alt.layer(ref_line, ci_bars, pts).properties(width=PLOT_W, height=height)

    # -- Stats panel -----------------------------------------------------------

    stats_panel = (
        alt.Chart(df)
        .mark_text(align="left", baseline="middle", fontSize=11, color="#222")
        .encode(x=alt.value(6), y=_y(y_hidden), text="stat_str:N")
        .properties(width=STATS_W, height=height)
    )

    # -- Footer ----------------------------------------------------------------

    hk_note = ", HK-adjusted" if loo_result.hartung_knapp else ""
    footer = (
        f"Leave-one-out sensitivity  ({level_pct}% CI, method: "
        f"{loo_result.method}{hk_note});  "
        f"orange line = full-data estimate"
    )

    return (
        alt.hconcat(label_panel, forest_panel, stats_panel, spacing=0)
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


def loo_forest_plot(
    loo_result: LooResult,
    *,
    x_label: str | None = None,
    back_transform: bool | None = None,
    width: int = 700,
) -> Any:
    """Render a leave-one-out sensitivity analysis as a forest plot.

    Each row represents the pooled estimate obtained when the labeled study is
    excluded.  A Δ column on the right shows the signed change relative to the
    full-data estimate (always on the raw/log scale, regardless of
    `back_transform`).

    Parameters
    ----------
    loo_result : LooResult
        Output of `loo()`.
    x_label : str, optional
        X-axis label. Inferred from the measure when omitted.
    back_transform : bool, optional
        Exponentiate the x-axis for log-scale measures (`OR`, `RR`, `PLO`,
        `IRR`). Defaults to `True` for those measures, `False` otherwise.
    width : int
        Total chart width in pixels. Default 700.

    Returns
    -------
    altair.Chart

    Examples
    --------
    LOO forest plot for the BCG vaccine trials:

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
    lr = gd.loo(m)
    lr.forest()
    ```
    """
    try:
        import altair as alt  # pyright: ignore[reportMissingImports]
    except ImportError as exc:  # pragma: no cover
        raise ImportError(  # pragma: no cover
            "Altair is required for loo_forest_plot. Install it with `pip install altair`."
        ) from exc

    # -- Back-transform --------------------------------------------------------

    measure = loo_result.measure
    if back_transform is None:
        back_transform = (
            measure in _LOG_MEASURES or measure in _TANH_MEASURES or measure in _ASIN2_MEASURES
        )

    if x_label is None:
        bt_label, raw_label = _MEASURE_LABELS.get(measure, ("Effect Size", "Effect Size"))
        x_label = bt_label if back_transform else raw_label

    k = loo_result.k
    raw_estimates = loo_result.estimates.copy()
    estimates = loo_result.estimates.copy()
    ci_lows = loo_result.ci_lows.copy()
    ci_highs = loo_result.ci_highs.copy()
    orig_est_raw = float(loo_result.original.estimate)
    orig_ci_low_raw = float(loo_result.original.ci_low)
    orig_ci_high_raw = float(loo_result.original.ci_high)

    # Δ always on raw (pre-transform) scale
    deltas = raw_estimates - orig_est_raw
    delta_strs = [(f"+{d:.3f}" if d >= 0 else f"−{abs(d):.3f}") for d in deltas]

    if back_transform:
        estimates = _back_transform(estimates, measure)
        ci_lows = _back_transform(ci_lows, measure)
        ci_highs = _back_transform(ci_highs, measure)
        orig_est = float(_back_transform(orig_est_raw, measure))
        orig_ci_low = float(_back_transform(orig_ci_low_raw, measure))
        orig_ci_high = float(_back_transform(orig_ci_high_raw, measure))
    else:
        orig_est = orig_est_raw
        orig_ci_low = orig_ci_low_raw
        orig_ci_high = orig_ci_high_raw

    level_pct = int(loo_result.conf_level * 100)

    stat_strs = [
        _fmt_ci(float(estimates[i]), float(ci_lows[i]), float(ci_highs[i])) for i in range(k)
    ]

    # Row ordering: study 1 at top (highest row number)
    rows = list(range(k, 0, -1))
    HEADER_ROW = k + 1

    df = _inline(
        {
            "row": rows,
            "label": loo_result.labels,
            "est": estimates,
            "ci_low": ci_lows,
            "ci_high": ci_highs,
            "stat_str": stat_strs,
            "delta_str": delta_strs,
        }
    )

    header_df = _inline(
        {
            "row": [HEADER_ROW],
            "label": ["Excluded study"],
            "stat_str": [f"Estimate [{level_pct}% CI]"],
            "delta_str": ["Δ"],
        }
    )

    # -- Scales ----------------------------------------------------------------

    all_x = np.concatenate([ci_lows, ci_highs, [orig_ci_low, orig_ci_high]])
    x_range = float(all_x.max()) - float(all_x.min())
    x_pad = max(x_range * 0.08, 1e-6)
    x_min = float(all_x.min()) - x_pad
    x_max = float(all_x.max()) + x_pad
    x_scale = alt.Scale(domain=[x_min, x_max])

    y_scale = alt.Scale(domain=[0, HEADER_ROW + 1])
    y_hidden = _hidden_axis()

    row_px = 22
    height = int((k + 3) * row_px)

    LABEL_W = 185
    STATS_W = 165
    DELTA_W = 80
    PLOT_W = max(180, width - LABEL_W - STATS_W - DELTA_W)

    _x, _y = _row_encoders(x_scale, y_scale, x_label)

    # -- Label panel -----------------------------------------------------------

    label_data = (
        alt.Chart(df)
        .mark_text(align="right", baseline="middle", fontSize=11, color="#222")
        .encode(x=alt.value(LABEL_W - 6), y=_y(y_hidden), text="label:N")
        .properties(width=LABEL_W, height=height)
    )
    label_hdr = (
        alt.Chart(header_df)
        .mark_text(align="right", baseline="middle", fontSize=11, fontWeight="bold", color="#222")
        .encode(x=alt.value(LABEL_W - 6), y=_y(y_hidden), text="label:N")
        .properties(width=LABEL_W, height=height)
    )
    label_panel = alt.layer(label_data, label_hdr)

    # -- Forest panel ----------------------------------------------------------

    ci_bars = (
        alt.Chart(df)
        .mark_rule(strokeWidth=1.5, color="#1f77b4")
        .encode(x=_x("ci_low"), x2="ci_high:Q", y=_y(y_hidden))
    )
    pts = (
        alt.Chart(df)
        .mark_point(filled=True, shape="circle", color="#1f77b4", size=50)
        .encode(x=_x("est"), y=_y(y_hidden))
    )
    ref_df_lf = _inline({"x": [orig_est]})
    ref_line = (
        alt.Chart(ref_df_lf)
        .mark_rule(strokeDash=[4, 3], color="#e07020", strokeWidth=1.5)
        .encode(x=alt.X("x:Q", scale=x_scale))
    )
    forest_panel = alt.layer(ref_line, ci_bars, pts).properties(width=PLOT_W, height=height)

    # -- Stats panel -----------------------------------------------------------

    stats_data = (
        alt.Chart(df)
        .mark_text(align="left", baseline="middle", fontSize=11, color="#222")
        .encode(x=alt.value(6), y=_y(y_hidden), text="stat_str:N")
        .properties(width=STATS_W, height=height)
    )
    stats_hdr = (
        alt.Chart(header_df)
        .mark_text(align="left", baseline="middle", fontSize=11, fontWeight="bold", color="#222")
        .encode(x=alt.value(6), y=_y(y_hidden), text="stat_str:N")
        .properties(width=STATS_W, height=height)
    )
    stats_panel = alt.layer(stats_data, stats_hdr)

    # -- Delta panel -----------------------------------------------------------

    delta_data = (
        alt.Chart(df)
        .mark_text(align="right", baseline="middle", fontSize=11, color="#222")
        .encode(x=alt.value(DELTA_W - 6), y=_y(y_hidden), text="delta_str:N")
        .properties(width=DELTA_W, height=height)
    )
    delta_hdr = (
        alt.Chart(header_df)
        .mark_text(align="right", baseline="middle", fontSize=11, fontWeight="bold", color="#222")
        .encode(x=alt.value(DELTA_W - 6), y=_y(y_hidden), text="delta_str:N")
        .properties(width=DELTA_W, height=height)
    )
    delta_panel = alt.layer(delta_data, delta_hdr)

    # -- Footer ----------------------------------------------------------------

    hk_note_lf = ", HK-adjusted" if loo_result.hartung_knapp else ""
    scale_note = " on log scale" if back_transform else ""
    footer_lf = (
        f"Leave-one-out sensitivity  ({level_pct}% CI, method: "
        f"{loo_result.method}{hk_note_lf});  "
        f"orange line = full-data estimate;  Δ = change in estimate{scale_note}"
    )

    return (
        alt.hconcat(label_panel, forest_panel, stats_panel, delta_panel, spacing=0)
        .resolve_scale(y="shared")
        .properties(
            title=alt.TitleParams(
                text=footer_lf,
                anchor="start",
                fontSize=10,
                color="#666",
            )
        )
        .configure_view(strokeWidth=0)
        .configure_axis(grid=False)
    )


def subgroup_plot(
    sg_result: SubgroupResult,
    *,
    x_label: str | None = None,
    back_transform: bool | None = None,
    width: int = 600,
) -> Any:
    """Render a subgroup comparison plot.

    Parameters
    ----------
    sg_result : SubgroupResult
        Output of `subgroup()`.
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
    sg = gd.subgroup(m, bcg["latitude"])
    sg.plot()
    ```
    """
    try:
        import altair as alt  # pyright: ignore[reportMissingImports]
    except ImportError as exc:  # pragma: no cover
        raise ImportError(  # pragma: no cover
            "Altair is required for subgroup_plot. Install it with `pip install altair`."
        ) from exc

    # -- Back-transform --------------------------------------------------------

    measure = sg_result.measure
    if back_transform is None:
        back_transform = (
            measure in _LOG_MEASURES or measure in _TANH_MEASURES or measure in _ASIN2_MEASURES
        )

    if x_label is None:
        bt_label, raw_label = _MEASURE_LABELS.get(measure, ("Effect Size", "Effect Size"))
        x_label = bt_label if back_transform else raw_label

    group_names = sg_result.group_names
    G = len(group_names)
    level_pct = int(sg_result.conf_level * 100)

    _bt = _back_transformer(measure, back_transform)

    estimates = np.array([_bt(sg_result.results[g].estimate) for g in group_names])
    ci_lows = np.array([_bt(sg_result.results[g].ci_low) for g in group_names])
    ci_highs = np.array([_bt(sg_result.results[g].ci_high) for g in group_names])
    k_per_group = [sg_result.results[g].k for g in group_names]

    orig_est = _bt(sg_result.original.estimate)
    orig_ci_low = _bt(sg_result.original.ci_low)
    orig_ci_high = _bt(sg_result.original.ci_high)

    stat_strs = [
        _fmt_ci(float(estimates[i]), float(ci_lows[i]), float(ci_highs[i])) for i in range(G)
    ]
    labels = [f"{g}  (k = {k_per_group[i]})" for i, g in enumerate(group_names)]

    # Rows: G at top -> 1 at bottom
    rows = list(range(G, 0, -1))

    df = _inline(
        {
            "row": rows,
            "label": labels,
            "est": estimates,
            "ci_low": ci_lows,
            "ci_high": ci_highs,
            "stat_str": stat_strs,
        }
    )

    # -- Scales ----------------------------------------------------------------

    all_x = np.concatenate([ci_lows, ci_highs, [orig_ci_low, orig_ci_high]])
    x_range = float(all_x.max()) - float(all_x.min())
    x_pad = max(x_range * 0.10, 1e-6)
    x_min = float(all_x.min()) - x_pad
    x_max = float(all_x.max()) + x_pad
    x_scale = alt.Scale(domain=[x_min, x_max])

    y_scale = alt.Scale(domain=[0, G + 1])
    y_hidden = _hidden_axis()

    row_px = 26
    height = int((G + 2) * row_px)

    LABEL_W = 200
    STATS_W = 165
    PLOT_W = max(180, width - LABEL_W - STATS_W)

    _x, _y = _row_encoders(x_scale, y_scale, x_label)

    # -- Label panel -----------------------------------------------------------

    label_panel = (
        alt.Chart(df)
        .mark_text(align="right", baseline="middle", fontSize=11, color="#222")
        .encode(x=alt.value(LABEL_W - 6), y=_y(y_hidden), text="label:N")
        .properties(width=LABEL_W, height=height)
    )

    # -- Forest panel ----------------------------------------------------------

    ci_bars = (
        alt.Chart(df)
        .mark_rule(strokeWidth=2, color="#1f77b4")
        .encode(x=_x("ci_low"), x2="ci_high:Q", y=_y(y_hidden))
    )

    diamonds = (
        alt.Chart(df)
        .mark_point(filled=True, shape="diamond", color="#1f77b4", size=100)
        .encode(x=_x("est"), y=_y(y_hidden))
    )

    ref_df_sg = _inline({"x": [orig_est]})
    ref_line = (
        alt.Chart(ref_df_sg)
        .mark_rule(strokeDash=[4, 3], color="#e07020", strokeWidth=1.5)
        .encode(x=alt.X("x:Q", scale=x_scale))
    )

    forest_panel = alt.layer(ref_line, ci_bars, diamonds).properties(width=PLOT_W, height=height)

    # -- Stats panel -----------------------------------------------------------

    stats_panel = (
        alt.Chart(df)
        .mark_text(align="left", baseline="middle", fontSize=11, color="#222")
        .encode(x=alt.value(6), y=_y(y_hidden), text="stat_str:N")
        .properties(width=STATS_W, height=height)
    )

    # -- Footer ----------------------------------------------------------------

    hk_note = ", HK-adjusted" if sg_result.hartung_knapp else ""
    footer = (
        f"Q_between({sg_result.q_between_df}) = {sg_result.q_between:.3f}, "
        f"p = {sg_result.q_between_pval:.3f}  "
        f"(method: {sg_result.method}{hk_note});  "
        f"orange line = overall pooled estimate"
    )

    return (
        alt.hconcat(label_panel, forest_panel, stats_panel, spacing=0)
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


# ── Grouped forest plot ───────────────────────────────────────────────────────


def grouped_forest_plot(
    sg_result: SubgroupResult,
    *,
    x_label: str | None = None,
    back_transform: bool | None = None,
    add_overall: bool = True,
    width: int = 700,
) -> Any:
    """Render a grouped forest plot with one study block per subgroup.

    Parameters
    ----------
    sg_result : SubgroupResult
        Output of `subgroup()`, which keeps the studies and their groups.
    x_label : str, optional
        X-axis label. Inferred from the measure when omitted.
    back_transform : bool, optional
        Exponentiate the x-axis for log-scale measures (`OR`, `RR`, `PLO`, `IRR`).
        Defaults to `True` for those measures, `False` otherwise.
    add_overall : bool
        Append an overall pooled summary row below all subgroup blocks. Default `True`.
    width : int
        Total chart width in pixels. Default 700.

    Returns
    -------
    altair.Chart
        An `hconcat` Altair chart suitable for notebook display or `.save()`.

    Examples
    --------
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
        "latitude": ["High", "High", "High", "High", "Low", "Low",
                     "Low", "Low", "Low", "High", "Low", "High", "Low"],
    })
    es = gd.effect_size(bcg, measure="OR", ai="tpos", bi="tneg", ci="cpos", di="cneg",
                        labels="author")
    m = gd.meta(es, method="REML")
    sg = gd.subgroup(m, bcg["latitude"])
    sg.forest()
    ```
    """
    _check_result(sg_result, "SubgroupResult", "grouped_forest_plot", "subgroup()")
    es = sg_result.original.es
    try:
        import altair as alt  # pyright: ignore[reportMissingImports]
    except ImportError as exc:  # pragma: no cover
        raise ImportError(  # pragma: no cover
            "Altair is required for grouped_forest_plot. Install it with `pip install altair`."
        ) from exc

    # ── Back-transform and axis label ─────────────────────────────────────────

    measure = es.measure
    if back_transform is None:
        back_transform = (
            measure in _LOG_MEASURES or measure in _TANH_MEASURES or measure in _ASIN2_MEASURES
        )
    if x_label is None:
        bt_label, raw_label = _MEASURE_LABELS.get(measure, ("Effect Size", "Effect Size"))
        x_label = bt_label if back_transform else raw_label

    _bt = _back_transformer(measure, back_transform)

    k = es.k
    group_list = sg_result.groups

    all_labels = list(es.labels if es.labels is not None else [f"Study {i + 1}" for i in range(k)])
    conf_z = float(norm.ppf(1.0 - (1.0 - sg_result.conf_level) / 2.0))
    level_pct = int(sg_result.conf_level * 100)
    ref_x = float(_back_transform(0.0, measure)) if back_transform else 0.0

    group_names = sg_result.group_names
    G = len(group_names)

    # Per-group study indices, preserving original order
    group_indices = {g: [i for i, gl in enumerate(group_list) if gl == g] for g in group_names}

    # ── Row assignment ────────────────────────────────────────────────────────
    # Row 0: column headers
    # For each group: header row, study rows, subtotal row, gap row
    # Overall summary at end (optional)

    current_row = 1
    ghdr_data: list[dict] = []
    study_data: list[dict] = []
    gsum_data: list[dict] = []
    sep_y_vals: list[float] = []

    for gi, g in enumerate(group_names):
        g_result = sg_result.results[g]
        g_indices = group_indices[g]
        k_g = len(g_indices)

        # Bold group header row (no CI or weight)
        ghdr_data.append({"row": float(current_row), "label": g, "stat_str": "", "weight_str": ""})
        current_row += 1

        # Individual studies within the group
        for local_i, global_i in enumerate(g_indices):
            yi_r = float(es.yi[global_i])
            sei_r = float(es.sei[global_i])
            ci_lo_r = yi_r - conf_z * sei_r
            ci_hi_r = yi_r + conf_z * sei_r
            yi_s = _bt(yi_r)
            ci_lo_s = _bt(ci_lo_r)
            ci_hi_s = _bt(ci_hi_r)
            w = float(g_result.weights[local_i])
            study_data.append(
                {
                    "row": float(current_row),
                    "label": all_labels[global_i],
                    "yi": yi_s,
                    "ci_low": ci_lo_s,
                    "ci_high": ci_hi_s,
                    "weight": w,
                    "stat_str": _fmt_ci(yi_s, ci_lo_s, ci_hi_s),
                    "weight_str": f"{w:.1f}%",
                }
            )
            current_row += 1

        # Subtotal row (bold diamond) for this group
        est_s = _bt(g_result.estimate)
        ci_lo_s = _bt(g_result.ci_low)
        ci_hi_s = _bt(g_result.ci_high)
        gsum_data.append(
            {
                "row": float(current_row),
                "label": f"Subtotal  (k = {k_g})",
                "est": est_s,
                "ci_low": ci_lo_s,
                "ci_high": ci_hi_s,
                "stat_str": _fmt_ci(est_s, ci_lo_s, ci_hi_s),
                "weight_str": "",
            }
        )
        current_row += 1

        # Gap row with separator line before next section
        has_next = gi < G - 1 or add_overall
        if has_next:
            sep_y_vals.append(float(current_row))
            current_row += 1

    # Overall summary row
    overall_data: list[dict] = []
    if add_overall:
        orig = sg_result.original
        est_s = _bt(orig.estimate)
        ci_lo_s = _bt(orig.ci_low)
        ci_hi_s = _bt(orig.ci_high)
        overall_data.append(
            {
                "row": float(current_row),
                "label": "Overall",
                "est": est_s,
                "ci_low": ci_lo_s,
                "ci_high": ci_hi_s,
                "stat_str": _fmt_ci(est_s, ci_lo_s, ci_hi_s),
                "weight_str": "",
            }
        )
        current_row += 1

    total_rows = current_row

    # ── Chart data ────────────────────────────────────────────────────────────

    study_df = _inline(study_data)
    all_sum_df = _inline(gsum_data + overall_data)

    hdr_data = [
        {
            "row": 0.0,
            "label": "Study",
            "stat_str": f"Estimate [{level_pct}% CI]",
            "weight_str": "Weight†",
        }
    ]

    # Text data: bold (header + group headers + subtotals + overall) vs regular (studies)
    text_cols = ("row", "label", "stat_str", "weight_str")
    bold_text_df = _inline(
        [{c: d[c] for c in text_cols} for d in hdr_data + ghdr_data + gsum_data + overall_data]
    )
    regular_text_df = _inline([{c: d[c] for c in text_cols} for d in study_data])

    # ── X scale ───────────────────────────────────────────────────────────────

    all_x_vals: list[float] = []
    for d in study_data:
        all_x_vals += [d["ci_low"], d["ci_high"]]
    for d in gsum_data + overall_data:
        all_x_vals += [d["ci_low"], d["ci_high"]]
    all_x = np.array(all_x_vals)
    x_range = float(all_x.max()) - float(all_x.min())
    x_pad = max(x_range * 0.08, 1e-6)
    x_min = float(all_x.min()) - x_pad
    x_max = float(all_x.max()) + x_pad
    x_scale = alt.Scale(domain=[x_min, x_max])

    # ── Y scale (reversed: row 0 at top) ─────────────────────────────────────

    y_top = -0.7
    y_bot = float(total_rows) + 0.3
    y_scale = alt.Scale(domain=[y_bot, y_top])

    row_px = 22
    height = int(total_rows * row_px)

    # ── Panel widths ──────────────────────────────────────────────────────────

    LABEL_W = 200
    STATS_W = 160
    WEIGHT_W = 65
    PLOT_W = max(180, width - LABEL_W - STATS_W - WEIGHT_W)

    # ── Helpers ───────────────────────────────────────────────────────────────

    _x, _y = _row_encoders(x_scale, y_scale, x_label)
    _y_hidden = _hidden_axis()

    # ── Label panel ───────────────────────────────────────────────────────────
    # Study labels are indented (14px to the left of bold rows) for visual hierarchy

    label_regular = (
        alt.Chart(regular_text_df)
        .mark_text(align="right", baseline="middle", fontSize=11, color="#444")
        .encode(x=alt.value(LABEL_W - 20), y=_y(_y_hidden), text="label:N")
    )
    label_bold = (
        alt.Chart(bold_text_df)
        .mark_text(align="right", baseline="middle", fontSize=11, fontWeight="bold", color="#222")
        .encode(x=alt.value(LABEL_W - 6), y=_y(_y_hidden), text="label:N")
    )
    label_panel = alt.layer(label_regular, label_bold).properties(width=LABEL_W, height=height)

    # ── Forest panel ──────────────────────────────────────────────────────────

    # Individual study CI bars and weighted squares
    ci_bars = (
        alt.Chart(study_df)
        .mark_rule(strokeWidth=1.5, color="#1f77b4")
        .encode(x=_x("ci_low"), x2="ci_high:Q", y=_y(_y_hidden))
    )
    pts = (
        alt.Chart(study_df)
        .mark_point(filled=True, shape="square", color="#1f77b4")
        .encode(
            x=_x("yi"),
            y=_y(_y_hidden),
            size=alt.Size("weight:Q", scale=alt.Scale(range=[20, 200]), legend=None),
        )
    )

    # Subtotal + overall CI bars (thicker) and diamonds
    sum_ci_bars = (
        alt.Chart(all_sum_df)
        .mark_rule(strokeWidth=2, color="#1f77b4")
        .encode(x=_x("ci_low"), x2="ci_high:Q", y=_y(_y_hidden))
    )
    sum_diamonds = (
        alt.Chart(all_sum_df)
        .mark_point(filled=True, shape="diamond", color="#1f77b4", size=140)
        .encode(x=_x("est"), y=_y(_y_hidden))
    )

    # Null reference line
    ref_df_g = _inline({"x": [ref_x]})
    ref_line = (
        alt.Chart(ref_df_g)
        .mark_rule(strokeDash=[4, 3], color="#999", strokeWidth=1)
        .encode(x=alt.X("x:Q", scale=x_scale))
    )

    # Horizontal separators between subgroup blocks
    sep_layers: list[Any] = []
    if sep_y_vals:
        sep_df_g = _inline({"y": sep_y_vals})
        sep_lines = (
            alt.Chart(sep_df_g)
            .mark_rule(color="#ccc", strokeWidth=0.8)
            .encode(y=alt.Y("y:Q", scale=y_scale))
        )
        sep_layers = [sep_lines]

    forest_panel = alt.layer(
        ref_line, ci_bars, pts, *sep_layers, sum_ci_bars, sum_diamonds
    ).properties(width=PLOT_W, height=height)

    # ── Statistics text panel ─────────────────────────────────────────────────

    stats_regular = (
        alt.Chart(regular_text_df)
        .mark_text(align="left", baseline="middle", fontSize=11, color="#222")
        .encode(x=alt.value(6), y=_y(_y_hidden), text="stat_str:N")
    )
    stats_bold = (
        alt.Chart(bold_text_df)
        .mark_text(align="left", baseline="middle", fontSize=11, fontWeight="bold", color="#222")
        .encode(x=alt.value(6), y=_y(_y_hidden), text="stat_str:N")
    )
    stats_panel = alt.layer(stats_regular, stats_bold).properties(width=STATS_W, height=height)

    # ── Weight text panel ─────────────────────────────────────────────────────

    weight_regular = (
        alt.Chart(regular_text_df)
        .mark_text(align="right", baseline="middle", fontSize=11, color="#555")
        .encode(x=alt.value(WEIGHT_W - 4), y=_y(_y_hidden), text="weight_str:N")
    )
    weight_bold = (
        alt.Chart(bold_text_df)
        .mark_text(align="right", baseline="middle", fontSize=11, fontWeight="bold", color="#555")
        .encode(x=alt.value(WEIGHT_W - 4), y=_y(_y_hidden), text="weight_str:N")
    )
    weight_panel = alt.layer(weight_regular, weight_bold).properties(width=WEIGHT_W, height=height)

    # ── Footer ────────────────────────────────────────────────────────────────

    hk_note = ", HK-adjusted" if sg_result.hartung_knapp else ""
    footer = (
        f"Q_between({sg_result.q_between_df}) = {sg_result.q_between:.3f}, "
        f"p = {sg_result.q_between_pval:.3f}  "
        f"(method: {sg_result.method}{hk_note})  |  "
        f"† weight within subgroup"
    )

    return (
        alt.hconcat(label_panel, forest_panel, stats_panel, weight_panel, spacing=0)
        .resolve_scale(y="shared")
        .properties(title=alt.TitleParams(text=footer, anchor="start", fontSize=10, color="#666"))
        .configure_view(strokeWidth=0)
        .configure_axis(grid=False)
    )


# ── Cumulative meta-analysis plot ─────────────────────────────────────────────


def cumulative_plot(
    result: CumulativeResult,
    *,
    x_label: str | None = None,
    back_transform: bool | None = None,
    width: int = 650,
) -> Any:
    """Render a cumulative meta-analysis plot.

    Each row shows the pooled estimate after adding the study named in that
    row. The final row matches the full-data pooled estimate. An orange
    dashed vertical line marks the original full-data estimate.

    Parameters
    ----------
    result : CumulativeResult
        Output of `cumulative()`.
    x_label : str, optional
        X-axis label. Inferred from measure when omitted.
    back_transform : bool, optional
        Exponentiate the axis for log-scale measures. Defaults to `True` for OR, RR, PLO, IRR.
    width : int
        Chart width in pixels. Default 650.

    Returns
    -------
    altair.HConcatChart
    """
    import altair as alt

    measure = result.measure
    do_bt = (
        (measure in _LOG_MEASURES or measure in _TANH_MEASURES or measure in _ASIN2_MEASURES)
        if back_transform is None
        else back_transform
    )

    if x_label is None:
        bt_label, raw_label = _MEASURE_LABELS.get(measure, ("Effect Size", "Effect Size"))
        x_label = bt_label if do_bt else raw_label

    level_pct = int(result.conf_level * 100)
    k = result.k

    rows: list[dict[str, Any]] = []
    for i in range(k):
        est = result.estimates[i]
        lo = result.ci_lows[i]
        hi = result.ci_highs[i]
        tau2 = result.tau2s[i]
        i2 = result.i2s[i]
        lbl = result.labels[i]
        if np.isnan(est):
            rows.append(
                {
                    "label": lbl,
                    "step": i,
                    "k_step": i + 1,
                    "est": None,
                    "ci_low": None,
                    "ci_high": None,
                    "tau2": None,
                    "i2": None,
                    "valid": False,
                }
            )
        else:
            est_plot = float(_back_transform(est, measure)) if do_bt else float(est)
            lo_plot = float(_back_transform(lo, measure)) if do_bt else float(lo)
            hi_plot = float(_back_transform(hi, measure)) if do_bt else float(hi)
            rows.append(
                {
                    "label": lbl,
                    "step": i,
                    "k_step": i + 1,
                    "est": est_plot,
                    "ci_low": lo_plot,
                    "ci_high": hi_plot,
                    "tau2": round(float(tau2), 4),
                    "i2": round(float(i2), 1),
                    "valid": True,
                }
            )

    # Full-data reference line
    full_est = result.original.estimate
    ref_val = float(_back_transform(full_est, measure)) if do_bt else float(full_est)

    sort_order = [r["label"] for r in rows]

    base = alt.Chart(alt.Data(values=rows))

    # --- CI panel ---
    valid_base = base.transform_filter("datum.valid === true")

    ci_bars = valid_base.mark_rule(color="#555", strokeWidth=1.5).encode(
        x=alt.X("ci_low:Q", title=x_label, scale=alt.Scale(zero=False)),
        x2="ci_high:Q",
        y=alt.Y("label:N", sort=sort_order, title=None, axis=alt.Axis(labelLimit=240)),
    )
    diamonds = valid_base.mark_point(shape="diamond", filled=True, size=60, color="#1e6091").encode(
        x=alt.X("est:Q"),
        y=alt.Y("label:N", sort=sort_order),
        tooltip=[
            alt.Tooltip("label:N", title="Study added"),
            alt.Tooltip("k_step:Q", title="k"),
            alt.Tooltip("est:Q", title=x_label, format=".4f"),
            alt.Tooltip("ci_low:Q", title=f"CI low ({level_pct}%)", format=".4f"),
            alt.Tooltip("ci_high:Q", title=f"CI high ({level_pct}%)", format=".4f"),
            alt.Tooltip("tau2:Q", title="τ²", format=".4f"),
            alt.Tooltip("i2:Q", title="I²", format=".1f"),
        ],
    )
    ref_line = (
        alt.Chart(alt.Data(values=[{"x": ref_val}]))
        .mark_rule(color="orange", strokeDash=[4, 3], strokeWidth=1.5)
        .encode(x=alt.X("x:Q"))
    )

    ci_panel = (ref_line + ci_bars + diamonds).properties(width=width)

    # --- τ² panel ---
    tau2_panel = (
        valid_base.mark_bar(color="#b0c4d8", size=10)
        .encode(
            x=alt.X("tau2:Q", title="τ²"),
            y=alt.Y("label:N", sort=sort_order, title=None, axis=None),
        )
        .properties(width=80)
    )

    # --- I² panel ---
    i2_panel = (
        valid_base.mark_bar(color="#aed6a0", size=10)
        .encode(
            x=alt.X("i2:Q", title="I² (%)"),
            y=alt.Y("label:N", sort=sort_order, title=None, axis=None),
        )
        .properties(width=80)
    )

    # Footer
    hk_note = "  (HK-adjusted)" if result.hartung_knapp else ""
    footer = (
        f"Cumulative meta-analysis: {result.method}, {level_pct}% CI{hk_note}  "
        f"|  Orange line = full-data estimate ({ref_val:.3f})"
    )

    chart = (
        alt.hconcat(ci_panel, tau2_panel, i2_panel)
        .resolve_scale(y="shared")
        .properties(title=alt.TitleParams(text=footer, anchor="start", fontSize=10, color="#666"))
        .configure_view(strokeWidth=0)
        .configure_axis(grid=False)
    )
    return chart


# ── Cumulative forest plot ────────────────────────────────────────────────────


def cumulative_forest_plot(
    result: CumulativeResult,
    *,
    x_label: str | None = None,
    back_transform: bool | None = None,
    width: int = 700,
) -> Any:
    """Render a forest-style cumulative meta-analysis plot.

    Each row shows the pooled estimate after adding the study named in that row,
    in the same 4-panel layout as `forest_plot` (label | forest | statistics | k).
    The final row corresponds to the full-data estimate. An orange dashed vertical
    line marks the full-data reference estimate.

    Parameters
    ----------
    result : CumulativeResult
        Output of `cumulative()`.
    x_label : str, optional
        X-axis label. Inferred from measure when omitted.
    back_transform : bool, optional
        Exponentiate the axis for log-scale measures (`OR`, `RR`, `PLO`, `IRR`).
        Defaults to `True` for those measures, `False` otherwise.
    width : int
        Total chart width in pixels. Default 700.

    Returns
    -------
    altair.HConcatChart

    Examples
    --------
    Draw a cumulative forest plot for BCG-trial log odds ratios:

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
    m_cum = gd.cumulative(m)
    m_cum.forest()
    ```
    """
    try:
        import altair as alt  # pyright: ignore[reportMissingImports]
    except ImportError as exc:  # pragma: no cover
        raise ImportError(  # pragma: no cover
            "Altair is required for cumulative_forest_plot. Install it with `pip install altair`."
        ) from exc

    # ── Back-transform and axis label ─────────────────────────────────────────

    measure = result.measure
    do_bt = (
        (measure in _LOG_MEASURES or measure in _TANH_MEASURES or measure in _ASIN2_MEASURES)
        if back_transform is None
        else back_transform
    )

    if x_label is None:
        bt_label, raw_label = _MEASURE_LABELS.get(measure, ("Effect Size", "Effect Size"))
        x_label = bt_label if do_bt else raw_label

    level_pct = int(result.conf_level * 100)
    k = result.k

    # ── Build data rows ───────────────────────────────────────────────────────

    all_data_rows: list[dict] = []
    valid_rows: list[dict] = []
    nan_rows: list[dict] = []

    for i in range(k):
        row_num = float(i + 1)
        est_raw = result.estimates[i]
        lo_raw = result.ci_lows[i]
        hi_raw = result.ci_highs[i]
        lbl = result.labels[i]
        k_step = i + 1

        if np.isnan(est_raw):
            r: dict = {
                "row": row_num,
                "label": lbl,
                "k_str": f"k = {k_step}",
                "stat_str": "—",  # em dash
            }
            nan_rows.append(r)
            all_data_rows.append(r)
        else:
            est_plot = float(_back_transform(est_raw, measure)) if do_bt else float(est_raw)
            lo_plot = float(_back_transform(lo_raw, measure)) if do_bt else float(lo_raw)
            hi_plot = float(_back_transform(hi_raw, measure)) if do_bt else float(hi_raw)
            r = {
                "row": row_num,
                "label": lbl,
                "k_str": f"k = {k_step}",
                "stat_str": _fmt_ci(est_plot, lo_plot, hi_plot),
                "est": est_plot,
                "ci_low": lo_plot,
                "ci_high": hi_plot,
            }
            valid_rows.append(r)
            all_data_rows.append(r)

    # Header row (row 0)
    hdr_row = {
        "row": 0.0,
        "label": "Study added",
        "k_str": "k",
        "stat_str": f"Cumulative estimate [{level_pct}% CI]",
    }

    # Data for text panels
    hdr_df = _inline([hdr_row])
    all_data_df = _inline(all_data_rows)

    # Valid-only data for forest marks
    valid_df = _inline(valid_rows)

    # ── Reference line (full-data estimate) ───────────────────────────────────

    orig_est_raw = result.original.estimate
    ref_val = float(_back_transform(orig_est_raw, measure)) if do_bt else float(orig_est_raw)
    ref_df = _inline({"x": [ref_val]})

    # ── X scale ───────────────────────────────────────────────────────────────

    if valid_rows:
        all_x_vals = [r["ci_low"] for r in valid_rows] + [r["ci_high"] for r in valid_rows]
        all_x = np.array(all_x_vals, dtype=float)
        x_range = float(all_x.max()) - float(all_x.min())
        x_pad = max(x_range * 0.08, 1e-6)
        x_min = float(all_x.min()) - x_pad
        x_max = float(all_x.max()) + x_pad
    else:  # pragma: no cover
        x_min, x_max = ref_val - 1.0, ref_val + 1.0
    x_scale = alt.Scale(domain=[x_min, x_max])

    # ── Y scale (reversed: row 0 at top) ─────────────────────────────────────

    y_top = -0.7
    y_bot = float(k) + 0.7
    y_scale = alt.Scale(domain=[y_bot, y_top])

    row_px = 22
    height = int((k + 1.5) * row_px)

    # ── Panel widths ──────────────────────────────────────────────────────────

    LABEL_W = 200
    STATS_W = 175
    K_W = 55
    PLOT_W = max(180, width - LABEL_W - STATS_W - K_W)

    # ── Helpers ───────────────────────────────────────────────────────────────

    _x, _y = _row_encoders(x_scale, y_scale, x_label)
    _y_hidden = _hidden_axis()

    # ── Label panel ───────────────────────────────────────────────────────────

    label_regular = (
        alt.Chart(all_data_df)
        .mark_text(align="right", baseline="middle", fontSize=11, color="#222")
        .encode(x=alt.value(LABEL_W - 6), y=_y(_y_hidden), text="label:N")
    )
    label_bold = (
        alt.Chart(hdr_df)
        .mark_text(align="right", baseline="middle", fontSize=11, fontWeight="bold", color="#222")
        .encode(x=alt.value(LABEL_W - 6), y=_y(), text="label:N")
    )
    label_panel = alt.layer(label_regular, label_bold).properties(width=LABEL_W, height=height)

    # ── Forest panel ──────────────────────────────────────────────────────────

    ref_line = (
        alt.Chart(ref_df)
        .mark_rule(strokeDash=[4, 3], color="#e07020", strokeWidth=1.5)
        .encode(x=alt.X("x:Q", scale=x_scale))
    )

    forest_layers: list[Any] = [ref_line]

    if valid_rows:
        ci_bars = (
            alt.Chart(valid_df)
            .mark_rule(strokeWidth=1.5, color="#1f77b4")
            .encode(x=_x("ci_low"), x2="ci_high:Q", y=_y(_y_hidden))
        )
        pts = (
            alt.Chart(valid_df)
            .mark_point(filled=True, shape="diamond", color="#1f77b4", size=60)
            .encode(x=_x("est"), y=_y(_y_hidden))
        )
        forest_layers += [ci_bars, pts]

    forest_panel = alt.layer(*forest_layers).properties(width=PLOT_W, height=height)

    # ── Statistics text panel ─────────────────────────────────────────────────

    stats_regular = (
        alt.Chart(all_data_df)
        .mark_text(align="left", baseline="middle", fontSize=11, color="#222")
        .encode(x=alt.value(6), y=_y(_y_hidden), text="stat_str:N")
    )
    stats_bold = (
        alt.Chart(hdr_df)
        .mark_text(align="left", baseline="middle", fontSize=11, fontWeight="bold", color="#222")
        .encode(x=alt.value(6), y=_y(), text="stat_str:N")
    )
    stats_panel = alt.layer(stats_regular, stats_bold).properties(width=STATS_W, height=height)

    # ── k column panel ────────────────────────────────────────────────────────

    k_regular = (
        alt.Chart(all_data_df)
        .mark_text(align="right", baseline="middle", fontSize=11, color="#555")
        .encode(x=alt.value(K_W - 4), y=_y(_y_hidden), text="k_str:N")
    )
    k_bold = (
        alt.Chart(hdr_df)
        .mark_text(align="right", baseline="middle", fontSize=11, fontWeight="bold", color="#555")
        .encode(x=alt.value(K_W - 4), y=_y(), text="k_str:N")
    )
    k_panel = alt.layer(k_regular, k_bold).properties(width=K_W, height=height)

    # ── Footer ────────────────────────────────────────────────────────────────

    hk_note = ", HK-adjusted" if result.hartung_knapp else ""
    footer = f"Cumulative meta-analysis: {result.method}, k = {result.k}, {level_pct}% CI{hk_note}"

    chart = (
        alt.hconcat(label_panel, forest_panel, stats_panel, k_panel, spacing=0)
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
