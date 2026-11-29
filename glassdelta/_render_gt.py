"""Altair renderers for forest and funnel plots.

Uses Altair for the visual forest panel and a multi-panel `hconcat` layout to produce
publication-ready plots.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.stats import norm

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from glassdelta._models import (
        BaujatResult,
        CumulativeResult,
        DoiResult,
        GoshResult,
        InfluenceResult,
        LooResult,
        MetaMHResult,
        MetaRegResult,
        MetaResult,
        SubgroupResult,
        TrimFillResult,
    )

__all__ = [
    "baujat_plot",
    "bubble_plot",
    "cumulative_forest_plot",
    "cumulative_plot",
    "doi_plot",
    "forest_plot",
    "funnel_plot",
    "gosh_plot",
    "grouped_forest_plot",
    "influence_plot",
    "labbe_plot",
    "loo_forest_plot",
    "loo_plot",
    "metareg_plot",
    "qq_plot",
    "radial_plot",
    "residual_plot",
    "subgroup_plot",
    "summary_table",
    "trimfill_plot",
]

_LOG_MEASURES: frozenset[str] = frozenset(
    {"OR", "RR", "PLO", "IRR", "IR", "ROM", "PETO", "CVR", "VR"}
)
_TANH_MEASURES: frozenset[str] = frozenset({"ZCOR"})
_ASIN2_MEASURES: frozenset[str] = frozenset({"PFT"})

_MEASURE_LABELS: dict[str, tuple[str, str]] = {
    "SMD": ("Standardized Mean Difference (Hedges' g)", "Hedges' g"),
    "MD": ("Mean Difference", "Mean Difference"),
    "OR": ("Odds Ratio", "Log Odds Ratio"),
    "RR": ("Risk Ratio", "Log Risk Ratio"),
    "RD": ("Risk Difference", "Risk Difference"),
    "COR": ("Correlation (r)", "Correlation (r)"),
    "PLO": ("Proportion", "Logit Proportion"),
    "PRAW": ("Proportion", "Proportion"),
    "IRR": ("Incidence Rate Ratio", "Log Incidence Rate Ratio"),
    "IR": ("Incidence Rate", "Log Incidence Rate"),
    "ZCOR": ("Correlation (r)", "Fisher's z"),
    "SMCC": ("Std. Mean Change", "Std. Mean Change"),
    "SMCR": ("Std. Mean Change", "Std. Mean Change"),
    "ROM": ("Ratio of Means", "Log Ratio of Means"),
    "PETO": ("Peto OR", "Log Peto OR"),
    "PFT": ("Proportion", "FT Double Arcsine"),
    "MN": ("Mean", "Mean"),
    "CVR": ("CV Ratio", "Log CV Ratio"),
    "VR": ("Variability Ratio", "Log Variability Ratio"),
}


def _check_result(obj: Any, expected: str, func: str, source: str) -> None:
    """Raise a TypeError unless `obj` is the `glassdelta._models` class named `expected`."""
    from glassdelta import _models
    from glassdelta._effect_sizes import EffectSizeResult

    if not isinstance(obj, getattr(_models, expected)):
        article = "an" if expected[0] in "AEIOU" else "a"
        hint = (
            f" {article.capitalize()} {expected} keeps the effect sizes it was fitted to, so `es`"
            " is no longer passed."
            if isinstance(obj, EffectSizeResult)
            else ""
        )
        raise TypeError(
            f"{func}() needs {article} {expected} from {source}; got {type(obj).__name__}.{hint}"
        )


def _back_transform(x: Any, measure: str) -> Any:
    if measure in _TANH_MEASURES:
        return np.tanh(x)
    elif measure in _ASIN2_MEASURES:
        # Simple inverse of the Freeman-Tukey transform (metafor scale, range [0, π/2]); metafor's
        # transf.ipft.hm refines this with the harmonic mean of the sample sizes
        return np.sin(np.clip(x, 0.0, np.pi / 2.0)) ** 2
    else:
        return np.exp(x)


def summary_table(
    result: MetaResult,
    *,
    back_transform: bool | None = None,
    digits: int = 4,
) -> Any:
    """Produce a formatted summary table of a meta-analysis result.

    Parameters
    ----------
    result : MetaResult
        Pooled result from `meta()`.
    back_transform : bool, optional
        Exponentiate estimates for log-scale measures and apply `tanh` for
        Fisher's-z measures. Defaults to `True` for `OR`, `RR`, `PLO`, `IRR`,
        `IR`, `ROM`, and `ZCOR`; `False` otherwise.
    digits : int
        Decimal places for numeric values. Default 4.

    Returns
    -------
    great_tables.GT or pandas.DataFrame
        A `GT` object when `great_tables` is available; a plain `DataFrame` otherwise.

    Examples
    --------
    Summarize BCG meta-analysis results as a table:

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
    gd.summary_table(m)
    ```
    """
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover
        raise ImportError("pandas is required for summary_table.") from exc

    if back_transform is None:
        back_transform = (
            result.measure in _LOG_MEASURES
            or result.measure in _TANH_MEASURES
            or result.measure in _ASIN2_MEASURES
        )

    est = float(result.estimate)
    ci_lo = float(result.ci_low)
    ci_hi = float(result.ci_high)
    se = float(result.se)
    pct = int(result.conf_level * 100)

    if back_transform:
        est_bt = float(_back_transform(est, result.measure))
        ci_lo_bt = float(_back_transform(ci_lo, result.measure))
        ci_hi_bt = float(_back_transform(ci_hi, result.measure))
        bt_label, raw_label = _MEASURE_LABELS.get(result.measure, ("Effect", "Effect (raw)"))
    else:
        _, raw_label = _MEASURE_LABELS.get(result.measure, ("Effect", "Effect"))
        bt_label = raw_label

    def _fmt(x: float) -> str:
        return f"{x:.{digits}f}"

    def _fmt_p(p: float) -> str:
        return "< 0.0001" if p < 0.0001 else f"{p:.4f}"

    rows_est = [
        ("Method", result.method),
        ("k (studies)", str(result.k)),
        (f"Estimate ({raw_label})", _fmt(est)),
        (f"{pct}% CI", f"[{_fmt(ci_lo)}, {_fmt(ci_hi)}]"),
    ]
    if back_transform and result.measure in (_LOG_MEASURES | _TANH_MEASURES | _ASIN2_MEASURES):
        rows_est += [
            (f"Estimate ({bt_label})", _fmt(est_bt)),
            (f"{pct}% CI (back-transformed)", f"[{_fmt(ci_lo_bt)}, {_fmt(ci_hi_bt)}]"),
        ]
    z_stat = est / se if se > 0 else float("nan")
    rows_est += [
        ("SE", _fmt(se)),
        ("z", _fmt(z_stat)),
    ]
    pval = getattr(result, "pval", None)
    if pval is not None:
        rows_est.append(("p-value", _fmt_p(float(pval))))

    rows_het: list[tuple[str, str]] = []
    q = getattr(result, "q", None)
    q_df = getattr(result, "q_df", None)
    q_pval = getattr(result, "q_pval", None)
    i2 = getattr(result, "i2", None)
    tau2 = getattr(result, "tau2", None)
    h2 = getattr(result, "h2", None)

    if q is not None:
        rows_het.append(("Q", _fmt(float(q))))
    if q_df is not None:
        rows_het.append(("df", str(int(q_df))))
    if q_pval is not None:
        rows_het.append(("p(Q)", _fmt_p(float(q_pval))))
    if i2 is not None:
        rows_het.append(("I²", f"{float(i2):.1f}%"))
    if tau2 is not None:
        rows_het.append(("τ²", _fmt(float(tau2))))
    if h2 is not None:
        rows_het.append(("H²", _fmt(float(h2))))

    try:
        import great_tables as gt

        _all_rows = [("Pooled estimate", k, v) for k, v in rows_est]
        _all_rows += [("Heterogeneity", k, v) for k, v in rows_het]
        df = pd.DataFrame(_all_rows, columns=["Section", "Statistic", "Value"])
        tbl = (
            gt.GT(df, rowname_col="Statistic", groupname_col="Section")
            .tab_header(
                title="Meta-Analysis Results",
                subtitle=f"measure = {result.measure}",
            )
            .cols_hide("Section")
            .tab_style(
                style=gt.style.text(weight="bold"),
                locations=gt.loc.row_groups(),
            )
            .tab_options(table_width="400px")
        )
        return tbl
    except ImportError:  # pragma: no cover
        all_rows = [{"Section": "Pooled estimate", "Statistic": k, "Value": v} for k, v in rows_est]
        all_rows += [{"Section": "Heterogeneity", "Statistic": k, "Value": v} for k, v in rows_het]
        return pd.DataFrame(all_rows)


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

    try:
        import pandas as pd  # pyright: ignore[reportMissingImports]
    except ImportError as exc:  # pragma: no cover
        raise ImportError(  # pragma: no cover
            "pandas is required for forest_plot. Install it with `pip install pandas`."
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

    def _fmt(v: float, lo: float, hi: float) -> str:
        return f"{v:.3f} [{lo:.3f}, {hi:.3f}]"

    stat_strs = [
        _fmt(float(yi_show[i]), float(ci_low_arr[i]), float(ci_high_arr[i])) for i in range(k)
    ]
    sum_stat = _fmt(est_show, sum_ci_low, sum_ci_high)
    weight_strs = [f"{w:.1f}%" for w in weights]

    # ── Row numbering ─────────────────────────────────────────────────────────
    # Row 0: column headers; rows 1..k: studies; row k+2: summary (k+1 is the gap)

    study_rows = list(range(1, k + 1))
    sum_row = k + 2

    # ── DataFrames ────────────────────────────────────────────────────────────

    study_df = pd.DataFrame(
        {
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
    )

    sum_df = pd.DataFrame(
        {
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
    )

    # Header row used for text panels only
    hdr_df = pd.DataFrame(
        {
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
    )

    all_df = pd.concat([hdr_df, study_df, sum_df], ignore_index=True)
    regular_df = pd.DataFrame(all_df[all_df["is_summary"] == 0])
    bold_df = pd.DataFrame(all_df[all_df["is_summary"] != 0])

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

    all_x_vals = [float(v) for v in list(study_df["ci_low"]) + list(study_df["ci_high"])] + [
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

    # ── Helper: y encoding ────────────────────────────────────────────────────

    def _y(axis: Any = None) -> alt.Y:
        return alt.Y("row:Q", scale=y_scale, axis=axis)

    _y_hidden = alt.Axis(labels=False, ticks=False, domain=False, grid=False, title=None)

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

    x_ax = alt.Axis(title=x_label, titleFontSize=11, labelFontSize=10, tickCount=5)

    def _x(field: str = "ci_low") -> alt.X:
        return alt.X(f"{field}:Q", scale=x_scale, axis=x_ax)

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
    ref_df = pd.DataFrame({"x": [ref_x]})
    ref_line = (
        alt.Chart(ref_df)
        .mark_rule(strokeDash=[4, 3], color="#999", strokeWidth=1)
        .encode(x=alt.X("x:Q", scale=x_scale))
    )

    # Separator line between studies and summary
    sep_df = pd.DataFrame({"y": [k + 1.5]})
    sep_line = (
        alt.Chart(sep_df)
        .mark_rule(color="#ccc", strokeWidth=0.8)
        .encode(y=alt.Y("y:Q", scale=y_scale))
    )

    # PI dashed line at summary row (shown when add_pi and RE model with k ≥ 3)
    pi_layers: list[Any] = []
    if show_pi:
        pi_df = pd.DataFrame({"pi_lo": [pi_lo_show], "pi_hi": [pi_hi_show], "row": [sum_row]})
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


def funnel_plot(
    result: MetaResult,
    *,
    x_label: str | None = None,
    back_transform: bool | None = None,
    add_contours: bool = True,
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
        Exponentiate the x-axis for log-scale measures (`OR`, `RR`, `PLO`, `IRR`).
        Defaults to `False` (log scale is conventional for funnel plots).
    add_contours : bool
        Overlay significance contour lines at p = 0.10, 0.05, and 0.01 relative
        to the null (0 for raw scale, 1 for back-transformed). Default `True`.
    width : int
        Chart width in pixels. Default 500.

    Returns
    -------
    altair.Chart

    Examples
    --------
    Draw a funnel plot for BCG-trial log odds ratios:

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
    m.funnel()
    ```
    """
    _check_result(result, "MetaResult", "funnel_plot", "meta()")
    es = result.es
    try:
        import altair as alt  # pyright: ignore[reportMissingImports]
    except ImportError as exc:  # pragma: no cover
        raise ImportError(  # pragma: no cover
            "Altair is required for funnel_plot. Install it with `pip install altair`."
        ) from exc

    try:
        import pandas as pd  # pyright: ignore[reportMissingImports]
    except ImportError as exc:  # pragma: no cover
        raise ImportError(  # pragma: no cover
            "pandas is required for funnel_plot. Install it with `pip install pandas`."
        ) from exc

    # ── Back-transform and axis label ─────────────────────────────────────────

    measure = es.measure
    if back_transform is None:
        back_transform = False  # log scale is conventional for funnel plots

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

    funnel_df = pd.DataFrame(
        {
            "se": np.concatenate([se_vals, se_vals[::-1]]),
            "x": np.concatenate([funnel_hi, funnel_lo[::-1]]),
        }
    )

    # ── Study points ─────────────────────────────────────────────────────────

    study_df = pd.DataFrame({"yi": yi_show, "sei": sei})

    # ── Reference line (pooled estimate) ──────────────────────────────────────

    ref_df = pd.DataFrame({"x": [est_show]})

    # ── Significance contour lines ────────────────────────────────────────────
    # Centered on the null value (0 for raw scale, 1 for back-transformed).
    # Lines at z = 1.645 (p=0.10), 1.960 (p=0.05), 2.576 (p=0.01).

    null_x = (
        float(_back_transform(0.0, measure))
        if (back_transform and measure in _LOG_MEASURES)
        else 0.0
    )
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
                c_lo = null_x - z_crit * se_vals
                c_hi = null_x + z_crit * se_vals
            contour_x_vals.extend([float(c_lo.min()), float(c_hi.max())])
            for c_vals in [c_lo, c_hi]:
                contour_layers.append(
                    alt.Chart(pd.DataFrame({"se": se_vals, "x": c_vals}))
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
        alt.Chart(pd.DataFrame({"se": se_vals, "x": funnel_lo}))
        .mark_line(strokeDash=[4, 3], color="#1f77b4", strokeWidth=1, opacity=0.6)
        .encode(
            x=alt.X("x:Q", scale=x_scale),
            y=alt.Y("se:Q", scale=y_scale),
        )
    )

    funnel_border_hi = (
        alt.Chart(pd.DataFrame({"se": se_vals, "x": funnel_hi}))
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
        from glassdelta._models import begg_test, egger_test

        # Use the fitted model's settings, as metafor's `regtest(res)` does.
        eg = egger_test(es, method=result.method, hartung_knapp=result.hartung_knapp)
        bg = begg_test(es)
        footer = (
            f"Egger: bias = {eg.bias:.4f} (SE {eg.se:.4f}), "
            f"{eg.stat_label} = {eg.stat:.3f}, p = {eg.pval:.3f}  |  "
            f"Begg: τ = {bg.tau:.4f}, z = {bg.zval:.3f}, p = {bg.pval:.3f}"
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

    try:
        import pandas as pd  # pyright: ignore[reportMissingImports]
    except ImportError as exc:  # pragma: no cover
        raise ImportError(  # pragma: no cover
            "pandas is required for loo_plot. Install it with `pip install pandas`."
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

    def _fmt(v: float, lo: float, hi: float) -> str:
        return f"{v:.3f} [{lo:.3f}, {hi:.3f}]"

    stat_strs = [_fmt(float(estimates[i]), float(ci_lows[i]), float(ci_highs[i])) for i in range(k)]

    # Row ordering: first study at top
    rows = list(range(k, 0, -1))

    df = pd.DataFrame(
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
    y_hidden = alt.Axis(labels=False, ticks=False, domain=False, grid=False, title=None)

    row_px = 22
    height = int((k + 2) * row_px)

    LABEL_W = 185
    STATS_W = 165
    PLOT_W = max(180, width - LABEL_W - STATS_W)

    def _y(axis: Any = None) -> alt.Y:
        return alt.Y("row:Q", scale=y_scale, axis=axis)

    x_ax = alt.Axis(title=x_label, titleFontSize=11, labelFontSize=10, tickCount=5)

    def _x(field: str) -> alt.X:
        return alt.X(f"{field}:Q", scale=x_scale, axis=x_ax)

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

    ref_df_loo = pd.DataFrame({"x": [orig_est]})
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

    try:
        import pandas as pd  # pyright: ignore[reportMissingImports]
    except ImportError as exc:  # pragma: no cover
        raise ImportError(  # pragma: no cover
            "pandas is required for loo_forest_plot. Install it with `pip install pandas`."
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

    def _fmt(v: float, lo: float, hi: float) -> str:
        return f"{v:.3f} [{lo:.3f}, {hi:.3f}]"

    stat_strs = [_fmt(float(estimates[i]), float(ci_lows[i]), float(ci_highs[i])) for i in range(k)]

    # Row ordering: study 1 at top (highest row number)
    rows = list(range(k, 0, -1))
    HEADER_ROW = k + 1

    df = pd.DataFrame(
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

    header_df = pd.DataFrame(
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
    y_hidden = alt.Axis(labels=False, ticks=False, domain=False, grid=False, title=None)

    row_px = 22
    height = int((k + 3) * row_px)

    LABEL_W = 185
    STATS_W = 165
    DELTA_W = 80
    PLOT_W = max(180, width - LABEL_W - STATS_W - DELTA_W)

    def _y(axis: Any = None) -> alt.Y:
        return alt.Y("row:Q", scale=y_scale, axis=axis)

    x_ax = alt.Axis(title=x_label, titleFontSize=11, labelFontSize=10, tickCount=5)

    def _x(field: str) -> alt.X:
        return alt.X(f"{field}:Q", scale=x_scale, axis=x_ax)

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
    ref_df_lf = pd.DataFrame({"x": [orig_est]})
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

    try:
        import pandas as pd  # pyright: ignore[reportMissingImports]
    except ImportError as exc:  # pragma: no cover
        raise ImportError(  # pragma: no cover
            "pandas is required for subgroup_plot. Install it with `pip install pandas`."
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

    def _bt(v: float) -> float:
        return float(_back_transform(v, measure)) if back_transform else float(v)

    estimates = np.array([_bt(sg_result.results[g].estimate) for g in group_names])
    ci_lows = np.array([_bt(sg_result.results[g].ci_low) for g in group_names])
    ci_highs = np.array([_bt(sg_result.results[g].ci_high) for g in group_names])
    k_per_group = [sg_result.results[g].k for g in group_names]

    orig_est = _bt(sg_result.original.estimate)
    orig_ci_low = _bt(sg_result.original.ci_low)
    orig_ci_high = _bt(sg_result.original.ci_high)

    def _fmt(v: float, lo: float, hi: float) -> str:
        return f"{v:.3f} [{lo:.3f}, {hi:.3f}]"

    stat_strs = [_fmt(float(estimates[i]), float(ci_lows[i]), float(ci_highs[i])) for i in range(G)]
    labels = [f"{g}  (k = {k_per_group[i]})" for i, g in enumerate(group_names)]

    # Rows: G at top -> 1 at bottom
    rows = list(range(G, 0, -1))

    df = pd.DataFrame(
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
    y_hidden = alt.Axis(labels=False, ticks=False, domain=False, grid=False, title=None)

    row_px = 26
    height = int((G + 2) * row_px)

    LABEL_W = 200
    STATS_W = 165
    PLOT_W = max(180, width - LABEL_W - STATS_W)

    def _y(axis: Any = None) -> alt.Y:
        return alt.Y("row:Q", scale=y_scale, axis=axis)

    x_ax = alt.Axis(title=x_label, titleFontSize=11, labelFontSize=10, tickCount=5)

    def _x(field: str) -> alt.X:
        return alt.X(f"{field}:Q", scale=x_scale, axis=x_ax)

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

    ref_df_sg = pd.DataFrame({"x": [orig_est]})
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
    try:
        import pandas as pd  # pyright: ignore[reportMissingImports]
    except ImportError as exc:  # pragma: no cover
        raise ImportError(  # pragma: no cover
            "pandas is required for grouped_forest_plot. Install it with `pip install pandas`."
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

    def _bt(v: float) -> float:
        return float(_back_transform(v, measure)) if back_transform else float(v)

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

    def _fmt(v: float, lo: float, hi: float) -> str:
        return f"{v:.3f} [{lo:.3f}, {hi:.3f}]"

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
                    "stat_str": _fmt(yi_s, ci_lo_s, ci_hi_s),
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
                "stat_str": _fmt(est_s, ci_lo_s, ci_hi_s),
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
                "stat_str": _fmt(est_s, ci_lo_s, ci_hi_s),
                "weight_str": "",
            }
        )
        current_row += 1

    total_rows = current_row

    # ── DataFrames ────────────────────────────────────────────────────────────

    ghdr_df = pd.DataFrame(ghdr_data)
    study_df = pd.DataFrame(study_data)
    gsum_df = pd.DataFrame(gsum_data)
    all_sum_df = pd.concat(
        [gsum_df] + ([pd.DataFrame(overall_data)] if overall_data else []),
        ignore_index=True,
    )

    hdr_df = pd.DataFrame(
        [
            {
                "row": 0.0,
                "label": "Study",
                "stat_str": f"Estimate [{level_pct}% CI]",
                "weight_str": "Weight†",
            }
        ]
    )

    # Text DataFrames: bold (header + group headers + subtotals + overall) vs regular (studies)
    bold_text_df = pd.concat(
        [
            hdr_df,
            ghdr_df,
            all_sum_df[["row", "label", "stat_str", "weight_str"]],
        ],
        ignore_index=True,
    )
    regular_text_df = study_df[["row", "label", "stat_str", "weight_str"]].copy()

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

    def _y(axis: Any = None) -> alt.Y:
        return alt.Y("row:Q", scale=y_scale, axis=axis)

    _y_hidden = alt.Axis(labels=False, ticks=False, domain=False, grid=False, title=None)
    x_ax = alt.Axis(title=x_label, titleFontSize=11, labelFontSize=10, tickCount=5)

    def _x(field: str) -> alt.X:
        return alt.X(f"{field}:Q", scale=x_scale, axis=x_ax)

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
    ref_df_g = pd.DataFrame({"x": [ref_x]})
    ref_line = (
        alt.Chart(ref_df_g)
        .mark_rule(strokeDash=[4, 3], color="#999", strokeWidth=1)
        .encode(x=alt.X("x:Q", scale=x_scale))
    )

    # Horizontal separators between subgroup blocks
    sep_layers: list[Any] = []
    if sep_y_vals:
        sep_df_g = pd.DataFrame({"y": sep_y_vals})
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

    try:
        import pandas as pd  # pyright: ignore[reportMissingImports]
    except ImportError as exc:  # pragma: no cover
        raise ImportError(  # pragma: no cover
            "pandas is required for cumulative_forest_plot. Install it with `pip install pandas`."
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

    def _fmt(v: float, lo: float, hi: float) -> str:
        return f"{v:.3f} [{lo:.3f}, {hi:.3f}]"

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
                "stat_str": _fmt(est_plot, lo_plot, hi_plot),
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

    # DataFrames for text panels
    hdr_df = pd.DataFrame([hdr_row])
    all_data_df = pd.DataFrame(all_data_rows)

    # Valid-only DataFrame for forest marks
    valid_df = (
        pd.DataFrame(valid_rows)
        if valid_rows
        else pd.DataFrame(columns=["row", "label", "est", "ci_low", "ci_high", "stat_str", "k_str"])
    )

    # ── Reference line (full-data estimate) ───────────────────────────────────

    orig_est_raw = result.original.estimate
    ref_val = float(_back_transform(orig_est_raw, measure)) if do_bt else float(orig_est_raw)
    ref_df = pd.DataFrame({"x": [ref_val]})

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

    def _y(axis: Any = None) -> alt.Y:
        return alt.Y("row:Q", scale=y_scale, axis=axis)

    _y_hidden = alt.Axis(labels=False, ticks=False, domain=False, grid=False, title=None)
    x_ax = alt.Axis(title=x_label, titleFontSize=11, labelFontSize=10, tickCount=5)

    def _x(field: str) -> alt.X:
        return alt.X(f"{field}:Q", scale=x_scale, axis=x_ax)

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
        Exponentiate the x-axis for log-scale measures. Defaults to `True` for OR, RR, PLO, IRR.
    width : int
        Chart width in pixels. Default 500.

    Returns
    -------
    altair.Chart
    """
    _check_result(result, "TrimFillResult", "trimfill_plot", "trimfill()")
    es = result.original.es
    try:
        import pandas as pd  # pyright: ignore[reportMissingImports]
    except ImportError as exc:  # pragma: no cover
        raise ImportError(  # pragma: no cover
            "pandas is required for trimfill_plot. Install it with `pip install pandas`."
        ) from exc

    import altair as alt

    measure = result.measure
    do_bt = (
        (measure in _LOG_MEASURES or measure in _TANH_MEASURES or measure in _ASIN2_MEASURES)
        if back_transform is None
        else back_transform
    )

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

    funnel_df = pd.DataFrame(
        {
            "se": np.concatenate([se_vals, se_vals[::-1]]),
            "x": np.concatenate([funnel_hi, funnel_lo[::-1]]),
        }
    )
    funnel_lo_df = pd.DataFrame({"se": se_vals, "x": funnel_lo})
    funnel_hi_df = pd.DataFrame({"se": se_vals, "x": funnel_hi})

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
    footer_parts = [
        f"Trim-and-fill ({result.estimator}, side={result.side!r}): k0={result.k0} imputed studies",
        f"Original: {x_orig:.3f} [{float(_back_transform(result.original.ci_low, measure) if do_bt else result.original.ci_low):.3f}, "
        f"{float(_back_transform(result.original.ci_high, measure) if do_bt else result.original.ci_high):.3f}]  "
        f"Adjusted: {x_adj:.3f} [{float(_back_transform(result.adjusted.ci_low, measure) if do_bt else result.adjusted.ci_low):.3f}, "
        f"{float(_back_transform(result.adjusted.ci_high, measure) if do_bt else result.adjusted.ci_high):.3f}]  ({level_pct}% CI)",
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
    import pandas as pd

    from glassdelta._models import _check_choice, _influence_cutoffs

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

    df = pd.DataFrame(rows)
    base = alt.Chart(df)

    zero_df = pd.DataFrame(
        {"x0": [0.0] * k, "x1": df["value"].tolist(), "label": df["label"].tolist()}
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
        ref_df = pd.DataFrame({"x": [threshold]})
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

    from glassdelta._models import _influence_cutoffs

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

    Examples
    --------
    Radial plot for the BCG vaccine trials:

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
    try:
        import altair as alt  # pyright: ignore[reportMissingImports]
    except ImportError as exc:  # pragma: no cover
        raise ImportError(  # pragma: no cover
            "Altair is required for radial_plot. Install it with `pip install altair`."
        ) from exc

    try:
        import pandas as pd  # pyright: ignore[reportMissingImports]
    except ImportError as exc:  # pragma: no cover
        raise ImportError(  # pragma: no cover
            "pandas is required for radial_plot. Install it with `pip install pandas`."
        ) from exc

    k = es.k
    sei = es.sei
    prec = 1.0 / sei
    z_vals = es.yi / sei
    mu = float(result.estimate)
    study_labels = es.labels if es.labels else [f"Study {i + 1}" for i in range(k)]

    scatter_df = pd.DataFrame({"x": prec, "y": z_vals, "label": study_labels})

    x_max = float(prec.max()) * 1.15
    line_x = [0.0, x_max]
    main_df = pd.DataFrame({"x": line_x, "y": [mu * v for v in line_x]})
    upper_df = pd.DataFrame({"x": line_x, "y": [mu * v + 1.96 for v in line_x]})
    lower_df = pd.DataFrame({"x": line_x, "y": [mu * v - 1.96 for v in line_x]})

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

    try:
        import pandas as pd  # pyright: ignore[reportMissingImports]
    except ImportError as exc:  # pragma: no cover
        raise ImportError(  # pragma: no cover
            "pandas is required for labbe_plot. Install it with `pip install pandas`."
        ) from exc

    from glassdelta._models import MetaMHResult, MetaResult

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
    points_df = pd.DataFrame(
        {
            "x": transf(data["x"])[order],
            "y": transf(data["y"])[order],
            "size": (7.0 * data["cex"][order]) ** 2,
            "label": [labels[i] for i in data["ids"][order]],
        }
    )
    lo = float(min(points_df["x"].min(), points_df["y"].min()))
    hi = float(max(points_df["x"].max(), points_df["y"].max()))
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
        band_df = pd.DataFrame(
            {"x": transf(xs), "y": transf(band_low + xs), "y2": transf(band_high + xs)}
        )
        layers.append(
            alt.Chart(band_df)
            .mark_area(color="#e07020", opacity=opacity, clip=True)
            .encode(x=x_enc, y=y_enc, y2="y2:Q")
        )
    ends = transf(np.array(data["x_vals"]))
    layers.append(
        alt.Chart(pd.DataFrame({"x": ends, "y": ends}))
        .mark_line(color="#333", strokeWidth=1, clip=True)
        .encode(x=x_enc, y=y_enc)
    )
    layers.append(
        alt.Chart(pd.DataFrame({"x": transf(xs), "y": transf(b + xs)}))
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
        f"L'Abbé plot ({measure});  k={len(points_df)};  solid = no effect, "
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
    m = gd.meta(es)
    d = gd.doi(m)
    d.plot()
    ```
    """
    try:
        import altair as alt
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Altair is required for doi_plot.") from exc
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover
        raise ImportError("pandas is required for doi_plot.") from exc

    measure = doi_result.measure
    if back_transform is None:
        back_transform = (
            measure in _LOG_MEASURES or measure in _TANH_MEASURES or measure in _ASIN2_MEASURES
        )

    if x_label is None:
        bt_label, raw_label = _MEASURE_LABELS.get(measure, ("Effect Size", "Effect Size"))
        x_label = bt_label if back_transform else raw_label

    yi = doi_result.yi.copy()
    if back_transform:
        yi = _back_transform(yi, measure)

    wi_fe = 1.0 / doi_result.vi
    size_norm = np.sqrt(wi_fe / wi_fe.max()) * 200 + 20

    df = pd.DataFrame(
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
            alt.Chart(pd.DataFrame({"x": [orig_est]}))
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
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover
        raise ImportError("pandas is required for gosh_plot.") from exc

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

    df = pd.DataFrame(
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
        alt.Chart(alt.Data(values=df.to_dict(orient="records")))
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

    ref_df = pd.DataFrame({"x": [orig_est]})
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
        import pandas as pd
    except ImportError as exc:  # pragma: no cover
        raise ImportError("altair and pandas are required for residual_plot.") from exc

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

    df = pd.DataFrame(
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

    ref_df = pd.DataFrame({"y": [0.0]})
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
        import pandas as pd
    except ImportError as exc:  # pragma: no cover
        raise ImportError("altair and pandas are required for qq_plot.") from exc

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

    df = pd.DataFrame(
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

    diag_df = pd.DataFrame({"x": [xy_min, xy_max], "y": [xy_min, xy_max]})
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
