"""Tests for bubble_plot() and MetaRegResult.bubble() (glassdelta._render_gt)."""

from __future__ import annotations

import numpy as np
import pytest

import glassdelta as gd
from glassdelta._effect_sizes import EffectSizeResult
from glassdelta._models import MetaRegResult, meta, metareg
from glassdelta._render_gt import bubble_plot

# ── Shared fixtures ───────────────────────────────────────────────────────────

_K = 13
_YI = np.array([-0.94, -1.37, -1.67, -1.32, -0.45, -0.78, -1.69, -1.40, -1.17, -0.58,
                -1.63, -0.56, -0.58])
_VI = np.array([0.29, 0.11, 0.40, 0.06, 0.14, 0.07, 0.33, 0.07, 0.08, 0.29, 0.05, 0.40, 0.05])
_YEAR = np.array([1948, 1949, 1960, 1977, 1973, 1953, 1973, 1980, 1968, 1961, 1974, 1966, 1976],
                 dtype=float)


def _es(measure: str = "OR") -> EffectSizeResult:
    return EffectSizeResult(yi=_YI.copy(), vi=_VI.copy(), measure=measure)


def _reg(measure: str = "OR") -> tuple[MetaRegResult, EffectSizeResult]:
    es = _es(measure)
    m = meta(es, method="REML")
    reg = metareg(es, m, {"year": _YEAR})
    return reg, es


# ── TestBubblePlot ────────────────────────────────────────────────────────────


class TestBubblePlot:
    def test_returns_layer_chart(self) -> None:
        import altair as alt
        reg, es = _reg()
        chart = bubble_plot(reg, es)
        assert isinstance(chart, alt.LayerChart)

    def test_spec_has_layer(self) -> None:
        reg, es = _reg()
        chart = bubble_plot(reg, es)
        assert len(chart.layer) >= 2

    def test_footer_has_coefficient(self) -> None:
        reg, es = _reg()
        chart = bubble_plot(reg, es)
        title_text = chart.title.text
        assert "coef=" in title_text

    def test_back_transform_default_or(self) -> None:
        reg, es = _reg(measure="OR")
        chart = bubble_plot(reg, es)
        spec = chart.to_dict()
        y_title = spec["layer"][0]["encoding"]["y"]["title"]
        assert "Odds Ratio" in y_title or "OR" in y_title

    def test_back_transform_false(self) -> None:
        reg, es = _reg(measure="OR")
        chart = bubble_plot(reg, es, back_transform=False)
        spec = chart.to_dict()
        y_title = spec["layer"][0]["encoding"]["y"]["title"]
        assert "Log" in y_title or "log" in y_title or "Odds Ratio" not in y_title

    def test_custom_width_height(self) -> None:
        reg, es = _reg()
        chart = bubble_plot(reg, es, width=600, height=350)
        assert chart.width == 600
        assert chart.height == 350

    def test_bubble_method_on_reg_result(self) -> None:
        import altair as alt
        reg, es = _reg()
        chart = reg.bubble(es)
        assert isinstance(chart, alt.LayerChart)

    def test_or_y_axis_label(self) -> None:
        reg, es = _reg(measure="OR")
        chart = bubble_plot(reg, es)
        spec = chart.to_dict()
        y_title = spec["layer"][0]["encoding"]["y"]["title"]
        assert y_title is not None and len(y_title) > 0

    def test_moderator_by_index(self) -> None:
        import altair as alt
        reg, es = _reg()
        chart = bubble_plot(reg, es, moderator=0)
        assert isinstance(chart, alt.LayerChart)

    def test_accessible_from_top_level(self) -> None:
        assert hasattr(gd, "bubble_plot")
        assert callable(gd.bubble_plot)

    def test_single_moderator_no_argument_needed(self) -> None:
        reg, es = _reg()
        chart = bubble_plot(reg, es)
        assert chart is not None

    def test_regression_line_present(self) -> None:
        reg, es = _reg()
        chart = bubble_plot(reg, es)
        assert len(chart.layer) >= 2
