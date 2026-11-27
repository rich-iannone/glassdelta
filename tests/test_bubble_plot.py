"""Tests for bubble_plot() and MetaRegResult.bubble() (glassdelta._render_gt)."""

from __future__ import annotations

import inspect

import numpy as np
import pytest

import glassdelta as gd
from glassdelta._effect_sizes import EffectSizeResult
from glassdelta._models import MetaRegResult, meta, metareg
from glassdelta._render_gt import bubble_plot

# ── Shared fixtures ───────────────────────────────────────────────────────────

_K = 13
_YI = np.array(
    [-0.94, -1.37, -1.67, -1.32, -0.45, -0.78, -1.69, -1.40, -1.17, -0.58, -1.63, -0.56, -0.58]
)
_VI = np.array([0.29, 0.11, 0.40, 0.06, 0.14, 0.07, 0.33, 0.07, 0.08, 0.29, 0.05, 0.40, 0.05])
_YEAR = np.array(
    [1948, 1949, 1960, 1977, 1973, 1953, 1973, 1980, 1968, 1961, 1974, 1966, 1976], dtype=float
)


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


# ── Choice of moderator ───────────────────────────────────────────────────────

_DOSE = np.linspace(10, 100, _K)


def _reg_two() -> tuple[MetaRegResult, EffectSizeResult]:
    es = _es()
    return metareg(es, meta(es, method="REML"), {"year": _YEAR, "dose": _DOSE}), es


class TestModeratorChoice:
    @pytest.mark.parametrize(("moderator", "values"), [("dose", _DOSE), (0, _YEAR), (1, _DOSE)])
    def test_plots_the_chosen_moderator(self, moderator, values) -> None:
        reg, es = _reg_two()
        chart = bubble_plot(reg, es, moderator=moderator)
        points = chart.layer[0].data.values
        assert [row["x"] for row in points] == pytest.approx(values, abs=0)
        name = "dose" if values is _DOSE else "year"
        assert chart.layer[0].to_dict()["encoding"]["x"]["title"] == name
        assert f"moderator: {name}" in chart.title.text
        assert f"coef={reg.coef[name]:+.4f}" in chart.title.text

    def test_two_moderators_need_a_choice(self) -> None:
        reg, es = _reg_two()
        with pytest.raises(ValueError, match="Multiple moderators.*Specify `moderator`"):
            bubble_plot(reg, es)

    def test_unknown_name(self) -> None:
        reg, es = _reg_two()
        with pytest.raises(ValueError, match="'nonexistent' not found.*'year', 'dose'"):
            bubble_plot(reg, es, moderator="nonexistent")

    @pytest.mark.parametrize("index", [2, -1])
    def test_index_out_of_range(self, index) -> None:
        reg, es = _reg_two()
        with pytest.raises(ValueError, match=rf"index {index} out of range \(0\.\.1\)"):
            bubble_plot(reg, es, moderator=index)


class TestValidation:
    def test_needs_the_design_matrix(self) -> None:
        # A MetaRegResult built by hand from the public fields has no design matrix.
        reg, es = _reg()
        fields = inspect.signature(MetaRegResult).parameters
        bare = MetaRegResult(**{name: getattr(reg, name) for name in fields if name[0] != "_"})
        with pytest.raises(ValueError, match="needs the design matrix"):
            bubble_plot(bare, es)

    def test_model_without_moderators(self) -> None:
        es = _es()
        reg = metareg(es, meta(es), {})
        with pytest.raises(ValueError, match="non-intercept moderator"):
            bubble_plot(reg, es)

    def test_needs_a_metareg_result(self) -> None:
        es = _es()
        with pytest.raises(
            TypeError, match=r"needs a MetaRegResult from metareg\(\); got MetaResult"
        ):
            bubble_plot(meta(es), es)
