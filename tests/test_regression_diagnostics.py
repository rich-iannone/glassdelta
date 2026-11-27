"""Tests for residual_plot() and qq_plot() meta-regression diagnostics."""

import inspect

import numpy as np
import pytest

import glassdelta as gd
from glassdelta._effect_sizes import EffectSizeResult
from glassdelta._models import MetaRegResult, meta, metareg
from glassdelta._render_gt import qq_plot, residual_plot

_RNG = np.random.default_rng(0)
_K = 15
_YEAR = _RNG.integers(1990, 2010, _K).astype(float)
_YI = -0.03 * (_YEAR - 2000) + _RNG.normal(0, 0.2, _K)
_VI = _RNG.uniform(0.02, 0.08, _K)


@pytest.fixture(scope="module")
def es_reg():
    return EffectSizeResult(yi=_YI, vi=_VI, measure="SMD")


@pytest.fixture(scope="module")
def reg(es_reg):
    m = meta(es_reg)
    return metareg(es_reg, m, {"year": _YEAR})


# ── residual_plot ──────────────────────────────────────────────────────────────


class TestResidualsPlot:
    def test_returns_layer_chart(self, es_reg, reg) -> None:
        alt = pytest.importorskip("altair")
        chart = residual_plot(reg, es_reg)
        assert isinstance(chart, alt.LayerChart)

    def test_spec_has_layer(self, es_reg, reg) -> None:
        pytest.importorskip("altair")
        spec = residual_plot(reg, es_reg).to_dict()
        assert "layer" in spec

    def test_method_on_reg_result(self, es_reg, reg) -> None:
        pytest.importorskip("altair")
        chart = reg.residual_plot(es_reg)
        assert chart is not None

    def test_custom_dimensions(self, es_reg, reg) -> None:
        pytest.importorskip("altair")
        chart = residual_plot(reg, es_reg, width=300, height=200)
        spec = chart.to_dict()
        assert spec["width"] == 300
        assert spec["height"] == 200

    def test_footer_contains_residual(self, es_reg, reg) -> None:
        pytest.importorskip("altair")
        spec_str = str(residual_plot(reg, es_reg).to_dict())
        assert "residual" in spec_str.lower()

    def test_accessible_from_top_level(self, es_reg, reg) -> None:
        pytest.importorskip("altair")
        chart = gd.residual_plot(reg, es_reg)
        assert chart is not None


# ── qq_plot ───────────────────────────────────────────────────────────────────


class TestQQPlot:
    def test_returns_layer_chart(self, es_reg, reg) -> None:
        alt = pytest.importorskip("altair")
        chart = qq_plot(reg, es_reg)
        assert isinstance(chart, alt.LayerChart)

    def test_spec_has_layer(self, es_reg, reg) -> None:
        pytest.importorskip("altair")
        spec = qq_plot(reg, es_reg).to_dict()
        assert "layer" in spec

    def test_method_on_reg_result(self, es_reg, reg) -> None:
        pytest.importorskip("altair")
        chart = reg.qq_plot(es_reg)
        assert chart is not None

    def test_custom_dimensions(self, es_reg, reg) -> None:
        pytest.importorskip("altair")
        chart = qq_plot(reg, es_reg, width=300, height=300)
        spec = chart.to_dict()
        assert spec["width"] == 300
        assert spec["height"] == 300

    def test_footer_contains_qq(self, es_reg, reg) -> None:
        pytest.importorskip("altair")
        spec_str = str(qq_plot(reg, es_reg).to_dict())
        assert "Q-Q" in spec_str or "quantile" in spec_str.lower()

    def test_accessible_from_top_level(self, es_reg, reg) -> None:
        pytest.importorskip("altair")
        chart = gd.qq_plot(reg, es_reg)
        assert chart is not None


# ── Validation ─────────────────────────────────────────────────────────────────


def _without_design(reg) -> MetaRegResult:
    """A MetaRegResult built by hand from `reg`'s public fields, so without the design matrix."""
    fields = inspect.signature(MetaRegResult).parameters
    return MetaRegResult(**{name: getattr(reg, name) for name in fields if name[0] != "_"})


@pytest.mark.parametrize("plot", [residual_plot, qq_plot], ids=["residual", "qq"])
def test_needs_the_design_matrix(plot, es_reg, reg) -> None:
    pytest.importorskip("altair")
    with pytest.raises(ValueError, match=rf"{plot.__name__}\(\) needs the design matrix"):
        plot(_without_design(reg), es_reg)


@pytest.mark.parametrize("plot", [residual_plot, qq_plot], ids=["residual", "qq"])
def test_needs_a_metareg_result(plot, es_reg) -> None:
    pytest.importorskip("altair")
    name = plot.__name__
    with pytest.raises(TypeError, match=rf"{name}\(\) needs a MetaRegResult.*got MetaResult"):
        plot(meta(es_reg), es_reg)
