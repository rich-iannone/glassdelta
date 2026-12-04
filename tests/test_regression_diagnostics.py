"""Tests for residual_plot() and qq_plot() meta-regression diagnostics."""

import inspect

import altair as alt
import numpy as np
import pytest

import glassdelta as gd
from glassdelta._effect_sizes import EffectSizeResult
from glassdelta._metareg import MetaRegResult, _rstandard, metareg
from glassdelta._models import meta
from glassdelta._render import qq_plot, residual_plot
from glassdelta._render._metareg import _normal_quantiles, _qq_envelope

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
    return metareg(m, {"year": _YEAR})


def _marks(chart) -> list[str]:
    return [layer["mark"]["type"] for layer in chart.to_dict()["layer"]]


def _layer_rows(chart, i: int) -> list[dict]:
    """The rows that layer `i` of `chart` draws."""
    return chart.layer[i].data.values


# ── residual_plot ──────────────────────────────────────────────────────────────


class TestResidualsPlot:
    def test_returns_layer_chart(self, es_reg, reg) -> None:
        chart = residual_plot(reg)
        assert isinstance(chart, alt.LayerChart)

    def test_spec_has_layer(self, es_reg, reg) -> None:
        spec = residual_plot(reg).to_dict()
        assert "layer" in spec

    def test_method_on_reg_result(self, es_reg, reg) -> None:
        chart = reg.residual_plot()
        assert chart is not None

    def test_custom_dimensions(self, es_reg, reg) -> None:
        chart = residual_plot(reg, width=300, height=200)
        spec = chart.to_dict()
        assert spec["width"] == 300
        assert spec["height"] == 200

    def test_footer_contains_residual(self, es_reg, reg) -> None:
        spec_str = str(residual_plot(reg).to_dict())
        assert "residual" in spec_str.lower()

    def test_accessible_from_top_level(self, es_reg, reg) -> None:
        chart = gd.residual_plot(reg)
        assert chart is not None

    def test_plots_the_standardized_residuals(self, reg) -> None:
        chart = residual_plot(reg)
        assert _marks(chart) == ["rule", "rule", "point"]
        fitted, z = _rstandard(reg)
        rows = _layer_rows(chart, 2)
        np.testing.assert_allclose([r["fitted"] for r in rows], fitted)
        np.testing.assert_allclose([r["std_resid"] for r in rows], z)

    def test_reference_lines(self, reg) -> None:
        chart = residual_plot(reg)
        assert [r["y"] for r in _layer_rows(chart, 0)] == [0.0]
        assert [r["y"] for r in _layer_rows(chart, 1)] == pytest.approx([-1.959964, 1.959964])


# ── qq_plot ───────────────────────────────────────────────────────────────────


class TestQQPlot:
    def test_returns_layer_chart(self, es_reg, reg) -> None:
        chart = qq_plot(reg)
        assert isinstance(chart, alt.LayerChart)

    def test_spec_has_layer(self, es_reg, reg) -> None:
        spec = qq_plot(reg).to_dict()
        assert "layer" in spec

    def test_method_on_reg_result(self, es_reg, reg) -> None:
        chart = reg.qq_plot()
        assert chart is not None

    def test_custom_dimensions(self, es_reg, reg) -> None:
        chart = qq_plot(reg, width=300, height=300)
        spec = chart.to_dict()
        assert spec["width"] == 300
        assert spec["height"] == 300

    def test_footer_contains_qq(self, es_reg, reg) -> None:
        spec_str = str(qq_plot(reg).to_dict())
        assert "Q-Q" in spec_str or "quantile" in spec_str.lower()

    def test_accessible_from_top_level(self, es_reg, reg) -> None:
        chart = gd.qq_plot(reg)
        assert chart is not None

    def test_plots_sorted_residuals_at_ppoints(self, reg) -> None:
        rows = _layer_rows(qq_plot(reg, envelope=False), 1)
        _, z = _rstandard(reg)
        np.testing.assert_allclose([r["observed"] for r in rows], np.sort(z))
        np.testing.assert_allclose([r["theoretical"] for r in rows], _normal_quantiles(_K))

    def test_envelope_layers(self, reg) -> None:
        assert _marks(qq_plot(reg)) == ["area", "line", "line", "line", "point"]
        assert _marks(qq_plot(reg, envelope=False)) == ["line", "point"]

    def test_envelope_is_seeded(self, reg) -> None:
        assert qq_plot(reg).to_dict() == qq_plot(reg, seed=23).to_dict()
        assert qq_plot(reg).to_dict() != qq_plot(reg, seed=24).to_dict()

    def test_envelope_bounds(self, reg) -> None:
        x, lb, ub = _qq_envelope(reg, 0.95, 4000, 23)
        np.testing.assert_allclose(x, _normal_quantiles(_K))
        assert np.all(np.diff(lb) > 0) and np.all(np.diff(ub) > 0)
        assert np.all(lb < ub)
        # The envelope is symmetric about 0 up to simulation error.
        np.testing.assert_allclose(lb, -ub[::-1], atol=0.1)
        narrow = _qq_envelope(reg, 0.5, 4000, 23)
        assert np.all(narrow[1] > lb) and np.all(narrow[2] < ub)

    def test_conf_level_defaults_to_the_fit(self, es_reg) -> None:
        reg90 = metareg(meta(es_reg, conf_level=0.9), {"year": _YEAR})
        assert qq_plot(reg90).to_dict() == qq_plot(reg90, conf_level=0.9).to_dict()
        assert qq_plot(reg90).to_dict() != qq_plot(reg90, conf_level=0.95).to_dict()

    @pytest.mark.parametrize("kwargs", [{"conf_level": 1.0}, {"conf_level": 0.0}, {"reps": 0}])
    def test_rejects_bad_envelope_arguments(self, reg, kwargs) -> None:
        with pytest.raises(ValueError, match=next(iter(kwargs))):
            qq_plot(reg, **kwargs)


def test_study_with_leverage_one() -> None:
    # A dummy for one BCG trial fits it exactly. As in metafor, its residual (rounding error) is
    # set to 0, and so is its standardized residual: rstandard()$z[1] is 0.
    bcg = gd.dat_bcg()
    es = gd.effect_size(bcg, measure="RR", ai="tpos", bi="tneg", ci="cpos", di="cneg")
    only_first = (np.arange(es.k) == 0).astype(float)
    reg = metareg(meta(es), {"ablat": bcg["ablat"], "first": only_first})
    _, z = _rstandard(reg)
    assert z[0] == 0.0
    # metafor's values, at its default REML convergence.
    assert z[1:3] == pytest.approx([-0.4652233, -0.5310208], abs=1e-5)


def test_drops_non_finite_residuals(reg, monkeypatch) -> None:
    fitted, z = _rstandard(reg)
    z[0] = np.nan
    monkeypatch.setattr("glassdelta._metareg._rstandard", lambda _: (fitted, z))
    assert len(_layer_rows(residual_plot(reg), 2)) == _K - 1
    assert len(_layer_rows(qq_plot(reg), 4)) == _K - 1


# ── Validation ─────────────────────────────────────────────────────────────────


def _without_design(reg) -> MetaRegResult:
    """A MetaRegResult built by hand from `reg`'s public fields, so without the design matrix."""
    fields = inspect.signature(MetaRegResult).parameters
    return MetaRegResult(**{name: getattr(reg, name) for name in fields if name[0] != "_"})


@pytest.mark.parametrize("plot", [residual_plot, qq_plot], ids=["residual", "qq"])
def test_needs_the_design_matrix(plot, es_reg, reg) -> None:
    with pytest.raises(ValueError, match=rf"{plot.__name__}\(\) needs the design matrix"):
        plot(_without_design(reg))


@pytest.mark.parametrize("plot", [residual_plot, qq_plot], ids=["residual", "qq"])
def test_needs_a_metareg_result(plot, es_reg) -> None:
    name = plot.__name__
    with pytest.raises(TypeError, match=rf"{name}\(\) needs a MetaRegResult.*got MetaResult"):
        plot(meta(es_reg))
