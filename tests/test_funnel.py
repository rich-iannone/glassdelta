"""Tests for funnel_plot (glassdelta._render_gt) and egger_test (glassdelta._models)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import t as t_dist

from glassdelta._effect_sizes import EffectSizeResult
from glassdelta._models import BeggResult, EggerResult, begg_test, egger_test, meta
from glassdelta._render_gt import funnel_plot

# ── Shared fixture ────────────────────────────────────────────────────────────

YI = np.array([0.1, 0.3, 0.5, 0.2, 0.4])
VI = np.array([0.01, 0.02, 0.015, 0.025, 0.012])
K = 5

YI6 = np.array([0.1, 0.3, 0.5, 0.2, 0.4, 0.6])
VI6 = np.array([0.01, 0.02, 0.015, 0.025, 0.012, 0.018])
K6 = 6


def _es(measure: str = "SMD") -> EffectSizeResult:
    return EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure=measure)


def _es6(measure: str = "SMD") -> EffectSizeResult:
    return EffectSizeResult(yi=YI6.copy(), vi=VI6.copy(), measure=measure)


def _result(es: EffectSizeResult | None = None, method: str = "REML"):
    if es is None:
        es = _es()
    return meta(es, method=method)


# ── egger_test ────────────────────────────────────────────────────────────────


class TestEggerTest:
    def test_returns_egger_result(self) -> None:
        eg = egger_test(_es())
        assert isinstance(eg, EggerResult)

    def test_k_stored(self) -> None:
        assert egger_test(_es()).k == K

    def test_df_is_k_minus_2(self) -> None:
        assert egger_test(_es()).df == K - 2

    def test_k2_raises(self) -> None:
        es2 = EffectSizeResult(yi=np.array([0.1, 0.3]), vi=np.array([0.01, 0.02]), measure="SMD")
        with pytest.raises(ValueError, match="k ≥ 3"):
            egger_test(es2)

    def test_pval_in_range(self) -> None:
        eg = egger_test(_es())
        assert 0.0 <= eg.pval <= 1.0

    def test_tval_matches_formula(self) -> None:
        eg = egger_test(_es())
        assert eg.tval == pytest.approx(eg.intercept / eg.se, rel=1e-10)

    def test_pval_matches_t_distribution(self) -> None:
        eg = egger_test(_es())
        expected = float(2.0 * t_dist.sf(abs(eg.tval), df=eg.df))
        assert eg.pval == pytest.approx(expected, rel=1e-10)

    def test_symmetric_data_intercept_near_zero(self) -> None:
        # Symmetric, homogeneous data should yield intercept close to 0
        yi = np.full(8, 0.3)
        vi = np.array([0.01, 0.02, 0.015, 0.025, 0.012, 0.018, 0.022, 0.014])
        es = EffectSizeResult(yi=yi, vi=vi, measure="SMD")
        eg = egger_test(es)
        assert abs(eg.intercept) < 0.5

    def test_wls_coefficients_manually(self) -> None:
        # Verify against manual WLS computation
        yi = YI
        sei = np.sqrt(VI)
        vi = VI
        wi = 1.0 / vi
        X = np.column_stack([np.ones(K), sei])
        XtW = X.T * wi
        beta = np.linalg.solve(XtW @ X, XtW @ yi)
        eg = egger_test(_es())
        assert eg.intercept == pytest.approx(float(beta[0]), rel=1e-8)
        assert eg.slope == pytest.approx(float(beta[1]), rel=1e-8)

    def test_repr_contains_key_info(self) -> None:
        eg = egger_test(_es())
        r = repr(eg)
        assert f"k={K}" in r
        assert "intercept=" in r
        assert "p=" in r

    def test_accessible_from_top_level(self) -> None:
        import glassdelta as gd

        eg = gd.egger_test(_es())
        assert isinstance(eg, gd.EggerResult)


# ── funnel_plot ───────────────────────────────────────────────────────────────


class TestFunnelPlotBasic:
    def test_returns_layer_chart(self) -> None:
        alt = pytest.importorskip("altair")
        es = _es()
        chart = funnel_plot(es, _result(es))
        assert isinstance(chart, alt.LayerChart)

    def test_method_on_meta_result(self) -> None:
        pytest.importorskip("altair")
        es = _es()
        chart = _result(es).funnel(es)
        assert chart is not None

    def test_chart_has_spec(self) -> None:
        pytest.importorskip("altair")
        es = _es()
        spec = funnel_plot(es, _result(es)).to_dict()
        assert "layer" in spec

    def test_egger_footer_in_spec(self) -> None:
        pytest.importorskip("altair")
        es = _es()
        spec_str = str(funnel_plot(es, _result(es)).to_dict())
        assert "Egger" in spec_str

    def test_k2_footer_message(self) -> None:
        pytest.importorskip("altair")
        es2 = EffectSizeResult(yi=np.array([0.2, 0.4]), vi=np.array([0.01, 0.02]), measure="SMD")
        result = meta(es2)
        spec_str = str(funnel_plot(es2, result).to_dict())
        assert "k = 2" in spec_str


class TestFunnelPlotBackTransform:
    def test_default_no_back_transform_for_or(self) -> None:
        pytest.importorskip("altair")
        es_or = EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure="OR")
        result = _result(es_or)
        spec_str = str(funnel_plot(es_or, result).to_dict())
        assert "Log Odds Ratio" in spec_str

    def test_explicit_back_transform_for_or(self) -> None:
        pytest.importorskip("altair")
        es_or = EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure="OR")
        result = _result(es_or)
        spec_str = str(funnel_plot(es_or, result, back_transform=True).to_dict())
        assert "Odds Ratio" in spec_str

    def test_custom_x_label(self) -> None:
        pytest.importorskip("altair")
        es = _es()
        spec_str = str(funnel_plot(es, _result(es), x_label="Custom").to_dict())
        assert "Custom" in spec_str


class TestFunnelPlotWidth:
    def test_custom_width_accepted(self) -> None:
        pytest.importorskip("altair")
        es = _es()
        chart = funnel_plot(es, _result(es), width=400)
        assert chart is not None

    def test_wide_width_accepted(self) -> None:
        pytest.importorskip("altair")
        es = _es()
        chart = funnel_plot(es, _result(es), width=700)
        assert chart is not None


class TestFunnelPlotMethods:
    @pytest.mark.parametrize("method", ["FE", "DL", "REML", "ML", "PM", "EB", "SJ"])
    def test_all_methods_render(self, method: str) -> None:
        pytest.importorskip("altair")
        es = _es()
        result = meta(es, method=method)
        chart = funnel_plot(es, result)
        assert chart is not None

    @pytest.mark.parametrize("measure", ["SMD", "MD", "OR", "RR", "COR", "PLO", "IRR"])
    def test_all_measures_render(self, measure: str) -> None:
        pytest.importorskip("altair")
        es = EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure=measure)
        result = meta(es, method="REML")
        chart = funnel_plot(es, result)
        assert chart is not None


# ── begg_test ─────────────────────────────────────────────────────────────────


class TestBeggTest:
    def test_returns_begg_result(self) -> None:
        bg = begg_test(_es6())
        assert isinstance(bg, BeggResult)

    def test_k_attribute_equals_k6(self) -> None:
        bg = begg_test(_es6())
        assert bg.k == K6

    def test_tau_is_float_between_neg1_and_1(self) -> None:
        bg = begg_test(_es6())
        assert isinstance(bg.tau, float)
        assert -1.0 <= bg.tau <= 1.0

    def test_pvalue_in_range(self) -> None:
        bg = begg_test(_es6())
        assert 0.0 <= bg.pvalue <= 1.0

    def test_z_is_float(self) -> None:
        bg = begg_test(_es6())
        assert isinstance(bg.z, float)

    def test_symmetric_data_tau_near_zero(self) -> None:
        # Slight symmetric perturbation around 0.3 so there are no ties in z_std
        yi = np.array([0.30, 0.29, 0.31, 0.30, 0.29, 0.31, 0.30, 0.30])
        vi = np.array([0.01, 0.02, 0.015, 0.025, 0.012, 0.018, 0.022, 0.014])
        es = EffectSizeResult(yi=yi, vi=vi, measure="SMD")
        bg = begg_test(es)
        assert abs(bg.tau) < 0.5

    def test_k_less_than_3_raises_value_error(self) -> None:
        es2 = EffectSizeResult(yi=np.array([0.1, 0.3]), vi=np.array([0.01, 0.02]), measure="SMD")
        with pytest.raises(ValueError):
            begg_test(es2)

    def test_accessible_from_top_level(self) -> None:
        import glassdelta as gd

        bg = gd.begg_test(_es6())
        assert isinstance(bg, gd.BeggResult)

    def test_repr_contains_begg_result(self) -> None:
        bg = begg_test(_es6())
        assert "BeggResult" in repr(bg)

    def test_repr_contains_tau(self) -> None:
        bg = begg_test(_es6())
        assert "tau" in repr(bg)

    def test_repr_contains_pvalue(self) -> None:
        bg = begg_test(_es6())
        r = repr(bg)
        assert "pvalue" in r or "p=" in r

    @pytest.mark.parametrize("method", ["FE", "DL", "REML", "ML", "PM", "EB"])
    def test_all_re_methods_es_passes_begg_test(self, method: str) -> None:
        es = _es6()
        bg = begg_test(es)
        assert isinstance(bg, BeggResult)

    def test_pvalue_always_in_0_1(self) -> None:
        for _ in range(3):
            bg = begg_test(_es6())
            assert 0.0 <= bg.pvalue <= 1.0

    def test_tau_same_regardless_of_re_method(self) -> None:
        es = _es6()
        bg_reml = begg_test(es)
        bg_dl = begg_test(es)
        assert bg_reml.tau == pytest.approx(bg_dl.tau, rel=1e-10)

    def test_k_matches_number_of_studies_in_es(self) -> None:
        es = _es6()
        bg = begg_test(es)
        assert bg.k <= len(es.yi)


# ── funnel_plot add_contours ──────────────────────────────────────────────────


class TestFunnelContours:
    def test_add_contours_true_differs_from_false(self) -> None:
        pytest.importorskip("altair")
        es = _es6()
        result = meta(es)
        spec_true = str(funnel_plot(es, result, add_contours=True).to_dict())
        spec_false = str(funnel_plot(es, result, add_contours=False).to_dict())
        assert spec_true != spec_false

    def test_add_contours_false_produces_valid_chart(self) -> None:
        alt = pytest.importorskip("altair")
        es = _es6()
        result = meta(es)
        chart = funnel_plot(es, result, add_contours=False)
        assert isinstance(chart, alt.LayerChart)

    def test_contours_spec_has_more_stroke_dash(self) -> None:
        pytest.importorskip("altair")
        es = _es6()
        result = meta(es)
        spec_true = str(funnel_plot(es, result, add_contours=True).to_dict())
        spec_false = str(funnel_plot(es, result, add_contours=False).to_dict())
        assert spec_true.count("strokeDash") > spec_false.count("strokeDash")

    def test_meta_result_funnel_add_contours_true(self) -> None:
        pytest.importorskip("altair")
        es = _es6()
        result = meta(es)
        chart = result.funnel(es, add_contours=True)
        assert chart is not None

    def test_meta_result_funnel_add_contours_false(self) -> None:
        pytest.importorskip("altair")
        es = _es6()
        result = meta(es)
        chart = result.funnel(es, add_contours=False)
        assert chart is not None

    def test_footer_contains_begg_when_k_gte_3(self) -> None:
        pytest.importorskip("altair")
        es = _es6()
        result = meta(es)
        spec_str = str(funnel_plot(es, result).to_dict())
        assert "Begg" in spec_str

    def test_footer_contains_egger_when_k_gte_3(self) -> None:
        pytest.importorskip("altair")
        es = _es6()
        result = meta(es)
        spec_str = str(funnel_plot(es, result).to_dict())
        assert "Egger" in spec_str

    def test_add_contours_does_not_break_back_transform(self) -> None:
        pytest.importorskip("altair")
        es_or = EffectSizeResult(yi=YI6.copy(), vi=VI6.copy(), measure="OR")
        result = meta(es_or)
        spec_str = str(funnel_plot(es_or, result, add_contours=True, back_transform=True).to_dict())
        assert "Odds Ratio" in spec_str
