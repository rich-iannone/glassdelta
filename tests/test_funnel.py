"""Tests for funnel_plot (glassdelta._render._funnel) and egger_test (glassdelta._pubbias)."""

from __future__ import annotations

import altair as alt
import numpy as np
import pytest
from scipy.stats import norm
from scipy.stats import t as t_dist

from glassdelta._effect_sizes import EffectSizeResult
from glassdelta._models import meta
from glassdelta._pubbias import BeggResult, EggerResult, begg_test, egger_test
from glassdelta._render import funnel_plot

# ── Shared fixture ────────────────────────────────────────────────────────────

YI = np.array([0.1, 0.3, 0.5, 0.2, 0.4])
VI = np.array([0.01, 0.02, 0.015, 0.025, 0.012])
K = 5

YI6 = np.array([0.1, 0.3, 0.5, 0.2, 0.4, 0.6])
VI6 = np.array([0.01, 0.02, 0.015, 0.025, 0.012, 0.018])
K6 = 6


# dat.bcg (Colditz et al., 1994), log risk ratios as computed by metafor::escalc("RR").
_BCG_A = np.array([4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27], dtype=float)
_BCG_N1 = np.array(
    [123, 306, 231, 13598, 5069, 1541, 2545, 88391, 7499, 1716, 50634, 2498, 16913.0]
)
_BCG_C = np.array([11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29], dtype=float)
_BCG_N2 = np.array([139, 303, 220, 12867, 5808, 1451, 629, 88391, 7277, 1665, 27338, 2341, 17854.0])
BCG_YI = np.log((_BCG_A / _BCG_N1) / (_BCG_C / _BCG_N2))
BCG_VI = 1 / _BCG_A - 1 / _BCG_N1 + 1 / _BCG_C - 1 / _BCG_N2


def _bcg() -> EffectSizeResult:
    return EffectSizeResult(yi=BCG_YI.copy(), vi=BCG_VI.copy(), measure="RR")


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

    def test_default_is_rma_z_test(self) -> None:
        eg = egger_test(_es())
        assert eg.model == "rma"
        assert eg.method == "REML"
        assert eg.df is None
        assert eg.stat_label == "z"

    def test_lm_perfect_fit_is_nan(self) -> None:
        # Equal effects of 0 leave a slope and an SE of exactly 0: t and p are NA in metafor.
        es = EffectSizeResult(yi=np.zeros(3), vi=np.array([0.1, 0.2, 0.3]))
        eg = egger_test(es, model="lm")
        assert eg.bias == 0.0 and eg.se == 0.0
        assert np.isnan(eg.stat) and np.isnan(eg.pval)

    def test_lm_df_is_k_minus_2(self) -> None:
        eg = egger_test(_es(), model="lm")
        assert eg.df == K - 2
        assert eg.stat_label == f"t({K - 2})"

    def test_k2_raises(self) -> None:
        es2 = EffectSizeResult(yi=np.array([0.1, 0.3]), vi=np.array([0.01, 0.02]), measure="SMD")
        with pytest.raises(ValueError, match="k ≥ 3"):
            egger_test(es2)

    def test_bad_model_raises(self) -> None:
        with pytest.raises(ValueError, match="model"):
            egger_test(_es(), model="glm")

    def test_unsupported_method_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown method 'HS'"):
            egger_test(_es(), method="HS")

    def test_pval_in_range(self) -> None:
        eg = egger_test(_es())
        assert 0.0 <= eg.pval <= 1.0

    def test_stat_is_bias_over_se(self) -> None:
        eg = egger_test(_es())
        assert eg.stat == pytest.approx(eg.bias / eg.se, rel=1e-10)

    def test_rma_pval_matches_normal(self) -> None:
        eg = egger_test(_es())
        assert eg.pval == pytest.approx(float(2.0 * norm.sf(abs(eg.stat))), rel=1e-10)

    def test_lm_pval_matches_t_distribution(self) -> None:
        eg = egger_test(_es(), model="lm")
        expected = float(2.0 * t_dist.sf(abs(eg.stat), df=eg.df))
        assert eg.pval == pytest.approx(expected, rel=1e-10)

    def test_homogeneous_data_bias_zero(self) -> None:
        # Identical effects carry no small-study signal: the bias coefficient is exactly 0.
        yi = np.full(8, 0.3)
        vi = np.array([0.01, 0.02, 0.015, 0.025, 0.012, 0.018, 0.022, 0.014])
        es = EffectSizeResult(yi=yi, vi=vi, measure="SMD")
        for model in ("rma", "lm"):
            eg = egger_test(es, model=model)
            assert eg.bias == pytest.approx(0.0, abs=1e-10)
            assert eg.limit_estimate == pytest.approx(0.3, rel=1e-10)

    def test_lm_matches_classic_egger_regression(self) -> None:
        # Classic Egger (1997): OLS of y/se on 1/se; the *intercept* of that regression is the
        # bias term, and its SE uses the residual variance.
        sei = np.sqrt(BCG_VI)
        z = BCG_YI / sei
        X = np.column_stack([np.ones(len(z)), 1.0 / sei])
        beta = np.linalg.solve(X.T @ X, X.T @ z)
        resid = z - X @ beta
        df = len(z) - 2
        cov = (resid @ resid / df) * np.linalg.inv(X.T @ X)
        eg = egger_test(_bcg(), model="lm")
        assert eg.bias == pytest.approx(float(beta[0]), rel=1e-8)
        assert eg.se == pytest.approx(float(np.sqrt(cov[0, 0])), rel=1e-8)
        assert eg.limit_estimate == pytest.approx(float(beta[1]), rel=1e-8)
        assert eg.df == df

    def test_fe_has_same_coefficients_as_lm_but_unscaled_se(self) -> None:
        eg_lm = egger_test(_bcg(), model="lm")
        eg_fe = egger_test(_bcg(), method="FE")
        assert eg_fe.bias == pytest.approx(eg_lm.bias, rel=1e-10)
        assert eg_fe.tau2 == 0.0
        assert eg_fe.df is None
        assert eg_fe.se != pytest.approx(eg_lm.se, rel=1e-3)

    def test_rma_reml_tau2_is_residual_reml(self) -> None:
        # Brute-force REML for the model y ~ 1 + sei, evaluated on a fine grid.
        sei = np.sqrt(BCG_VI)
        X = np.column_stack([np.ones(len(sei)), sei])

        def neg_reml(t: float) -> float:
            w = 1.0 / (BCG_VI + t)
            A = (X.T * w) @ X
            b = np.linalg.solve(A, (X.T * w) @ BCG_YI)
            r = BCG_YI - X @ b
            return float(np.sum(np.log(BCG_VI + t)) + np.sum(w * r * r) + np.linalg.slogdet(A)[1])

        grid = np.linspace(0.0, 1.0, 100_001)
        t_grid = float(grid[np.argmin([neg_reml(t) for t in grid])])
        eg = egger_test(_bcg())
        assert eg.tau2 == pytest.approx(t_grid, abs=2e-5)

    def test_bcg_rma_reml_values(self) -> None:
        # dat.bcg, log RR, regtest(rma(yi, vi)) — mixed-effects model, REML, z-test.
        # Matches metafor 5.2-1; full coverage of this case is in tests/test_rparity.py.
        eg = egger_test(_bcg())
        assert eg.stat == pytest.approx(-0.8033, abs=5e-4)
        assert eg.pval == pytest.approx(0.4218, abs=5e-4)
        assert eg.limit_estimate == pytest.approx(-0.5104, abs=5e-4)

    def test_hartung_knapp_uses_t_and_scales_se(self) -> None:
        eg_z = egger_test(_bcg())
        eg_t = egger_test(_bcg(), hartung_knapp=True)
        assert eg_t.df == 11
        assert eg_t.bias == pytest.approx(eg_z.bias, rel=1e-10)
        assert eg_t.se != pytest.approx(eg_z.se, rel=1e-6)

    def test_limit_ci_contains_estimate(self) -> None:
        for kw in ({}, {"model": "lm"}, {"method": "DL"}, {"method": "PM"}, {"method": "ML"}):
            eg = egger_test(_bcg(), **kw)
            assert eg.limit_ci_low < eg.limit_estimate < eg.limit_ci_high

    @pytest.mark.parametrize("method", ["DL", "REML", "ML", "PM", "EB", "SJ"])
    def test_homogeneous_data_tau2_zero(self, method: str) -> None:
        yi = np.full(8, 0.3)
        vi = np.array([0.01, 0.02, 0.015, 0.025, 0.012, 0.018, 0.022, 0.014])
        es = EffectSizeResult(yi=yi, vi=vi, measure="SMD")
        assert egger_test(es, method=method).tau2 == 0.0

    def test_pm_tau2_solves_generalized_q(self) -> None:
        # PM: residual generalized Q equals its expectation k - p at the estimate.
        eg = egger_test(_bcg(), method="PM")
        X = np.column_stack([np.ones(len(BCG_YI)), np.sqrt(BCG_VI)])
        w = 1.0 / (BCG_VI + eg.tau2)
        beta = np.linalg.solve((X.T * w) @ X, (X.T * w) @ BCG_YI)
        q = float(np.sum(w * (BCG_YI - X @ beta) ** 2))
        assert q == pytest.approx(len(BCG_YI) - 2, abs=1e-8)

    def test_eb_equals_pm(self) -> None:
        assert egger_test(_bcg(), method="EB").tau2 == egger_test(_bcg(), method="PM").tau2

    def test_repr_contains_key_info(self) -> None:
        eg = egger_test(_es())
        r = repr(eg)
        assert f"k={K}" in r
        assert "bias=" in r
        assert "limit_estimate=" in r
        assert "p=" in r

    def test_accessible_from_top_level(self) -> None:
        import glassdelta as gd

        eg = gd.egger_test(_es())
        assert isinstance(eg, gd.EggerResult)

    def test_default_predictor_is_sei(self) -> None:
        eg = egger_test(_es())
        assert eg.predictor == "sei"
        assert "predictor='sei'" in repr(eg)

    @pytest.mark.parametrize(
        ("predictor", "column"),
        [
            ("vi", lambda vi, n: vi),
            ("ni", lambda vi, n: n),
            ("ninv", lambda vi, n: 1 / n),
            ("sqrtni", lambda vi, n: np.sqrt(n)),
            ("sqrtninv", lambda vi, n: 1 / np.sqrt(n)),
        ],
    )
    def test_predictor_is_the_regression_column(self, predictor: str, column) -> None:
        # Under FE the slope is the weighted least-squares slope of yi on the predictor.
        n = _BCG_N1 + _BCG_N2
        es = EffectSizeResult(yi=BCG_YI.copy(), vi=BCG_VI.copy(), measure="RR", ni=n)
        X = np.column_stack([np.ones(len(n)), column(BCG_VI, n)])
        w = 1.0 / BCG_VI
        beta = np.linalg.solve((X.T * w) @ X, (X.T * w) @ BCG_YI)
        eg = egger_test(es, predictor=predictor, method="FE")
        assert eg.predictor == predictor
        assert eg.bias == pytest.approx(float(beta[1]), rel=1e-8)
        if predictor in ("ni", "sqrtni"):
            assert np.isnan(eg.limit_estimate)
        else:
            assert eg.limit_estimate == pytest.approx(float(beta[0]), rel=1e-8)

    def test_ni_argument_overrides_es_ni(self) -> None:
        n = _BCG_N1 + _BCG_N2
        es = EffectSizeResult(yi=BCG_YI.copy(), vi=BCG_VI.copy(), measure="RR", ni=n)
        a = egger_test(es, predictor="ninv")
        b = egger_test(_bcg(), predictor="ninv", ni=list(n))
        assert a.bias == pytest.approx(b.bias, rel=1e-12)
        c = egger_test(es, predictor="ninv", ni=n * 2)
        assert c.bias == pytest.approx(2 * a.bias, rel=1e-8)

    def test_sample_size_predictor_without_ni_raises(self) -> None:
        with pytest.raises(ValueError, match="sample sizes"):
            egger_test(_bcg(), predictor="ni")

    def test_ni_wrong_length_raises(self) -> None:
        with pytest.raises(ValueError, match="one value per study"):
            egger_test(_bcg(), predictor="ni", ni=[10, 20])

    def test_unknown_predictor_raises(self) -> None:
        with pytest.raises(ValueError, match="predictor"):
            egger_test(_es(), predictor="sqrtvi")

    def test_constant_predictor_raises(self) -> None:
        es = EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure="SMD", ni=np.full(K, 50.0))
        with pytest.raises(ValueError, match="constant"):
            egger_test(es, predictor="ni")

    def test_effect_size_supplies_ni(self) -> None:
        import pandas as pd

        import glassdelta as gd

        df = pd.DataFrame({"a": _BCG_A, "b": _BCG_N1 - _BCG_A, "c": _BCG_C, "d": _BCG_N2 - _BCG_C})
        es = gd.effect_size(df, measure="RR", ai="a", bi="b", ci="c", di="d")
        np.testing.assert_array_equal(es.ni, _BCG_N1 + _BCG_N2)
        assert egger_test(es, predictor="sqrtninv").predictor == "sqrtninv"


class TestEggerTestMethod:
    @pytest.mark.parametrize("method", ["FE", "DL", "REML"])
    @pytest.mark.parametrize("hk", [False, True])
    def test_inherits_settings(self, method: str, hk: bool) -> None:
        m = meta(_bcg(), method=method, hartung_knapp=hk, conf_level=0.9)
        eg = m.egger_test()
        ref = egger_test(_bcg(), method=method, hartung_knapp=hk, conf_level=0.9)
        assert eg.method == ref.method
        assert eg.conf_level == 0.9
        assert eg.df == ref.df
        assert eg.stat == pytest.approx(ref.stat, rel=1e-12)
        assert eg.limit_ci_low == pytest.approx(ref.limit_ci_low, rel=1e-12)

    def test_lm_and_predictor_pass_through(self) -> None:
        m = meta(_bcg())
        assert m.egger_test(model="lm").model == "lm"
        n = _BCG_N1 + _BCG_N2
        eg = m.egger_test(predictor="ni", ni=n)
        assert eg.bias == pytest.approx(egger_test(_bcg(), predictor="ni", ni=n).bias)

    def test_function_takes_meta_result(self) -> None:
        # As metafor's regtest() on a fitted model.
        m = meta(_bcg(), method="DL", hartung_knapp=True, conf_level=0.9)
        eg = egger_test(m)
        assert (eg.method, eg.df, eg.conf_level) == ("DL", 11, 0.9)
        assert eg.stat == m.egger_test().stat
        assert eg.stat == egger_test(_bcg(), method="DL", hartung_knapp=True).stat

    def test_explicit_settings_override_the_fit(self) -> None:
        eg = egger_test(
            meta(_bcg(), method="DL", hartung_knapp=True), method="REML", hartung_knapp=False
        )
        ref = egger_test(_bcg())
        assert (eg.method, eg.df) == ("REML", None)
        assert eg.stat == pytest.approx(ref.stat, rel=1e-12)

    def test_rejects_other_input(self) -> None:
        with pytest.raises(TypeError, match="EffectSizeResult or a MetaResult; got list"):
            egger_test([0.1, 0.2, 0.3])  # type: ignore[arg-type]


# ── funnel_plot ───────────────────────────────────────────────────────────────


class TestFunnelPlotBasic:
    def test_returns_layer_chart(self) -> None:
        es = _es()
        chart = funnel_plot(_result(es))
        assert isinstance(chart, alt.LayerChart)

    def test_method_on_meta_result(self) -> None:
        es = _es()
        chart = _result(es).funnel()
        assert chart is not None

    def test_chart_has_spec(self) -> None:
        es = _es()
        spec = funnel_plot(_result(es)).to_dict()
        assert "layer" in spec

    def test_egger_footer_in_spec(self) -> None:
        es = _es()
        spec_str = str(funnel_plot(_result(es)).to_dict())
        assert "Egger" in spec_str

    def test_k2_footer_message(self) -> None:
        es2 = EffectSizeResult(yi=np.array([0.2, 0.4]), vi=np.array([0.01, 0.02]), measure="SMD")
        result = meta(es2)
        spec_str = str(funnel_plot(result).to_dict())
        assert "k = 2" in spec_str


class TestFunnelPlotBackTransform:
    def test_default_no_back_transform_for_or(self) -> None:
        es_or = EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure="OR")
        result = _result(es_or)
        spec_str = str(funnel_plot(result).to_dict())
        assert "Log Odds Ratio" in spec_str

    def test_explicit_back_transform_for_or(self) -> None:
        es_or = EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure="OR")
        result = _result(es_or)
        spec_str = str(funnel_plot(result, back_transform=True).to_dict())
        assert "Odds Ratio" in spec_str

    def test_custom_x_label(self) -> None:
        es = _es()
        spec_str = str(funnel_plot(_result(es), x_label="Custom").to_dict())
        assert "Custom" in spec_str


class TestFunnelPlotWidth:
    def test_custom_width_accepted(self) -> None:
        es = _es()
        chart = funnel_plot(_result(es), width=400)
        assert chart is not None

    def test_wide_width_accepted(self) -> None:
        es = _es()
        chart = funnel_plot(_result(es), width=700)
        assert chart is not None


class TestFunnelPlotMethods:
    @pytest.mark.parametrize("method", ["FE", "DL", "REML", "ML", "PM", "EB", "SJ"])
    def test_all_methods_render(self, method: str) -> None:
        es = _es()
        result = meta(es, method=method)
        chart = funnel_plot(result)
        assert chart is not None

    @pytest.mark.parametrize("measure", ["SMD", "MD", "OR", "RR", "COR", "PLO", "IRR"])
    def test_all_measures_render(self, measure: str) -> None:
        es = EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure=measure)
        result = meta(es, method="REML")
        chart = funnel_plot(result)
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
        assert 0.0 <= bg.pval <= 1.0

    def test_z_is_float(self) -> None:
        bg = begg_test(_es6())
        assert isinstance(bg.zval, float)

    def test_symmetric_data_tau_near_zero(self) -> None:
        # Slight symmetric perturbation around 0.3 so there are no ties in z_std
        yi = np.array([0.30, 0.29, 0.31, 0.30, 0.29, 0.31, 0.30, 0.30])
        vi = np.array([0.01, 0.02, 0.015, 0.025, 0.012, 0.018, 0.022, 0.014])
        es = EffectSizeResult(yi=yi, vi=vi, measure="SMD")
        bg = begg_test(es)
        assert abs(bg.tau) < 0.5

    def test_k1_raises_value_error(self) -> None:
        es1 = EffectSizeResult(yi=np.array([0.1]), vi=np.array([0.01]), measure="SMD")
        with pytest.raises(ValueError, match="k ≥ 2"):
            begg_test(es1)

    def test_k2_as_metafor(self) -> None:
        # metafor's ranktest() gives tau = ±1 and the exact p-value 1 for two studies.
        es2 = EffectSizeResult(yi=np.array([-0.3, 0.4]), vi=np.array([0.05, 0.02]), measure="SMD")
        bg = begg_test(es2)
        assert (bg.tau, bg.pval, bg.k) == (pytest.approx(-1.0), pytest.approx(1.0), 2)

    def test_exact_without_ties_and_normal_with_ties(self) -> None:
        # As R's cor.test(exact = TRUE): exact for 40 untied studies (scipy's "auto" would use
        # the normal approximation above 33), tie-corrected normal approximation otherwise.
        from scipy.stats import kendalltau

        rng = np.random.default_rng(23)
        yi, vi = rng.normal(0, 0.3, 40), rng.uniform(0.01, 0.1, 40)
        bg = begg_test(EffectSizeResult(yi=yi, vi=vi, measure="SMD"))
        w = 1 / vi
        zs = (yi - np.sum(w * yi) / w.sum()) / np.sqrt(vi - 1 / w.sum())
        assert bg.pval == pytest.approx(kendalltau(zs, vi, method="exact").pvalue)
        vi_tied = np.round(vi, 2)
        bg = begg_test(EffectSizeResult(yi=yi, vi=vi_tied, measure="SMD"))
        w = 1 / vi_tied
        zs = (yi - np.sum(w * yi) / w.sum()) / np.sqrt(vi_tied - 1 / w.sum())
        assert bg.pval == pytest.approx(kendalltau(zs, vi_tied, method="asymptotic").pvalue)

    def test_accessible_from_top_level(self) -> None:
        import glassdelta as gd

        bg = gd.begg_test(_es6())
        assert isinstance(bg, gd.BeggResult)

    def test_takes_meta_result(self) -> None:
        # As metafor's ranktest() on a fitted model: the studies, whatever the τ² method.
        bg = begg_test(meta(_bcg(), method="DL"))
        ref = begg_test(_bcg())
        assert (bg.tau, bg.pval, bg.k) == (ref.tau, ref.pval, ref.k)
        assert meta(_bcg()).begg_test().tau == ref.tau

    def test_rejects_other_input(self) -> None:
        with pytest.raises(TypeError, match="EffectSizeResult or a MetaResult"):
            begg_test([0.1, 0.2, 0.3])  # type: ignore[arg-type]

    def test_repr_contains_begg_result(self) -> None:
        bg = begg_test(_es6())
        assert "BeggResult" in repr(bg)

    def test_repr_contains_tau(self) -> None:
        bg = begg_test(_es6())
        assert "tau" in repr(bg)

    def test_repr_contains_pvalue(self) -> None:
        bg = begg_test(_es6())
        r = repr(bg)
        assert "pval" in r or "p=" in r

    @pytest.mark.parametrize("method", ["FE", "DL", "REML", "ML", "PM", "EB"])
    def test_all_re_methods_es_passes_begg_test(self, method: str) -> None:
        es = _es6()
        bg = begg_test(es)
        assert isinstance(bg, BeggResult)

    def test_pvalue_always_in_0_1(self) -> None:
        for _ in range(3):
            bg = begg_test(_es6())
            assert 0.0 <= bg.pval <= 1.0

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
    def test_no_contours_by_default(self) -> None:
        # As metafor's funnel(), which draws contours only when given `level=`.
        result = meta(_es6())
        assert funnel_plot(result).to_dict() == funnel_plot(result, add_contours=False).to_dict()
        assert result.funnel().to_dict() == funnel_plot(result).to_dict()

    def test_add_contours_true_differs_from_false(self) -> None:
        es = _es6()
        result = meta(es)
        spec_true = str(funnel_plot(result, add_contours=True).to_dict())
        spec_false = str(funnel_plot(result, add_contours=False).to_dict())
        assert spec_true != spec_false

    def test_add_contours_false_produces_valid_chart(self) -> None:
        es = _es6()
        result = meta(es)
        chart = funnel_plot(result, add_contours=False)
        assert isinstance(chart, alt.LayerChart)

    def test_contours_spec_has_more_stroke_dash(self) -> None:
        es = _es6()
        result = meta(es)
        spec_true = str(funnel_plot(result, add_contours=True).to_dict())
        spec_false = str(funnel_plot(result, add_contours=False).to_dict())
        assert spec_true.count("strokeDash") > spec_false.count("strokeDash")

    def test_meta_result_funnel_add_contours_true(self) -> None:
        es = _es6()
        result = meta(es)
        chart = result.funnel(add_contours=True)
        assert chart is not None

    def test_meta_result_funnel_add_contours_false(self) -> None:
        es = _es6()
        result = meta(es)
        chart = result.funnel(add_contours=False)
        assert chart is not None

    def test_footer_contains_begg_when_k_gte_3(self) -> None:
        es = _es6()
        result = meta(es)
        spec_str = str(funnel_plot(result).to_dict())
        assert "Begg" in spec_str

    def test_footer_contains_egger_when_k_gte_3(self) -> None:
        es = _es6()
        result = meta(es)
        spec_str = str(funnel_plot(result).to_dict())
        assert "Egger" in spec_str

    def test_add_contours_does_not_break_back_transform(self) -> None:
        es_or = EffectSizeResult(yi=YI6.copy(), vi=VI6.copy(), measure="OR")
        result = meta(es_or)
        spec_str = str(funnel_plot(result, add_contours=True, back_transform=True).to_dict())
        assert "Odds Ratio" in spec_str
