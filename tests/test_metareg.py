"""Tests for metareg() and MetaRegResult (glassdelta._models / _render_gt)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import chi2, f, norm, t

from glassdelta._effect_sizes import EffectSizeResult
from glassdelta._models import MetaRegResult, meta, metareg
from glassdelta._render_gt import metareg_plot

# ── Shared fixtures ───────────────────────────────────────────────────────────

YI = np.array([0.1, 0.3, 0.5, 0.2, 0.4, 0.6])
VI = np.array([0.01, 0.02, 0.015, 0.025, 0.012, 0.018])
X_MOD = np.array([1.0, 2.0, 3.0, 1.5, 2.5, 3.5])
CATS = ["A", "A", "B", "B", "C", "C"]
K = 6


def _es(measure: str = "SMD") -> EffectSizeResult:
    return EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure=measure)


def _result(es: EffectSizeResult | None = None, method: str = "REML"):
    if es is None:
        es = _es()
    return meta(es, method=method)


def _mr(method: str = "REML") -> MetaRegResult:
    es = _es()
    m = _result(es, method=method)
    return metareg(es, m, {"x": X_MOD})


# ── metareg() ─────────────────────────────────────────────────────────────────


class TestMetareg:
    def test_returns_metareg_result(self) -> None:
        assert isinstance(_mr(), MetaRegResult)

    def test_predictor_names_contains_intercept(self) -> None:
        assert "intercept" in _mr().predictor_names

    def test_predictor_names_contains_moderator(self) -> None:
        assert "x" in _mr().predictor_names

    def test_predictor_names_order(self) -> None:
        mr = _mr()
        assert mr.predictor_names[0] == "intercept"
        assert mr.predictor_names[1] == "x"

    def test_k_matches_input(self) -> None:
        assert _mr().k == K

    def test_p_equals_intercept_plus_predictors(self) -> None:
        # 1 moderator + intercept → p = 2
        assert _mr().p == 2

    def test_tau2_nonnegative(self) -> None:
        assert _mr().tau2 >= 0.0

    def test_r2_in_unit_interval(self) -> None:
        mr = _mr()
        assert 0.0 <= mr.r2 <= 1.0

    def test_q_model_df_equals_p_minus_1(self) -> None:
        mr = _mr()
        assert mr.q_model_df == mr.p - 1

    def test_q_model_pvalue_in_range(self) -> None:
        assert 0.0 <= _mr().q_model_pvalue <= 1.0

    def test_q_residual_df_equals_k_minus_p(self) -> None:
        mr = _mr()
        assert mr.q_residual_df == mr.k - mr.p

    def test_q_residual_pvalue_in_range(self) -> None:
        assert 0.0 <= _mr().q_residual_pvalue <= 1.0

    def test_coef_keys_match_predictor_names(self) -> None:
        mr = _mr()
        assert set(mr.coef.keys()) == set(mr.predictor_names)

    def test_se_keys_match_predictor_names(self) -> None:
        mr = _mr()
        assert set(mr.se.keys()) == set(mr.predictor_names)

    def test_stat_keys_match_predictor_names(self) -> None:
        mr = _mr()
        assert set(mr.stat.keys()) == set(mr.predictor_names)

    def test_pval_keys_match_predictor_names(self) -> None:
        mr = _mr()
        assert set(mr.pval.keys()) == set(mr.predictor_names)

    def test_pval_in_unit_interval(self) -> None:
        mr = _mr()
        for name in mr.predictor_names:
            assert 0.0 <= mr.pval[name] <= 1.0

    def test_se_positive(self) -> None:
        mr = _mr()
        for name in mr.predictor_names:
            assert mr.se[name] > 0.0

    def test_ci_straddles_coef(self) -> None:
        mr = _mr()
        for name in mr.predictor_names:
            assert mr.ci_low[name] < mr.coef[name] < mr.ci_high[name]

    def test_wls_formula_matches_manual(self) -> None:
        es = _es()
        m = _result(es)
        mr = metareg(es, m, {"x": X_MOD})

        tau2 = mr.tau2
        wi = 1.0 / (VI + tau2)
        X = np.column_stack([np.ones(K), X_MOD])
        XtW = X.T * wi
        beta_manual = np.linalg.solve(XtW @ X, XtW @ YI)

        assert mr.coef["intercept"] == pytest.approx(float(beta_manual[0]), rel=1e-8)
        assert mr.coef["x"] == pytest.approx(float(beta_manual[1]), rel=1e-8)

    def test_z_tests_by_default(self) -> None:
        mr = _mr()
        assert mr.df is None
        assert mr.hartung_knapp is False
        z = norm.ppf(0.975)
        for name in mr.predictor_names:
            assert mr.stat[name] == pytest.approx(mr.coef[name] / mr.se[name], rel=1e-14)
            assert mr.pval[name] == pytest.approx(2 * norm.sf(abs(mr.stat[name])), rel=1e-12)
            assert mr.ci_high[name] == pytest.approx(mr.coef[name] + z * mr.se[name], rel=1e-14)
        assert mr.q_model == pytest.approx(mr.stat["x"] ** 2, rel=1e-12)
        assert mr.q_model_pvalue == pytest.approx(chi2.sf(mr.q_model, 1), rel=1e-12)

    @pytest.mark.parametrize("method", ["REML", "FE"])
    def test_hartung_knapp(self, method: str) -> None:
        # YI is exactly linear in X_MOD, so add residuals.
        yi = YI + np.array([0.05, -0.03, 0.02, -0.04, 0.01, 0.03])
        es = EffectSizeResult(yi=yi, vi=VI.copy(), measure="SMD")
        plain = metareg(es, meta(es, method=method), {"x": X_MOD})
        mr = metareg(es, meta(es, method=method, hartung_knapp=True), {"x": X_MOD})
        assert mr.hartung_knapp is True
        assert mr.df == K - 2
        assert mr.coef == plain.coef
        # The covariance is scaled by the weighted RSS / (k − p); for FE that RSS is Q_E.
        X = np.column_stack([np.ones(K), X_MOD])
        resid = yi - X @ np.array([mr.coef["intercept"], mr.coef["x"]])
        s2w = float(np.sum(resid**2 / (VI + mr.tau2))) / (K - 2)
        if method == "FE":
            assert s2w * (K - 2) == pytest.approx(mr.q_residual, rel=1e-12)
        crit = t.ppf(0.975, K - 2)
        for name in mr.predictor_names:
            assert mr.se[name] == pytest.approx(plain.se[name] * np.sqrt(s2w), rel=1e-12)
            assert mr.pval[name] == pytest.approx(2 * t.sf(abs(mr.stat[name]), K - 2), rel=1e-12)
            assert mr.ci_low[name] == pytest.approx(mr.coef[name] - crit * mr.se[name], rel=1e-12)
        assert mr.q_model == pytest.approx(mr.stat["x"] ** 2, rel=1e-12)  # F(1, k − p)
        assert mr.q_model_pvalue == pytest.approx(f.sf(mr.q_model, 1, K - 2), rel=1e-12)
        assert mr.q_model_pvalue == pytest.approx(mr.pval["x"], rel=1e-12)

    def test_hartung_knapp_zero_residuals(self) -> None:
        es = _es()  # YI = 0.2 · X_MOD − 0.1 exactly
        mr = metareg(es, meta(es, method="FE", hartung_knapp=True), {"x": X_MOD})
        assert mr.se["x"] == 0.0
        assert mr.pval["x"] == 0.0
        assert np.isnan(mr.q_model) and np.isnan(mr.q_model_pvalue)

    @pytest.mark.parametrize("method", ["DL", "REML", "ML", "PM", "SJ"])
    def test_tau2_uses_result_method(self, method: str) -> None:
        from glassdelta._models import _tau2_mixed

        es = _es()
        mr = metareg(es, meta(es, method=method), {"x": X_MOD})
        X = np.column_stack([np.ones(K), X_MOD])
        assert mr.tau2 == _tau2_mixed(YI, VI, X, method)

    def test_r2_against_intercept_only_tau2(self) -> None:
        es = EffectSizeResult(yi=YI + 0.3 * X_MOD**2, vi=VI.copy(), measure="SMD")
        m = meta(es, method="DL")
        mr = metareg(es, m, {"x": X_MOD})
        assert m.tau2 > mr.tau2 > 0
        assert mr.r2 == pytest.approx((m.tau2 - mr.tau2) / m.tau2, rel=1e-12)

    def test_fe_r2_is_adjusted_r2(self) -> None:
        es = _es()
        m = meta(es, method="FE")
        mr = metareg(es, m, {"x": X_MOD})
        expected = 1 - (mr.q_residual / (K - 2)) / (m.q / (K - 1))
        assert mr.r2 == pytest.approx(max(0.0, expected), rel=1e-12)

    def test_residual_heterogeneity_uses_fe_weights(self) -> None:
        mr = _mr()
        X = np.column_stack([np.ones(K), X_MOD])
        w = 1.0 / VI
        beta = np.linalg.solve((X.T * w) @ X, (X.T * w) @ YI)
        assert mr.q_residual == pytest.approx(float(np.sum(w * (YI - X @ beta) ** 2)), rel=1e-12)

    def test_i2_h2(self) -> None:
        es = EffectSizeResult(yi=YI + 0.3 * X_MOD**2, vi=VI.copy(), measure="SMD")
        mr = metareg(es, meta(es), {"x": X_MOD})
        X = np.column_stack([np.ones(K), X_MOD])
        W = np.diag(1.0 / VI)
        P = W - W @ X @ np.linalg.inv(X.T @ W @ X) @ X.T @ W
        vt = (K - 2) / np.trace(P)
        assert mr.i2 == pytest.approx(100 * mr.tau2 / (vt + mr.tau2), rel=1e-12)
        assert mr.h2 == pytest.approx(mr.tau2 / vt + 1, rel=1e-12)
        fe = metareg(es, meta(es, method="FE"), {"x": X_MOD})
        assert fe.h2 == pytest.approx(fe.q_residual / (K - 2), rel=1e-12)
        assert fe.i2 == pytest.approx(100 * (fe.q_residual - (K - 2)) / fe.q_residual, rel=1e-12)

    def test_es_must_match_result(self) -> None:
        es = _es()
        m = meta(EffectSizeResult(yi=YI[:4], vi=VI[:4], measure="SMD"))
        with pytest.raises(ValueError, match="fitted to"):
            metareg(es, m, {"x": X_MOD})

    def test_too_few_studies_raises_value_error(self) -> None:
        # k=2, p=3 (intercept + 2 moderators) → should raise
        yi_small = np.array([0.1, 0.3])
        vi_small = np.array([0.01, 0.02])
        es = EffectSizeResult(yi=yi_small, vi=vi_small, measure="SMD")
        m = meta(es)
        with pytest.raises(ValueError, match="k > p"):
            metareg(es, m, {"x": np.array([1.0, 2.0]), "z": np.array([0.5, 1.5])})

    def test_numeric_moderator_as_list(self) -> None:
        es = _es()
        m = _result(es)
        mr = metareg(es, m, {"x": list(X_MOD)})
        assert isinstance(mr, MetaRegResult)
        assert mr.k == K

    def test_categorical_moderator_dummy_codes(self) -> None:
        # 3 categories → p = 1 (intercept) + 2 (dummy cols) = 3
        es = _es()
        m = _result(es)
        mr = metareg(es, m, {"cat": CATS})
        assert mr.p == 3
        assert "intercept" in mr.predictor_names

    def test_accessible_from_top_level(self) -> None:
        import glassdelta as gd

        es = _es()
        m = _result(es)
        mr = gd.metareg(es, m, {"x": X_MOD})
        assert isinstance(mr, gd.MetaRegResult)

    def test_method_on_meta_result(self) -> None:
        es = _es()
        m = _result(es)
        mr = m.metareg(es, {"x": X_MOD})
        assert isinstance(mr, MetaRegResult)

    def test_method_propagated(self) -> None:
        for method in ["DL", "REML", "ML"]:
            es = _es()
            m = _result(es, method=method)
            mr = metareg(es, m, {"x": X_MOD})
            assert mr.method == method

    def test_conf_level_propagated(self) -> None:
        es = _es()
        m = meta(es, conf_level=0.90)
        mr = metareg(es, m, {"x": X_MOD})
        assert mr.conf_level == 0.90

    def test_conf_level_affects_ci_width(self) -> None:
        es = _es()
        m95 = meta(es, conf_level=0.95)
        m90 = meta(es, conf_level=0.90)
        mr95 = metareg(es, m95, {"x": X_MOD})
        mr90 = metareg(es, m90, {"x": X_MOD})
        width95 = mr95.ci_high["x"] - mr95.ci_low["x"]
        width90 = mr90.ci_high["x"] - mr90.ci_low["x"]
        assert width95 > width90

    def test_fe_method_sets_tau2_zero(self) -> None:
        es = _es()
        m = _result(es, method="FE")
        mr = metareg(es, m, {"x": X_MOD})
        assert mr.tau2 == 0.0

    def test_two_numeric_moderators(self) -> None:
        es = _es()
        m = _result(es)
        z_mod = np.array([0.5, 1.0, 1.5, 0.8, 1.2, 1.8])
        mr = metareg(es, m, {"x": X_MOD, "z": z_mod})
        assert mr.p == 3
        assert "z" in mr.predictor_names

    def test_moderators_as_dataframe(self) -> None:
        import pandas as pd

        es = _es()
        m = _result(es)
        df = pd.DataFrame({"x": X_MOD})
        mr = metareg(es, m, df)
        assert isinstance(mr, MetaRegResult)
        assert "x" in mr.predictor_names

    def test_moderators_as_list(self) -> None:
        es = _es()
        m = _result(es)
        mr = metareg(es, m, list(X_MOD))
        assert isinstance(mr, MetaRegResult)
        assert "x" in mr.predictor_names

    def test_moderators_2d_array_raises(self) -> None:
        es = _es()
        m = _result(es)
        with pytest.raises(ValueError, match="dict.*DataFrame"):
            metareg(es, m, np.column_stack([X_MOD, X_MOD]))

    def test_moderator_length_mismatch_raises(self) -> None:
        es = _es()
        m = _result(es)
        with pytest.raises(ValueError, match="length"):
            metareg(es, m, {"x": np.array([1.0, 2.0])})

    @pytest.mark.parametrize("hk", [False, True])
    def test_without_moderators(self, hk: bool) -> None:
        # metafor's `mods = ~ 1`: the coefficient is the pooled estimate, Q_model tests it (the
        # default `btt`), and R² is undefined.
        es = EffectSizeResult(yi=YI + 0.05 * (-1) ** np.arange(K), vi=VI.copy(), measure="SMD")
        m = meta(es, hartung_knapp=hk)
        mr = metareg(es, m, {})
        assert mr.p == 1 and mr.predictor_names == ["intercept"]
        assert mr.coef["intercept"] == pytest.approx(m.estimate, rel=1e-12)
        assert mr.se["intercept"] == pytest.approx(m.se, rel=1e-12)
        assert mr.tau2 == pytest.approx(m.tau2, rel=1e-12)
        assert mr.q_residual == pytest.approx(m.q, rel=1e-12)
        assert mr.q_model_df == 1
        assert mr.q_model == pytest.approx((m.estimate / m.se) ** 2, rel=1e-12)
        if hk:
            assert mr.q_model_pvalue == pytest.approx(f.sf(mr.q_model, 1, K - 1), rel=1e-12)
        else:
            assert mr.q_model_pvalue == pytest.approx(chi2.sf(mr.q_model, 1), rel=1e-12)
        assert mr.q_model_pvalue == pytest.approx(mr.pval["intercept"], rel=1e-10)
        assert np.isnan(mr.r2)
        assert "R²" not in repr(mr)


# ── MetaRegResult.__repr__() ──────────────────────────────────────────────────


class TestMetaregRepr:
    def test_repr_contains_r2(self) -> None:
        assert "R²=" in repr(_mr())

    def test_repr_contains_class_name(self) -> None:
        assert "MetaRegResult" in repr(_mr())

    def test_repr_contains_q_model(self) -> None:
        rep = repr(_mr())
        assert "Q_model(1) = " in rep
        assert "z=" in rep

    def test_repr_hartung_knapp(self) -> None:
        es = _es()
        rep = repr(metareg(es, meta(es, hartung_knapp=True), {"x": X_MOD}))
        assert f"F(1, {K - 2}) = " in rep
        assert "t=" in rep

    def test_repr_contains_predictor_names(self) -> None:
        rep = repr(_mr())
        assert "intercept" in rep
        assert "x" in rep


# ── MetaRegResult.plot() ──────────────────────────────────────────────────────


class TestMetaregPlot:
    def test_returns_altair_chart(self) -> None:
        alt = pytest.importorskip("altair")
        mr = _mr()
        chart = metareg_plot(mr)
        assert isinstance(chart, alt.TopLevelMixin)

    def test_exclude_intercept_default(self) -> None:
        pytest.importorskip("altair")
        mr = _mr()
        spec_str = str(metareg_plot(mr).to_dict())
        assert "intercept" not in spec_str

    def test_exclude_intercept_false_shows_intercept(self) -> None:
        pytest.importorskip("altair")
        mr = _mr()
        spec_str = str(metareg_plot(mr, exclude_intercept=False).to_dict())
        assert "intercept" in spec_str

    def test_width_parameter_accepted(self) -> None:
        pytest.importorskip("altair")
        mr = _mr()
        chart = metareg_plot(mr, width=800)
        assert chart is not None

    def test_plot_method_on_result(self) -> None:
        pytest.importorskip("altair")
        mr = _mr()
        chart = mr.plot()
        assert chart is not None

    def test_plot_method_exclude_intercept_false(self) -> None:
        pytest.importorskip("altair")
        mr = _mr()
        chart = mr.plot(exclude_intercept=False)
        spec_str = str(chart.to_dict())
        assert "intercept" in spec_str

    def test_chart_has_to_dict(self) -> None:
        pytest.importorskip("altair")
        mr = _mr()
        chart = metareg_plot(mr)
        spec = chart.to_dict()
        assert isinstance(spec, dict)

    def test_moderator_name_in_spec(self) -> None:
        pytest.importorskip("altair")
        mr = _mr()
        spec_str = str(metareg_plot(mr, exclude_intercept=False).to_dict())
        assert "x" in spec_str

    def test_footer_names_the_omnibus_test(self) -> None:
        pytest.importorskip("altair")
        es = _es()
        assert "Q_model(1)=" in str(metareg_plot(_mr()).to_dict())
        mr = metareg(es, meta(es, hartung_knapp=True), {"x": X_MOD})
        assert f"F(1, {K - 2})=" in str(metareg_plot(mr).to_dict())
