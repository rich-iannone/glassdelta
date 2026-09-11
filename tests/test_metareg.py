"""Tests for metareg() and MetaRegResult (glassdelta._models / _render_gt)."""

from __future__ import annotations

import numpy as np
import pytest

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

    def test_tval_keys_match_predictor_names(self) -> None:
        mr = _mr()
        assert set(mr.tval.keys()) == set(mr.predictor_names)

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


# ── MetaRegResult.__repr__() ──────────────────────────────────────────────────


class TestMetaregRepr:
    def test_repr_contains_class_name(self) -> None:
        assert "MetaRegResult" in repr(_mr())

    def test_repr_contains_q_model(self) -> None:
        assert "Q_model" in repr(_mr())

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
