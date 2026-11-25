"""Tests for baujat() and BaujatResult (glassdelta._models / glassdelta._render_gt)."""

from __future__ import annotations

import numpy as np
import pytest

import glassdelta as gd
from glassdelta._effect_sizes import EffectSizeResult
from glassdelta._models import BaujatResult, baujat, meta
from glassdelta._render_gt import baujat_plot

# ── Shared fixture data ───────────────────────────────────────────────────────

YI = np.array([0.1, 0.3, 0.5, 0.2, 0.4, 0.6])
VI = np.array([0.01, 0.02, 0.015, 0.025, 0.012, 0.018])
K = 6


def _es(measure: str = "SMD") -> EffectSizeResult:
    return EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure=measure)


def _result(es: EffectSizeResult | None = None, method: str = "REML") -> gd.MetaResult:
    if es is None:
        es = _es()
    return meta(es, method=method)


def _baujat(method: str = "REML", measure: str = "SMD") -> BaujatResult:
    es = _es(measure)
    return baujat(es, _result(es, method))


# ── baujat() ──────────────────────────────────────────────────────────────────


class TestBaujat:
    def test_returns_baujat_result(self) -> None:
        r = _baujat()
        assert isinstance(r, BaujatResult)

    def test_k_attribute_equals_k(self) -> None:
        r = _baujat()
        assert r.k == K

    def test_heterogeneity_shape(self) -> None:
        r = _baujat()
        assert r.heterogeneity.shape == (K,)

    def test_influence_shape(self) -> None:
        r = _baujat()
        assert r.influence.shape == (K,)

    def test_heterogeneity_all_nonnegative(self) -> None:
        r = _baujat()
        assert np.all(r.heterogeneity >= 0)

    def test_influence_all_nonnegative(self) -> None:
        r = _baujat()
        assert np.all(r.influence >= 0)

    def test_fe_heterogeneity_sums_to_q(self) -> None:
        es = _es()
        m = _result(es, method="FE")
        r = baujat(es, m)
        assert float(r.heterogeneity.sum()) == pytest.approx(m.q, rel=1e-12)

    @pytest.mark.parametrize("method", ["FE", "REML", "DL"])
    def test_heterogeneity_is_squared_pearson_residual(self, method: str) -> None:
        es = _es()
        m = _result(es, method=method)
        r = baujat(es, m)
        expected = (YI - m.estimate) ** 2 / (VI + m.tau2)
        np.testing.assert_allclose(r.heterogeneity, expected, rtol=1e-12)

    @pytest.mark.parametrize("hk", [False, True])
    def test_influence_is_standardized_squared_loo_shift(self, hk: bool) -> None:
        es = _es()
        m = meta(es, method="REML", hartung_knapp=hk)
        r = baujat(es, m)
        loo = gd.loo(es, m)
        expected = (loo.estimates - m.estimate) ** 2 / loo.ses**2
        np.testing.assert_allclose(r.influence, expected, rtol=1e-12)

    def test_es_must_match_result(self) -> None:
        es = _es()
        other = EffectSizeResult(yi=YI[:5].copy(), vi=VI[:5].copy(), measure="SMD")
        with pytest.raises(ValueError, match="fitted to"):
            baujat(es, meta(other))

    def test_labels_length_equals_k(self) -> None:
        r = _baujat()
        assert len(r.labels) == K

    def test_default_labels_when_no_es_labels(self) -> None:
        r = _baujat()
        assert r.labels == [f"Study {i + 1}" for i in range(K)]

    def test_custom_labels_from_es(self) -> None:
        es = _es()
        custom = [f"Trial {i}" for i in range(K)]
        es.labels = custom
        r = baujat(es, _result(es))
        assert r.labels == custom

    def test_original_is_meta_result_passed_in(self) -> None:
        es = _es()
        m = _result(es)
        r = baujat(es, m)
        assert r.original is m

    def test_method_propagated(self) -> None:
        es = _es()
        m = meta(es, method="DL")
        r = baujat(es, m)
        assert r.method == "DL"

    def test_conf_level_propagated(self) -> None:
        es = _es()
        m = meta(es, conf_level=0.90)
        r = baujat(es, m)
        assert r.conf_level == pytest.approx(0.90)

    def test_outlier_has_largest_heterogeneity(self) -> None:
        yi = YI.copy()
        vi = VI.copy()
        # Replace last study with a clear outlier far from the FE estimate
        yi[-1] = 5.0
        es_out = EffectSizeResult(yi=yi, vi=vi, measure="SMD")
        r = baujat(es_out, _result(es_out))
        # The outlier study (index 5) should have the largest squared residual
        assert int(np.argmax(r.heterogeneity)) == K - 1

    def test_k_less_than_3_raises_value_error(self) -> None:
        es2 = EffectSizeResult(
            yi=np.array([0.1, 0.3]),
            vi=np.array([0.01, 0.02]),
            measure="SMD",
        )
        with pytest.raises(ValueError):
            baujat(es2, meta(es2))

    def test_accessible_from_top_level(self) -> None:
        es = _es()
        r = gd.baujat(es, _result(es))
        assert isinstance(r, gd.BaujatResult)

    def test_method_on_meta_result(self) -> None:
        es = _es()
        m = _result(es)
        r = m.baujat(es)
        assert isinstance(r, BaujatResult)
        assert r.k == K

    @pytest.mark.parametrize("method", ["DL", "REML", "ML", "PM", "EB", "SJ"])
    def test_all_re_methods(self, method: str) -> None:
        r = _baujat(method=method)
        assert r.k == K

    def test_fe_method_works(self) -> None:
        es = _es()
        m = meta(es, method="FE")
        r = baujat(es, m)
        assert isinstance(r, BaujatResult)
        assert r.k == K


# ── BaujatResult repr ─────────────────────────────────────────────────────────


class TestBaujatRepr:
    def test_repr_contains_class_name(self) -> None:
        r = _baujat()
        assert "BaujatResult" in repr(r)

    def test_repr_contains_highest_heterogeneity(self) -> None:
        r = _baujat()
        assert "Highest heterogeneity" in repr(r)
        assert "Highest influence" in repr(r)


# ── baujat_plot() ─────────────────────────────────────────────────────────────


class TestBaujatPlot:
    def test_returns_layer_chart(self) -> None:
        alt = pytest.importorskip("altair")
        r = _baujat()
        chart = baujat_plot(r)
        assert isinstance(chart, alt.LayerChart)

    def test_plot_method_on_baujat_result(self) -> None:
        pytest.importorskip("altair")
        r = _baujat()
        chart = r.plot()
        assert chart is not None

    def test_chart_has_to_dict(self) -> None:
        pytest.importorskip("altair")
        r = _baujat()
        spec = baujat_plot(r).to_dict()
        assert isinstance(spec, dict)

    def test_footer_contains_baujat(self) -> None:
        pytest.importorskip("altair")
        r = _baujat()
        spec_str = str(baujat_plot(r).to_dict())
        assert "Baujat" in spec_str

    def test_re_x_axis_is_squared_pearson_residual(self) -> None:
        pytest.importorskip("altair")
        r = _baujat()
        spec_str = str(baujat_plot(r).to_dict())
        assert "Squared Pearson residual" in spec_str

    def test_fe_x_axis_is_contribution_to_heterogeneity(self) -> None:
        pytest.importorskip("altair")
        r = _baujat(method="FE")
        spec_str = str(baujat_plot(r).to_dict())
        assert "Contribution to overall heterogeneity" in spec_str

    def test_influence_appears_in_spec(self) -> None:
        pytest.importorskip("altair")
        r = _baujat()
        spec_str = str(baujat_plot(r).to_dict())
        assert "Influence" in spec_str

    def test_width_and_height_parameters_accepted(self) -> None:
        pytest.importorskip("altair")
        r = _baujat()
        chart = baujat_plot(r, width=800, height=600)
        assert chart is not None
