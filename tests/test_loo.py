"""Tests for loo() and loo_plot() (glassdelta._models / glassdelta._render_gt)."""

from __future__ import annotations

import numpy as np
import pytest

from glassdelta._effect_sizes import EffectSizeResult
from glassdelta._models import LooResult, loo, meta
from glassdelta._render_gt import loo_plot

# ── Shared fixture ────────────────────────────────────────────────────────────

YI = np.array([0.1, 0.3, 0.5, 0.2, 0.4])
VI = np.array([0.01, 0.02, 0.015, 0.025, 0.012])
K = 5


def _es(measure: str = "SMD") -> EffectSizeResult:
    return EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure=measure)


def _result(es: EffectSizeResult | None = None, method: str = "REML"):
    if es is None:
        es = _es()
    return meta(es, method=method)


# ── loo() ─────────────────────────────────────────────────────────────────────


class TestLoo:
    def test_returns_loo_result(self) -> None:
        r = loo(_es(), _result())
        assert isinstance(r, LooResult)

    def test_k_correct(self) -> None:
        r = loo(_es(), _result())
        assert r.k == K

    def test_estimates_shape(self) -> None:
        r = loo(_es(), _result())
        assert r.estimates.shape == (K,)

    def test_ci_shapes(self) -> None:
        r = loo(_es(), _result())
        assert r.ci_lows.shape == (K,)
        assert r.ci_highs.shape == (K,)

    def test_tau2_shape(self) -> None:
        assert loo(_es(), _result()).tau2s.shape == (K,)

    def test_i2_shape(self) -> None:
        assert loo(_es(), _result()).i2s.shape == (K,)

    def test_labels_length(self) -> None:
        r = loo(_es(), _result())
        assert len(r.labels) == K

    def test_default_labels_when_none(self) -> None:
        r = loo(_es(), _result())
        assert r.labels[0] == "Study 1"
        assert r.labels[-1] == f"Study {K}"

    def test_custom_labels_preserved(self) -> None:
        lbls = ["A", "B", "C", "D", "E"]
        es = EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure="SMD", labels=lbls)
        r = loo(es, meta(es))
        assert r.labels == lbls

    def test_ci_contains_estimate(self) -> None:
        r = loo(_es(), _result())
        for i in range(K):
            assert r.ci_lows[i] < r.estimates[i] < r.ci_highs[i]

    def test_original_stored(self) -> None:
        m = _result()
        r = loo(_es(), m)
        assert r.original is m

    def test_method_stored(self) -> None:
        r = loo(_es(), _result())
        assert r.method == "REML"

    def test_conf_level_stored(self) -> None:
        m = meta(_es(), conf_level=0.90)
        r = loo(_es(), m)
        assert r.conf_level == 0.90

    def test_hartung_knapp_propagated(self) -> None:
        m = meta(_es(), hartung_knapp=True)
        r = loo(_es(), m)
        assert r.hartung_knapp is True

    def test_measure_stored(self) -> None:
        assert loo(_es("OR"), _result(_es("OR"))).measure == "OR"

    def test_k2_raises(self) -> None:
        es2 = EffectSizeResult(yi=np.array([0.1, 0.3]), vi=np.array([0.01, 0.02]), measure="SMD")
        with pytest.raises(ValueError, match="k ≥ 3"):
            loo(es2, meta(es2))

    def test_estimates_vary(self) -> None:
        # Each LOO estimate should differ (not all identical)
        r = loo(_es(), _result())
        assert not np.allclose(r.estimates, r.estimates[0])

    def test_fe_method_all_tau2_zero(self) -> None:
        m = _result(method="FE")
        r = loo(_es(), m)
        assert np.allclose(r.tau2s, 0.0)

    @pytest.mark.parametrize("method", ["DL", "REML", "ML", "PM", "EB", "SJ"])
    def test_all_re_methods(self, method: str) -> None:
        r = loo(_es(), meta(_es(), method=method))
        assert r.k == K

    def test_accessible_from_top_level(self) -> None:
        import glassdelta as gd

        r = gd.loo(_es(), _result())
        assert isinstance(r, gd.LooResult)

    def test_repr_contains_key_info(self) -> None:
        r = loo(_es(), _result())
        rep = repr(r)
        assert "LooResult" in rep
        assert "REML" in rep
        assert "Study 1" in rep

    def test_method_on_meta_result(self) -> None:
        m = _result()
        r = m.loo(_es())
        assert isinstance(r, LooResult)
        assert r.k == K


# ── loo_plot() ────────────────────────────────────────────────────────────────


class TestLooPlot:
    def test_returns_hconcat_chart(self) -> None:
        alt = pytest.importorskip("altair")
        r = loo(_es(), _result())
        chart = loo_plot(r)
        assert isinstance(chart, alt.HConcatChart)

    def test_plot_method_on_loo_result(self) -> None:
        pytest.importorskip("altair")
        r = loo(_es(), _result())
        chart = r.plot()
        assert chart is not None

    def test_chart_has_spec(self) -> None:
        pytest.importorskip("altair")
        r = loo(_es(), _result())
        spec = loo_plot(r).to_dict()
        assert "hconcat" in spec

    def test_footer_in_spec(self) -> None:
        pytest.importorskip("altair")
        r = loo(_es(), _result())
        spec_str = str(loo_plot(r).to_dict())
        assert "Leave-one-out" in spec_str

    def test_back_transform_default_for_or(self) -> None:
        pytest.importorskip("altair")
        es_or = EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure="OR")
        r = loo(es_or, meta(es_or))
        spec_str = str(loo_plot(r).to_dict())
        assert "Odds Ratio" in spec_str

    def test_back_transform_false_for_or(self) -> None:
        pytest.importorskip("altair")
        es_or = EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure="OR")
        r = loo(es_or, meta(es_or))
        spec_str = str(loo_plot(r, back_transform=False).to_dict())
        assert "Log Odds Ratio" in spec_str

    def test_custom_x_label(self) -> None:
        pytest.importorskip("altair")
        r = loo(_es(), _result())
        spec_str = str(loo_plot(r, x_label="Custom").to_dict())
        assert "Custom" in spec_str

    def test_custom_width_accepted(self) -> None:
        pytest.importorskip("altair")
        r = loo(_es(), _result())
        chart = loo_plot(r, width=800)
        assert chart is not None

    def test_hk_note_in_footer(self) -> None:
        pytest.importorskip("altair")
        m = meta(_es(), hartung_knapp=True)
        r = loo(_es(), m)
        spec_str = str(loo_plot(r).to_dict())
        assert "HK-adjusted" in spec_str

    def test_study_labels_in_spec(self) -> None:
        pytest.importorskip("altair")
        lbls = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon"]
        es = EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure="SMD", labels=lbls)
        r = loo(es, meta(es))
        spec_str = str(loo_plot(r).to_dict())
        for lbl in lbls:
            assert lbl in spec_str
