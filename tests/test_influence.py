"""Tests for influence() and InfluenceResult (glassdelta._models / glassdelta._render_gt)."""

from __future__ import annotations

import numpy as np
import pytest

from glassdelta._effect_sizes import EffectSizeResult
from glassdelta._models import InfluenceResult, influence, meta
from glassdelta._render_gt import influence_plot

# ── Shared fixtures ───────────────────────────────────────────────────────────

YI = np.array([0.1, 0.3, 0.5, 0.2, 0.4, 0.6])
VI = np.array([0.01, 0.02, 0.015, 0.025, 0.012, 0.018])
K = 6


def _es(measure: str = "SMD") -> EffectSizeResult:
    return EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure=measure)


def _result(es: EffectSizeResult | None = None, method: str = "REML"):
    if es is None:
        es = _es()
    return meta(es, method=method)


def _influence(method: str = "REML") -> InfluenceResult:
    es = _es()
    return influence(es, _result(es, method))


# ── influence() ───────────────────────────────────────────────────────────────


class TestInfluence:
    def test_returns_influence_result(self) -> None:
        assert isinstance(_influence(), InfluenceResult)

    def test_k_attribute(self) -> None:
        assert _influence().k == K

    def test_hat_shape(self) -> None:
        assert _influence().hat.shape == (K,)

    def test_rstudent_shape(self) -> None:
        assert _influence().rstudent.shape == (K,)

    def test_cook_d_shape(self) -> None:
        assert _influence().cook_d.shape == (K,)

    def test_dffits_shape(self) -> None:
        assert _influence().dffits.shape == (K,)

    def test_tau2_del_shape(self) -> None:
        assert _influence().tau2_del.shape == (K,)

    def test_q_del_shape(self) -> None:
        assert _influence().q_del.shape == (K,)

    def test_hat_sums_to_one(self) -> None:
        assert _influence().hat.sum() == pytest.approx(1.0, rel=1e-10)

    def test_hat_all_positive(self) -> None:
        assert np.all(_influence().hat > 0)

    def test_hat_all_less_than_one(self) -> None:
        assert np.all(_influence().hat < 1)

    def test_cook_d_non_negative(self) -> None:
        assert np.all(_influence().cook_d >= 0)

    def test_tau2_del_non_negative_re(self) -> None:
        assert np.all(_influence().tau2_del >= 0)

    def test_q_del_non_negative(self) -> None:
        assert np.all(_influence().q_del >= 0)

    def test_labels_length(self) -> None:
        assert len(_influence().labels) == K

    def test_default_labels_when_none(self) -> None:
        r = _influence()
        assert r.labels[0] == "Study 1"
        assert r.labels[-1] == f"Study {K}"

    def test_custom_labels_used(self) -> None:
        lbls = ["A", "B", "C", "D", "E", "F"]
        es = EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure="SMD", labels=lbls)
        r = influence(es, meta(es))
        assert r.labels == lbls

    def test_original_stored(self) -> None:
        es = _es()
        m = _result(es)
        r = influence(es, m)
        assert r.original is m

    def test_method_propagated(self) -> None:
        r = _influence(method="DL")
        assert r.method == "DL"

    def test_conf_level_propagated(self) -> None:
        es = _es()
        m = meta(es, conf_level=0.90)
        r = influence(es, m)
        assert r.conf_level == pytest.approx(0.90)

    def test_k_less_than_3_raises(self) -> None:
        es2 = EffectSizeResult(
            yi=np.array([0.1, 0.3]),
            vi=np.array([0.01, 0.02]),
            measure="SMD",
        )
        with pytest.raises(ValueError, match="k >= 3"):
            influence(es2, meta(es2))

    def test_accessible_from_top_level(self) -> None:
        import glassdelta as gd

        es = _es()
        r = gd.influence(es, _result(es))
        assert isinstance(r, gd.InfluenceResult)

    def test_meta_result_influence_method(self) -> None:
        es = _es()
        m = _result(es)
        r = m.influence(es)
        assert isinstance(r, InfluenceResult)
        assert r.k == K

    @pytest.mark.parametrize("method", ["DL", "REML", "ML", "PM", "EB", "SJ"])
    def test_all_re_methods(self, method: str) -> None:
        r = _influence(method=method)
        assert r.k == K

    def test_fe_method_tau2_del_all_zero(self) -> None:
        es = _es()
        m = _result(es, method="FE")
        r = influence(es, m)
        assert np.allclose(r.tau2_del, 0.0)


# ── InfluenceResult repr ──────────────────────────────────────────────────────


class TestInfluenceRepr:
    def test_repr_contains_influence_result(self) -> None:
        assert "InfluenceResult" in repr(_influence())

    def test_repr_contains_leverage(self) -> None:
        assert "leverage" in repr(_influence())

    def test_repr_contains_cooks_d(self) -> None:
        assert "Cook's D" in repr(_influence())


# ── influence_plot() ──────────────────────────────────────────────────────────


class TestInfluencePlot:
    def test_returns_hconcat_chart(self) -> None:
        alt = pytest.importorskip("altair")
        r = _influence()
        chart = influence_plot(r)
        assert isinstance(chart, alt.HConcatChart)

    def test_plot_method_on_influence_result(self) -> None:
        pytest.importorskip("altair")
        r = _influence()
        chart = r.plot()
        assert chart is not None

    def test_to_dict_works(self) -> None:
        pytest.importorskip("altair")
        r = _influence()
        spec = influence_plot(r).to_dict()
        assert isinstance(spec, dict)

    def test_hat_in_spec(self) -> None:
        pytest.importorskip("altair")
        r = _influence()
        spec_str = str(influence_plot(r).to_dict())
        assert "Hat" in spec_str

    def test_cook_in_spec(self) -> None:
        pytest.importorskip("altair")
        r = _influence()
        spec_str = str(influence_plot(r).to_dict())
        assert "Cook" in spec_str

    def test_dffits_in_spec(self) -> None:
        pytest.importorskip("altair")
        r = _influence()
        spec_str = str(influence_plot(r).to_dict())
        assert "DFFITS" in spec_str

    def test_width_parameter_accepted(self) -> None:
        pytest.importorskip("altair")
        r = _influence()
        chart = influence_plot(r, width=800)
        assert chart is not None
