"""Tests for influence() and InfluenceResult (glassdelta._models / glassdelta._render_gt)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import chi2

import glassdelta as gd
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

    @pytest.mark.parametrize("method", ["FE", "DL", "REML"])
    @pytest.mark.parametrize("hk", [False, True])
    def test_formulas(self, method: str, hk: bool) -> None:
        es = _es()
        m = meta(es, method=method, hartung_knapp=hk)
        r = influence(es, m)
        loo = gd.loo(es, m)
        mu_del, var_del, tau2_del = loo.estimates, loo.ses**2, loo.tau2s
        w = 1.0 / (VI + m.tau2)
        hat = w / w.sum()
        # The Hartung-Knapp scale of each deletion fit
        s2w = np.ones(K)
        if hk:
            for i in range(K):
                keep = np.arange(K) != i
                wi = 1.0 / (VI[keep] + tau2_del[i])
                rss = np.sum(wi * (YI[keep] - mu_del[i]) ** 2)
                s2w[i] = rss / (K - 2)
        delta = m.estimate - mu_del
        vb_del = np.array([1.0 / np.sum(1.0 / (VI + t2)) for t2 in tau2_del])
        np.testing.assert_allclose(r.hat, hat, rtol=1e-12)
        np.testing.assert_allclose(r.weight, 100 * hat, rtol=1e-12)
        np.testing.assert_allclose(
            r.rstudent, (YI - mu_del) / np.sqrt(s2w * (VI + tau2_del) + var_del), rtol=1e-10
        )
        np.testing.assert_allclose(
            r.dffits, delta / np.sqrt(s2w * hat * (tau2_del + VI)), rtol=1e-10
        )
        np.testing.assert_allclose(r.dfbetas, delta / np.sqrt(s2w * vb_del), rtol=1e-10)
        np.testing.assert_allclose(r.cook_d, delta**2 / m.se**2, rtol=1e-12)
        np.testing.assert_allclose(r.cov_r, var_del / m.se**2, rtol=1e-12)

    def test_q_del_is_fe_q_without_the_study(self) -> None:
        r = _influence()
        for i in range(K):
            keep = np.arange(K) != i
            assert r.q_del[i] == pytest.approx(
                meta(EffectSizeResult(yi=YI[keep], vi=VI[keep], measure="SMD"), method="FE").q,
                rel=1e-12,
            )

    def test_is_influential_uses_metafor_cutoffs(self) -> None:
        r = _influence()
        expected = (
            (np.abs(r.dffits) > 3 * np.sqrt(1 / (K - 1)))
            | (chi2.cdf(r.cook_d, df=1) > 0.5)
            | (r.hat > 3 / K)
            | (np.abs(r.dfbetas) > 1)
        )
        np.testing.assert_array_equal(r.is_influential, expected)

    def test_outlier_is_flagged(self) -> None:
        yi = YI.copy()
        yi[-1] = 2.6
        es = EffectSizeResult(yi=yi, vi=VI.copy(), measure="SMD")
        r = influence(es, meta(es))
        assert r.is_influential[-1]
        assert not r.is_influential[:-1].any()

    def test_hk_without_residual_variation_is_not_finite(self) -> None:
        # Identical effects: every Hartung-Knapp scale is 0, and the shifts are 0 up to rounding,
        # so the scaled diagnostics are NaN or inf (metafor stops with an error).
        es = EffectSizeResult(yi=np.full(K, 0.3), vi=VI.copy(), measure="SMD")
        r = influence(es, meta(es, method="FE", hartung_knapp=True))
        for values in (r.cook_d, r.dffits, r.dfbetas, r.rstudent):
            assert not np.isfinite(values).any()

    def test_es_must_match_result(self) -> None:
        other = EffectSizeResult(yi=YI[:5].copy(), vi=VI[:5].copy(), measure="SMD")
        with pytest.raises(ValueError, match="fitted to"):
            influence(_es(), meta(other))


# ── InfluenceResult repr ──────────────────────────────────────────────────────


class TestInfluenceRepr:
    def test_repr_contains_influence_result(self) -> None:
        assert "InfluenceResult" in repr(_influence())

    def test_repr_contains_leverage(self) -> None:
        assert "leverage" in repr(_influence())

    def test_repr_contains_cooks_d(self) -> None:
        assert "Cook's D" in repr(_influence())

    def test_repr_lists_influential_studies(self) -> None:
        yi = YI.copy()
        yi[-1] = 2.6
        es = EffectSizeResult(yi=yi, vi=VI.copy(), measure="SMD")
        text = repr(influence(es, meta(es)))
        assert "Influential:" in text
        assert "['Study 6']" in text
        assert "hat > 0.500" in text
        assert "D > 0.455" in text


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

    def test_footer_shows_metafor_cutoffs(self) -> None:
        pytest.importorskip("altair")
        spec_str = str(influence_plot(_influence()).to_dict())
        assert "hat > 3/k=0.500" in spec_str
        assert "Cook's D > 0.455" in spec_str
        assert "|DFFITS| > 1.342" in spec_str

    @pytest.mark.parametrize(
        ("stat", "label", "cutoff"),
        [
            ("dfbetas", "DFBETAS", 1.0),
            ("cov_r", "Covariance ratio", 1.0),
            ("weight", "Weight (%)", None),
            ("leverage", "Leverage (hat)", 0.5),
            ("cook_d", "Cook's D", float(chi2.ppf(0.5, df=1))),
        ],
    )
    def test_single_stat_default_thresholds(
        self, stat: str, label: str, cutoff: float | None
    ) -> None:
        pytest.importorskip("altair")
        spec = influence_plot(_influence(), stat=stat).to_dict()
        assert label in str(spec)
        rules = [v["x"] for d in spec["datasets"].values() for v in d if set(v) == {"x"}]
        assert rules == ([] if cutoff is None else [pytest.approx(cutoff)])
