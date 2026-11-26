"""Tests for gosh() and gosh_plot() (glassdelta._models / glassdelta._render_gt)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from glassdelta._effect_sizes import EffectSizeResult
from glassdelta._models import GoshResult, gosh, meta

# ── Shared fixtures ───────────────────────────────────────────────────────────

YI = np.array([0.1, 0.3, 0.5, 0.2, 0.4, 0.6])
VI = np.array([0.01, 0.02, 0.015, 0.025, 0.012, 0.018])


def _es(k: int | None = None, measure: str = "SMD") -> EffectSizeResult:
    if k is None:
        return EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure=measure)
    yi = np.linspace(0.1, 0.5, k)
    vi = np.full(k, 0.02)
    return EffectSizeResult(yi=yi, vi=vi, measure=measure)


def _result(es: EffectSizeResult | None = None, method: str = "DL"):
    if es is None:
        es = _es()
    return meta(es, method=method)


# ── TestGosh ──────────────────────────────────────────────────────────────────


class TestGosh:
    @pytest.mark.parametrize("method", ["FE", "DL", "REML"])
    def test_i2_as_in_meta(self, method: str) -> None:
        # Each subset's I² is the one meta() reports for it: τ²-based for random effects.
        es = _es()
        gr = gosh(es, _result(es, method))
        for mask in (3, 7, 21, 63):
            idx = [i for i in range(len(YI)) if mask & (1 << i)]
            sub = meta(EffectSizeResult(yi=YI[idx], vi=VI[idx], measure="SMD"), method=method)
            assert gr.i2s[mask - 1] == pytest.approx(sub.i2, rel=1e-9, abs=1e-9)
            assert gr.estimates[mask - 1] == pytest.approx(sub.estimate, rel=1e-9)

    def test_returns_gosh_result(self) -> None:
        es = _es()
        gr = gosh(es, _result(es))
        assert isinstance(gr, GoshResult)

    def test_exhaustive_for_small_k(self) -> None:
        es = _es(k=5)
        gr = gosh(es, _result(es), max_subsets=100)
        assert not gr.sampled
        assert gr.n_subsets == (1 << 5) - 1

    def test_sampled_for_large_k(self) -> None:
        es = _es(k=10)
        gr = gosh(es, _result(es), max_subsets=10)
        assert gr.sampled
        assert gr.n_subsets == 10

    def test_n_subsets_exhaustive(self) -> None:
        es = _es(k=4)
        gr = gosh(es, _result(es), max_subsets=100)
        assert gr.n_subsets == gr.n_possible

    def test_n_subsets_sampled(self) -> None:
        es = _es(k=10)
        gr = gosh(es, _result(es), max_subsets=50)
        assert gr.n_subsets == 50

    def test_estimates_finite(self) -> None:
        es = _es()
        gr = gosh(es, _result(es))
        assert np.all(np.isfinite(gr.estimates))

    def test_i2s_in_range(self) -> None:
        es = _es()
        gr = gosh(es, _result(es))
        assert np.all(gr.i2s >= 0.0)
        assert np.all(gr.i2s <= 100.0)

    def test_method_on_meta_result(self) -> None:
        es = _es()
        m = _result(es)
        gr = m.gosh(es)
        assert isinstance(gr, GoshResult)

    def test_seed_reproducible(self) -> None:
        es = _es(k=10)
        m = _result(es)
        gr1 = gosh(es, m, max_subsets=50, seed=7)
        gr2 = gosh(es, m, max_subsets=50, seed=7)
        np.testing.assert_array_equal(gr1.estimates, gr2.estimates)

    def test_sampling_includes_each_study_with_p_half(self) -> None:
        # metafor's scheme: size ~ Binomial(k, 1/2) truncated to ≥ 1, then a random subset of
        # that size, so each study is in a subset with probability 1/2 (conditional on ≥ 1).
        k, n = 16, 20_000  # 2^16 - 1 = 65 535 subsets, so gosh() samples
        es = _es(k=k)
        gr = gosh(es, _result(es), max_subsets=n, seed=1)
        assert gr.sampled and gr.n_subsets == n
        sizes = gr.subset_sizes.astype(int)
        observed = np.bincount(sizes, minlength=k + 1)[1:]
        expected = stats.binom.pmf(np.arange(1, k + 1), k, 0.5)
        expected = n * expected / expected.sum()
        pooled = observed[3:12], expected[3:12]  # sizes 4..12; the tails are too sparse
        chi2_stat = float(np.sum((pooled[0] - pooled[1]) ** 2 / pooled[1]))
        assert stats.chi2.sf(chi2_stat, df=len(pooled[0]) - 1) > 1e-3
        assert sizes.mean() == pytest.approx(k / 2 / (1 - 0.5**k), abs=0.05)

    def test_sampled_subsets_use_their_studies(self) -> None:
        # Each sampled subset's estimate is that of meta() on the studies of that size drawn.
        es = _es(k=10)
        es = EffectSizeResult(yi=es.yi + np.arange(10) * 0.07, vi=es.vi, measure="SMD")
        gr = gosh(es, _result(es), max_subsets=30, seed=3)
        assert gr.sampled
        rng = np.random.default_rng(3)
        sizes = np.arange(1, 11)
        probs = stats.binom.pmf(sizes, 10, 0.5)
        drawn = rng.choice(sizes, size=30, p=probs / probs.sum())
        for j, m in enumerate(drawn):
            idx = sorted(rng.choice(10, size=int(m), replace=False).tolist())
            sub = EffectSizeResult(yi=es.yi[idx], vi=es.vi[idx], measure="SMD")
            expected = sub.yi[0] if m == 1 else meta(sub, method="DL").estimate
            assert gr.estimates[j] == pytest.approx(expected, rel=1e-12)

    def test_one_study_raises(self) -> None:
        es = EffectSizeResult(yi=YI[:1].copy(), vi=VI[:1].copy(), measure="SMD")
        with pytest.raises(ValueError, match="at least 2 studies"):
            gosh(es, meta(es, method="FE"))

    def test_max_subsets_below_two_raises(self) -> None:
        es = _es()
        with pytest.raises(ValueError, match="max_subsets"):
            gosh(es, _result(es), max_subsets=1)

    def test_subset_sizes_in_range(self) -> None:
        es = _es(k=5)
        gr = gosh(es, _result(es))
        assert np.all(gr.subset_sizes >= 1)
        assert np.all(gr.subset_sizes <= 5)

    def test_repr_contains_info(self) -> None:
        es = _es()
        gr = gosh(es, _result(es))
        r = repr(gr)
        assert "GoshResult" in r
        assert "DL" in r

    def test_fe_method_uses_fixed_effect_path(self) -> None:
        es = _es()
        m = meta(es, method="FE")
        gr = gosh(es, m, max_subsets=20)
        assert isinstance(gr, GoshResult)
        assert np.all(np.isfinite(gr.estimates))

    def test_accessible_from_top_level(self) -> None:
        import glassdelta as gd

        es = _es()
        gr = gd.gosh(es, _result(es))
        assert isinstance(gr, gd.GoshResult)


# ── TestGoshPlot ──────────────────────────────────────────────────────────────


class TestGoshPlot:
    def test_returns_layer_chart(self) -> None:
        alt = pytest.importorskip("altair")
        from glassdelta._render_gt import gosh_plot

        es = _es()
        gr = gosh(es, _result(es))
        chart = gosh_plot(gr)
        assert isinstance(chart, alt.LayerChart)

    def test_plot_method(self) -> None:
        pytest.importorskip("altair")
        es = _es()
        gr = gosh(es, _result(es))
        chart = gr.plot()
        assert chart is not None

    def test_spec_has_layer(self) -> None:
        pytest.importorskip("altair")
        from glassdelta._render_gt import gosh_plot

        es = _es()
        gr = gosh(es, _result(es))
        spec = gosh_plot(gr).to_dict()
        assert "layer" in spec

    def test_footer_has_k(self) -> None:
        pytest.importorskip("altair")
        from glassdelta._render_gt import gosh_plot

        es = _es()
        gr = gosh(es, _result(es))
        spec_str = str(gosh_plot(gr).to_dict())
        assert f"k={gr.k}" in spec_str

    def test_footer_has_method(self) -> None:
        pytest.importorskip("altair")
        from glassdelta._render_gt import gosh_plot

        es = _es()
        gr = gosh(es, _result(es))
        spec_str = str(gosh_plot(gr).to_dict())
        assert gr.method in spec_str

    def test_back_transform_for_or(self) -> None:
        pytest.importorskip("altair")
        from glassdelta._render_gt import gosh_plot

        es = EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure="OR")
        gr = gosh(es, meta(es, method="DL"))
        spec_str = str(gosh_plot(gr).to_dict())
        assert "Odds Ratio" in spec_str

    def test_more_than_5000_subsets(self) -> None:
        # Altair's default transformer refuses > 5000 rows; the plot inlines its data instead.
        pytest.importorskip("altair")
        from glassdelta._render_gt import gosh_plot

        es = _es(k=13)
        gr = gosh(es, meta(es, method="FE"))
        assert gr.n_subsets == 8191
        spec = gosh_plot(gr).to_dict()
        points = [layer for layer in spec["layer"] if "values" in layer.get("data", {})]
        assert len(points[0]["data"]["values"]) == 8191

    def test_custom_width_height(self) -> None:
        pytest.importorskip("altair")
        from glassdelta._render_gt import gosh_plot

        es = _es()
        gr = gosh(es, _result(es))
        spec = gosh_plot(gr, width=600, height=350).to_dict()
        assert spec["width"] == 600
        assert spec["height"] == 350

    def test_accessible_from_top_level(self) -> None:
        pytest.importorskip("altair")
        import glassdelta as gd

        es = _es()
        gr = gd.gosh(es, _result(es))
        chart = gd.gosh_plot(gr)
        assert chart is not None
