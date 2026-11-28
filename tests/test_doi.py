"""Tests for doi() and doi_plot() (glassdelta._models / glassdelta._render_gt).

Numeric parity with metasens's `lfkindex()` is tested in tests/test_rparity.py.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from glassdelta._effect_sizes import EffectSizeResult
from glassdelta._models import DoiResult, doi, meta

# ── Shared fixtures ───────────────────────────────────────────────────────────

YI = np.array([0.1, 0.3, 0.5, 0.2, 0.4, 0.6])
VI = np.array([0.01, 0.02, 0.015, 0.025, 0.012, 0.018])


def _es(measure: str = "SMD", yi=YI, vi=VI) -> EffectSizeResult:
    return EffectSizeResult(
        yi=np.array(yi, dtype=float), vi=np.array(vi, dtype=float), measure=measure
    )


def _result(method: str = "REML"):
    return meta(_es(), method=method)


# ── TestDoi ───────────────────────────────────────────────────────────────────


class TestDoi:
    def test_returns_doi_result(self) -> None:
        d = doi(_es(), _result())
        assert isinstance(d, DoiResult)
        assert d.k == len(YI)

    def test_sorted_by_effect_size(self) -> None:
        d = doi(_es())
        order = np.argsort(YI)
        np.testing.assert_array_equal(d.yi, YI[order])
        np.testing.assert_array_equal(d.vi, VI[order])
        assert d.labels == [f"Study {i + 1}" for i in order]

    def test_ties_keep_their_order(self) -> None:
        d = doi(_es(yi=[0.2, 0.2, 0.5, 0.1, 0.2], vi=[0.04, 0.01, 0.02, 0.03, 0.05]))
        np.testing.assert_array_equal(d.vi, [0.03, 0.04, 0.01, 0.05, 0.02])

    def test_percentiles_from_weighted_midranks(self) -> None:
        d = doi(_es())
        n = 100 * d.vi.max() / d.vi
        mid = [n[:i].sum() + n[i] / 2 for i in range(len(n))]
        np.testing.assert_allclose(d.percentile, (np.array(mid) - 0.5) / n.sum(), rtol=1e-14)
        np.testing.assert_allclose(d.zscore, norm.ppf(d.percentile), rtol=1e-14)
        np.testing.assert_array_equal(d.abs_zscore, np.abs(d.zscore))

    def test_lfk_formula(self) -> None:
        d = doi(_es())
        j = int(np.argmin(d.abs_zscore))
        assert d.anchor == d.yi[j]
        diff = d.yi - d.anchor
        scale = np.ptp(d.zscore) / np.ptp(diff)
        expected = 5 / (2 * len(YI)) * np.sum(d.zscore + scale * diff)
        assert d.lfk == pytest.approx(expected, rel=1e-14)

    def test_sign_follows_the_longer_tail(self) -> None:
        vi = np.full(7, 0.02)
        low = doi(_es(yi=[-1.5, -0.6, -0.1, 0.0, 0.1, 0.2, 0.3], vi=vi))
        high = doi(_es(yi=[-0.3, -0.2, -0.1, 0.0, 0.1, 0.6, 1.5], vi=vi))
        even = doi(_es(yi=[-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3], vi=vi))
        assert low.lfk < 0 < high.lfk
        assert abs(even.lfk) < 0.01

    def test_invariant_to_location_and_scale(self) -> None:
        ref = doi(_es()).lfk
        assert doi(_es(yi=3.0 * YI - 7.0)).lfk == pytest.approx(ref, rel=1e-12)
        assert doi(_es(vi=4.0 * VI)).lfk == pytest.approx(ref, rel=1e-12)

    def test_result_is_optional(self) -> None:
        m = _result()
        assert doi(_es()).original is None
        assert doi(_es(), m).original is m
        assert doi(_es(), m).lfk == doi(_es()).lfk

    @pytest.mark.parametrize(
        ("lfk", "label"),
        [
            (0.0, "no asymmetry"),
            (1.0, "no asymmetry"),
            (-1.0, "no asymmetry"),
            (1.5, "minor asymmetry"),
            (2.0, "minor asymmetry"),
            (-2.0, "minor asymmetry"),
            (2.0001, "major asymmetry"),
            (-4.9, "major asymmetry"),
        ],
    )
    def test_interpretation_cutoffs(self, lfk: float, label: str) -> None:
        d = doi(_es())
        d.lfk = lfk
        assert d.lfk_interpretation == label

    def test_repr(self) -> None:
        r = repr(doi(_es()))
        assert r.startswith("DoiResult(k=6)\n  LFK index = ")
        assert "|z|=" in r

    def test_method_on_meta_result(self) -> None:
        m = _result()
        d = m.doi(_es())
        assert isinstance(d, DoiResult)
        assert d.original is m

    def test_accessible_from_top_level(self) -> None:
        import glassdelta as gd

        d = gd.doi(_es(), _result())
        assert isinstance(d, gd.DoiResult)


class TestValidation:
    def test_needs_two_studies(self) -> None:
        with pytest.raises(ValueError, match="at least two"):
            doi(_es(yi=[0.1], vi=[0.01]))

    def test_all_equal_effects(self) -> None:
        with pytest.raises(ValueError, match="all effect sizes are equal"):
            doi(_es(yi=np.full(6, 0.3), vi=VI))

    def test_non_finite(self) -> None:
        with pytest.raises(ValueError, match="finite"):
            doi(_es(yi=[0.1, 0.2, 0.3], vi=[0.01, np.inf, 0.03]))

    def test_nan_study_omitted(self) -> None:
        with pytest.warns(UserWarning, match="1 study with a NaN yi or vi omitted from doi"):
            res = doi(_es(yi=[0.1, np.nan, 0.3, 0.5], vi=[0.01, 0.02, 0.03, 0.04]))
        expected = doi(_es(yi=[0.1, 0.3, 0.5], vi=[0.01, 0.03, 0.04]))
        assert res.k == 3
        assert res.lfk == expected.lfk
        assert sorted(res.labels) == ["Study 1", "Study 3", "Study 4"]

    def test_non_positive_variance(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            doi(_es(yi=[0.1, 0.2, 0.3], vi=[0.01, 0.0, 0.03]))

    def test_es_must_match_result(self) -> None:
        with pytest.raises(ValueError, match="fitted to"):
            doi(_es(yi=YI[:4], vi=VI[:4]), _result())


# ── TestDoiPlot ───────────────────────────────────────────────────────────────


class TestDoiPlot:
    def test_returns_layer_chart(self) -> None:
        alt = pytest.importorskip("altair")
        from glassdelta._render_gt import doi_plot

        d = doi(_es(), _result())
        chart = doi_plot(d)
        assert isinstance(chart, alt.LayerChart)

    def test_plot_method(self) -> None:
        pytest.importorskip("altair")
        d = doi(_es(), _result())
        chart = d.plot()
        assert chart is not None

    def test_line_points_and_reversed_axis(self) -> None:
        pytest.importorskip("altair")
        from glassdelta._render_gt import doi_plot

        spec = doi_plot(doi(_es())).to_dict()
        marks = [layer["mark"]["type"] for layer in spec["layer"]]
        assert marks == ["line", "point", "text"]
        assert spec["layer"][0]["encoding"]["y"]["scale"]["reverse"] is True

    def test_pooled_line_only_with_result(self) -> None:
        pytest.importorskip("altair")
        from glassdelta._render_gt import doi_plot

        spec = doi_plot(doi(_es(), _result())).to_dict()
        assert spec["layer"][0]["mark"]["type"] == "rule"
        assert "pooled estimate (REML)" in str(spec)
        assert "pooled estimate" not in str(doi_plot(doi(_es())).to_dict())

    def test_footer_has_lfk_and_interpretation(self) -> None:
        pytest.importorskip("altair")
        from glassdelta._render_gt import doi_plot

        d = doi(_es(), _result())
        spec_str = str(doi_plot(d).to_dict())
        assert f"LFK index = {d.lfk:.2f}" in spec_str
        assert d.lfk_interpretation in spec_str

    def test_back_transform_default_or(self) -> None:
        pytest.importorskip("altair")
        from glassdelta._render_gt import doi_plot

        es = _es("OR")
        d = doi(es, meta(es))
        spec_str = str(doi_plot(d).to_dict())
        assert "Odds Ratio" in spec_str

    def test_back_transform_false(self) -> None:
        pytest.importorskip("altair")
        from glassdelta._render_gt import doi_plot

        es = _es("OR")
        d = doi(es, meta(es))
        spec_str = str(doi_plot(d, back_transform=False).to_dict())
        assert "Log Odds Ratio" in spec_str

    def test_custom_width_height(self) -> None:
        pytest.importorskip("altair")
        from glassdelta._render_gt import doi_plot

        d = doi(_es(), _result())
        spec = doi_plot(d, width=600, height=350).to_dict()
        assert spec["width"] == 600
        assert spec["height"] == 350

    def test_accessible_from_top_level(self) -> None:
        pytest.importorskip("altair")
        import glassdelta as gd

        d = gd.doi(_es(), _result())
        chart = gd.doi_plot(d)
        assert chart is not None
