"""Tests for doi() and doi_plot() (glassdelta._models / glassdelta._render_gt)."""

from __future__ import annotations

import numpy as np
import pytest

from glassdelta._effect_sizes import EffectSizeResult
from glassdelta._models import DoiResult, doi, meta

# ── Shared fixtures ───────────────────────────────────────────────────────────

YI = np.array([0.1, 0.3, 0.5, 0.2, 0.4, 0.6])
VI = np.array([0.01, 0.02, 0.015, 0.025, 0.012, 0.018])


def _es(measure: str = "SMD") -> EffectSizeResult:
    return EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure=measure)


def _result(method: str = "REML"):
    return meta(_es(), method=method)


# ── TestDoi ───────────────────────────────────────────────────────────────────


class TestDoi:
    def test_returns_doi_result(self) -> None:
        d = doi(_es(), _result())
        assert isinstance(d, DoiResult)

    def test_k_correct(self) -> None:
        d = doi(_es(), _result())
        assert d.k == len(YI)

    def test_yi_sorted(self) -> None:
        d = doi(_es(), _result())
        assert np.all(np.diff(d.yi) >= 0)

    def test_z_vals_positive(self) -> None:
        d = doi(_es(), _result())
        assert np.all(d.z_vals >= 0)

    def test_lfk_finite(self) -> None:
        d = doi(_es(), _result())
        assert np.isfinite(d.lfk)

    def test_lfk_interpretation_no_asymmetry(self) -> None:
        yi_hom = np.full(6, 0.3)
        vi_hom = np.full(6, 0.02)
        es = EffectSizeResult(yi=yi_hom.copy(), vi=vi_hom.copy(), measure="SMD")
        m = meta(es)
        d = doi(es, m)
        assert d.lfk_interpretation == "no asymmetry"

    def test_lfk_interpretation_major_via_property(self) -> None:
        d = doi(_es(), _result())
        d.lfk = 2.5
        assert d.lfk_interpretation == "major asymmetry"

    def test_lfk_interpretation_minor_via_property(self) -> None:
        d = doi(_es(), _result())
        d.lfk = 1.5
        assert d.lfk_interpretation == "minor asymmetry"

    def test_lfk_property(self) -> None:
        d = doi(_es(), _result())
        a = abs(d.lfk)
        if a < 1.0:
            assert d.lfk_interpretation == "no asymmetry"
        elif a < 2.0:
            assert d.lfk_interpretation == "minor asymmetry"
        else:
            assert d.lfk_interpretation == "major asymmetry"

    def test_repr_contains_lfk(self) -> None:
        d = doi(_es(), _result())
        assert "LFK" in repr(d)

    def test_method_on_meta_result(self) -> None:
        m = _result()
        d = m.doi(_es())
        assert isinstance(d, DoiResult)

    def test_accessible_from_top_level(self) -> None:
        import glassdelta as gd

        d = gd.doi(_es(), _result())
        assert isinstance(d, gd.DoiResult)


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

    def test_spec_has_layer(self) -> None:
        pytest.importorskip("altair")
        from glassdelta._render_gt import doi_plot

        d = doi(_es(), _result())
        spec = doi_plot(d).to_dict()
        assert "layer" in spec

    def test_footer_has_lfk(self) -> None:
        pytest.importorskip("altair")
        from glassdelta._render_gt import doi_plot

        d = doi(_es(), _result())
        spec_str = str(doi_plot(d).to_dict())
        assert "LFK" in spec_str

    def test_footer_has_interpretation(self) -> None:
        pytest.importorskip("altair")
        from glassdelta._render_gt import doi_plot

        d = doi(_es(), _result())
        spec_str = str(doi_plot(d).to_dict())
        assert d.lfk_interpretation in spec_str

    def test_back_transform_default_or(self) -> None:
        pytest.importorskip("altair")
        from glassdelta._render_gt import doi_plot

        es = EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure="OR")
        d = doi(es, meta(es))
        spec_str = str(doi_plot(d).to_dict())
        assert "Odds Ratio" in spec_str

    def test_back_transform_false(self) -> None:
        pytest.importorskip("altair")
        from glassdelta._render_gt import doi_plot

        es = EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure="OR")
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

    def test_or_axis_label(self) -> None:
        pytest.importorskip("altair")
        from glassdelta._render_gt import doi_plot

        es = EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure="OR")
        d = doi(es, meta(es))
        spec_str = str(doi_plot(d).to_dict())
        assert "Odds Ratio" in spec_str

    def test_accessible_from_top_level(self) -> None:
        pytest.importorskip("altair")
        import glassdelta as gd

        d = gd.doi(_es(), _result())
        chart = gd.doi_plot(d)
        assert chart is not None
