"""Tests for radial_plot() (glassdelta._render_gt)."""

from __future__ import annotations

import numpy as np
import pytest

from glassdelta._effect_sizes import EffectSizeResult
from glassdelta._models import meta
from glassdelta._render_gt import radial_plot

# ── Shared fixtures ───────────────────────────────────────────────────────────

YI = np.array([0.1, 0.3, 0.5, 0.2, 0.4, 0.6])
VI = np.array([0.01, 0.02, 0.015, 0.025, 0.012, 0.018])


def _es(measure: str = "SMD") -> EffectSizeResult:
    return EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure=measure)


def _result(method: str = "REML"):
    return meta(_es(), method=method)


# ── radial_plot() ─────────────────────────────────────────────────────────────


class TestRadialPlot:
    def test_returns_layer_chart(self) -> None:
        alt = pytest.importorskip("altair")
        chart = radial_plot(_es(), _result())
        assert isinstance(chart, alt.LayerChart)

    def test_radial_method_on_meta_result(self) -> None:
        pytest.importorskip("altair")
        m = _result()
        chart = m.radial(_es())
        assert chart is not None

    def test_spec_has_layer(self) -> None:
        pytest.importorskip("altair")
        spec = radial_plot(_es(), _result()).to_dict()
        assert "layer" in spec

    def test_footer_has_method(self) -> None:
        pytest.importorskip("altair")
        spec_str = str(radial_plot(_es(), _result()).to_dict())
        assert "REML" in spec_str

    def test_footer_has_pooled_estimate(self) -> None:
        pytest.importorskip("altair")
        m = _result()
        spec_str = str(radial_plot(_es(), m).to_dict())
        assert f"{m.estimate:.4f}" in spec_str

    def test_footer_has_plus_minus_196(self) -> None:
        pytest.importorskip("altair")
        spec_str = str(radial_plot(_es(), _result()).to_dict())
        assert "1.96" in spec_str

    def test_footer_has_measure(self) -> None:
        pytest.importorskip("altair")
        es_or = EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure="OR")
        spec_str = str(radial_plot(es_or, meta(es_or)).to_dict())
        assert "OR" in spec_str

    def test_study_labels_appear(self) -> None:
        pytest.importorskip("altair")
        lbls = ["A", "B", "C", "D", "E", "F"]
        es = EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure="SMD", labels=lbls)
        spec_str = str(radial_plot(es, meta(es)).to_dict())
        for lbl in lbls:
            assert lbl in spec_str

    def test_default_labels_when_none(self) -> None:
        pytest.importorskip("altair")
        spec_str = str(radial_plot(_es(), _result()).to_dict())
        assert "Study 1" in spec_str

    def test_precision_axis_title(self) -> None:
        pytest.importorskip("altair")
        spec_str = str(radial_plot(_es(), _result()).to_dict())
        assert "Precision" in spec_str

    def test_custom_width_height(self) -> None:
        pytest.importorskip("altair")
        spec = radial_plot(_es(), _result(), width=600, height=500).to_dict()
        assert spec["width"] == 600
        assert spec["height"] == 500

    def test_fe_method(self) -> None:
        pytest.importorskip("altair")
        m = meta(_es(), method="FE")
        chart = radial_plot(_es(), m)
        assert chart is not None

    @pytest.mark.parametrize("method", ["DL", "REML", "ML", "PM", "EB", "SJ"])
    def test_all_re_methods(self, method: str) -> None:
        pytest.importorskip("altair")
        m = meta(_es(), method=method)
        chart = radial_plot(_es(), m)
        assert chart is not None

    def test_accessible_from_top_level(self) -> None:
        pytest.importorskip("altair")
        import glassdelta as gd

        chart = gd.radial_plot(_es(), _result())
        assert chart is not None
