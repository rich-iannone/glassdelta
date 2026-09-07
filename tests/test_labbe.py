"""Tests for labbe_plot() (glassdelta._render_gt)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from glassdelta._effect_sizes import EffectSizeResult
from glassdelta._models import meta
from glassdelta._render_gt import labbe_plot

# ── Shared fixtures ───────────────────────────────────────────────────────────

_DATA = pd.DataFrame(
    {
        "ai": [4.0, 6.0, 3.0, 62.0, 33.0],
        "bi": [119.0, 300.0, 228.0, 13536.0, 5036.0],
        "ci": [11.0, 29.0, 11.0, 248.0, 47.0],
        "di": [128.0, 274.0, 209.0, 12619.0, 5761.0],
        "author": ["A", "B", "C", "D", "E"],
    }
)


# ── labbe_plot() ──────────────────────────────────────────────────────────────


class TestLabbePlot:
    def test_returns_layer_chart(self) -> None:
        alt = pytest.importorskip("altair")
        chart = labbe_plot(_DATA, ai="ai", bi="bi", ci="ci", di="di")
        assert isinstance(chart, alt.LayerChart)

    def test_labbe_method_on_meta_result(self) -> None:
        pytest.importorskip("altair")
        es = EffectSizeResult(
            yi=np.array([0.1, 0.2, 0.3, 0.4, 0.5]),
            vi=np.array([0.01, 0.02, 0.015, 0.025, 0.012]),
            measure="OR",
        )
        m = meta(es)
        chart = m.labbe(_DATA, ai="ai", bi="bi", ci="ci", di="di")
        assert chart is not None

    def test_spec_has_layer(self) -> None:
        pytest.importorskip("altair")
        spec = labbe_plot(_DATA, ai="ai", bi="bi", ci="ci", di="di").to_dict()
        assert "layer" in spec

    def test_footer_has_k(self) -> None:
        pytest.importorskip("altair")
        spec_str = str(labbe_plot(_DATA, ai="ai", bi="bi", ci="ci", di="di").to_dict())
        assert "k=5" in spec_str

    def test_footer_has_measure_when_provided(self) -> None:
        pytest.importorskip("altair")
        spec_str = str(
            labbe_plot(_DATA, ai="ai", bi="bi", ci="ci", di="di", measure="OR").to_dict()
        )
        assert "OR" in spec_str

    def test_footer_no_measure_when_omitted(self) -> None:
        pytest.importorskip("altair")
        spec_str = str(labbe_plot(_DATA, ai="ai", bi="bi", ci="ci", di="di").to_dict())
        assert "L’Abb\xe9" in spec_str or "L'Abb" in spec_str

    def test_study_labels_appear(self) -> None:
        pytest.importorskip("altair")
        spec_str = str(
            labbe_plot(_DATA, ai="ai", bi="bi", ci="ci", di="di", labels="author").to_dict()
        )
        for lbl in ["A", "B", "C", "D", "E"]:
            assert lbl in spec_str

    def test_default_labels_when_none(self) -> None:
        pytest.importorskip("altair")
        spec_str = str(labbe_plot(_DATA, ai="ai", bi="bi", ci="ci", di="di").to_dict())
        assert "Study 1" in spec_str

    def test_null_diagonal_present(self) -> None:
        pytest.importorskip("altair")
        spec_str = str(labbe_plot(_DATA, ai="ai", bi="bi", ci="ci", di="di").to_dict())
        assert "diagonal" in spec_str or "#ccc" in spec_str

    def test_custom_width_height(self) -> None:
        pytest.importorskip("altair")
        spec = labbe_plot(
            _DATA, ai="ai", bi="bi", ci="ci", di="di", width=500, height=500
        ).to_dict()
        assert spec["width"] == 500
        assert spec["height"] == 500

    def test_event_rate_axis_titles(self) -> None:
        pytest.importorskip("altair")
        spec_str = str(labbe_plot(_DATA, ai="ai", bi="bi", ci="ci", di="di").to_dict())
        assert "Event Rate" in spec_str

    def test_measure_passed_from_meta_result(self) -> None:
        pytest.importorskip("altair")
        es = EffectSizeResult(
            yi=np.array([0.1, 0.2, 0.3, 0.4, 0.5]),
            vi=np.array([0.01, 0.02, 0.015, 0.025, 0.012]),
            measure="RR",
        )
        m = meta(es)
        spec_str = str(m.labbe(_DATA, ai="ai", bi="bi", ci="ci", di="di").to_dict())
        assert "RR" in spec_str

    def test_accessible_from_top_level(self) -> None:
        pytest.importorskip("altair")
        import glassdelta as gd

        chart = gd.labbe_plot(_DATA, ai="ai", bi="bi", ci="ci", di="di")
        assert chart is not None

    def test_polars_input(self) -> None:
        polars = pytest.importorskip("polars")
        pytest.importorskip("altair")
        df_pl = polars.from_pandas(_DATA)
        chart = labbe_plot(df_pl, ai="ai", bi="bi", ci="ci", di="di")
        assert chart is not None
