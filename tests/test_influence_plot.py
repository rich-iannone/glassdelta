"""Tests for influence_plot() single-stat lollipop mode (Feature 2)."""

import pandas as pd
import pytest

import glassdelta as gd
from glassdelta._influence import influence
from glassdelta._models import meta
from glassdelta._render import influence_plot

_BCG = pd.DataFrame(
    {
        "tpos": [4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27],
        "tneg": [119, 300, 228, 13536, 5036, 1361, 2537, 87886, 7470, 1699, 50448, 2493, 16886],
        "cpos": [11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29],
        "cneg": [128, 274, 209, 12619, 5761, 1079, 619, 87892, 7232, 1600, 27197, 2338, 17825],
    }
)


@pytest.fixture(scope="module")
def inf():
    es = gd.effect_size(_BCG, measure="OR", ai="tpos", bi="tneg", ci="cpos", di="cneg")
    m = meta(es)
    return influence(m)


class TestInfluencePlot:
    def test_returns_layer_chart(self, inf) -> None:
        alt = pytest.importorskip("altair")
        chart = influence_plot(inf, stat="cook_d")
        assert isinstance(chart, alt.LayerChart)

    def test_default_stat_cook_d(self, inf) -> None:
        pytest.importorskip("altair")
        chart = influence_plot(inf, stat="cook_d")
        spec_str = str(chart.to_dict())
        assert "Cook" in spec_str

    def test_dffits_stat(self, inf) -> None:
        pytest.importorskip("altair")
        chart = influence_plot(inf, stat="dffits")
        spec_str = str(chart.to_dict())
        assert "DFFITS" in spec_str

    def test_leverage_stat(self, inf) -> None:
        pytest.importorskip("altair")
        chart = influence_plot(inf, stat="leverage")
        assert chart is not None

    def test_custom_width(self, inf) -> None:
        pytest.importorskip("altair")
        chart = influence_plot(inf, stat="cook_d", width=700)
        spec = chart.to_dict()
        assert spec["width"] == 700

    def test_threshold_reference_line_present(self, inf) -> None:
        pytest.importorskip("altair")
        chart = influence_plot(inf, stat="cook_d", threshold=0.5)
        spec_str = str(chart.to_dict())
        assert "0.5" in spec_str

    def test_method_on_influence_result(self, inf) -> None:
        pytest.importorskip("altair")
        chart = inf.plot()
        assert chart is not None

    def test_accessible_from_top_level(self, inf) -> None:
        pytest.importorskip("altair")
        chart = gd.influence_plot(inf, stat="cook_d")
        assert chart is not None


class TestValidation:
    def test_unknown_stat(self, inf) -> None:
        pytest.importorskip("altair")
        with pytest.raises(ValueError, match="Unknown stat 'bogus'.*cook_d"):
            influence_plot(inf, stat="bogus")

    @pytest.mark.parametrize("stat", [None, "cook_d"])
    def test_needs_an_influence_result(self, inf, stat) -> None:
        pytest.importorskip("altair")
        es = gd.effect_size(_BCG, measure="OR", ai="tpos", bi="tneg", ci="cpos", di="cneg")
        with pytest.raises(TypeError, match="needs an InfluenceResult.*got MetaResult"):
            influence_plot(meta(es), stat=stat)
