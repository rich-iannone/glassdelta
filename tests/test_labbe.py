"""Tests for labbe_plot() (glassdelta._render._diagnostics).

The plotted values are checked against metafor's `labbe()` in tests/test_rparity.py.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

import glassdelta as gd
from glassdelta._effect_sizes import EffectSizeResult
from glassdelta._render import labbe_plot
from glassdelta._render._diagnostics import _labbe_data

alt = pytest.importorskip("altair")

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
_COUNTS = {"ai": "ai", "bi": "bi", "ci": "ci", "di": "di"}
_RATES = pd.DataFrame(
    {"x1i": [3.0, 8.0, 12.0], "t1i": [100.0, 250.0, 300.0], "x2i": [6.0, 9.0, 20.0],
     "t2i": [110.0, 240.0, 310.0]}
)  # fmt: skip


def _es(measure: str = "RR", **kwargs: Any) -> EffectSizeResult:
    return gd.effect_size(_DATA, measure=measure, **_COUNTS, **kwargs)


def _marks(chart: Any) -> list[str]:
    return [layer["mark"]["type"] for layer in chart.to_dict()["layer"]]


def _layer_data(chart: Any, i: int) -> pd.DataFrame:
    """The rows that layer `i` of `chart` draws."""
    return pd.DataFrame(chart.layer[i].data.values)


# ── labbe_plot() ──────────────────────────────────────────────────────────────


class TestLabbePlot:
    def test_returns_layer_chart(self) -> None:
        chart = labbe_plot(gd.meta(_es()))
        assert isinstance(chart, alt.LayerChart)
        assert _marks(chart) == ["line", "line", "circle"]

    def test_top_level(self) -> None:
        assert gd.labbe_plot is labbe_plot

    def test_title_has_measure_and_k(self) -> None:
        spec = str(labbe_plot(gd.meta(_es("OR"))).to_dict())
        assert "L'Abbé plot (OR)" in spec
        assert "k=5" in spec

    def test_width_height(self) -> None:
        spec = labbe_plot(gd.meta(_es()), width=500, height=300).to_dict()
        assert (spec["width"], spec["height"]) == (500, 300)

    def test_study_labels_in_tooltips(self) -> None:
        spec = str(labbe_plot(gd.meta(_es(labels="author"))).to_dict())
        for label in ["A", "B", "C", "D", "E"]:
            assert f"'{label}'" in spec

    def test_default_labels(self) -> None:
        assert "Study 1" in str(labbe_plot(gd.meta(_es())).to_dict())

    @pytest.mark.parametrize(
        ("measure", "raw", "back"),
        [("OR", "Log Odds", "Probability"), ("RR", "Log Risk", "Risk"), ("RD", "Risk", "Risk")],
    )
    def test_axis_titles(self, measure: str, raw: str, back: str) -> None:
        m = gd.meta(_es(measure))
        spec = str(labbe_plot(m).to_dict())
        assert f"{raw} (Group 1)" in spec and f"{raw} (Group 2)" in spec
        spec = str(labbe_plot(m, back_transform=True).to_dict())
        assert f"{back} (Group 1)" in spec

    def test_points_sorted_largest_first(self) -> None:
        m = gd.meta(_es(labels="author"))
        df = _layer_data(labbe_plot(m), -1)
        assert list(df["size"]) == sorted(df["size"], reverse=True)
        data = _labbe_data(m)
        assert df["label"].iloc[0] == "ABCDE"[int(data["ids"][np.argmax(data["cex"])])]

    def test_back_transform_values(self) -> None:
        m = gd.meta(_es("OR"))
        data = _labbe_data(m)
        df = _layer_data(labbe_plot(m, back_transform=True), -1)
        expit = 1.0 / (1.0 + np.exp(-data["x"]))
        np.testing.assert_allclose(np.sort(df["x"]), np.sort(expit))
        # The effect line is a curve when back-transformed.
        assert len(_layer_data(labbe_plot(m, back_transform=True), 1)) == 101
        assert len(_layer_data(labbe_plot(m), 1)) == 2

    def test_rd_back_transform_is_straight(self) -> None:
        m = gd.meta(_es("RD"))
        chart = labbe_plot(m, back_transform=True)
        assert len(_layer_data(chart, 1)) == 2
        np.testing.assert_allclose(
            np.sort(_layer_data(chart, -1)["x"]), np.sort(_labbe_data(m)["x"])
        )

    def test_irr(self) -> None:
        es = gd.effect_size(_RATES, measure="IRR", x1i="x1i", t1i="t1i", x2i="x2i", t2i="t2i")
        m = gd.meta(es)
        spec = str(labbe_plot(m).to_dict())
        assert "Log Rate (Group 1)" in spec
        df = _layer_data(labbe_plot(m, back_transform=True), -1)
        np.testing.assert_allclose(
            np.sort(df["y"]), np.sort(_RATES["x1i"] / _RATES["t1i"]), rtol=1e-12
        )

    def test_ci_and_pi_bands(self) -> None:
        m = gd.meta(_es())
        assert _marks(labbe_plot(m, ci=True)) == ["area", "line", "line", "circle"]
        assert _marks(labbe_plot(m, ci=True, pi=True)) == ["area", "area", "line", "line", "circle"]
        chart = labbe_plot(m, pi=True)
        band = _layer_data(chart, 0)
        assert m.pred_low is not None and m.pred_high is not None
        x = np.asarray(band["x"])
        np.testing.assert_allclose(band["y"], m.pred_low + x)
        np.testing.assert_allclose(band["y2"], m.pred_high + x)

    def test_band_back_transformed(self) -> None:
        m = gd.meta(_es())
        band = _layer_data(labbe_plot(m, ci=True, back_transform=True), 0)
        x = np.log(np.asarray(band["x"]))
        np.testing.assert_allclose(band["y"], np.exp(m.ci_low + x))

    def test_method_is_wrapper(self) -> None:
        m = gd.meta(_es())
        assert m.labbe(ci=True).to_dict() == labbe_plot(m, ci=True).to_dict()

    def test_mantel_haenszel(self) -> None:
        mh = gd.meta_mh(_es("OR"))
        chart = mh.labbe(pi=True)
        assert chart.to_dict() == labbe_plot(mh, pi=True).to_dict()
        # No prediction interval for a Mantel-Haenszel model, so the band is the CI.
        band = _layer_data(chart, 0)
        np.testing.assert_allclose(band["y"], mh.ci_low + np.asarray(band["x"]))

    def test_omitted_studies(self) -> None:
        data = _DATA.copy()
        data.loc[1, "ai"] = np.nan
        with pytest.warns(UserWarning, match="omitted"):
            m = gd.meta(gd.effect_size(data, measure="RR", labels="author", **_COUNTS))
        assert m.es.inputs is not None and len(m.es.inputs["ai"]) == 4
        df = _layer_data(labbe_plot(m), -1)
        assert sorted(df["label"]) == ["A", "C", "D", "E"]

    def test_equal_precision(self) -> None:
        es = gd.effect_size(_DATA.iloc[[0, 0]], measure="RR", **_COUNTS)
        np.testing.assert_array_equal(_labbe_data(gd.meta(es, method="FE"))["cex"], [1.0, 1.0])

    def test_polars_input(self) -> None:
        polars = pytest.importorskip("polars")
        es = gd.effect_size(polars.from_pandas(_DATA), measure="RR", **_COUNTS)
        assert isinstance(labbe_plot(gd.meta(es)), alt.LayerChart)


class TestLabbeErrors:
    def test_not_a_model(self) -> None:
        with pytest.raises(TypeError, match="MetaResult"):
            labbe_plot(_DATA)  # type: ignore[arg-type]

    def test_measure(self) -> None:
        es = gd.effect_size(
            pd.DataFrame({"xi": [3, 5, 8], "ni": [20, 30, 40]}), measure="PLO", xi="xi", ni="ni"
        )
        with pytest.raises(ValueError, match='"OR", "RR", "RD" or "IRR"'):
            labbe_plot(gd.meta(es))

    def test_precomputed(self) -> None:
        es = _es("OR")
        byo = gd.effect_size(pd.DataFrame({"y": es.yi, "v": es.vi}), yi="y", vi="v", measure="OR")
        with pytest.raises(ValueError, match="study counts"):
            labbe_plot(gd.meta(byo))

    def test_no_finite_estimate(self) -> None:
        tab = pd.DataFrame({"ai": [3, 1, 4], "bi": [47, 49, 46], "ci": [0, 0, 0], "di": [50] * 3})
        mh = gd.meta_mh(tab, **_COUNTS)
        with pytest.raises(ValueError, match="finite pooled estimate"):
            labbe_plot(mh)

    def test_nothing_to_plot(self) -> None:
        # Every table has a zero cell, so with no continuity correction no arm has a finite log
        # odds; the Mantel-Haenszel odds ratio is still 1.
        tab = pd.DataFrame({"ai": [0, 5], "bi": [10, 0], "ci": [5, 10], "di": [10, 10]})
        mh = gd.meta_mh(tab, cc=None, **_COUNTS)
        assert mh.estimate == pytest.approx(0.0)
        with pytest.raises(ValueError, match="no study"):
            labbe_plot(mh)
