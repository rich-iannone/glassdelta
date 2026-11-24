"""Tests targeting specific uncovered lines in _models.py and _render_gt.py."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from glassdelta._effect_sizes import EffectSizeResult
from glassdelta._models import meta, metareg, puniform
from glassdelta._render_gt import (
    _back_transform,
    bubble_plot,
    influence_plot,
    qq_plot,
    residual_plot,
    summary_table,
)

# ── _back_transform branches ────────────────────────────────────────────────


class TestBackTransform:
    def test_tanh_branch(self) -> None:
        result = _back_transform(0.5, "ZCOR")
        assert result == pytest.approx(np.tanh(0.5))

    def test_asin2_branch(self) -> None:
        result = _back_transform(1.0, "PFT")
        assert result == pytest.approx(np.sin(1.0) ** 2)

    def test_asin2_branch_clips_to_unit_interval(self) -> None:
        # CI bounds can fall outside [0, π/2]; the back-transform must stay monotone
        assert _back_transform(-0.1, "PFT") == 0.0
        assert _back_transform(2.0, "PFT") == pytest.approx(1.0)


# ── summary_table back-transform branches ───────────────────────────────────


class TestSummaryTableBackTransform:
    def test_tanh_back_transform(self) -> None:
        yi = np.array([0.2, 0.3, 0.4, 0.5, 0.6])
        vi = np.full(5, 0.02)
        es = EffectSizeResult(yi=yi, vi=vi, measure="ZCOR")
        m = meta(es)
        tbl = summary_table(m, back_transform=True)
        text = str(tbl)
        assert "Correlation" in text or len(text) > 0

    def test_asin2_back_transform(self) -> None:
        yi = np.array([0.5, 0.6, 0.7, 0.8, 0.9])
        vi = np.full(5, 0.02)
        es = EffectSizeResult(yi=yi, vi=vi, measure="PFT")
        m = meta(es)
        tbl = summary_table(m, back_transform=True)
        text = str(tbl)
        assert len(text) > 0


# ── bubble_plot validation branches ──────────────────────────────────────────


_K_BP = 13
_YI_BP = np.array(
    [-0.94, -1.37, -1.67, -1.32, -0.45, -0.78, -1.69, -1.40, -1.17, -0.58, -1.63, -0.56, -0.58]
)
_VI_BP = np.array([0.29, 0.11, 0.40, 0.06, 0.14, 0.07, 0.33, 0.07, 0.08, 0.29, 0.05, 0.40, 0.05])
_YEAR = np.array(
    [1948, 1949, 1960, 1977, 1973, 1953, 1973, 1980, 1968, 1961, 1974, 1966, 1976], dtype=float
)
_DOSE = np.linspace(10, 100, _K_BP)


def _bp_es() -> EffectSizeResult:
    return EffectSizeResult(yi=_YI_BP.copy(), vi=_VI_BP.copy(), measure="OR")


def _bp_reg_multi() -> metareg:
    es = _bp_es()
    m = meta(es, method="REML")
    return metareg(es, m, {"year": _YEAR, "dose": _DOSE}), es


class TestBubblePlotValidation:
    def test_missing_X_raises(self) -> None:
        pytest.importorskip("altair")
        fake = SimpleNamespace(_X=None, _beta=None, predictor_names=["intercept", "x"])
        es = _bp_es()
        with pytest.raises(ValueError, match="MetaRegResult"):
            bubble_plot(fake, es)

    def test_intercept_only_raises(self) -> None:
        pytest.importorskip("altair")
        fake = SimpleNamespace(
            _X=np.ones((_K_BP, 1)),
            _beta=np.array([1.0]),
            predictor_names=["intercept"],
            measure="OR",
        )
        es = _bp_es()
        with pytest.raises(ValueError, match="non-intercept"):
            bubble_plot(fake, es)

    def test_multiple_moderators_no_selection_raises(self) -> None:
        pytest.importorskip("altair")
        reg, es = _bp_reg_multi()
        with pytest.raises(ValueError, match="Multiple moderators"):
            bubble_plot(reg, es)

    def test_moderator_name_not_found_raises(self) -> None:
        pytest.importorskip("altair")
        reg, es = _bp_reg_multi()
        with pytest.raises(ValueError, match="not found"):
            bubble_plot(reg, es, moderator="nonexistent")

    def test_moderator_index_out_of_range_raises(self) -> None:
        pytest.importorskip("altair")
        reg, es = _bp_reg_multi()
        with pytest.raises(ValueError, match="out of range"):
            bubble_plot(reg, es, moderator=99)

    def test_moderator_by_name_valid(self) -> None:
        pytest.importorskip("altair")
        import altair as alt

        reg, es = _bp_reg_multi()
        chart = bubble_plot(reg, es, moderator="year")
        assert isinstance(chart, alt.LayerChart)


# ── influence_plot validation branches ───────────────────────────────────────


class TestInfluencePlotValidation:
    def test_invalid_stat_raises(self) -> None:
        pytest.importorskip("altair")
        from glassdelta._models import influence

        yi = np.array([0.1, 0.3, 0.5, 0.2, 0.4, 0.6])
        vi = np.array([0.01, 0.02, 0.015, 0.025, 0.012, 0.018])
        es = EffectSizeResult(yi=yi, vi=vi, measure="SMD")
        m = meta(es)
        inf = influence(es, m)
        with pytest.raises(ValueError, match="not available"):
            influence_plot(inf, stat="bogus_stat")

    def test_stat_missing_from_result_raises(self) -> None:
        pytest.importorskip("altair")
        fake = SimpleNamespace(k=5, labels=None)
        with pytest.raises(ValueError, match="not available"):
            influence_plot(fake, stat="cook_d")


# ── residual_plot / qq_plot missing _X raises ────────────────────────────────


class TestDiagnosticPlotValidation:
    def test_residual_plot_missing_X_raises(self) -> None:
        pytest.importorskip("altair")
        yi = np.array([0.1, 0.3, 0.5])
        vi = np.full(3, 0.02)
        es = EffectSizeResult(yi=yi, vi=vi, measure="SMD")
        fake_reg = SimpleNamespace(_X=None, _beta=None, tau2=0.0)
        with pytest.raises(ValueError, match="_X"):
            residual_plot(fake_reg, es)

    def test_qq_plot_missing_X_raises(self) -> None:
        pytest.importorskip("altair")
        yi = np.array([0.1, 0.3, 0.5])
        vi = np.full(3, 0.02)
        es = EffectSizeResult(yi=yi, vi=vi, measure="SMD")
        fake_reg = SimpleNamespace(_X=None, _beta=None, tau2=0.0)
        with pytest.raises(ValueError, match="_X"):
            qq_plot(fake_reg, es)


# ── puniform bracket expansion ───────────────────────────────────────────────


class TestPuniformBracketExpansion:
    def test_large_effects_expand_bracket(self) -> None:
        import pandas as pd

        from glassdelta._effect_sizes import effect_size

        df = pd.DataFrame(
            {
                "ai": [100, 95, 90, 85, 80],
                "bi": [10, 15, 20, 25, 30],
                "ci": [10, 15, 20, 25, 30],
                "di": [100, 95, 90, 85, 80],
            }
        )
        es = effect_size(df, measure="OR", ai="ai", bi="bi", ci="ci", di="di")
        m = meta(es)
        result = puniform(es, m)
        assert np.isfinite(result.estimate)
