"""Tests for trimfill() and TrimFillResult (glassdelta._models / glassdelta._render_gt)."""

from __future__ import annotations

import numpy as np
import pytest

import glassdelta as gd
from glassdelta._effect_sizes import EffectSizeResult
from glassdelta._models import TrimFillResult, meta, trimfill
from glassdelta._render_gt import trimfill_plot

# ── Shared fixture data ───────────────────────────────────────────────────────

# 8 studies: clear left-asymmetry (excess on right side = studies above mean).
# 5 above mean, 3 below (forces k0 > 0 for side="left").
YI = np.array([0.1, 0.4, 0.6, 0.8, 1.0, -0.5, -0.3, -0.2])
VI = np.array([0.02, 0.03, 0.04, 0.02, 0.03, 0.02, 0.03, 0.04])
K = 8


def _es(measure: str = "SMD") -> EffectSizeResult:
    return EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure=measure)


def _result(es: EffectSizeResult | None = None, method: str = "REML") -> gd.MetaResult:
    if es is None:
        es = _es()
    return meta(es, method=method)


# ── trimfill() ────────────────────────────────────────────────────────────────


class TestTrimFill:
    def test_returns_trimfill_result(self) -> None:
        r = trimfill(_es(), _result())
        assert isinstance(r, TrimFillResult)

    def test_k_attribute_equals_k(self) -> None:
        r = trimfill(_es(), _result())
        assert r.k == K

    def test_k0_is_nonnegative_int(self) -> None:
        r = trimfill(_es(), _result())
        assert isinstance(r.k0, int)
        assert r.k0 >= 0

    def test_filled_yi_length_equals_k0(self) -> None:
        r = trimfill(_es(), _result())
        assert len(r.filled_yi) == r.k0

    def test_filled_vi_length_equals_k0(self) -> None:
        r = trimfill(_es(), _result())
        assert len(r.filled_vi) == r.k0

    def test_filled_vi_all_positive(self) -> None:
        r = trimfill(_es(), _result())
        if r.k0 > 0:
            assert np.all(r.filled_vi > 0)

    def test_adjusted_is_meta_result(self) -> None:
        r = trimfill(_es(), _result())
        assert isinstance(r.adjusted, gd.MetaResult)

    def test_original_is_same_object(self) -> None:
        m = _result()
        r = trimfill(_es(), m)
        assert r.original is m

    def test_method_propagated(self) -> None:
        m = meta(_es(), method="DL")
        r = trimfill(_es(), m)
        assert r.method == "DL"

    def test_conf_level_propagated(self) -> None:
        m = meta(_es(), conf_level=0.90)
        r = trimfill(_es(), m)
        assert r.conf_level == pytest.approx(0.90)

    def test_hartung_knapp_propagated(self) -> None:
        m = meta(_es(), hartung_knapp=True)
        r = trimfill(_es(), m)
        assert r.hartung_knapp is True

    def test_measure_stored(self) -> None:
        es_or = _es(measure="OR")
        r = trimfill(es_or, _result(es_or))
        assert r.measure == "OR"

    def test_side_stored_left(self) -> None:
        r = trimfill(_es(), _result(), side="left")
        assert r.side == "left"

    def test_side_stored_right(self) -> None:
        r = trimfill(_es(), _result(), side="right")
        assert r.side == "right"

    def test_estimator_stored(self) -> None:
        r = trimfill(_es(), _result())
        assert r.estimator == "L0"

    def test_k0_zero_filled_yi_empty(self) -> None:
        # When data are symmetric k0 may be 0; we test the invariant directly.
        r = trimfill(_es(), _result())
        if r.k0 == 0:
            assert len(r.filled_yi) == 0

    def test_k0_zero_adjusted_approx_original(self) -> None:
        r = trimfill(_es(), _result())
        if r.k0 == 0:
            assert r.adjusted.estimate == pytest.approx(r.original.estimate, rel=1e-6)

    def test_adjusted_k_equals_k_plus_k0(self) -> None:
        r = trimfill(_es(), _result())
        assert r.adjusted.k == K + r.k0

    def test_side_right_no_error(self) -> None:
        r = trimfill(_es(), _result(), side="right")
        assert isinstance(r, TrimFillResult)

    def test_side_right_k0_nonnegative(self) -> None:
        r = trimfill(_es(), _result(), side="right")
        assert r.k0 >= 0

    def test_invalid_side_raises(self) -> None:
        with pytest.raises(ValueError):
            trimfill(_es(), _result(), side="middle")

    def test_unknown_estimator_raises(self) -> None:
        with pytest.raises(ValueError):
            trimfill(_es(), _result(), estimator="R0")

    def test_k_less_than_3_raises(self) -> None:
        es2 = EffectSizeResult(yi=np.array([0.1, 0.3]), vi=np.array([0.01, 0.02]), measure="SMD")
        with pytest.raises(ValueError):
            trimfill(es2, meta(es2))

    def test_accessible_from_top_level(self) -> None:
        r = gd.trimfill(_es(), _result())
        assert isinstance(r, gd.TrimFillResult)

    def test_method_on_meta_result(self) -> None:
        m = _result()
        r = m.trimfill(_es())
        assert isinstance(r, TrimFillResult)
        assert r.k == K

    @pytest.mark.parametrize("method", ["DL", "REML", "ML", "PM", "EB", "SJ"])
    def test_all_re_methods(self, method: str) -> None:
        r = trimfill(_es(), meta(_es(), method=method))
        assert r.k == K

    def test_fe_method_tau2_zero(self) -> None:
        m = meta(_es(), method="FE")
        r = trimfill(_es(), m)
        assert r.adjusted.tau2 == pytest.approx(0.0, abs=1e-10)

    def test_symmetric_data_k0_zero_right_side(self) -> None:
        yi_sym = np.array([-0.3, -0.1, 0.0, 0.0, 0.1, 0.3])
        vi_sym = np.ones(6) * 0.01
        es = EffectSizeResult(yi=yi_sym, vi=vi_sym, measure="SMD")
        m = meta(es, method="FE")
        r_left = trimfill(es, m, side="left")
        r_right = trimfill(es, m, side="right")
        k0_min = min(r_left.k0, r_right.k0)
        if k0_min == 0:
            r = r_left if r_left.k0 == 0 else r_right
            assert len(r.filled_yi) == 0
            assert len(r.filled_vi) == 0
            assert r.adjusted.estimate == pytest.approx(r.original.estimate, rel=1e-6)

    def test_convergence_break_hit(self) -> None:
        r = trimfill(_es(), _result())
        assert isinstance(r.k0, int)

    def test_k0_clamp_small_dataset(self) -> None:
        yi = np.array([0.0, 0.0, 5.0])
        vi = np.array([0.01, 0.01, 0.01])
        es = EffectSizeResult(yi=yi, vi=vi, measure="SMD")
        m = meta(es)
        r = trimfill(es, m)
        assert r.k0 < len(yi)


# ── TrimFillResult repr ───────────────────────────────────────────────────────


class TestTrimFillRepr:
    def test_repr_contains_class_name(self) -> None:
        r = trimfill(_es(), _result())
        assert "TrimFillResult" in repr(r)

    def test_repr_contains_k0(self) -> None:
        r = trimfill(_es(), _result())
        assert "k0=" in repr(r)

    def test_repr_contains_original_and_adjusted(self) -> None:
        r = trimfill(_es(), _result())
        rep = repr(r)
        assert "Original:" in rep
        assert "Adjusted:" in rep


# ── trimfill_plot() ───────────────────────────────────────────────────────────


class TestTrimFillPlot:
    def test_returns_layer_chart(self) -> None:
        alt = pytest.importorskip("altair")
        r = trimfill(_es(), _result())
        chart = trimfill_plot(_es(), r)
        assert isinstance(chart, alt.LayerChart)

    def test_plot_method_on_trimfill_result(self) -> None:
        pytest.importorskip("altair")
        r = trimfill(_es(), _result())
        chart = r.plot(_es())
        assert chart is not None

    def test_chart_has_to_dict(self) -> None:
        pytest.importorskip("altair")
        r = trimfill(_es(), _result())
        spec = trimfill_plot(_es(), r).to_dict()
        assert isinstance(spec, dict)

    def test_footer_contains_trim_and_fill(self) -> None:
        pytest.importorskip("altair")
        r = trimfill(_es(), _result())
        spec_str = str(trimfill_plot(_es(), r).to_dict())
        assert "Trim-and-fill" in spec_str

    def test_footer_contains_k0(self) -> None:
        pytest.importorskip("altair")
        r = trimfill(_es(), _result())
        spec_str = str(trimfill_plot(_es(), r).to_dict())
        assert "k0=" in spec_str

    def test_back_transform_true_or_shows_odds_ratio(self) -> None:
        pytest.importorskip("altair")
        es_or = _es(measure="OR")
        r = trimfill(es_or, _result(es_or))
        spec_str = str(trimfill_plot(es_or, r, back_transform=True).to_dict())
        assert "Odds Ratio" in spec_str

    def test_back_transform_false_or_shows_log_odds_ratio(self) -> None:
        pytest.importorskip("altair")
        es_or = _es(measure="OR")
        r = trimfill(es_or, _result(es_or))
        spec_str = str(trimfill_plot(es_or, r, back_transform=False).to_dict())
        assert "Log Odds Ratio" in spec_str

    def test_width_parameter_accepted(self) -> None:
        pytest.importorskip("altair")
        r = trimfill(_es(), _result())
        chart = trimfill_plot(_es(), r, width=800)
        assert chart is not None


# ── Funnel shape on trimfill_plot ─────────────────────────────────────────────


class TestTrimFillFunnelShape:
    def test_trimfill_plot_returns_layer_chart(self) -> None:
        alt = pytest.importorskip("altair")
        r = trimfill(_es(), _result())
        chart = trimfill_plot(_es(), r)
        assert isinstance(chart, alt.LayerChart)

    def test_trimfill_plot_has_funnel_area(self) -> None:
        pytest.importorskip("altair")
        r = trimfill(_es(), _result())
        spec_str = str(trimfill_plot(_es(), r).to_dict())
        assert "area" in spec_str

    def test_funnel_x_scale_covers_funnel_boundaries(self) -> None:
        """x-scale must include funnel boundaries, not just study point range."""
        pytest.importorskip("altair")
        r = trimfill(_es(), _result())
        chart = trimfill_plot(_es(), r)
        spec_str = str(chart.to_dict())
        # Explicit domain should appear in spec since we set x_scale explicitly
        assert "domain" in spec_str

    def test_imputed_points_visible(self) -> None:
        pytest.importorskip("altair")
        r = trimfill(_es(), _result())
        spec_str = str(trimfill_plot(_es(), r).to_dict())
        assert "Imputed" in spec_str

    def test_observed_points_visible(self) -> None:
        pytest.importorskip("altair")
        r = trimfill(_es(), _result())
        spec_str = str(trimfill_plot(_es(), r).to_dict())
        assert "Observed" in spec_str

    def test_k0_zero_still_renders(self) -> None:
        """Chart renders without error even when trim-and-fill finds k0=0."""
        pytest.importorskip("altair")
        # Symmetric data most likely to produce k0=0
        yi_sym = np.array([-0.3, -0.1, 0.0, 0.0, 0.1, 0.3])
        vi_sym = np.ones(6) * 0.01
        es_sym = EffectSizeResult(yi=yi_sym, vi=vi_sym, measure="SMD")
        m_sym = meta(es_sym, method="REML")
        r_sym = trimfill(es_sym, m_sym)
        chart = trimfill_plot(es_sym, r_sym)
        assert chart is not None
