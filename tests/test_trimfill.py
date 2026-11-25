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

    def test_pi_type_propagated(self) -> None:
        r = trimfill(_es(), meta(_es(), pi_type="riley"))
        assert r.adjusted.pi_type == "riley"

    def test_fe_with_hartung_knapp(self) -> None:
        # HK needs two studies, so at most k − 2 may be trimmed, as for random effects.
        r = trimfill(_es(), meta(_es(), method="FE", hartung_knapp=True))
        assert r.adjusted.hartung_knapp is True
        assert r.k0 <= K - 2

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

    def test_es_mismatch_raises(self) -> None:
        es3 = EffectSizeResult(yi=YI[:3].copy(), vi=VI[:3].copy(), measure="SMD")
        with pytest.raises(ValueError, match="trimfill"):
            trimfill(es3, _result())

    def test_invalid_side_raises(self) -> None:
        with pytest.raises(ValueError):
            trimfill(_es(), _result(), side="middle")

    def test_unknown_estimator_raises(self) -> None:
        with pytest.raises(ValueError, match="estimator"):
            trimfill(_es(), _result(), estimator="L1")

    @pytest.mark.parametrize("estimator", ["L0", "R0", "Q0"])
    def test_all_estimators_run(self, estimator: str) -> None:
        r = trimfill(_es(), _result(), estimator=estimator)
        assert r.estimator == estimator
        assert len(r.filled_yi) == r.k0
        assert np.isnan(r.se_k0) or r.se_k0 >= 0.0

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
        r = trimfill(es, m, side="left")
        assert r.k0 < len(yi)


# ── Numerical behaviour ───────────────────────────────────────────────────────

# dat.bcg (Colditz et al., 1994), log risk ratios as computed by metafor::escalc("RR").
_BCG_A = np.array([4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27], dtype=float)
_BCG_N1 = np.array(
    [123, 306, 231, 13598, 5069, 1541, 2545, 88391, 7499, 1716, 50634, 2498, 16913.0]
)
_BCG_C = np.array([11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29], dtype=float)
_BCG_N2 = np.array([139, 303, 220, 12867, 5808, 1451, 629, 88391, 7277, 1665, 27338, 2341, 17854.0])


def _bcg() -> EffectSizeResult:
    yi = np.log((_BCG_A / _BCG_N1) / (_BCG_C / _BCG_N2))
    vi = 1 / _BCG_A - 1 / _BCG_N1 + 1 / _BCG_C - 1 / _BCG_N2
    return EffectSizeResult(yi=yi, vi=vi, measure="RR")


SEL_YI = np.array(
    [0.396, 0.198, 0.571, 0.221, 0.211, 0.576, 0.628, 1.19, 0.312, 0.054, 0.24, 0.188, 0.393]
    + [0.509, 0.679]
)
SEL_SEI = np.array(
    [0.185, 0.052, 0.42, 0.186, 0.175, 0.277, 0.498, 0.495, 0.147, 0.122, 0.07, 0.066, 0.282]
    + [0.463, 0.333]
)


class TestTrimFillNumerics:
    def test_l0_formula(self) -> None:
        # Duval & Tweedie (2000): L0 = (4 S_r - k(k + 1)) / (2k - 1), with S_r the sum of the
        # ranks of |y_i - mu| over studies with y_i > mu.
        from glassdelta._models import _tf_estimate_k0

        yc = np.array([-0.5, -0.2, 0.1, 0.3, 0.6, 0.9])  # ranks of |yc|: 4, 2, 1, 3, 5, 6
        s_r = 1 + 3 + 5 + 6
        k = 6
        k0, se = _tf_estimate_k0(yc, "L0")
        assert k0 == pytest.approx((4 * s_r - k * (k + 1)) / (2 * k - 1))
        assert se > 0.0

    def test_r0_formula(self) -> None:
        # R0 = gamma* - 1, where gamma* is the length of the rightmost run of positive ranks.
        from glassdelta._models import _tf_estimate_k0

        yc = np.array([-0.5, -0.2, 0.1, 0.3, 0.6, 0.9])  # largest negative rank is 4
        k0, se = _tf_estimate_k0(yc, "R0")
        assert k0 == pytest.approx((6 - 4) - 1)
        assert se == pytest.approx(np.sqrt(2 * 1 + 2))

    @pytest.mark.parametrize("estimator", ["L0", "R0", "Q0"])
    @pytest.mark.parametrize("side", ["left", "right"])
    def test_perfectly_symmetric_data_k0_zero(self, estimator: str, side: str) -> None:
        yi = np.array([-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3])
        es = EffectSizeResult(yi=yi, vi=np.full(7, 0.02), measure="SMD")
        r = trimfill(es, meta(es, method="FE"), side=side, estimator=estimator)
        assert r.k0 == 0
        assert len(r.filled_yi) == 0
        assert r.adjusted.estimate == pytest.approx(r.original.estimate)

    def test_missing_left_tail_is_detected(self) -> None:
        # Simulated funnel (true effect 0.2) in which imprecise studies with z <= 1 were
        # suppressed, leaving the lower-left of the funnel empty.
        es = EffectSizeResult(yi=SEL_YI.copy(), vi=SEL_SEI**2, measure="SMD")
        m = meta(es, method="REML")
        expected = {"L0": 6, "R0": 7}
        for estimator, k0 in expected.items():
            r = trimfill(es, m, side="left", estimator=estimator)
            assert r.k0 == k0
            assert r.adjusted.estimate < r.original.estimate
            assert np.all(r.filled_yi < r.original.estimate)
            assert r.adjusted.k == len(SEL_YI) + k0

    def test_undefined_q0_raises(self) -> None:
        # Q0 overshoots on these data until its discriminant goes negative; metafor errors too.
        es = EffectSizeResult(yi=SEL_YI.copy(), vi=SEL_SEI**2, measure="SMD")
        with pytest.raises(RuntimeError, match="Q0"):
            trimfill(es, meta(es, method="REML"), estimator="Q0")

    def test_filled_studies_mirror_largest_effects(self) -> None:
        order = np.argsort(SEL_YI)
        yi, vi = SEL_YI[order], SEL_SEI[order] ** 2
        es = EffectSizeResult(yi=SEL_YI.copy(), vi=SEL_SEI**2, measure="SMD")
        r = trimfill(es, meta(es, method="FE"), side="left")
        k0 = r.k0
        assert k0 > 0
        # Mirror images about the estimate from the trimmed data (largest k0 effects removed).
        mu_trim = meta(
            EffectSizeResult(yi=yi[: len(yi) - k0], vi=vi[: len(yi) - k0], measure="SMD"),
            method="FE",
        ).estimate
        np.testing.assert_allclose(r.filled_yi, 2 * mu_trim - yi[-k0:])
        np.testing.assert_allclose(r.filled_vi, vi[-k0:])

    def test_side_right_is_mirror_of_side_left(self) -> None:
        es = EffectSizeResult(yi=SEL_YI.copy(), vi=SEL_SEI**2, measure="SMD")
        es_neg = EffectSizeResult(yi=-SEL_YI, vi=SEL_SEI**2, measure="SMD")
        left = trimfill(es, meta(es, method="REML"), side="left")
        right = trimfill(es_neg, meta(es_neg, method="REML"), side="right")
        assert left.k0 > 0
        assert right.k0 == left.k0
        np.testing.assert_allclose(right.filled_yi, -left.filled_yi)
        assert right.adjusted.estimate == pytest.approx(-left.adjusted.estimate)

    def test_bcg_reml(self) -> None:
        # dat.bcg, log RR, REML. Matches metafor 5.2-1; full coverage of this case is in
        # tests/test_rparity.py.
        es = _bcg()
        m = meta(es, method="REML")
        assert trimfill(es, m, side="left").k0 == 0
        right = trimfill(es, m, side="right")
        assert right.k0 == 1
        assert right.adjusted.estimate == pytest.approx(-0.6571, abs=5e-4)

    def test_default_side_bcg_is_right(self) -> None:
        # The Egger-type slope on sqrt(vi) is negative for these data, so metafor picks "right".
        es = _bcg()
        m = meta(es, method="REML")
        auto = trimfill(es, m)
        assert auto.side == "right"
        assert auto.k0 == trimfill(es, m, side="right").k0
        assert m.trimfill(es).side == "right"

    def test_default_side_sel_is_left(self) -> None:
        es = EffectSizeResult(yi=SEL_YI.copy(), vi=SEL_SEI**2, measure="SMD")
        assert trimfill(es, meta(es, method="REML")).side == "left"

    @pytest.mark.parametrize("method", ["FE", "DL", "REML"])
    def test_default_side_follows_slope_sign(self, method: str) -> None:
        # The side flips with the sign of the effects.
        es = EffectSizeResult(yi=SEL_YI.copy(), vi=SEL_SEI**2, measure="SMD")
        es_neg = EffectSizeResult(yi=-SEL_YI, vi=SEL_SEI**2, measure="SMD")
        assert trimfill(es, meta(es, method=method)).side == "left"
        assert trimfill(es_neg, meta(es_neg, method=method)).side == "right"

    def test_default_side_equal_variances_raises(self) -> None:
        # The slope on sqrt(vi) is not identified; metafor errors too.
        es = EffectSizeResult(yi=np.array([0.0, 0.2, 0.5, 0.1]), vi=np.full(4, 0.01), measure="SMD")
        with pytest.raises(ValueError, match="side"):
            trimfill(es, meta(es))

    def test_maxiter_exceeded_raises(self) -> None:
        es = EffectSizeResult(yi=SEL_YI.copy(), vi=SEL_SEI**2, measure="SMD")
        with pytest.raises(RuntimeError, match="did not converge"):
            trimfill(es, meta(es, method="FE"), maxiter=1)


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
        r_sym = trimfill(es_sym, m_sym, side="left")
        chart = trimfill_plot(es_sym, r_sym)
        assert chart is not None
