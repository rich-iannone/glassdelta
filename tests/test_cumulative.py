"""Tests for cumulative() and CumulativeResult (glassdelta._models / glassdelta._render_gt)."""

from __future__ import annotations

import numpy as np
import pytest

from glassdelta._effect_sizes import EffectSizeResult
from glassdelta._models import CumulativeResult, cumulative, meta
from glassdelta._render_gt import cumulative_forest_plot, cumulative_plot

# ── Shared fixture data ───────────────────────────────────────────────────────

YI = np.array([0.1, 0.3, 0.5, 0.2, 0.4, 0.6])
VI = np.array([0.01, 0.02, 0.015, 0.025, 0.012, 0.018])
K = 6


def _es(measure: str = "SMD") -> EffectSizeResult:
    return EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure=measure)


def _result(es: EffectSizeResult | None = None, method: str = "REML", **kwargs):
    if es is None:
        es = _es()
    return meta(es, method=method, **kwargs)


# ── cumulative() ──────────────────────────────────────────────────────────────


class TestCumulative:
    def test_returns_cumulative_result(self) -> None:
        r = cumulative(_es(), _result())
        assert isinstance(r, CumulativeResult)

    def test_k_correct(self) -> None:
        r = cumulative(_es(), _result())
        assert r.k == K

    def test_labels_length(self) -> None:
        r = cumulative(_es(), _result())
        assert len(r.labels) == K

    def test_estimates_shape(self) -> None:
        r = cumulative(_es(), _result())
        assert r.estimates.shape == (K,)

    def test_ci_lows_shape(self) -> None:
        r = cumulative(_es(), _result())
        assert r.ci_lows.shape == (K,)

    def test_ci_highs_shape(self) -> None:
        r = cumulative(_es(), _result())
        assert r.ci_highs.shape == (K,)

    def test_ses_shape(self) -> None:
        r = cumulative(_es(), _result())
        assert r.ses.shape == (K,)

    def test_tau2s_shape(self) -> None:
        r = cumulative(_es(), _result())
        assert r.tau2s.shape == (K,)

    def test_i2s_shape(self) -> None:
        r = cumulative(_es(), _result())
        assert r.i2s.shape == (K,)

    def test_first_step_nan_for_re(self) -> None:
        r = cumulative(_es(), _result(method="REML"))
        assert np.isnan(r.estimates[0])

    def test_first_step_not_nan_for_fe(self) -> None:
        r = cumulative(_es(), _result(method="FE"))
        assert not np.isnan(r.estimates[0])

    def test_last_estimate_matches_full_pooling(self) -> None:
        m = _result()
        r = cumulative(_es(), m)
        assert r.estimates[-1] == pytest.approx(m.estimate, rel=1e-6)

    def test_ci_contains_estimate_for_valid_steps(self) -> None:
        r = cumulative(_es(), _result())
        for i in range(K):
            if not np.isnan(r.estimates[i]):
                assert r.ci_lows[i] < r.estimates[i] < r.ci_highs[i]

    def test_tau2s_nonnegative_for_valid_steps(self) -> None:
        r = cumulative(_es(), _result())
        for i in range(K):
            if not np.isnan(r.tau2s[i]):
                assert r.tau2s[i] >= 0

    def test_i2s_nonnegative_for_valid_steps(self) -> None:
        r = cumulative(_es(), _result())
        for i in range(K):
            if not np.isnan(r.i2s[i]):
                assert r.i2s[i] >= 0

    def test_default_order(self) -> None:
        r = cumulative(_es(), _result())
        assert r.order == list(range(K))

    def test_custom_order_reorders_labels(self) -> None:
        custom_order = [5, 4, 3, 2, 1, 0]
        es = _es()
        r = cumulative(es, _result(), order=custom_order)
        assert r.labels[0] == f"Study {custom_order[0] + 1}"
        assert r.labels[-1] == f"Study {custom_order[-1] + 1}"

    def test_invalid_order_raises_value_error(self) -> None:
        with pytest.raises(ValueError):
            cumulative(_es(), _result(), order=[0, 1, 2, 3, 4, 99])

    def test_order_stored_correctly(self) -> None:
        custom_order = [2, 0, 1, 5, 3, 4]
        r = cumulative(_es(), _result(), order=custom_order)
        assert r.order == custom_order

    def test_original_stored(self) -> None:
        m = _result()
        r = cumulative(_es(), m)
        assert r.original is m

    def test_method_propagated(self) -> None:
        r = cumulative(_es(), _result(method="DL"))
        assert r.method == "DL"

    def test_conf_level_propagated(self) -> None:
        m = meta(_es(), conf_level=0.90)
        r = cumulative(_es(), m)
        assert r.conf_level == 0.90

    def test_fe_with_hartung_knapp_skips_first_step(self) -> None:
        # HK needs two studies, so step 1 is NaN, as for random effects.
        fe = cumulative(_es(), _result(method="FE"))
        hk = cumulative(_es(), _result(method="FE", hartung_knapp=True))
        assert np.isfinite(fe.estimates[0])
        assert np.isnan(hk.estimates[0])
        assert np.all(np.isfinite(hk.estimates[1:]))

    def test_pi_type_propagated(self) -> None:
        r = cumulative(_es(), _result(pi_type="t"))
        assert r.original.pi_type == "t"

    def test_hartung_knapp_propagated(self) -> None:
        m = meta(_es(), hartung_knapp=True)
        r = cumulative(_es(), m)
        assert r.hartung_knapp is True

    def test_measure_propagated(self) -> None:
        es = _es("OR")
        r = cumulative(es, _result(es))
        assert r.measure == "OR"

    def test_labels_from_es_labels(self) -> None:
        lbls = ["A", "B", "C", "D", "E", "F"]
        es = EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure="SMD", labels=lbls)
        r = cumulative(es, meta(es))
        assert r.labels == lbls

    def test_default_labels_when_none(self) -> None:
        r = cumulative(_es(), _result())
        assert r.labels[0] == "Study 1"
        assert r.labels[-1] == f"Study {K}"

    def test_accessible_from_top_level(self) -> None:
        import glassdelta as gd

        r = gd.cumulative(_es(), _result())
        assert isinstance(r, gd.CumulativeResult)

    def test_method_on_meta_result(self) -> None:
        m = _result()
        r = m.cumulative(_es())
        assert isinstance(r, CumulativeResult)
        assert r.k == K


# ── CumulativeResult.plot() ───────────────────────────────────────────────────


class TestCumulativePlot:
    def test_returns_hconcat_chart(self) -> None:
        alt = pytest.importorskip("altair")
        r = cumulative(_es(), _result())
        chart = cumulative_plot(r)
        assert isinstance(chart, alt.HConcatChart)

    def test_plot_method_returns_hconcat(self) -> None:
        alt = pytest.importorskip("altair")
        r = cumulative(_es(), _result())
        chart = r.plot()
        assert isinstance(chart, alt.HConcatChart)

    def test_back_transform_true_or_produces_odds_ratio(self) -> None:
        pytest.importorskip("altair")
        es_or = EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure="OR")
        r = cumulative(es_or, meta(es_or))
        spec_str = str(cumulative_plot(r, back_transform=True).to_dict())
        assert "Odds Ratio" in spec_str

    def test_back_transform_false_or_produces_log_odds_ratio(self) -> None:
        pytest.importorskip("altair")
        es_or = EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure="OR")
        r = cumulative(es_or, meta(es_or))
        spec_str = str(cumulative_plot(r, back_transform=False).to_dict())
        assert "Log Odds Ratio" in spec_str

    def test_x_label_reflected_in_spec(self) -> None:
        pytest.importorskip("altair")
        r = cumulative(_es(), _result())
        spec_str = str(cumulative_plot(r, x_label="Custom Label").to_dict())
        assert "Custom Label" in spec_str

    def test_width_accepted(self) -> None:
        pytest.importorskip("altair")
        r = cumulative(_es(), _result())
        chart = cumulative_plot(r, width=900)
        assert chart is not None

    def test_hk_note_in_footer(self) -> None:
        pytest.importorskip("altair")
        m = meta(_es(), hartung_knapp=True)
        r = cumulative(_es(), m)
        spec_str = str(cumulative_plot(r).to_dict())
        assert "HK-adjusted" in spec_str

    def test_no_hk_note_without_hartung_knapp(self) -> None:
        pytest.importorskip("altair")
        r = cumulative(_es(), _result())
        spec_str = str(cumulative_plot(r).to_dict())
        assert "HK-adjusted" not in spec_str

    def test_orange_reference_line_value_in_footer(self) -> None:
        pytest.importorskip("altair")
        m = _result()
        r = cumulative(_es(), m)
        spec_str = str(cumulative_plot(r).to_dict())
        ref_val = f"{m.estimate:.3f}"
        assert ref_val in spec_str


# ── CumulativeResult.__repr__() ───────────────────────────────────────────────


class TestCumulativeRepr:
    def test_contains_class_name(self) -> None:
        r = cumulative(_es(), _result())
        assert "CumulativeResult" in repr(r)

    def test_contains_method_name(self) -> None:
        r = cumulative(_es(), _result(method="REML"))
        assert "REML" in repr(r)

    def test_first_re_step_shows_insufficient(self) -> None:
        r = cumulative(_es(), _result(method="REML"))
        rep = repr(r)
        assert "(k=1, insufficient)" in rep

    def test_valid_steps_show_estimate_values(self) -> None:
        r = cumulative(_es(), _result())
        rep = repr(r)
        # Step 2 (index 1) should be valid and contain "est="
        assert "est=" in rep


# ── CumulativeResult.forest() ─────────────────────────────────────────────────


class TestCumulativeForestPlot:
    def test_returns_hconcat_chart(self) -> None:
        alt = pytest.importorskip("altair")
        r = cumulative(_es(), _result())
        chart = cumulative_forest_plot(r)
        assert isinstance(chart, alt.HConcatChart)

    def test_method_on_cumulative_result(self) -> None:
        pytest.importorskip("altair")
        r = cumulative(_es(), _result())
        chart = r.forest()
        assert chart is not None

    def test_spec_has_hconcat(self) -> None:
        pytest.importorskip("altair")
        r = cumulative(_es(), _result())
        spec_str = str(cumulative_forest_plot(r).to_dict())
        assert "hconcat" in spec_str

    def test_study_labels_appear(self) -> None:
        pytest.importorskip("altair")
        r = cumulative(_es(), _result())
        spec_str = str(cumulative_forest_plot(r).to_dict())
        assert "Study" in spec_str

    def test_footer_contains_method(self) -> None:
        pytest.importorskip("altair")
        r = cumulative(_es(), _result(method="DL"))
        spec_str = str(cumulative_forest_plot(r).to_dict())
        assert "DL" in spec_str

    def test_back_transform_or(self) -> None:
        pytest.importorskip("altair")
        es_or = EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure="OR")
        r = cumulative(es_or, meta(es_or))
        spec_str = str(cumulative_forest_plot(r, back_transform=True).to_dict())
        assert "Odds Ratio" in spec_str

    def test_no_back_transform(self) -> None:
        pytest.importorskip("altair")
        es_or = EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure="OR")
        r = cumulative(es_or, meta(es_or))
        spec_str = str(cumulative_forest_plot(r, back_transform=False).to_dict())
        assert "Log" in spec_str

    def test_custom_width(self) -> None:
        pytest.importorskip("altair")
        r = cumulative(_es(), _result())
        chart = cumulative_forest_plot(r, width=900)
        assert chart is not None

    def test_custom_x_label(self) -> None:
        pytest.importorskip("altair")
        r = cumulative(_es(), _result())
        spec_str = str(cumulative_forest_plot(r, x_label="My Label").to_dict())
        assert "My Label" in spec_str

    @pytest.mark.parametrize("method", ["DL", "REML", "ML", "PM", "EB", "SJ", "FE"])
    def test_all_methods_render(self, method: str) -> None:
        pytest.importorskip("altair")
        r = cumulative(_es(), _result(method=method))
        chart = cumulative_forest_plot(r)
        assert chart is not None

    def test_cumulative_forest_exported(self) -> None:
        import glassdelta as gd

        assert hasattr(gd, "cumulative_forest_plot")
        assert callable(gd.cumulative_forest_plot)
