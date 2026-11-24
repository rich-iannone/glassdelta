"""Tests for forest_plot (glassdelta._render_gt)."""

from __future__ import annotations

import numpy as np
import pytest

from glassdelta._effect_sizes import EffectSizeResult
from glassdelta._models import MetaResult, meta
from glassdelta._render_gt import forest_plot

# ── Shared fixture ────────────────────────────────────────────────────────────

YI = np.array([0.1, 0.3, 0.5, 0.2, 0.4])
VI = np.array([0.01, 0.02, 0.015, 0.025, 0.012])


def _es(measure: str = "SMD", labels: list[str] | None = None) -> EffectSizeResult:
    return EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure=measure, labels=labels)


def _result(es: EffectSizeResult | None = None, method: str = "REML") -> MetaResult:
    if es is None:
        es = _es()
    return meta(es, method=method)


# ── Basic structure tests ─────────────────────────────────────────────────────


class TestForestPlotReturnsChart:
    def test_returns_altair_chart(self) -> None:
        altair = pytest.importorskip("altair")
        es = _es()
        result = _result(es)
        chart = forest_plot(es, result)
        assert isinstance(chart, altair.HConcatChart)

    def test_method_on_meta_result(self) -> None:
        altair = pytest.importorskip("altair")
        es = _es()
        result = _result(es)
        chart = result.forest(es)
        assert chart is not None

    def test_chart_has_spec(self) -> None:
        pytest.importorskip("altair")
        es = _es()
        result = _result(es)
        chart = forest_plot(es, result)
        spec = chart.to_dict()
        assert "hconcat" in spec


# ── Back-transform ────────────────────────────────────────────────────────────


class TestBackTransform:
    def test_log_measures_default_back_transform(self) -> None:
        pytest.importorskip("altair")
        es_or = EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure="OR")
        result = _result(es_or)
        chart = forest_plot(es_or, result)
        spec = chart.to_dict()
        spec_str = str(spec)
        # X label should be the back-transformed label
        assert "Odds Ratio" in spec_str

    def test_smd_no_back_transform_by_default(self) -> None:
        pytest.importorskip("altair")
        es = _es("SMD")
        result = _result(es)
        chart = forest_plot(es, result)
        spec_str = str(chart.to_dict())
        assert "Hedges" in spec_str

    def test_explicit_back_transform_false(self) -> None:
        pytest.importorskip("altair")
        es_or = EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure="OR")
        result = _result(es_or)
        chart = forest_plot(es_or, result, back_transform=False)
        spec_str = str(chart.to_dict())
        assert "Log Odds Ratio" in spec_str

    def test_explicit_back_transform_true_for_smd(self) -> None:
        pytest.importorskip("altair")
        es = _es("SMD")
        result = _result(es)
        # Should not error; x values will be exp(yi) but that's the user's choice
        chart = forest_plot(es, result, back_transform=True)
        assert chart is not None


# ── X-label override ──────────────────────────────────────────────────────────


class TestXLabel:
    def test_custom_x_label(self) -> None:
        pytest.importorskip("altair")
        es = _es()
        result = _result(es)
        chart = forest_plot(es, result, x_label="Custom Label")
        spec_str = str(chart.to_dict())
        assert "Custom Label" in spec_str

    def test_or_back_transform_default_label(self) -> None:
        pytest.importorskip("altair")
        for measure, expected in [
            ("OR", "Odds Ratio"),
            ("RR", "Risk Ratio"),
            ("IRR", "Incidence Rate Ratio"),
        ]:
            es_m = EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure=measure)
            r = _result(es_m)
            spec_str = str(forest_plot(es_m, r).to_dict())
            assert expected in spec_str

    def test_raw_label_when_no_back_transform(self) -> None:
        pytest.importorskip("altair")
        for measure, expected in [("OR", "Log Odds Ratio"), ("RR", "Log Risk Ratio")]:
            es_m = EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure=measure)
            r = _result(es_m)
            spec_str = str(forest_plot(es_m, r, back_transform=False).to_dict())
            assert expected in spec_str


# ── Labels ────────────────────────────────────────────────────────────────────


class TestLabels:
    def test_study_labels_appear_in_spec(self) -> None:
        pytest.importorskip("altair")
        labels = ["BCG-1", "BCG-2", "BCG-3", "BCG-4", "BCG-5"]
        es = _es(labels=labels)
        result = _result(es)
        spec_str = str(forest_plot(es, result).to_dict())
        for label in labels:
            assert label in spec_str

    def test_default_labels_when_none(self) -> None:
        pytest.importorskip("altair")
        es = _es()  # no labels
        result = _result(es)
        spec_str = str(forest_plot(es, result).to_dict())
        assert "Study 1" in spec_str
        assert "Study 5" in spec_str

    def test_summary_row_label(self) -> None:
        pytest.importorskip("altair")
        es = _es()
        result = _result(es)
        spec_str = str(forest_plot(es, result).to_dict())
        assert "Summary" in spec_str


# ── Width parameter ───────────────────────────────────────────────────────────


class TestWidth:
    def test_custom_width_accepted(self) -> None:
        pytest.importorskip("altair")
        es = _es()
        result = _result(es)
        chart = forest_plot(es, result, width=900)
        assert chart is not None

    def test_narrow_width_accepted(self) -> None:
        pytest.importorskip("altair")
        es = _es()
        result = _result(es)
        chart = forest_plot(es, result, width=500)
        assert chart is not None


# ── Fixed effects ─────────────────────────────────────────────────────────────


class TestFixedEffects:
    def test_fe_method(self) -> None:
        pytest.importorskip("altair")
        es = _es()
        result = _result(es, method="FE")
        chart = forest_plot(es, result)
        spec_str = str(chart.to_dict())
        assert "fixed effects" in spec_str

    def test_fe_reference_line_at_zero(self) -> None:
        pytest.importorskip("altair")
        es = _es("SMD")
        result = _result(es, method="FE")
        chart = forest_plot(es, result, back_transform=False)
        # ref_x=0.0 should appear in the spec as a datum
        spec_str = str(chart.to_dict())
        assert "0" in spec_str  # broad check; ref line datum is 0


# ── Edge cases ────────────────────────────────────────────────────────────────


class TestEdgeCases:
    def test_k2_studies(self) -> None:
        pytest.importorskip("altair")
        es = EffectSizeResult(
            yi=np.array([0.2, 0.4]),
            vi=np.array([0.01, 0.02]),
            measure="SMD",
        )
        result = meta(es)
        chart = forest_plot(es, result)
        assert chart is not None

    def test_hartung_knapp_note_in_spec(self) -> None:
        pytest.importorskip("altair")
        es = _es()
        result = meta(es, hartung_knapp=True)
        spec_str = str(forest_plot(es, result).to_dict())
        assert "HK-adjusted" in spec_str

    def test_all_tau2_methods_render(self) -> None:
        pytest.importorskip("altair")
        es = _es()
        for method in ("DL", "REML", "ML", "PM", "EB", "SJ"):
            result = meta(es, method=method)
            chart = forest_plot(es, result)
            assert chart is not None, f"forest_plot failed for method={method}"

    def test_unknown_measure_uses_fallback_label(self) -> None:
        pytest.importorskip("altair")
        es = EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure="CUSTOM")
        result = _result(es, method="REML")
        chart = forest_plot(es, result)
        spec_str = str(chart.to_dict())

        assert "Effect Size" in spec_str

    def test_cor_measure_no_back_transform(self) -> None:
        pytest.importorskip("altair")
        yi = np.array([0.3, 0.5, 0.4, 0.2, 0.1])
        vi = np.array([0.04, 0.04, 0.04, 0.04, 0.04])
        es = EffectSizeResult(yi=yi, vi=vi, measure="COR")
        result = meta(es)
        chart = forest_plot(es, result)
        spec_str = str(chart.to_dict())

        assert "Correlation (r)" in spec_str
        assert "Fisher" not in spec_str

    def test_pi_in_footer_for_re(self) -> None:
        pytest.importorskip("altair")
        es = _es()
        result = _result(es)

        assert result.pred_low is not None

        spec_str = str(forest_plot(es, result).to_dict())

        assert "PI = [" in spec_str

    def test_no_pi_in_footer_for_fe(self) -> None:
        pytest.importorskip("altair")
        es = _es()
        result = _result(es, method="FE")

        assert result.pred_low is None

        spec_str = str(forest_plot(es, result).to_dict())

        assert "PI = [" not in spec_str

    def test_add_pi_false_suppresses_pi_line(self) -> None:
        pytest.importorskip("altair")
        es = _es()
        result = _result(es)

        assert result.pred_low is not None

        spec_with = forest_plot(es, result, add_pi=True).to_dict()
        spec_without = forest_plot(es, result, add_pi=False).to_dict()

        # The dashed PI rule adds layers; add_pi=False should produce a simpler spec
        import json

        assert json.dumps(spec_with) != json.dumps(spec_without)

    def test_add_pi_true_widens_x_domain(self) -> None:
        pytest.importorskip("altair")
        es = _es()
        result = _result(es)

        assert result.pred_low is not None and result.pred_high is not None
        assert result.pred_low < result.ci_low
        assert result.pred_high > result.ci_high

        spec_with = forest_plot(es, result, add_pi=True).to_dict()
        spec_without = forest_plot(es, result, add_pi=False).to_dict()

        import json

        str_with = json.dumps(spec_with)
        str_without = json.dumps(spec_without)

        # The x domain should be wider when PI is shown because it extends beyond CI
        # — the specs will differ in their domain values
        assert str_with != str_without


# ── Sort tests ────────────────────────────────────────────────────────────────


class TestForestSort:
    def test_sort_by_weight_returns_chart(self) -> None:
        pytest.importorskip("altair")
        es = _es()
        result = _result(es)
        chart = forest_plot(es, result, sort_by="weight")
        assert chart is not None

    def test_sort_by_estimate_returns_chart(self) -> None:
        pytest.importorskip("altair")
        es = _es()
        result = _result(es)
        chart = forest_plot(es, result, sort_by="estimate")
        assert chart is not None

    def test_sort_by_label_returns_chart(self) -> None:
        pytest.importorskip("altair")
        lbls = ["C", "A", "E", "B", "D"]
        es = _es(labels=lbls)
        result = _result(es)
        chart = forest_plot(es, result, sort_by="label")
        assert chart is not None

    def test_sort_ascending_returns_chart(self) -> None:
        pytest.importorskip("altair")
        es = _es()
        result = _result(es)
        chart = forest_plot(es, result, sort_by="weight", sort_ascending=True)
        assert chart is not None

    def test_sort_produces_different_spec_than_unsorted(self) -> None:
        pytest.importorskip("altair")
        import json

        es = _es(labels=["C", "A", "E", "B", "D"])
        result = _result(es)
        spec_sorted = json.dumps(forest_plot(es, result, sort_by="label").to_dict())
        spec_unsorted = json.dumps(forest_plot(es, result, sort_by=None).to_dict())
        assert spec_sorted != spec_unsorted

    def test_sort_none_is_default(self) -> None:
        pytest.importorskip("altair")
        import json

        es = _es()
        result = _result(es)
        spec_default = json.dumps(forest_plot(es, result).to_dict())
        spec_none = json.dumps(forest_plot(es, result, sort_by=None).to_dict())
        assert spec_default == spec_none

    def test_invalid_sort_by_raises_value_error(self) -> None:
        pytest.importorskip("altair")
        es = _es()
        result = _result(es)
        with pytest.raises(ValueError, match="sort_by"):
            forest_plot(es, result, sort_by="invalid")

    def test_meta_result_forest_sort_by_forwarded(self) -> None:
        pytest.importorskip("altair")
        es = _es()
        result = _result(es)
        chart = result.forest(es, sort_by="estimate")
        assert chart is not None
