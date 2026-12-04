"""Tests for forest_plot (glassdelta._render._forest)."""

from __future__ import annotations

from typing import Any

import altair as alt
import numpy as np
import pytest

from glassdelta._effect_sizes import EffectSizeResult
from glassdelta._models import MetaResult, meta
from glassdelta._render import forest_plot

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
        es = _es()
        result = _result(es)
        chart = forest_plot(result)
        assert isinstance(chart, alt.HConcatChart)

    def test_method_on_meta_result(self) -> None:
        es = _es()
        result = _result(es)
        chart = result.forest()
        assert chart is not None

    def test_chart_has_spec(self) -> None:
        es = _es()
        result = _result(es)
        chart = forest_plot(result)
        spec = chart.to_dict()
        assert "hconcat" in spec


# ── Back-transform ────────────────────────────────────────────────────────────


class TestBackTransform:
    def test_log_measures_default_back_transform(self) -> None:
        es_or = EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure="OR")
        result = _result(es_or)
        chart = forest_plot(result)
        spec = chart.to_dict()
        spec_str = str(spec)
        # X label should be the back-transformed label
        assert "Odds Ratio" in spec_str

    def test_logit_proportions_by_default(self) -> None:
        # PLO back-transforms through the inverse logit: the null line sits at a proportion of 0.5.
        es = EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure="PLO")
        spec_str = str(forest_plot(_result(es)).to_dict())
        assert "Proportion" in spec_str and "{'x': 0.5}" in spec_str

    def test_smd_no_back_transform_by_default(self) -> None:
        es = _es("SMD")
        result = _result(es)
        chart = forest_plot(result)
        spec_str = str(chart.to_dict())
        assert "Hedges" in spec_str

    def test_explicit_back_transform_false(self) -> None:
        es_or = EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure="OR")
        result = _result(es_or)
        chart = forest_plot(result, back_transform=False)
        spec_str = str(chart.to_dict())
        assert "Log Odds Ratio" in spec_str

    def test_explicit_back_transform_true_for_smd(self) -> None:
        es = _es("SMD")
        result = _result(es)
        # Should not error; x values will be exp(yi) but that's the user's choice
        chart = forest_plot(result, back_transform=True)
        assert chart is not None


# ── Log axis for ratios ───────────────────────────────────────────────────────


def _x_scales(chart: Any) -> list[dict[str, Any]]:
    """The x scales of every layer of a chart's spec."""
    found: list[dict[str, Any]] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            x = node.get("encoding", {}).get("x")
            if isinstance(x, dict) and "scale" in x:
                found.append(x["scale"])
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(chart.to_dict())
    return found


def _forest_type_charts(measure: str, **kw: Any) -> dict[str, Any]:
    import glassdelta as gd

    m = _result(_es(measure, labels=list("ABCDE")))
    sg = gd.subgroup(m, ["a", "a", "b", "b", "b"])
    return {
        "forest": forest_plot(m, **kw),
        "loo": gd.loo_plot(gd.loo(m), **kw),
        "loo_forest": gd.loo_forest_plot(gd.loo(m), **kw),
        "subgroup": gd.subgroup_plot(sg, **kw),
        "grouped": gd.grouped_forest_plot(sg, **kw),
        "cumulative": gd.cumulative_plot(gd.cumulative(m), **kw),
        "cumulative_forest": gd.cumulative_forest_plot(gd.cumulative(m), **kw),
    }


class TestLogAxis:
    # Back-transformed ratios sit on a log axis, as metafor's `atransf = exp` keeps them.
    @pytest.mark.parametrize("measure", ["OR", "RR", "IRR"])
    def test_ratios_on_a_log_axis(self, measure: str) -> None:
        for name, chart in _forest_type_charts(measure).items():
            scales = _x_scales(chart)
            assert scales and all(s.get("type") == "log" for s in scales), name

    @pytest.mark.parametrize("measure", ["SMD", "PLO", "ZCOR"])
    def test_other_measures_stay_linear(self, measure: str) -> None:
        # PLO and ZCOR are back-transformed too, but to proportions and correlations.
        for name, chart in _forest_type_charts(measure).items():
            assert all(s.get("type") != "log" for s in _x_scales(chart)), name

    def test_log_scale_without_back_transform_is_linear(self) -> None:
        for name, chart in _forest_type_charts("OR", back_transform=False).items():
            assert all(s.get("type") != "log" for s in _x_scales(chart)), name

    def test_log_axis_labels_and_ticks(self) -> None:
        spec = str(forest_plot(_result(_es("OR"))).to_dict())
        assert "format(datum.value, '~g')" in spec
        # The CIs run from OR 0.9 to 2.1, too narrow for 1-2-5 ticks.
        assert "'values': [1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2]" in spec
        wide = _result(
            EffectSizeResult(yi=np.log([0.2, 0.5, 1.5, 3.0]), vi=np.full(4, 0.01), measure="OR"),
            method="FE",  # no prediction interval to widen the axis
        )
        assert "'values': [0.2, 0.5, 1.0, 2.0]" in str(forest_plot(wide).to_dict())

    def test_ratio_ticks(self) -> None:
        from glassdelta._render._common import _ratio_ticks

        assert _ratio_ticks(0.05, 80.0) == [0.1, 1.0, 10.0]
        assert _ratio_ticks(0.05, 8.0) == [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]
        assert _ratio_ticks(0.15, 6.0) == [0.2, 0.5, 1.0, 2.0, 5.0]
        assert _ratio_ticks(0.004, 2000.0) == [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
        # Evenly spaced, for narrow ranges.
        assert _ratio_ticks(0.3, 0.8) == [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
        assert _ratio_ticks(0.95, 1.05) == [0.96, 0.98, 1.0, 1.02, 1.04]

    def test_duplicate_labels_keep_their_rows(self) -> None:
        import glassdelta as gd

        m = _result(_es("OR", labels=["A", "B", "A", "C", "B"]))
        spec = gd.cumulative_plot(gd.cumulative(m)).to_dict()
        assert '["A", "B", "A", "C", "B"][datum.value]' in str(spec)


class TestFooterP:
    def test_small_p_values_read_p_less_than(self) -> None:
        from glassdelta._render._common import _p_eq

        assert _p_eq(0.0004) == "p < 0.001"
        assert _p_eq(0.001) == "p = 0.001"
        assert _p_eq(0.0123) == "p = 0.012"

    def test_forest_footer_has_no_zero_p(self) -> None:
        es = EffectSizeResult(yi=np.array([-1.0, 0.0, 1.0, 2.0]), vi=np.full(4, 0.01))
        spec = str(forest_plot(meta(es)).to_dict())
        assert "p < 0.001" in spec and "p = 0.000" not in spec


# ── X-label override ──────────────────────────────────────────────────────────


class TestXLabel:
    def test_custom_x_label(self) -> None:
        es = _es()
        result = _result(es)
        chart = forest_plot(result, x_label="Custom Label")
        spec_str = str(chart.to_dict())
        assert "Custom Label" in spec_str

    def test_or_back_transform_default_label(self) -> None:
        for measure, expected in [
            ("OR", "Odds Ratio"),
            ("RR", "Risk Ratio"),
            ("IRR", "Incidence Rate Ratio"),
        ]:
            es_m = EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure=measure)
            r = _result(es_m)
            spec_str = str(forest_plot(r).to_dict())
            assert expected in spec_str

    def test_raw_label_when_no_back_transform(self) -> None:
        for measure, expected in [("OR", "Log Odds Ratio"), ("RR", "Log Risk Ratio")]:
            es_m = EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure=measure)
            r = _result(es_m)
            spec_str = str(forest_plot(r, back_transform=False).to_dict())
            assert expected in spec_str


# ── Labels ────────────────────────────────────────────────────────────────────


class TestLabels:
    def test_study_labels_appear_in_spec(self) -> None:
        labels = ["BCG-1", "BCG-2", "BCG-3", "BCG-4", "BCG-5"]
        es = _es(labels=labels)
        result = _result(es)
        spec_str = str(forest_plot(result).to_dict())
        for label in labels:
            assert label in spec_str

    def test_default_labels_when_none(self) -> None:
        es = _es()  # no labels
        result = _result(es)
        spec_str = str(forest_plot(result).to_dict())
        assert "Study 1" in spec_str
        assert "Study 5" in spec_str

    def test_summary_row_label(self) -> None:
        es = _es()
        result = _result(es)
        spec_str = str(forest_plot(result).to_dict())
        assert "Summary" in spec_str


# ── Width parameter ───────────────────────────────────────────────────────────


class TestWidth:
    def test_custom_width_accepted(self) -> None:
        es = _es()
        result = _result(es)
        chart = forest_plot(result, width=900)
        assert chart is not None

    def test_narrow_width_accepted(self) -> None:
        es = _es()
        result = _result(es)
        chart = forest_plot(result, width=500)
        assert chart is not None


# ── Fixed effects ─────────────────────────────────────────────────────────────


class TestFixedEffects:
    def test_fe_method(self) -> None:
        es = _es()
        result = _result(es, method="FE")
        chart = forest_plot(result)
        spec_str = str(chart.to_dict())
        assert "fixed effects" in spec_str

    def test_fe_reference_line_at_zero(self) -> None:
        es = _es("SMD")
        result = _result(es, method="FE")
        chart = forest_plot(result, back_transform=False)
        # ref_x=0.0 should appear in the spec as a datum
        spec_str = str(chart.to_dict())
        assert "0" in spec_str  # broad check; ref line datum is 0


# ── Edge cases ────────────────────────────────────────────────────────────────


class TestEdgeCases:
    def test_k2_studies(self) -> None:
        es = EffectSizeResult(
            yi=np.array([0.2, 0.4]),
            vi=np.array([0.01, 0.02]),
            measure="SMD",
        )
        result = meta(es)
        chart = forest_plot(result)
        assert chart is not None

    def test_hartung_knapp_note_in_spec(self) -> None:
        es = _es()
        result = meta(es, hartung_knapp=True)
        spec_str = str(forest_plot(result).to_dict())
        assert "HK-adjusted" in spec_str

    def test_all_tau2_methods_render(self) -> None:
        es = _es()
        for method in ("DL", "REML", "ML", "PM", "EB", "SJ"):
            result = meta(es, method=method)
            chart = forest_plot(result)
            assert chart is not None, f"forest_plot failed for method={method}"

    def test_unknown_measure_uses_fallback_label(self) -> None:
        es = EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure="CUSTOM")
        result = _result(es, method="REML")
        chart = forest_plot(result)
        spec_str = str(chart.to_dict())

        assert "Effect Size" in spec_str

    def test_cor_measure_no_back_transform(self) -> None:
        yi = np.array([0.3, 0.5, 0.4, 0.2, 0.1])
        vi = np.array([0.04, 0.04, 0.04, 0.04, 0.04])
        es = EffectSizeResult(yi=yi, vi=vi, measure="COR")
        result = meta(es)
        chart = forest_plot(result)
        spec_str = str(chart.to_dict())

        assert "Correlation (r)" in spec_str
        assert "Fisher" not in spec_str

    def test_pi_in_footer_for_re(self) -> None:
        es = _es()
        result = _result(es)

        assert result.pred_low is not None

        spec_str = str(forest_plot(result).to_dict())

        assert "PI = [" in spec_str

    def test_no_pi_in_footer_for_fe(self) -> None:
        es = _es()
        result = _result(es, method="FE")

        assert result.pred_low is None

        spec_str = str(forest_plot(result).to_dict())

        assert "PI = [" not in spec_str

    def test_add_pi_false_suppresses_pi_line(self) -> None:
        es = _es()
        result = _result(es)

        assert result.pred_low is not None

        spec_with = forest_plot(result, add_pi=True).to_dict()
        spec_without = forest_plot(result, add_pi=False).to_dict()

        # The dashed PI rule adds layers; add_pi=False should produce a simpler spec
        import json

        assert json.dumps(spec_with) != json.dumps(spec_without)

    def test_add_pi_true_widens_x_domain(self) -> None:
        es = _es()
        result = _result(es)

        assert result.pred_low is not None and result.pred_high is not None
        assert result.pred_low < result.ci_low
        assert result.pred_high > result.ci_high

        spec_with = forest_plot(result, add_pi=True).to_dict()
        spec_without = forest_plot(result, add_pi=False).to_dict()

        import json

        str_with = json.dumps(spec_with)
        str_without = json.dumps(spec_without)

        # The x domain should be wider when PI is shown because it extends beyond CI
        # — the specs will differ in their domain values
        assert str_with != str_without


# ── Sort tests ────────────────────────────────────────────────────────────────


class TestForestSort:
    def test_sort_by_weight_returns_chart(self) -> None:
        es = _es()
        result = _result(es)
        chart = forest_plot(result, sort_by="weight")
        assert chart is not None

    def test_sort_by_estimate_returns_chart(self) -> None:
        es = _es()
        result = _result(es)
        chart = forest_plot(result, sort_by="estimate")
        assert chart is not None

    def test_sort_by_label_returns_chart(self) -> None:
        lbls = ["C", "A", "E", "B", "D"]
        es = _es(labels=lbls)
        result = _result(es)
        chart = forest_plot(result, sort_by="label")
        assert chart is not None

    def test_sort_ascending_returns_chart(self) -> None:
        es = _es()
        result = _result(es)
        chart = forest_plot(result, sort_by="weight", sort_ascending=True)
        assert chart is not None

    def test_sort_produces_different_spec_than_unsorted(self) -> None:
        import json

        es = _es(labels=["C", "A", "E", "B", "D"])
        result = _result(es)
        spec_sorted = json.dumps(forest_plot(result, sort_by="label").to_dict())
        spec_unsorted = json.dumps(forest_plot(result, sort_by=None).to_dict())
        assert spec_sorted != spec_unsorted

    def test_sort_none_is_default(self) -> None:
        import json

        es = _es()
        result = _result(es)
        spec_default = json.dumps(forest_plot(result).to_dict())
        spec_none = json.dumps(forest_plot(result, sort_by=None).to_dict())
        assert spec_default == spec_none

    def test_invalid_sort_by_raises_value_error(self) -> None:
        es = _es()
        result = _result(es)
        with pytest.raises(ValueError, match="sort_by"):
            forest_plot(result, sort_by="invalid")

    def test_meta_result_forest_sort_by_forwarded(self) -> None:
        es = _es()
        result = _result(es)
        chart = result.forest(sort_by="estimate")
        assert chart is not None
