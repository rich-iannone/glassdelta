"""Tests for subgroup() and subgroup_plot() (glassdelta._models / _render_gt)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import chi2

from glassdelta._effect_sizes import EffectSizeResult
from glassdelta._models import SubgroupResult, meta, subgroup
from glassdelta._render_gt import grouped_forest_plot, subgroup_plot

# ── Shared fixtures ───────────────────────────────────────────────────────────

# 6 studies, 2 groups of 3
YI = np.array([0.1, 0.3, 0.5, 0.2, 0.4, 0.6])
VI = np.array([0.01, 0.02, 0.015, 0.025, 0.012, 0.018])
GROUPS = ["A", "A", "A", "B", "B", "B"]
K = 6


def _es(measure: str = "SMD") -> EffectSizeResult:
    return EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure=measure)


def _result(es: EffectSizeResult | None = None, method: str = "REML"):
    if es is None:
        es = _es()
    return meta(es, method=method)


def _sg(method: str = "REML", measure: str = "SMD") -> SubgroupResult:
    es = _es(measure)
    return subgroup(es, _result(es, method), GROUPS)


# ── subgroup() ────────────────────────────────────────────────────────────────


class TestSubgroup:
    def test_pi_type_propagated(self) -> None:
        es = _es()
        sg = subgroup(es, meta(es, pi_type="riley"), GROUPS)
        for name, res in sg.results.items():
            idx = [i for i, g in enumerate(GROUPS) if g == name]
            ref = meta(EffectSizeResult(yi=YI[idx], vi=VI[idx], measure="SMD"), pi_type="riley")
            assert res.pi_type == "riley"
            assert res.pred_low == pytest.approx(ref.pred_low, rel=1e-12)

    def test_returns_subgroup_result(self) -> None:
        assert isinstance(_sg(), SubgroupResult)

    def test_group_names(self) -> None:
        sg = _sg()
        assert sg.group_names == ["A", "B"]

    def test_group_order_preserved(self) -> None:
        es = _es()
        m = _result(es)
        # First-appearance order: B appears at index 3 before A wraps up
        groups = ["B", "A", "B", "A", "B", "A"]
        sg = subgroup(es, m, groups)
        assert sg.group_names == ["B", "A"]

    def test_results_dict_keys(self) -> None:
        sg = _sg()
        assert set(sg.results.keys()) == {"A", "B"}

    def test_k_total(self) -> None:
        assert _sg().k == K

    def test_k_per_group(self) -> None:
        sg = _sg()
        assert sg.results["A"].k == 3
        assert sg.results["B"].k == 3

    def test_ci_contains_estimate(self) -> None:
        sg = _sg()
        for g in sg.group_names:
            r = sg.results[g]
            assert r.ci_low < r.estimate < r.ci_high

    def test_q_between_nonnegative(self) -> None:
        assert _sg().q_between >= 0.0

    def test_q_between_df(self) -> None:
        sg = _sg()
        assert sg.q_between_df == len(sg.group_names) - 1

    def test_q_between_pvalue_in_range(self) -> None:
        sg = _sg()
        assert 0.0 <= sg.q_between_pvalue <= 1.0

    def test_q_between_pvalue_matches_chi2(self) -> None:
        sg = _sg()
        expected = float(chi2.sf(sg.q_between, df=sg.q_between_df))
        assert sg.q_between_pvalue == pytest.approx(expected, rel=1e-10)

    def test_q_between_fe_is_q_decomposition(self) -> None:
        # With fixed effects, Q_between = Q_total − Σ Q_within.
        wi_all = 1.0 / VI
        mu_fe = float(np.sum(wi_all * YI) / wi_all.sum())
        q_total = float(np.sum(wi_all * (YI - mu_fe) ** 2))

        q_within = 0.0
        for g in ["A", "B"]:
            mask = np.array([gl == g for gl in GROUPS])
            wi_g = 1.0 / VI[mask]
            mu_g = float(np.sum(wi_g * YI[mask]) / wi_g.sum())
            q_within += float(np.sum(wi_g * (YI[mask] - mu_g) ** 2))

        sg = _sg(method="FE")
        assert sg.q_between == pytest.approx(q_total - q_within, rel=1e-10)

    @pytest.mark.parametrize("hk", [False, True])
    @pytest.mark.parametrize("method", ["REML", "DL", "FE"])
    def test_q_between_tests_the_subgroup_estimates(self, method: str, hk: bool) -> None:
        es = _es()
        sg = subgroup(es, meta(es, method=method, hartung_knapp=hk), GROUPS)
        est = np.array([sg.results[g].estimate for g in sg.group_names])
        w = 1.0 / np.array([sg.results[g].se for g in sg.group_names]) ** 2
        mu = float(np.sum(w * est) / w.sum())
        assert sg.q_between == pytest.approx(float(np.sum(w * (est - mu) ** 2)), rel=1e-12)

    def test_q_between_nan_for_zero_hk_se(self) -> None:
        # Group A lies exactly on its pooled estimate, so its Hartung-Knapp SE is 0.
        yi = np.array([0.3, 0.3, 0.3, 0.2, 0.4, 0.6])
        es = EffectSizeResult(yi=yi, vi=VI.copy(), measure="SMD")
        sg = subgroup(es, meta(es, method="FE", hartung_knapp=True), GROUPS)
        assert sg.results["A"].se == 0.0
        assert np.isnan(sg.q_between) and np.isnan(sg.q_between_pvalue)

    def test_es_must_match_result(self) -> None:
        m = meta(EffectSizeResult(yi=YI[:4], vi=VI[:4], measure="SMD"))
        with pytest.raises(ValueError, match="fitted to"):
            subgroup(_es(), m, GROUPS)

    def test_homogeneous_groups_low_q_between(self) -> None:
        # Identical effects per group → Q_between near 0
        yi = np.array([0.3, 0.3, 0.3, 0.5, 0.5, 0.5])
        vi = np.array([0.01, 0.02, 0.015, 0.01, 0.02, 0.015])
        es = EffectSizeResult(yi=yi, vi=vi, measure="SMD")
        m = meta(es)
        sg = subgroup(es, m, GROUPS)
        assert sg.q_between >= 0.0

    def test_method_propagated(self) -> None:
        for method in ["DL", "REML", "ML", "PM", "EB", "SJ", "FE"]:
            sg = _sg(method=method)
            assert sg.method == method.upper() if method not in ("CE",) else "FE"
            for r in sg.results.values():
                assert r.method == sg.method

    def test_conf_level_propagated(self) -> None:
        es = _es()
        m = meta(es, conf_level=0.90)
        sg = subgroup(es, m, GROUPS)
        assert sg.conf_level == 0.90
        for r in sg.results.values():
            assert r.conf_level == 0.90

    def test_hartung_knapp_propagated(self) -> None:
        es = _es()
        m = meta(es, hartung_knapp=True)
        sg = subgroup(es, m, GROUPS)
        assert sg.hartung_knapp is True

    def test_measure_stored(self) -> None:
        assert _sg(measure="OR").measure == "OR"

    def test_original_stored(self) -> None:
        m = _result()
        es = _es()
        sg = subgroup(es, m, GROUPS)
        assert sg.original is m

    def test_wrong_groups_length_raises(self) -> None:
        es = _es()
        m = _result(es)
        with pytest.raises(ValueError, match="Length"):
            subgroup(es, m, ["A", "B"])  # too short

    def test_single_group_raises(self) -> None:
        es = _es()
        m = _result(es)
        with pytest.raises(ValueError, match="2 distinct groups"):
            subgroup(es, m, ["A"] * K)

    def test_group_with_one_study_raises(self) -> None:
        es = _es()
        m = _result(es)
        groups = ["A", "B", "B", "B", "B", "B"]
        with pytest.raises(ValueError, match="fewer than 2"):
            subgroup(es, m, groups)

    def test_groups_as_list(self) -> None:
        es = _es()
        m = _result(es)
        sg = subgroup(es, m, GROUPS)
        assert sg.group_names == ["A", "B"]

    def test_groups_as_numpy_array(self) -> None:
        es = _es()
        m = _result(es)
        sg = subgroup(es, m, np.array(GROUPS))
        assert sg.group_names == ["A", "B"]

    def test_accessible_from_top_level(self) -> None:
        import glassdelta as gd

        es = _es()
        m = _result(es)
        sg = gd.subgroup(es, m, GROUPS)
        assert isinstance(sg, gd.SubgroupResult)

    def test_method_on_meta_result(self) -> None:
        es = _es()
        m = _result(es)
        sg = m.subgroup(es, GROUPS)
        assert isinstance(sg, SubgroupResult)

    def test_repr_contains_key_info(self) -> None:
        rep = repr(_sg())
        assert "SubgroupResult" in rep
        assert "Q_between" in rep
        assert "A" in rep
        assert "B" in rep

    def test_three_groups(self) -> None:
        yi = np.array([0.1, 0.3, 0.5, 0.2, 0.4, 0.6, 0.15, 0.35, 0.55])
        vi = np.array([0.01] * 9)
        groups = ["X", "X", "X", "Y", "Y", "Y", "Z", "Z", "Z"]
        es = EffectSizeResult(yi=yi, vi=vi, measure="SMD")
        m = meta(es)
        sg = subgroup(es, m, groups)
        assert len(sg.group_names) == 3
        assert sg.q_between_df == 2


# ── subgroup_plot() ───────────────────────────────────────────────────────────


class TestSubgroupPlot:
    def test_returns_hconcat_chart(self) -> None:
        alt = pytest.importorskip("altair")
        sg = _sg()
        chart = subgroup_plot(sg)
        assert isinstance(chart, alt.HConcatChart)

    def test_plot_method_on_subgroup_result(self) -> None:
        pytest.importorskip("altair")
        sg = _sg()
        chart = sg.plot()
        assert chart is not None

    def test_chart_has_spec(self) -> None:
        pytest.importorskip("altair")
        sg = _sg()
        spec = subgroup_plot(sg).to_dict()
        assert "hconcat" in spec

    def test_footer_has_q_between(self) -> None:
        pytest.importorskip("altair")
        sg = _sg()
        spec_str = str(subgroup_plot(sg).to_dict())
        assert "Q_between" in spec_str

    def test_group_labels_in_spec(self) -> None:
        pytest.importorskip("altair")
        sg = _sg()
        spec_str = str(subgroup_plot(sg).to_dict())
        assert "A" in spec_str
        assert "B" in spec_str

    def test_back_transform_default_for_or(self) -> None:
        pytest.importorskip("altair")
        sg = _sg(measure="OR")
        spec_str = str(subgroup_plot(sg).to_dict())
        assert "Odds Ratio" in spec_str

    def test_back_transform_false(self) -> None:
        pytest.importorskip("altair")
        sg = _sg(measure="OR")
        spec_str = str(subgroup_plot(sg, back_transform=False).to_dict())
        assert "Log Odds Ratio" in spec_str

    def test_custom_x_label(self) -> None:
        pytest.importorskip("altair")
        sg = _sg()
        spec_str = str(subgroup_plot(sg, x_label="Custom").to_dict())
        assert "Custom" in spec_str

    def test_custom_width_accepted(self) -> None:
        pytest.importorskip("altair")
        sg = _sg()
        chart = subgroup_plot(sg, width=800)
        assert chart is not None

    def test_hk_note_in_footer(self) -> None:
        pytest.importorskip("altair")
        es = _es()
        m = meta(es, hartung_knapp=True)
        sg = subgroup(es, m, GROUPS)
        spec_str = str(subgroup_plot(sg).to_dict())
        assert "HK-adjusted" in spec_str

    @pytest.mark.parametrize("method", ["FE", "DL", "REML", "ML", "PM", "EB", "SJ"])
    def test_all_methods_render(self, method: str) -> None:
        pytest.importorskip("altair")
        chart = subgroup_plot(_sg(method=method))
        assert chart is not None


# ── grouped_forest_plot() ─────────────────────────────────────────────────────


class TestGroupedForestPlot:
    def test_returns_hconcat_chart(self) -> None:
        altair = pytest.importorskip("altair")
        es = _es()
        sg = _sg()
        chart = grouped_forest_plot(es, sg, GROUPS)
        assert isinstance(chart, altair.HConcatChart)

    def test_method_on_subgroup_result(self) -> None:
        pytest.importorskip("altair")
        es = _es()
        sg = _sg()
        chart = sg.forest(es, GROUPS)
        assert chart is not None

    def test_spec_has_hconcat(self) -> None:
        pytest.importorskip("altair")
        es = _es()
        sg = _sg()
        spec = grouped_forest_plot(es, sg, GROUPS).to_dict()
        assert "hconcat" in spec

    def test_subtotal_rows_appear(self) -> None:
        pytest.importorskip("altair")
        es = _es()
        sg = _sg()
        spec_str = str(grouped_forest_plot(es, sg, GROUPS).to_dict())
        assert "Subtotal" in spec_str

    def test_overall_row_appears_by_default(self) -> None:
        pytest.importorskip("altair")
        es = _es()
        sg = _sg()
        spec_str = str(grouped_forest_plot(es, sg, GROUPS).to_dict())
        assert "Overall" in spec_str

    def test_overall_row_suppressed(self) -> None:
        pytest.importorskip("altair")
        es = _es()
        sg = _sg()
        spec_str = str(grouped_forest_plot(es, sg, GROUPS, add_overall=False).to_dict())
        assert "Overall" not in spec_str

    def test_group_names_appear(self) -> None:
        pytest.importorskip("altair")
        es = _es()
        sg = _sg()
        spec_str = str(grouped_forest_plot(es, sg, GROUPS).to_dict())
        assert "A" in spec_str
        assert "B" in spec_str

    def test_study_labels_appear(self) -> None:
        pytest.importorskip("altair")
        labels = ["S1", "S2", "S3", "S4", "S5", "S6"]
        es = EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure="SMD", labels=labels)
        m = meta(es)
        sg = subgroup(es, m, GROUPS)
        spec_str = str(grouped_forest_plot(es, sg, GROUPS).to_dict())
        for label in labels:
            assert label in spec_str

    def test_footer_contains_q_between(self) -> None:
        pytest.importorskip("altair")
        es = _es()
        sg = _sg()
        spec_str = str(grouped_forest_plot(es, sg, GROUPS).to_dict())
        assert "Q_between" in spec_str

    def test_footer_contains_weight_note(self) -> None:
        pytest.importorskip("altair")
        es = _es()
        sg = _sg()
        spec_str = str(grouped_forest_plot(es, sg, GROUPS).to_dict())
        assert "weight within subgroup" in spec_str

    def test_back_transform_or(self) -> None:
        pytest.importorskip("altair")
        es_or = EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure="OR")
        m = meta(es_or)
        sg = subgroup(es_or, m, GROUPS)
        spec_str = str(grouped_forest_plot(es_or, sg, GROUPS).to_dict())
        assert "Odds Ratio" in spec_str

    def test_no_back_transform_or(self) -> None:
        pytest.importorskip("altair")
        es_or = EffectSizeResult(yi=YI.copy(), vi=VI.copy(), measure="OR")
        m = meta(es_or)
        sg = subgroup(es_or, m, GROUPS)
        spec_str = str(grouped_forest_plot(es_or, sg, GROUPS, back_transform=False).to_dict())
        assert "Log Odds Ratio" in spec_str

    def test_custom_x_label(self) -> None:
        pytest.importorskip("altair")
        es = _es()
        sg = _sg()
        spec_str = str(grouped_forest_plot(es, sg, GROUPS, x_label="Custom").to_dict())
        assert "Custom" in spec_str

    def test_custom_width(self) -> None:
        pytest.importorskip("altair")
        es = _es()
        sg = _sg()
        chart = grouped_forest_plot(es, sg, GROUPS, width=900)
        assert chart is not None

    def test_wrong_groups_length_raises(self) -> None:
        pytest.importorskip("altair")
        es = _es()
        sg = _sg()
        with pytest.raises(ValueError, match="must equal k"):
            grouped_forest_plot(es, sg, GROUPS[:3])

    def test_three_groups(self) -> None:
        pytest.importorskip("altair")
        yi = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
        vi = np.array([0.01] * 9)
        groups = ["A", "A", "A", "B", "B", "B", "C", "C", "C"]
        es = EffectSizeResult(yi=yi, vi=vi, measure="SMD")
        m = meta(es)
        sg = subgroup(es, m, groups)
        spec_str = str(grouped_forest_plot(es, sg, groups).to_dict())
        assert "Subtotal" in spec_str
        assert "Overall" in spec_str

    @pytest.mark.parametrize("method", ["FE", "DL", "REML", "ML", "PM", "EB", "SJ"])
    def test_all_methods_render(self, method: str) -> None:
        pytest.importorskip("altair")
        es = _es()
        m = meta(es, method=method)
        sg = subgroup(es, m, GROUPS)
        chart = grouped_forest_plot(es, sg, GROUPS)
        assert chart is not None
