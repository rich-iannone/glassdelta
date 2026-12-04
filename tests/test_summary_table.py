"""Tests for glassdelta.summary_table and MetaResult.to_gt()."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

import glassdelta as gd
from glassdelta._render import summary_table
from glassdelta._result import _back_transform


@pytest.fixture()
def bcg_result() -> gd.MetaResult:
    bcg = pd.DataFrame(
        {
            "tpos": [4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27],
            "tneg": [119, 300, 228, 13536, 5036, 1361, 2537, 87886, 7470, 1699, 50448, 2493, 16886],
            "cpos": [11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29],
            "cneg": [128, 274, 209, 12619, 5761, 1079, 619, 87892, 7232, 1600, 27197, 2338, 17825],
        }
    )
    es = gd.effect_size(bcg, measure="OR", ai="tpos", bi="tneg", ci="cpos", di="cneg")
    return gd.meta(es, method="REML")


class TestSummaryTable:
    def test_returns_dataframe_or_gt(self, bcg_result: gd.MetaResult) -> None:
        result = summary_table(bcg_result)
        assert type(result).__name__ in {"DataFrame", "GT"}

    def test_contains_estimate(self, bcg_result: gd.MetaResult) -> None:
        result = summary_table(bcg_result)
        text = str(result)
        expected = f"{bcg_result.estimate:.4f}"
        assert expected in text

    def test_contains_k(self, bcg_result: gd.MetaResult) -> None:
        result = summary_table(bcg_result)
        assert str(bcg_result.k) in str(result)

    def test_contains_method(self, bcg_result: gd.MetaResult) -> None:
        result = summary_table(bcg_result)
        assert bcg_result.method in str(result)

    def test_back_transform_or(self, bcg_result: gd.MetaResult) -> None:
        result = summary_table(bcg_result, back_transform=True)
        text = str(result)
        assert "Odds Ratio" in text or "back-transformed" in text

    def test_no_back_transform(self, bcg_result: gd.MetaResult) -> None:
        result_bt = summary_table(bcg_result, back_transform=True)
        result_no = summary_table(bcg_result, back_transform=False)
        assert "back-transformed" not in str(result_no)
        assert len(str(result_bt)) > len(str(result_no))

    def test_heterogeneity_present(self, bcg_result: gd.MetaResult) -> None:
        result = summary_table(bcg_result)
        text = str(result)
        assert "Q" in text or "Heterogeneity" in text

    def test_to_gt_method_on_meta_result(self, bcg_result: gd.MetaResult) -> None:
        result = bcg_result.to_gt()
        assert type(result).__name__ in {"DataFrame", "GT"}

    def test_digits_parameter(self, bcg_result: gd.MetaResult) -> None:
        result_4 = summary_table(bcg_result, digits=4)
        result_2 = summary_table(bcg_result, digits=2)
        assert len(str(result_2)) < len(str(result_4))

    def test_accessible_from_top_level(self, bcg_result: gd.MetaResult) -> None:
        result = gd.summary_table(bcg_result)
        assert type(result).__name__ in {"DataFrame", "GT"}


def _rows(table) -> dict[str, str]:
    return dict(zip(table._tbl_data["Statistic"], table._tbl_data["Value"], strict=True))


class TestBackTransform:
    def test_fisher_z_to_correlation(self) -> None:
        es = gd.EffectSizeResult(
            yi=np.array([0.2, 0.3, 0.4, 0.5, 0.6]), vi=np.full(5, 0.02), measure="ZCOR"
        )
        m = gd.meta(es)
        rows = _rows(summary_table(m, back_transform=True))
        assert rows["Estimate (Correlation (r))"] == f"{np.tanh(m.estimate):.4f}"
        low, high = np.tanh(m.ci_low), np.tanh(m.ci_high)
        assert rows["95% CI (back-transformed)"] == f"[{low:.4f}, {high:.4f}]"

    def test_freeman_tukey_to_proportion(self) -> None:
        # The CI of the pooled PFT dips below 0, where sin² would fold back; it is clipped to 0.
        es = gd.EffectSizeResult(
            yi=np.array([0.02, 0.05, 0.1, 0.03, 0.08]), vi=np.full(5, 0.02), measure="PFT"
        )
        m = gd.meta(es)
        assert m.ci_low < 0
        rows = _rows(summary_table(m, back_transform=True))
        assert rows["Estimate (Proportion)"] == f"{np.sin(m.estimate) ** 2:.4f}"
        assert rows["95% CI (back-transformed)"] == f"[0.0000, {np.sin(m.ci_high) ** 2:.4f}]"

    def test_logit_to_proportion(self) -> None:
        # The inverse logit (metafor's transf.ilogit), not exp, which would give the odds.
        df = pd.DataFrame({"x": [10, 20, 30], "n": [100, 100, 100]})
        m = gd.meta(gd.effect_size(df, measure="PLO", xi="x", ni="n"))
        rows = _rows(summary_table(m, back_transform=True))
        assert rows["Estimate (Proportion)"] == f"{expit(m.estimate):.4f}"
        low, high = expit(m.ci_low), expit(m.ci_high)
        assert rows["95% CI (back-transformed)"] == f"[{low:.4f}, {high:.4f}]"
        assert 0.0 < low < high < 1.0

    def test_logit_back_transform_by_default(self) -> None:
        es = gd.EffectSizeResult(yi=np.array([-1.0, 0.0, 1.0]), vi=np.full(3, 0.1), measure="PLO")
        assert _back_transform(0.0, "PLO") == pytest.approx(0.5)
        np.testing.assert_allclose(_back_transform(es.yi, "PLO"), expit(es.yi))
        assert "Estimate (Proportion)" in _rows(summary_table(gd.meta(es)))

    def test_freeman_tukey_clipped_above(self) -> None:
        es = gd.EffectSizeResult(
            yi=np.array([1.5, 1.55, 1.45, 1.52, 1.48]), vi=np.full(5, 0.02), measure="PFT"
        )
        m = gd.meta(es)
        assert m.ci_high > np.pi / 2
        rows = _rows(summary_table(m, back_transform=True))
        assert rows["95% CI (back-transformed)"].endswith(", 1.0000]")
