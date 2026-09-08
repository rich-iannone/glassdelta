"""Tests for glassdelta.summary_table and MetaResult.to_gt()."""

from __future__ import annotations

import pandas as pd
import pytest

import glassdelta as gd
from glassdelta._render_gt import summary_table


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
