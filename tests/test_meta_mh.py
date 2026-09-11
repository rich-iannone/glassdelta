"""Tests for glassdelta.meta_mh (Mantel-Haenszel pooling)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import glassdelta as gd
from glassdelta._models import MetaMHResult, meta_mh


@pytest.fixture()
def bcg() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "tpos": [4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27],
            "tneg": [119, 300, 228, 13536, 5036, 1361, 2537, 87886, 7470, 1699, 50448, 2493, 16886],
            "cpos": [11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29],
            "cneg": [128, 274, 209, 12619, 5761, 1079, 619, 87892, 7232, 1600, 27197, 2338, 17825],
        }
    )


class TestMetaMH:
    def _kw(self) -> dict:
        return {"ai": "tpos", "bi": "tneg", "ci": "cpos", "di": "cneg"}

    def test_returns_meta_mh_result(self, bcg: pd.DataFrame) -> None:
        result = meta_mh(bcg, **self._kw(), measure="OR")

        assert isinstance(result, MetaMHResult)

    def test_or_estimate_in_range(self, bcg: pd.DataFrame) -> None:
        result = meta_mh(bcg, **self._kw(), measure="OR")

        assert 0.3 < result.estimate < 0.7

    def test_ci_ordered_or(self, bcg: pd.DataFrame) -> None:
        result = meta_mh(bcg, **self._kw(), measure="OR")

        assert result.ci_low < result.estimate < result.ci_high

    def test_rr_returns_result(self, bcg: pd.DataFrame) -> None:
        result = meta_mh(bcg, **self._kw(), measure="RR")

        assert isinstance(result, MetaMHResult)
        assert result.measure == "RR"

    def test_rr_estimate_positive(self, bcg: pd.DataFrame) -> None:
        result = meta_mh(bcg, **self._kw(), measure="RR")

        assert result.estimate > 0

    def test_rd_returns_result(self, bcg: pd.DataFrame) -> None:
        result = meta_mh(bcg, **self._kw(), measure="RD")

        assert isinstance(result, MetaMHResult)
        assert result.measure == "RD"

    def test_rd_ci_ordered(self, bcg: pd.DataFrame) -> None:
        result = meta_mh(bcg, **self._kw(), measure="RD")

        assert result.ci_low < result.estimate < result.ci_high

    def test_k_correct(self, bcg: pd.DataFrame) -> None:
        result = meta_mh(bcg, **self._kw(), measure="OR")

        assert result.k == 13

    def test_q_nonneg(self, bcg: pd.DataFrame) -> None:
        result = meta_mh(bcg, **self._kw(), measure="OR")

        assert result.q >= 0.0

    def test_i2_in_range(self, bcg: pd.DataFrame) -> None:
        result = meta_mh(bcg, **self._kw(), measure="OR")

        assert 0.0 <= result.i2 <= 100.0

    def test_p_value_in_unit_interval(self, bcg: pd.DataFrame) -> None:
        result = meta_mh(bcg, **self._kw(), measure="OR")

        assert 0.0 <= result.p_value <= 1.0

    def test_repr_contains_estimate(self, bcg: pd.DataFrame) -> None:
        result = meta_mh(bcg, **self._kw(), measure="OR")
        r = repr(result)

        assert "MetaMHResult" in r
        assert "OR" in r

    def test_cc_none_with_zero_cell_nonfinite(self) -> None:
        df = pd.DataFrame(
            {
                "tpos": [0, 6],
                "tneg": [10, 300],
                "cpos": [5, 29],
                "cneg": [5, 274],
            }
        )
        result = meta_mh(df, ai="tpos", bi="tneg", ci="cpos", di="cneg", measure="OR", cc=None)

        # The MH estimate itself may still be finite, but the heterogeneity Q
        # stat is non-finite because the per-study log-OR is undefined (log 0).
        assert not np.isfinite(result.q)

    def test_cc_applied_with_zero_cell(self) -> None:
        df = pd.DataFrame(
            {
                "tpos": [0, 6],
                "tneg": [10, 300],
                "cpos": [5, 29],
                "cneg": [5, 274],
            }
        )
        result = meta_mh(df, ai="tpos", bi="tneg", ci="cpos", di="cneg", measure="OR", cc=0.5)

        assert np.isfinite(result.estimate)

    def test_invalid_measure_raises(self, bcg: pd.DataFrame) -> None:
        with pytest.raises(ValueError, match="must be"):
            meta_mh(bcg, **self._kw(), measure="HR")

    def test_accessible_from_top_level(self, bcg: pd.DataFrame) -> None:
        result = gd.meta_mh(bcg, **self._kw(), measure="OR")

        assert isinstance(result, gd.MetaMHResult)
