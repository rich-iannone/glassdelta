"""Tests for glassdelta.meta_mh (Mantel-Haenszel pooling)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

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

        assert np.log(0.3) < result.estimate < np.log(0.7)

    def test_ci_ordered_or(self, bcg: pd.DataFrame) -> None:
        result = meta_mh(bcg, **self._kw(), measure="OR")

        assert result.ci_low < result.estimate < result.ci_high

    def test_rr_returns_result(self, bcg: pd.DataFrame) -> None:
        result = meta_mh(bcg, **self._kw(), measure="RR")

        assert isinstance(result, MetaMHResult)
        assert result.measure == "RR"

    def test_rr_estimate_below_one(self, bcg: pd.DataFrame) -> None:
        result = meta_mh(bcg, **self._kw(), measure="RR")

        assert result.estimate < 0  # log RR: the vaccine lowers the risk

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

        assert 0.0 <= result.pval <= 1.0

    def test_repr_contains_estimate(self, bcg: pd.DataFrame) -> None:
        result = meta_mh(bcg, **self._kw(), measure="OR")
        r = repr(result)

        assert "MetaMHResult" in r
        assert "MH estimate (log OR) = " in r
        assert f"OR = {np.exp(result.estimate):.4f}" in r

    def test_estimate_on_the_analysis_scale(self, bcg: pd.DataFrame) -> None:
        # As metafor's rma.mh() and meta(): log OR/RR, with the CI on the same scale.
        for measure in ("OR", "RR"):
            res = meta_mh(bcg, **self._kw(), measure=measure)
            crit = float(norm.ppf(0.975))

            assert res.ci_low == pytest.approx(res.estimate - crit * res.se, rel=1e-12)
            assert res.ci_high == pytest.approx(res.estimate + crit * res.se, rel=1e-12)
            assert res.zval == pytest.approx(res.estimate / res.se, rel=1e-12)

    def test_rd_repr_has_no_back_transform(self, bcg: pd.DataFrame) -> None:
        r = repr(meta_mh(bcg, **self._kw(), measure="RD"))

        assert "MH estimate = " in r
        assert "log" not in r

    def test_estimate_ignores_cc(self) -> None:
        # The MH estimate pools the raw counts; `cc` only enters the per-study estimates for Q.
        df = pd.DataFrame({"a": [0, 6, 3], "b": [10, 300, 40], "c": [5, 29, 8], "d": [5, 274, 35]})
        kw = {"ai": "a", "bi": "b", "ci": "c", "di": "d"}
        raw = meta_mh(df, **kw, cc=None)
        corrected = meta_mh(df, **kw, cc=0.5)

        assert raw.estimate == corrected.estimate
        assert raw.se == corrected.se
        assert raw.q != corrected.q

    def test_estimate_from_raw_counts(self) -> None:
        df = pd.DataFrame({"a": [0, 6], "b": [10, 300], "c": [5, 29], "d": [5, 274]})
        res = meta_mh(df, ai="a", bi="b", ci="c", di="d")
        n = np.array([20.0, 609.0])
        r = np.array([0 * 5, 6 * 274]) / n
        s = np.array([10 * 5, 300 * 29]) / n

        assert res.estimate == pytest.approx(np.log(r.sum() / s.sum()), rel=1e-12)

    def test_cc_none_drops_zero_cell_studies_from_q(self) -> None:
        df = pd.DataFrame({"a": [0, 6, 3], "b": [10, 300, 40], "c": [5, 29, 8], "d": [5, 274, 35]})
        kw = {"ai": "a", "bi": "b", "ci": "c", "di": "d"}

        assert meta_mh(df, **kw, cc=None).q_df == 1
        assert meta_mh(df, **kw, cc=0.5).q_df == 2

    def test_drop00_leaves_double_zero_studies_out_of_q(self) -> None:
        df = pd.DataFrame({"a": [0, 6, 3], "b": [10, 300, 40], "c": [0, 29, 8], "d": [12, 274, 35]})
        kw = {"ai": "a", "bi": "b", "ci": "c", "di": "d"}
        dropped = meta_mh(df, **kw)
        kept = meta_mh(df, **kw, drop00=False)

        assert dropped.k == kept.k == 3
        assert dropped.q_df == 1
        assert kept.q_df == 2
        assert dropped.estimate == kept.estimate

    def test_q_is_around_the_mh_estimate(self, bcg: pd.DataFrame) -> None:
        res = meta_mh(bcg, **self._kw(), measure="OR")
        es = gd.effect_size(bcg, measure="OR", ai="tpos", bi="tneg", ci="cpos", di="cneg")
        q = float(np.sum((es.yi - res.estimate) ** 2 / es.vi))

        assert res.q == pytest.approx(q, rel=1e-12)
        assert res.h2 == pytest.approx(q / 12, rel=1e-12)

    def test_no_control_events_gives_nan_estimate(self) -> None:
        df = pd.DataFrame({"a": [3, 1, 4], "b": [47, 49, 46], "c": [0, 0, 0], "d": [50, 50, 50]})
        kw = {"ai": "a", "bi": "b", "ci": "c", "di": "d"}
        for measure in ("OR", "RR"):
            res = meta_mh(df, **kw, measure=measure)

            assert np.isnan(res.estimate)
            assert np.isnan(res.q)

        assert np.isfinite(meta_mh(df, **kw, measure="RD").estimate)

    def test_rd_without_events_has_nan_test(self) -> None:
        # No events anywhere: the RD is 0 with se 0, and the z-test is undefined (metafor: NA).
        df = pd.DataFrame({"a": [0, 0, 0], "b": [10, 20, 15], "c": [0, 0, 0], "d": [12, 18, 15]})
        res = meta_mh(df, ai="a", bi="b", ci="c", di="d", measure="RD")

        assert (res.estimate, res.se, res.ci_low, res.ci_high) == (0.0, 0.0, 0.0, 0.0)
        assert np.isnan(res.zval) and np.isnan(res.pval)
        assert (res.q, res.q_df, res.q_pval) == (0.0, 0, 1.0)

    def test_cmh_and_tarone_for_or(self, bcg: pd.DataFrame) -> None:
        res = meta_mh(bcg, **self._kw(), measure="OR")

        assert res.cmh > 0 and 0.0 <= res.cmh_pval <= 1.0
        assert res.tarone > 0 and res.tarone_df == 12

    def test_tarone_at_an_mh_odds_ratio_of_one(self) -> None:
        # metafor: rma.mh(ai=c(20,10), bi=c(10,10), ci=c(10,20), di=c(10,10))
        df = pd.DataFrame({"a": [20, 10], "b": [10, 10], "c": [10, 20], "d": [10, 10]})
        res = meta_mh(df, ai="a", bi="b", ci="c", di="d", measure="OR")

        assert res.estimate == pytest.approx(0.0, abs=1e-15)
        assert res.tarone == pytest.approx(2.7777777777777777, rel=1e-12)
        assert res.tarone_pval == pytest.approx(0.0955807045456288, rel=1e-10)

    def test_cmh_continuity_correction(self, bcg: pd.DataFrame) -> None:
        corrected = meta_mh(bcg, **self._kw(), measure="OR")
        uncorrected = meta_mh(bcg, **self._kw(), measure="OR", correct=False)

        assert uncorrected.cmh > corrected.cmh
        assert uncorrected.estimate == corrected.estimate

    @pytest.mark.parametrize("measure", ["RR", "RD"])
    def test_no_cmh_or_tarone_for_rr_rd(self, bcg: pd.DataFrame, measure: str) -> None:
        res = meta_mh(bcg, **self._kw(), measure=measure)

        assert np.isnan(res.cmh) and np.isnan(res.tarone)
        assert "CMH" not in repr(res)

    def test_repr_shows_tests_for_or(self, bcg: pd.DataFrame) -> None:
        r = repr(meta_mh(bcg, **self._kw(), measure="OR"))

        assert "CMH = " in r
        assert "Tarone(12) = " in r
        assert "H² = " in r

    def test_polars_input(self, bcg: pd.DataFrame) -> None:
        pl = pytest.importorskip("polars")
        res_pd = meta_mh(bcg, **self._kw(), measure="RR")
        res_pl = meta_mh(pl.from_pandas(bcg), **self._kw(), measure="RR")

        assert res_pl.estimate == res_pd.estimate
        assert res_pl.q == res_pd.q

    def test_invalid_measure_raises(self, bcg: pd.DataFrame) -> None:
        with pytest.raises(ValueError, match="Unknown measure 'HR'"):
            meta_mh(bcg, **self._kw(), measure="HR")

    def test_accessible_from_top_level(self, bcg: pd.DataFrame) -> None:
        result = gd.meta_mh(bcg, **self._kw(), measure="OR")

        assert isinstance(result, gd.MetaMHResult)
