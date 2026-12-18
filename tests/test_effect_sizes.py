"""Tests for glassdelta._effect_sizes.

Reference values are derived analytically or cross-checked against metafor (Viechtbauer 2010).
R-parity fixtures (dat.bcg, dat.normand1999, etc.) will be added as a separate rparity suite once
the R fixture harness is in place.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from glassdelta._effect_sizes import (
    EffectSizeResult,
    _calc_cor,
    _calc_cvr,
    _calc_irln,
    _calc_irr,
    _calc_md,
    _calc_mn,
    _calc_or,
    _calc_peto,
    _calc_pft,
    _calc_plo,
    _calc_pr,
    _calc_rd,
    _calc_rom,
    _calc_rr,
    _calc_smcc,
    _calc_smcr,
    _calc_smd,
    _calc_vr,
    _calc_zcor,
    effect_size,
)

# ── Helpers ───────────────────────────────────────────────────────────────────


def _arr(*values: float) -> np.ndarray:
    return np.asarray(values, dtype=np.float64)


def _exact_j(m: float) -> float:
    # Hedges' exact small-sample correction, Γ(m/2) / (√(m/2) Γ((m - 1)/2))
    return math.gamma(m / 2) / (math.sqrt(m / 2) * math.gamma((m - 1) / 2))


# ── _calc_md ─────────────────────────────────────────────────────────────────


class TestCalcMD:
    def test_basic(self) -> None:
        yi, vi = _calc_md(
            _arr(10.0),
            _arr(2.0),
            _arr(30.0),
            _arr(8.0),
            _arr(2.0),
            _arr(30.0),
        )

        assert yi[0] == pytest.approx(2.0)
        assert vi[0] == pytest.approx(4.0 / 30 + 4.0 / 30)

    def test_unequal_sds(self) -> None:
        yi, vi = _calc_md(
            _arr(5.0),
            _arr(1.0),
            _arr(20.0),
            _arr(3.0),
            _arr(2.0),
            _arr(25.0),
        )

        assert yi[0] == pytest.approx(2.0)
        assert vi[0] == pytest.approx(1.0 / 20 + 4.0 / 25)

    def test_multiple_studies(self) -> None:
        yi, vi = _calc_md(
            _arr(10.0, 12.0),
            _arr(2.0, 3.0),
            _arr(30.0, 40.0),
            _arr(8.0, 9.0),
            _arr(2.0, 3.0),
            _arr(30.0, 40.0),
        )

        assert len(yi) == 2
        assert yi[0] == pytest.approx(2.0)
        assert yi[1] == pytest.approx(3.0)


# ── _calc_smd ─────────────────────────────────────────────────────────────────


class TestCalcSMD:
    def test_equal_groups_unit_d(self) -> None:
        # m1-m2i=2, sp=2 → d=1 → g=J(58)*1
        n = 30.0
        j = _exact_j(n + n - 2)  # 0.98702
        yi, vi = _calc_smd(
            _arr(10.0),
            _arr(2.0),
            _arr(n),
            _arr(8.0),
            _arr(2.0),
            _arr(n),
        )

        assert yi[0] == pytest.approx(j, rel=1e-10)
        assert yi[0] == pytest.approx(1.0 - 3.0 / (4.0 * 58 - 1.0), rel=1e-4)

        # metafor's LS variance: 1/n1 + 1/n2 + g² / (2(n1 + n2))
        expected_vi = 2 / n + j**2 / (2.0 * 2 * n)

        assert vi[0] == pytest.approx(expected_vi, rel=1e-10)

    def test_exact_j_undefined_for_one_degree_of_freedom(self) -> None:
        yi, vi = _calc_smd(_arr(2.0), _arr(1.0), _arr(2.0), _arr(1.0), _arr(1.0), _arr(1.0))

        assert np.isnan(yi[0])
        assert np.isnan(vi[0])

    def test_zero_difference(self) -> None:
        yi, vi = _calc_smd(
            _arr(5.0),
            _arr(2.0),
            _arr(20.0),
            _arr(5.0),
            _arr(2.0),
            _arr(20.0),
        )

        assert yi[0] == pytest.approx(0.0, abs=1e-15)

    def test_pooled_sd(self) -> None:
        # Verify sp uses the pooled formula
        n1, n2 = 20.0, 30.0
        sd1, sd2 = 2.0, 3.0
        df = n1 + n2 - 2
        sp = np.sqrt(((n1 - 1) * sd1**2 + (n2 - 1) * sd2**2) / df)
        j = _exact_j(df)
        d = 1.0 / sp  # m1-m2i=1
        yi, _ = _calc_smd(
            _arr(6.0),
            _arr(sd1),
            _arr(n1),
            _arr(5.0),
            _arr(sd2),
            _arr(n2),
        )

        assert yi[0] == pytest.approx(j * d, rel=1e-10)


# ── _calc_or ─────────────────────────────────────────────────────────────────


class TestCalcOR:
    def test_basic(self) -> None:
        # OR = (40*80)/(60*20) = 8/3
        yi, vi = _calc_or(_arr(40.0), _arr(60.0), _arr(20.0), _arr(80.0))

        assert yi[0] == pytest.approx(np.log(8.0 / 3.0), rel=1e-10)
        assert vi[0] == pytest.approx(1 / 40 + 1 / 60 + 1 / 20 + 1 / 80, rel=1e-10)

    def test_zero_cell_no_internal_correction(self) -> None:
        # _calc_or no longer corrects internally; zero cell produces non-finite yi
        yi, vi = _calc_or(_arr(0.0), _arr(10.0), _arr(5.0), _arr(5.0))

        assert not np.isfinite(yi[0])

    def test_no_correction_when_no_zero(self) -> None:
        ai_orig = np.array([40.0])
        yi, vi = _calc_or(ai_orig, _arr(60.0), _arr(20.0), _arr(80.0))

        assert yi[0] == pytest.approx(np.log(40 * 80 / (60 * 20)), rel=1e-10)


# ── _calc_rr ─────────────────────────────────────────────────────────────────


class TestCalcRR:
    def test_basic(self) -> None:
        # group1: 40 events / 100 total = 0.4; group2: 20/100 = 0.2 → RR=2
        yi, vi = _calc_rr(_arr(40.0), _arr(60.0), _arr(20.0), _arr(80.0))

        assert yi[0] == pytest.approx(np.log(2.0), rel=1e-10)

        n1, n2 = 100.0, 100.0
        expected_vi = 60 / (40 * n1) + 80 / (20 * n2)

        assert vi[0] == pytest.approx(expected_vi, rel=1e-10)

    def test_zero_cell_no_internal_correction(self) -> None:
        # _calc_rr no longer corrects internally; zero cell produces non-finite yi
        yi, vi = _calc_rr(_arr(0.0), _arr(10.0), _arr(5.0), _arr(5.0))

        assert not np.isfinite(yi[0])


# ── _calc_cor ─────────────────────────────────────────────────────────────────


class TestCalcCOR:
    def test_basic(self) -> None:
        yi, vi = _calc_cor(_arr(0.5), _arr(100.0))

        assert yi[0] == pytest.approx(0.5, rel=1e-15)
        assert vi[0] == pytest.approx(0.75**2 / 99.0, rel=1e-10)

    def test_zero_correlation(self) -> None:
        yi, vi = _calc_cor(_arr(0.0), _arr(50.0))

        assert yi[0] == pytest.approx(0.0, abs=1e-15)
        assert vi[0] == pytest.approx(1.0 / 49.0, rel=1e-10)

    def test_negative_correlation(self) -> None:
        yi, vi = _calc_cor(_arr(-0.3), _arr(80.0))

        assert yi[0] == pytest.approx(-0.3, rel=1e-15)
        assert vi[0] == pytest.approx(0.91**2 / 79.0, rel=1e-10)

    def test_does_not_alias_input(self) -> None:
        ri = _arr(0.5)
        yi, _ = _calc_cor(ri, _arr(100.0))
        yi[0] = 0.0

        assert ri[0] == 0.5


# ── _calc_plo ─────────────────────────────────────────────────────────────────


class TestCalcPLO:
    def test_basic(self) -> None:
        # 30 events out of 100
        yi, vi = _calc_plo(_arr(30.0), _arr(100.0))

        assert yi[0] == pytest.approx(np.log(30.0 / 70.0), rel=1e-10)
        assert vi[0] == pytest.approx(1 / 30 + 1 / 70, rel=1e-10)

    def test_zero_events_no_internal_correction(self) -> None:
        # The correction lives in effect_size(cc=...), as for the 2x2 measures
        yi, vi = _calc_plo(_arr(0.0), _arr(50.0))

        assert yi[0] == -np.inf
        assert vi[0] == np.inf

    def test_zero_events_correction(self) -> None:
        df = pd.DataFrame({"x": [0], "n": [50]})
        es = effect_size(df, measure="PLO", xi="x", ni="n")

        # metafor: 1/2 is added to xi and ni - xi, so p = 0.5 / 51
        assert es.yi[0] == pytest.approx(np.log(0.5 / 50.5), rel=1e-10)
        assert es.vi[0] == pytest.approx(1 / 0.5 + 1 / 50.5, rel=1e-10)

    def test_full_events_correction(self) -> None:
        df = pd.DataFrame({"x": [20], "n": [20]})
        es = effect_size(df, measure="PLO", xi="x", ni="n")

        assert es.yi[0] == pytest.approx(np.log(20.5 / 0.5), rel=1e-10)

    def test_cc_none_disables_correction(self) -> None:
        df = pd.DataFrame({"x": [0, 5], "n": [50, 50]})
        with pytest.warns(UserWarning, match="infinite yi or vi, set to NaN"):
            es = effect_size(df, measure="PLO", xi="x", ni="n", cc=None)

        assert np.isnan(es.yi[0])  # log(0) = -Inf, recoded to NaN as escalc() does
        assert es.yi[1] == pytest.approx(np.log(5 / 45), rel=1e-10)

    def test_no_mutation(self) -> None:
        df = pd.DataFrame({"x": [0.0], "n": [10.0]})
        effect_size(df, measure="PLO", xi="x", ni="n")

        assert df["x"][0] == 0.0


# ── _calc_irr ─────────────────────────────────────────────────────────────────


class TestCalcIRR:
    def test_basic(self) -> None:
        # rate1 = 50/1000 = 0.05; rate2 = 25/1000 = 0.025 → IRR = 2
        yi, vi = _calc_irr(_arr(50.0), _arr(1000.0), _arr(25.0), _arr(1000.0))

        assert yi[0] == pytest.approx(np.log(2.0), rel=1e-10)
        assert vi[0] == pytest.approx(1 / 50 + 1 / 25, rel=1e-10)

    def test_equal_rates(self) -> None:
        yi, _ = _calc_irr(_arr(30.0), _arr(600.0), _arr(30.0), _arr(600.0))

        assert yi[0] == pytest.approx(0.0, abs=1e-15)

    def test_zero_count_corrects_both_groups(self) -> None:
        df = pd.DataFrame(
            {"x1": [0.0, 4.0], "t1": [100.0, 120.0], "x2": [3.0, 6.0], "t2": [110.0, 95.0]}
        )
        es = effect_size(df, measure="IRR", x1i="x1", t1i="t1", x2i="x2", t2i="t2")

        # metafor: 1/2 is added to both counts of a study with a zero count
        assert es.yi[0] == pytest.approx(np.log(0.5 / 100) - np.log(3.5 / 110), rel=1e-12)
        assert es.vi[0] == pytest.approx(1 / 0.5 + 1 / 3.5, rel=1e-12)
        assert es.yi[1] == pytest.approx(np.log(4 / 120) - np.log(6 / 95), rel=1e-12)


# ── effect_size() public API ─────────────────────────────────────────────────


class TestEffectSizeAPI:
    def _bcg_like_df(self) -> pd.DataFrame:
        """BCG-like data: ai/bi/ci/di columns."""
        return pd.DataFrame(
            {
                "tpos": [4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27],
                "tneg": [
                    119,
                    300,
                    228,
                    13536,
                    5036,
                    1361,
                    2537,
                    87886,
                    7470,
                    1699,
                    50448,
                    2493,
                    16886,
                ],
                "cpos": [11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29],
                "cneg": [
                    128,
                    274,
                    209,
                    12619,
                    5761,
                    1079,
                    619,
                    87892,
                    7232,
                    1600,
                    27197,
                    2338,
                    17825,
                ],
                "trial": [f"T{i + 1}" for i in range(13)],
            }
        )

    def test_smd_basic(self) -> None:
        df = pd.DataFrame(
            {
                "mt": [10.0, 12.0],
                "mc": [8.0, 9.0],
                "st": [2.0, 2.5],
                "sc": [2.0, 2.5],
                "nt": [30, 40],
                "nc": [30, 40],
            }
        )
        es = effect_size(
            df, measure="SMD", m1i="mt", sd1i="st", n1i="nt", m2i="mc", sd2i="sc", n2i="nc"
        )

        assert isinstance(es, EffectSizeResult)
        assert es.measure == "SMD"
        assert es.k == 2
        assert len(es.yi) == 2
        assert len(es.vi) == 2
        assert len(es.sei) == 2
        assert np.all(es.vi > 0)

    def test_or_with_labels(self) -> None:
        df = self._bcg_like_df()
        es = effect_size(
            df, measure="OR", ai="tpos", bi="tneg", ci="cpos", di="cneg", labels="trial"
        )

        assert es.k == 13
        assert es.labels is not None
        assert es.labels[0] == "T1"
        assert np.all(es.vi > 0)

    def test_rr(self) -> None:
        df = self._bcg_like_df()
        es = effect_size(df, measure="RR", ai="tpos", bi="tneg", ci="cpos", di="cneg")

        assert es.measure == "RR"
        assert es.k == 13

    def test_cor(self) -> None:
        df = pd.DataFrame({"r": [0.2, 0.4, -0.1, 0.6], "n": [50, 80, 60, 100]})
        es = effect_size(df, measure="COR", ri="r", ni="n")

        assert es.k == 4
        np.testing.assert_array_equal(es.yi, [0.2, 0.4, -0.1, 0.6])
        assert es.vi[0] == pytest.approx((1 - 0.2**2) ** 2 / 49, rel=1e-12)

    def test_cor_differs_from_zcor(self) -> None:
        df = pd.DataFrame({"r": [0.6], "n": [100]})
        cor = effect_size(df, measure="COR", ri="r", ni="n")
        zcor = effect_size(df, measure="ZCOR", ri="r", ni="n")

        assert cor.yi[0] == pytest.approx(0.6)
        assert zcor.yi[0] == pytest.approx(np.arctanh(0.6))
        assert zcor.vi[0] == pytest.approx(1 / 97)

    def test_md(self) -> None:
        df = pd.DataFrame(
            {"m1": [10.0], "m2": [8.0], "sd1": [2.0], "sd2": [2.0], "n1": [30], "n2": [30]}
        )
        es = effect_size(
            df, measure="MD", m1i="m1", sd1i="sd1", n1i="n1", m2i="m2", sd2i="sd2", n2i="n2"
        )

        assert es.yi[0] == pytest.approx(2.0)

    def test_plo(self) -> None:
        df = pd.DataFrame({"x": [30, 50, 70], "n": [100, 100, 100]})
        es = effect_size(df, measure="PLO", xi="x", ni="n")

        assert es.k == 3

    def test_irr(self) -> None:
        df = pd.DataFrame({"x1": [50.0], "t1": [1000.0], "x2": [25.0], "t2": [1000.0]})
        es = effect_size(df, measure="IRR", x1i="x1", t1i="t1", x2i="x2", t2i="t2")

        assert es.yi[0] == pytest.approx(np.log(2.0), rel=1e-10)

    def test_measure_case_insensitive(self) -> None:
        df = pd.DataFrame({"r": [0.5], "n": [100]})
        es = effect_size(df, measure="cor", ri="r", ni="n")

        assert es.measure == "COR"

    def test_unknown_measure_raises(self) -> None:
        df = pd.DataFrame({"x": [1]})
        with pytest.raises(ValueError, match="Unknown measure"):
            effect_size(df, measure="XYZ", x="x")

    @pytest.mark.parametrize(
        ("measure", "cols", "hint"),
        [
            ("PRAW", {"xi": "x", "ni": "n"}, 'raw proportion is "PR"'),
            ("ir", {"xi": "x", "ti": "n"}, 'log incidence rate is "IRLN"'),
        ],
    )
    def test_metafor_names_hint(self, measure: str, cols: dict[str, str], hint: str) -> None:
        # The codes are metafor's; metafor's "IR" is the raw rate, which glassdelta lacks.
        df = pd.DataFrame({"x": [3, 5], "n": [10, 12]})
        with pytest.raises(ValueError, match=hint):
            effect_size(df, measure=measure, **cols)
        with pytest.raises(ValueError, match=hint):
            effect_size(df, yi="x", vi="n", measure=measure)

    def test_missing_column_arg_raises(self) -> None:
        df = pd.DataFrame(
            {"mt": [10.0], "mc": [8.0], "st": [2.0], "sc": [2.0], "nt": [30], "nc": [30]}
        )
        with pytest.raises(ValueError, match="requires column argument"):
            effect_size(
                df, measure="SMD", m1i="mt", sd1i="st", n1i="nt", m2i="mc", sd2i="sc"
            )  # nc missing

    def test_unexpected_column_arg_raises(self) -> None:
        df = pd.DataFrame({"r": [0.3, 0.5], "n": [50, 80]})
        with pytest.raises(ValueError, match=r"takes the column arguments ri, ni; got n1i\.$"):
            effect_size(df, measure="COR", ri="r", ni="n", n1i="n")

    def test_repr(self) -> None:
        df = pd.DataFrame({"r": [0.3, 0.5], "n": [50, 80]})
        es = effect_size(df, measure="COR", ri="r", ni="n")
        r = repr(es)

        assert "COR" in r
        assert "k=2" in r

    def test_sei_property(self) -> None:
        df = pd.DataFrame({"r": [0.4], "n": [100]})
        es = effect_size(df, measure="COR", ri="r", ni="n")

        assert es.sei[0] == pytest.approx(np.sqrt(es.vi[0]), rel=1e-10)

    def test_rd(self) -> None:
        df = pd.DataFrame({"ai": [40.0], "bi": [60.0], "ci": [20.0], "di": [80.0]})
        es = effect_size(df, measure="RD", ai="ai", bi="bi", ci="ci", di="di")

        # group 1: 40/100 = 0.40, group 2: 20/100 = 0.20, RD = 0.20
        assert es.yi[0] == pytest.approx(0.20, rel=1e-10)
        assert es.k == 1

    def test_pr(self) -> None:
        df = pd.DataFrame({"x": [30.0], "n": [100.0]})
        es = effect_size(df, measure="PR", xi="x", ni="n")

        assert es.yi[0] == pytest.approx(0.30, rel=1e-10)
        assert es.k == 1

    def test_ir(self) -> None:
        df = pd.DataFrame({"x1": [50.0], "t1": [1000.0]})
        es = effect_size(df, measure="IRLN", xi="x1", ti="t1")

        assert es.yi[0] == pytest.approx(np.log(50.0 / 1000.0), rel=1e-10)
        assert es.k == 1

    def test_zcor(self) -> None:
        df = pd.DataFrame({"ri": [0.3, 0.5, -0.1], "ni": [50, 80, 100]})
        es = effect_size(df, measure="ZCOR", ri="ri", ni="ni")

        assert es.k == 3
        assert np.all(np.isfinite(es.yi))
        assert np.all(es.vi > 0)

    def _pre_post_df(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "post": [12.0, 10.0, 11.0],
                "pre": [10.0, 8.0, 12.0],
                "sd_post": [3.5, 2.0, 4.5],
                "sd_pre": [3.0, 2.5, 4.0],
                "ni": [30, 25, 40],
                "ri": [0.5, 0.4, 0.6],
            }
        )

    def test_smcr(self) -> None:
        es = effect_size(
            self._pre_post_df(),
            measure="SMCR",
            m1i="post",
            m2i="pre",
            sd1i="sd_pre",
            ni="ni",
            ri="ri",
        )

        assert es.k == 3
        assert es.yi[0] == pytest.approx(_exact_j(29) * 2.0 / 3.0, rel=1e-10)
        assert es.yi[2] < 0
        assert np.all(es.vi > 0)

    def test_smcc(self) -> None:
        es = effect_size(
            self._pre_post_df(),
            measure="SMCC",
            m1i="post",
            m2i="pre",
            sd1i="sd_post",
            sd2i="sd_pre",
            ni="ni",
            ri="ri",
        )

        sd_diff = math.sqrt(3.5**2 + 3.0**2 - 2 * 0.5 * 3.5 * 3.0)

        assert es.k == 3
        assert es.yi[0] == pytest.approx(_exact_j(29) * 2.0 / sd_diff, rel=1e-10)
        assert es.vi[0] == pytest.approx(1 / 30 + es.yi[0] ** 2 / 60, rel=1e-10)

    def test_smcc_requires_sd2i(self) -> None:
        # SMCC used to mean what is now SMCR; the old call signature fails loudly
        with pytest.raises(ValueError, match="sd2i"):
            effect_size(
                self._pre_post_df(),
                measure="SMCC",
                m1i="post",
                m2i="pre",
                sd1i="sd_pre",
                ni="ni",
                ri="ri",
            )

    def test_rom(self) -> None:
        df = pd.DataFrame(
            {
                "m1i": [10.0, 8.0, 15.0],
                "m2i": [20.0, 12.0, 18.0],
                "sd1i": [2.0, 1.5, 3.0],
                "sd2i": [3.0, 2.0, 4.0],
                "n1i": [30, 25, 40],
                "n2i": [30, 25, 40],
            }
        )
        es = effect_size(
            df,
            measure="ROM",
            m1i="m1i",
            m2i="m2i",
            sd1i="sd1i",
            sd2i="sd2i",
            n1i="n1i",
            n2i="n2i",
        )

        assert es.measure == "ROM"
        assert es.k == 3
        # Group 1 vs group 2, as in metafor: m1 < m2 throughout
        assert np.all(es.yi < 0)
        assert es.yi[0] == pytest.approx(np.log(0.5) + 0.5 * (4 / 3000 - 9 / 12000), rel=1e-10)
        assert np.all(es.vi > 0)

    def test_peto(self) -> None:
        df = pd.DataFrame(
            {
                "ai": [2.0, 1.0, 3.0, 0.0, 2.0],
                "bi": [98.0, 99.0, 97.0, 50.0, 48.0],
                "ci": [8.0, 6.0, 10.0, 4.0, 9.0],
                "di": [92.0, 94.0, 90.0, 46.0, 41.0],
            }
        )
        es = effect_size(df, measure="PETO", ai="ai", bi="bi", ci="ci", di="di")

        assert es.k == 5
        assert np.all(np.isfinite(es.yi))
        assert np.all(es.vi > 0)

    def test_pft(self) -> None:
        df = pd.DataFrame(
            {
                "xi": [5.0, 0.0, 10.0, 20.0, 50.0],
                "ni": [50.0, 30.0, 80.0, 100.0, 200.0],
            }
        )
        es = effect_size(df, measure="PFT", xi="xi", ni="ni")

        assert es.k == 5
        assert np.all(np.isfinite(es.yi))
        assert np.all(es.vi > 0)


# ── _calc_rd ─────────────────────────────────────────────────────────────────


class TestCalcRD:
    def test_equal_groups(self) -> None:
        # 50% vs 20% → RD = 0.30
        yi, vi = _calc_rd(_arr(50.0), _arr(50.0), _arr(20.0), _arr(80.0))

        assert yi[0] == pytest.approx(0.30, rel=1e-10)

    def test_variance_formula(self) -> None:
        ai, bi, ci, di = _arr(40.0), _arr(60.0), _arr(20.0), _arr(80.0)
        n1, n2 = 100.0, 100.0
        expected_vi = 40 * 60 / n1**3 + 20 * 80 / n2**3
        yi, vi = _calc_rd(ai, bi, ci, di)

        assert vi[0] == pytest.approx(expected_vi, rel=1e-10)

    def test_rd_zero_when_groups_equal(self) -> None:
        yi, vi = _calc_rd(_arr(30.0), _arr(70.0), _arr(30.0), _arr(70.0))

        assert yi[0] == pytest.approx(0.0, abs=1e-12)

    def test_multiple_studies(self) -> None:
        ai = _arr(20.0, 40.0)
        bi = _arr(80.0, 60.0)
        ci = _arr(10.0, 10.0)
        di = _arr(90.0, 90.0)
        yi, vi = _calc_rd(ai, bi, ci, di)

        assert yi[0] == pytest.approx(0.20 - 0.10, rel=1e-10)
        assert yi[1] == pytest.approx(0.40 - 0.10, rel=1e-10)


# ── _calc_pr ───────────────────────────────────────────────────────────────


class TestCalcPR:
    def test_basic(self) -> None:
        yi, vi = _calc_pr(_arr(30.0), _arr(100.0))

        assert yi[0] == pytest.approx(0.30, rel=1e-10)

    def test_variance_formula(self) -> None:
        xi, ni = 30.0, 100.0
        expected_vi = xi * (ni - xi) / ni**3
        yi, vi = _calc_pr(_arr(xi), _arr(ni))

        assert vi[0] == pytest.approx(expected_vi, rel=1e-10)

    def test_proportion_range(self) -> None:
        yi, vi = _calc_pr(_arr(0.0, 50.0, 100.0), _arr(100.0, 100.0, 100.0))

        assert yi[0] == pytest.approx(0.0, abs=1e-12)
        assert yi[1] == pytest.approx(0.5, rel=1e-10)
        assert yi[2] == pytest.approx(1.0, rel=1e-10)

    def test_vi_positive(self) -> None:
        yi, vi = _calc_pr(_arr(20.0, 50.0, 80.0), _arr(100.0, 100.0, 100.0))

        assert np.all(vi > 0)

    def test_zero_and_full_events_corrected(self) -> None:
        df = pd.DataFrame({"x": [0.0, 10.0], "n": [20.0, 10.0]})
        es = effect_size(df, measure="PR", xi="x", ni="n")

        # metafor: 1/2 is added to xi and ni - xi, so p = 0.5 / 21 and 10.5 / 11
        np.testing.assert_allclose(es.yi, [0.5 / 21, 10.5 / 11], rtol=1e-12)
        np.testing.assert_allclose(es.vi, [0.5 * 20.5 / 21**3, 10.5 * 0.5 / 11**3], rtol=1e-12)


# ── _calc_irln ─────────────────────────────────────────────────────────────────


class TestCalcIRLN:
    def test_basic(self) -> None:
        yi, vi = _calc_irln(_arr(50.0), _arr(1000.0))

        assert yi[0] == pytest.approx(np.log(50.0 / 1000.0), rel=1e-10)

    def test_variance_formula(self) -> None:
        x1i = 25.0
        yi, vi = _calc_irln(_arr(x1i), _arr(500.0))

        assert vi[0] == pytest.approx(1.0 / x1i, rel=1e-10)

    def test_multiple_studies(self) -> None:
        yi, vi = _calc_irln(_arr(10.0, 100.0), _arr(100.0, 1000.0))

        assert yi[0] == pytest.approx(np.log(0.10), rel=1e-10)
        assert yi[1] == pytest.approx(np.log(0.10), rel=1e-10)
        assert np.allclose(vi, [1.0 / 10.0, 1.0 / 100.0])

    def test_zero_count_corrected(self) -> None:
        df = pd.DataFrame({"x": [0.0, 4.0], "t": [100.0, 100.0]})
        es = effect_size(df, measure="IRLN", xi="x", ti="t")

        np.testing.assert_allclose(es.yi, np.log([0.5 / 100, 4 / 100]), rtol=1e-12)
        np.testing.assert_allclose(es.vi, [2.0, 0.25], rtol=1e-12)

    def test_cc_none_disables_correction(self) -> None:
        df = pd.DataFrame({"x": [0.0], "t": [100.0]})
        with pytest.warns(UserWarning, match="infinite yi or vi, set to NaN"):
            es = effect_size(df, measure="IRLN", xi="x", ti="t", cc=None)

        assert np.isnan(es.yi[0])  # log(0) = -Inf, recoded to NaN as escalc() does


# ── _calc_zcor ────────────────────────────────────────────────────────────────


class TestCalcZcor:
    def test_basic(self) -> None:
        yi, vi = _calc_zcor(_arr(0.5), _arr(100.0))

        assert np.isclose(yi[0], np.arctanh(0.5))
        assert np.isclose(vi[0], 1.0 / 97.0)

    def test_negative_r(self) -> None:
        yi, vi = _calc_zcor(_arr(-0.3), _arr(50.0))

        assert yi[0] < 0

    def test_vi_decreases_with_n(self) -> None:
        _, vi1 = _calc_zcor(_arr(0.4), _arr(50.0))
        _, vi2 = _calc_zcor(_arr(0.4), _arr(200.0))

        assert vi2[0] < vi1[0]

    def test_zero_correlation(self) -> None:
        yi, vi = _calc_zcor(_arr(0.0), _arr(80.0))

        assert np.isclose(yi[0], 0.0)

    def test_array_input(self) -> None:
        ri = np.array([0.1, 0.3, 0.5])
        ni = np.array([50.0, 100.0, 80.0])
        yi, vi = _calc_zcor(ri, ni)

        assert yi.shape == (3,)


# ── _calc_smcr / _calc_smcc ───────────────────────────────────────────────────


class TestCalcSmcr:
    # Occasion 1 vs occasion 2 (m1 - m2), as in metafor, so post-test first means an increase
    def test_positive_change(self) -> None:
        yi, vi = _calc_smcr(_arr(12.0), _arr(10.0), _arr(3.0), _arr(30.0), _arr(0.5))

        assert yi[0] > 0

    def test_negative_change(self) -> None:
        yi, vi = _calc_smcr(_arr(10.0), _arr(12.0), _arr(3.0), _arr(30.0), _arr(0.5))

        assert yi[0] < 0

    def test_formula(self) -> None:
        yi, vi = _calc_smcr(_arr(12.0), _arr(10.0), _arr(3.0), _arr(30.0), _arr(0.5))
        g = _exact_j(29) * 2.0 / 3.0

        assert yi[0] == pytest.approx(g, rel=1e-12)
        assert vi[0] == pytest.approx(2 * 0.5 / 30 + g**2 / 60, rel=1e-12)

    def test_vi_decreases_with_n(self) -> None:
        _, vi1 = _calc_smcr(_arr(12.0), _arr(10.0), _arr(3.0), _arr(30.0), _arr(0.5))
        _, vi2 = _calc_smcr(_arr(12.0), _arr(10.0), _arr(3.0), _arr(300.0), _arr(0.5))

        assert vi2[0] < vi1[0]

    def test_vi_decreases_with_ri(self) -> None:
        _, vi1 = _calc_smcr(_arr(12.0), _arr(10.0), _arr(3.0), _arr(50.0), _arr(0.2))
        _, vi2 = _calc_smcr(_arr(12.0), _arr(10.0), _arr(3.0), _arr(50.0), _arr(0.8))

        assert vi2[0] < vi1[0]

    def test_undefined_for_two_subjects(self) -> None:
        yi, _ = _calc_smcr(_arr(12.0), _arr(10.0), _arr(3.0), _arr(2.0), _arr(0.5))

        assert np.isnan(yi[0])

    def test_array_input(self) -> None:
        m1i = np.array([12.0, 10.0, 11.0])
        m2i = np.array([10.0, 8.0, 12.0])
        sd1i = np.array([3.0, 2.5, 4.0])
        ni = np.array([30.0, 25.0, 40.0])
        ri = np.array([0.5, 0.4, 0.6])
        yi, vi = _calc_smcr(m1i, m2i, sd1i, ni, ri)

        assert yi.shape == (3,)


class TestCalcSmcc:
    def test_formula(self) -> None:
        yi, vi = _calc_smcc(_arr(12.0), _arr(10.0), _arr(4.0), _arr(3.0), _arr(30.0), _arr(0.6))
        sd_diff = math.sqrt(16.0 + 9.0 - 2 * 0.6 * 4.0 * 3.0)
        g = _exact_j(29) * 2.0 / sd_diff

        assert yi[0] == pytest.approx(g, rel=1e-12)
        assert vi[0] == pytest.approx(1 / 30 + g**2 / 60, rel=1e-12)

    def test_larger_than_smcr_when_ri_high(self) -> None:
        # Change scores vary less than raw scores when the occasions are highly correlated
        args = (_arr(12.0), _arr(10.0))
        smcc, _ = _calc_smcc(*args, _arr(3.0), _arr(3.0), _arr(30.0), _arr(0.9))
        smcr, _ = _calc_smcr(*args, _arr(3.0), _arr(30.0), _arr(0.9))

        assert smcc[0] > smcr[0]

    def test_negative_change(self) -> None:
        yi, _ = _calc_smcc(_arr(10.0), _arr(12.0), _arr(3.0), _arr(3.0), _arr(30.0), _arr(0.5))

        assert yi[0] < 0


# ── _calc_rom ─────────────────────────────────────────────────────────────────


class TestCalcRom:
    def test_basic_positive_ratio(self) -> None:
        yi, vi = _calc_rom(_arr(20.0), _arr(10.0), _arr(3.0), _arr(2.0), _arr(30.0), _arr(30.0))

        # log(m1/m2) plus the bias correction (sd1²/(n1 m1²) - sd2²/(n2 m2²)) / 2
        expected = np.log(2.0) + 0.5 * (9.0 / (30 * 400) - 4.0 / (30 * 100))

        assert yi[0] == pytest.approx(expected, rel=1e-12)
        assert vi[0] == pytest.approx(9.0 / (30 * 400) + 4.0 / (30 * 100), rel=1e-12)

    def test_ratio_less_than_one_gives_negative_yi(self) -> None:
        yi, _ = _calc_rom(_arr(10.0), _arr(20.0), _arr(2.0), _arr(2.0), _arr(30.0), _arr(30.0))

        assert yi[0] < 0

    def test_vi_positive(self) -> None:
        _, vi = _calc_rom(_arr(10.0), _arr(15.0), _arr(2.0), _arr(3.0), _arr(30.0), _arr(30.0))

        assert vi[0] > 0

    def test_vi_decreases_with_larger_n(self) -> None:
        _, vi1 = _calc_rom(_arr(10.0), _arr(15.0), _arr(2.0), _arr(3.0), _arr(30.0), _arr(30.0))
        _, vi2 = _calc_rom(_arr(10.0), _arr(15.0), _arr(2.0), _arr(3.0), _arr(300.0), _arr(300.0))

        assert vi2[0] < vi1[0]

    def test_array_input(self) -> None:
        m1i = np.array([10.0, 5.0, 8.0])
        m2i = np.array([20.0, 10.0, 12.0])
        sd1i = np.array([2.0, 1.5, 2.5])
        sd2i = np.array([3.0, 2.0, 3.0])
        n1i = np.array([30.0, 40.0, 25.0])
        n2i = np.array([30.0, 40.0, 25.0])
        yi, vi = _calc_rom(m1i, m2i, sd1i, sd2i, n1i, n2i)

        assert yi.shape == (3,)
        assert np.all(vi > 0)


# ── _calc_peto ────────────────────────────────────────────────────────────────


class TestCalcPeto:
    def test_basic(self) -> None:
        yi, vi = _calc_peto(_arr(2.0), _arr(98.0), _arr(8.0), _arr(92.0))

        assert np.isfinite(yi[0])
        assert yi[0] < 0

    def test_vi_positive(self) -> None:
        _, vi = _calc_peto(_arr(2.0), _arr(98.0), _arr(8.0), _arr(92.0))

        assert vi[0] > 0

    def test_rare_events(self) -> None:
        yi, vi = _calc_peto(_arr(1.0), _arr(499.0), _arr(3.0), _arr(497.0))

        assert np.isfinite(yi[0])
        assert vi[0] > 0

    def test_equal_groups_zero_effect(self) -> None:
        ai, bi, ci, di = 5.0, 95.0, 5.0, 95.0
        n1i = ai + bi
        n2i = ci + di
        Ni = n1i + n2i
        E_i = n1i * (ai + ci) / Ni

        assert ai == pytest.approx(E_i)

        yi, _ = _calc_peto(_arr(ai), _arr(bi), _arr(ci), _arr(di))

        assert yi[0] == pytest.approx(0.0, abs=1e-12)

    def test_array_input(self) -> None:
        ai = np.array([2.0, 1.0, 3.0])
        bi = np.array([98.0, 99.0, 97.0])
        ci = np.array([8.0, 6.0, 10.0])
        di = np.array([92.0, 94.0, 90.0])
        yi, vi = _calc_peto(ai, bi, ci, di)

        assert yi.shape == (3,)
        assert np.all(vi > 0)


# ── _calc_pft ─────────────────────────────────────────────────────────────────


class TestCalcPft:
    def test_basic(self) -> None:
        yi, vi = _calc_pft(_arr(5.0), _arr(20.0))

        # metafor's scale: half the sum of the two arcsines, variance 1 / (4n + 2)
        expected = 0.5 * (np.arcsin(np.sqrt(5 / 21)) + np.arcsin(np.sqrt(6 / 21)))

        assert yi[0] == pytest.approx(expected, rel=1e-12)
        assert vi[0] == pytest.approx(1 / 82, rel=1e-12)

    def test_back_transform_recovers_proportion(self) -> None:
        yi, _ = _calc_pft(_arr(300.0), _arr(1000.0))

        assert np.sin(yi[0]) ** 2 == pytest.approx(0.3, abs=1e-3)

    def test_no_correction_at_zero_events(self) -> None:
        df = pd.DataFrame({"x": [0.0], "n": [20.0]})
        es = effect_size(df, measure="PFT", xi="x", ni="n")

        assert es.yi[0] == pytest.approx(0.5 * np.arcsin(np.sqrt(1 / 21)), rel=1e-12)

    def test_zero_events(self) -> None:
        yi, vi = _calc_pft(_arr(0.0), _arr(30.0))

        assert np.isfinite(yi[0])
        assert vi[0] > 0

    def test_all_events(self) -> None:
        yi, vi = _calc_pft(_arr(50.0), _arr(50.0))

        assert np.isfinite(yi[0])
        assert vi[0] > 0

    def test_vi_decreases_with_n(self) -> None:
        _, vi1 = _calc_pft(_arr(5.0), _arr(20.0))
        _, vi2 = _calc_pft(_arr(50.0), _arr(200.0))

        assert vi2[0] < vi1[0]

    def test_array_input(self) -> None:
        xi = np.array([5.0, 10.0, 15.0])
        ni = np.array([50.0, 80.0, 100.0])
        yi, vi = _calc_pft(xi, ni)

        assert yi.shape == (3,)
        assert np.all(vi > 0)


# ── Continuity correction in effect_size() ───────────────────────────────────


def _two_by_two_df(**kwargs: list) -> pd.DataFrame:
    return pd.DataFrame(kwargs)


class TestContinuityCorrection:
    def _no_zero_df(self) -> pd.DataFrame:
        return _two_by_two_df(ai=[4, 6, 3], bi=[119, 300, 228], ci=[11, 29, 11], di=[128, 274, 209])

    def _zero_cell_df(self) -> pd.DataFrame:
        return _two_by_two_df(ai=[0, 6, 3], bi=[10, 300, 228], ci=[5, 29, 11], di=[5, 274, 209])

    def test_or_no_zero_cells_unaffected(self) -> None:
        df = self._no_zero_df()
        es_cc = effect_size(df, measure="OR", cc=0.5, ai="ai", bi="bi", ci="ci", di="di")
        es_no = effect_size(df, measure="OR", cc=None, ai="ai", bi="bi", ci="ci", di="di")

        np.testing.assert_allclose(es_cc.yi, es_no.yi)
        np.testing.assert_allclose(es_cc.vi, es_no.vi)

    def test_or_zero_cell_nan_without_cc(self) -> None:
        df = self._zero_cell_df()
        with pytest.warns(UserWarning, match="infinite yi or vi, set to NaN"):
            es = effect_size(df, measure="OR", cc=None, ai="ai", bi="bi", ci="ci", di="di")

        assert np.isnan(es.yi[0])

    def test_or_zero_cell_corrected(self) -> None:
        df = self._zero_cell_df()
        es = effect_size(df, measure="OR", cc=0.5, ai="ai", bi="bi", ci="ci", di="di")

        assert np.all(np.isfinite(es.yi))
        assert np.all(np.isfinite(es.vi))

    def test_rr_zero_cell_corrected(self) -> None:
        df = self._zero_cell_df()
        es = effect_size(df, measure="RR", cc=0.5, ai="ai", bi="bi", ci="ci", di="di")

        assert np.all(np.isfinite(es.yi))

    def test_rd_zero_cell_corrected(self) -> None:
        df = _two_by_two_df(ai=[0, 4], bi=[10, 6], ci=[3, 3], di=[7, 7])
        es = effect_size(df, measure="RD", cc=0.5, ai="ai", bi="bi", ci="ci", di="di")

        assert np.all(np.isfinite(es.yi))
        assert np.all(np.isfinite(es.vi))

    def test_peto_zero_cell_corrected(self) -> None:
        df = _two_by_two_df(ai=[0, 2], bi=[50, 48], ci=[4, 9], di=[46, 41])
        es = effect_size(df, measure="PETO", cc=0.5, ai="ai", bi="bi", ci="ci", di="di")

        assert np.all(np.isfinite(es.yi))
        assert np.all(np.isfinite(es.vi))

    def test_cc_none_disables_correction(self) -> None:
        df = self._zero_cell_df()
        with pytest.warns(UserWarning, match="infinite yi or vi, set to NaN"):
            es = effect_size(df, measure="OR", cc=None, ai="ai", bi="bi", ci="ci", di="di")

        assert np.isnan(es.yi[0])

    def test_nonzero_studies_unchanged_with_cc(self) -> None:
        df = self._no_zero_df()
        es_0 = effect_size(df, measure="OR", cc=0.0, ai="ai", bi="bi", ci="ci", di="di")
        es_5 = effect_size(df, measure="OR", cc=0.5, ai="ai", bi="bi", ci="ci", di="di")

        np.testing.assert_allclose(es_0.yi, es_5.yi)
        np.testing.assert_allclose(es_0.vi, es_5.vi)

    def test_sample_sizes_are_uncorrected(self) -> None:
        # As in metafor's escalc(), `ni` counts the observed cells, not the corrected ones.
        df = self._zero_cell_df()
        es = effect_size(df, measure="OR", cc=0.5, ai="ai", bi="bi", ci="ci", di="di")
        np.testing.assert_array_equal(es.ni, [20, 609, 451])
        props = pd.DataFrame({"x": [0, 5, 20], "n": [20, 20, 20]})
        np.testing.assert_array_equal(effect_size(props, measure="PLO", xi="x", ni="n").ni, 20)


# ── Sample sizes (ni) ─────────────────────────────────────────────────────────


class TestSampleSizes:
    def test_constructor_default_is_none(self) -> None:
        es = EffectSizeResult(yi=np.array([0.1, 0.2]), vi=np.array([0.01, 0.02]), measure="SMD")
        assert es.ni is None

    def test_two_group_means_sum_both_groups(self) -> None:
        df = pd.DataFrame(
            {
                "m1": [1.0, 2.0],
                "s1": [1.0, 1.0],
                "n1": [10, 20],
                "m2": [0.5, 1.0],
                "s2": [1.0, 1.0],
                "n2": [12, 25],
            }
        )
        es = effect_size(
            df, measure="SMD", m1i="m1", sd1i="s1", n1i="n1", m2i="m2", sd2i="s2", n2i="n2"
        )
        np.testing.assert_array_equal(es.ni, [22, 45])

    def test_rates_use_person_time(self) -> None:
        df = pd.DataFrame({"x1": [3, 5], "t1": [100.0, 150.0], "x2": [4, 2], "t2": [90.0, 80.0]})
        irr = effect_size(df, measure="IRR", x1i="x1", t1i="t1", x2i="x2", t2i="t2")
        np.testing.assert_array_equal(irr.ni, [190.0, 230.0])
        ir = effect_size(df, measure="IRLN", xi="x1", ti="t1")
        np.testing.assert_array_equal(ir.ni, [100.0, 150.0])

    def test_mn_uses_its_sample_sizes(self) -> None:
        df = pd.DataFrame({"m": [1.0, 2.0], "sd": [0.1, 0.2], "n": [10, 20]})
        np.testing.assert_array_equal(
            effect_size(df, measure="MN", mi="m", sdi="sd", ni="n").ni, [10, 20]
        )


# ── _calc_mn ──────────────────────────────────────────────────────────────────


class TestCalcMN:
    def test_basic_positive_mean(self) -> None:
        yi, vi = _calc_mn(_arr(5.0), _arr(2.0), _arr(4.0))
        assert pytest.approx(float(yi[0])) == 5.0
        assert pytest.approx(float(vi[0])) == 1.0

    def test_negative_mean(self) -> None:
        yi, vi = _calc_mn(_arr(-3.0), _arr(1.0), _arr(4.0))
        assert pytest.approx(float(yi[0])) == -3.0
        assert pytest.approx(float(vi[0])) == 0.25

    def test_vi_is_sd_squared_over_n(self) -> None:
        sdi, ni = _arr(2.0, 3.0), _arr(10.0, 20.0)
        yi, vi = _calc_mn(_arr(1.0, 2.0), sdi, ni)
        np.testing.assert_allclose(vi, sdi**2 / ni)

    def test_array_input(self) -> None:
        yi, vi = _calc_mn(_arr(1.0, 2.0, 3.0), _arr(0.1, 0.2, 0.3), _arr(10.0, 10.0, 10.0))
        assert len(yi) == 3
        assert len(vi) == 3
        assert np.all(vi > 0)


# ── _calc_cvr ─────────────────────────────────────────────────────────────────


class TestCalcCVR:
    def test_basic_positive_ratio(self) -> None:
        yi, vi = _calc_cvr(_arr(10.0), _arr(10.0), _arr(4.0), _arr(2.0), _arr(50.0), _arr(50.0))
        # log(4/10) - log(2/10) = log(2), plus the bias correction for the log means
        expected = np.log(2.0) + 0.5 * (4.0 / (50 * 100) - 16.0 / (50 * 100))
        assert pytest.approx(float(yi[0]), rel=1e-12) == expected

    def test_ratio_less_than_one_gives_negative_yi(self) -> None:
        yi, vi = _calc_cvr(_arr(10.0), _arr(10.0), _arr(2.0), _arr(4.0), _arr(50.0), _arr(50.0))
        assert float(yi[0]) < 0.0

    def test_vi_positive(self) -> None:
        yi, vi = _calc_cvr(_arr(10.0), _arr(10.0), _arr(2.0), _arr(3.0), _arr(30.0), _arr(40.0))
        assert float(vi[0]) > 0.0

    def test_vi_decreases_with_larger_n(self) -> None:
        _, vi_small = _calc_cvr(
            _arr(10.0), _arr(10.0), _arr(2.0), _arr(3.0), _arr(10.0), _arr(10.0)
        )
        _, vi_large = _calc_cvr(
            _arr(10.0), _arr(10.0), _arr(2.0), _arr(3.0), _arr(100.0), _arr(100.0)
        )
        assert float(vi_small[0]) > float(vi_large[0])

    def test_array_input(self) -> None:
        yi, vi = _calc_cvr(
            _arr(10.0, 10.0),
            _arr(10.0, 10.0),
            _arr(2.0, 3.0),
            _arr(3.0, 4.0),
            _arr(30.0, 40.0),
            _arr(30.0, 40.0),
        )
        assert len(yi) == 2
        assert np.all(vi > 0)


# ── _calc_vr ──────────────────────────────────────────────────────────────────


class TestCalcVR:
    def test_basic_positive_ratio(self) -> None:
        # log(sd1/sd2); the bias corrections cancel when n1 = n2
        yi, vi = _calc_vr(_arr(2.0), _arr(1.0), _arr(50.0), _arr(50.0))
        assert pytest.approx(float(yi[0]), rel=1e-12) == np.log(2.0)

    def test_bias_correction(self) -> None:
        yi, vi = _calc_vr(_arr(2.0), _arr(1.0), _arr(11.0), _arr(21.0))
        assert float(yi[0]) == pytest.approx(np.log(2.0) + 1 / 20 - 1 / 40, rel=1e-12)
        assert float(vi[0]) == pytest.approx(1 / 20 + 1 / 40, rel=1e-12)

    def test_equal_sds_gives_yi_approx_zero(self) -> None:
        yi, vi = _calc_vr(_arr(3.0), _arr(3.0), _arr(100.0), _arr(100.0))
        assert pytest.approx(float(yi[0]), abs=1e-10) == 0.0

    def test_vi_positive(self) -> None:
        _, vi = _calc_vr(_arr(1.0), _arr(2.0), _arr(50.0), _arr(50.0))
        assert float(vi[0]) > 0.0

    def test_array_input(self) -> None:
        yi, vi = _calc_vr(_arr(1.0, 2.0), _arr(2.0, 4.0), _arr(30.0, 40.0), _arr(30.0, 40.0))
        assert len(yi) == 2
        assert np.all(vi > 0)


# ── effect_size() API for MN, CVR, VR ────────────────────────────────────────


class TestEffectSizeAPIMNCVRVR:
    def test_mn(self) -> None:
        df = pd.DataFrame({"mi": [5.0, 6.0, 4.0], "sdi": [2.0, 3.0, 1.6], "ni": [4, 4, 4]})
        es = effect_size(df, measure="MN", mi="mi", sdi="sdi", ni="ni")
        assert isinstance(es, EffectSizeResult)
        assert es.measure == "MN"
        assert es.k == 3
        np.testing.assert_allclose(es.yi, [5.0, 6.0, 4.0])
        np.testing.assert_allclose(es.vi, [1.0, 2.25, 0.64])

    def test_cvr(self) -> None:
        df = pd.DataFrame(
            {
                "m1i": [10.0],
                "m2i": [10.0],
                "sd1i": [2.0],
                "sd2i": [4.0],
                "n1i": [50.0],
                "n2i": [50.0],
            }
        )
        es = effect_size(
            df, measure="CVR", m1i="m1i", m2i="m2i", sd1i="sd1i", sd2i="sd2i", n1i="n1i", n2i="n2i"
        )
        assert isinstance(es, EffectSizeResult)
        assert es.measure == "CVR"
        assert es.k == 1
        assert np.all(np.isfinite(es.yi))
        assert np.all(es.vi > 0)

    def test_vr(self) -> None:
        df = pd.DataFrame(
            {"sd1i": [2.0, 3.0], "sd2i": [4.0, 6.0], "n1i": [50.0, 60.0], "n2i": [50.0, 60.0]}
        )
        es = effect_size(df, measure="VR", sd1i="sd1i", sd2i="sd2i", n1i="n1i", n2i="n2i")
        assert isinstance(es, EffectSizeResult)
        assert es.measure == "VR"
        assert es.k == 2
        np.testing.assert_allclose(es.yi, np.log([0.5, 0.5]))


# ── Precomputed effects ───────────────────────────────────────────────────────

_BYO = pd.DataFrame(
    {"study": ["A", "B", "C"], "y": [0.2, -0.1, 0.4], "v": [0.04, 0.09, 0.01],
     "se": [0.2, 0.3, 0.1], "n": [50, 30, 120]}
)  # fmt: skip


class TestPrecomputed:
    def test_generic_by_default(self) -> None:
        es = effect_size(_BYO, yi="y", vi="v")
        assert es.measure == "GEN"
        np.testing.assert_array_equal(es.yi, _BYO["y"])
        np.testing.assert_array_equal(es.vi, _BYO["v"])
        assert es.ni is None and es.labels is None
        assert es.inputs is None and es.cc is None

    def test_named_measure(self) -> None:
        es = effect_size(_BYO, yi="y", vi="v", measure="or", labels="study")
        assert es.measure == "OR"
        assert es.labels == ["A", "B", "C"]

    def test_standard_errors(self) -> None:
        es = effect_size(_BYO, yi="y", sei="se", ni="n")
        np.testing.assert_allclose(es.vi, _BYO["se"] ** 2)
        assert es.ni is not None
        np.testing.assert_array_equal(es.ni, [50.0, 30.0, 120.0])

    def test_matches_computed(self) -> None:
        df = pd.DataFrame({"ai": [4, 6], "bi": [119, 300], "ci": [11, 29], "di": [128, 274]})
        es = effect_size(df, measure="OR", ai="ai", bi="bi", ci="ci", di="di")
        byo = effect_size(pd.DataFrame({"y": es.yi, "v": es.vi}), yi="y", vi="v", measure="OR")
        np.testing.assert_array_equal(byo.yi, es.yi)
        np.testing.assert_array_equal(byo.vi, es.vi)

    def test_polars(self) -> None:
        pl = pytest.importorskip("polars")
        es = effect_size(pl.from_pandas(_BYO), yi="y", vi="v", labels="study")
        np.testing.assert_array_equal(es.yi, _BYO["y"])
        assert es.labels == ["A", "B", "C"]

    def test_infinite_is_nan(self) -> None:
        df = _BYO.assign(y=[np.inf, -0.1, 0.4], v=[0.04, np.inf, 0.01])
        with pytest.warns(UserWarning, match="Infinite yi or vi, set to NaN.*A, B"):
            es = effect_size(df, yi="y", vi="v", labels="study")
        assert np.isnan(es.yi[:2]).all() and np.isnan(es.vi[:2]).all()
        assert es.yi[2] == 0.4

    @pytest.mark.parametrize("col", ["v", "se"])
    def test_negative_is_nan(self, col: str) -> None:
        df = _BYO.copy()
        df.loc[1, col] = -0.09
        kind = "vi" if col == "v" else "sei"
        with pytest.warns(UserWarning, match="Negative sampling variances.*Study 2"):
            es = effect_size(df, yi="y", **{kind: col})
        assert np.isnan(es.vi[1])
        assert es.yi[1] == -0.1  # metafor keeps yi; meta() omits the study for its NaN vi

    def test_zero_variance_warns(self) -> None:
        with pytest.warns(UserWarning, match="Zero or negative sampling variances"):
            effect_size(_BYO.assign(v=[0.0, 0.09, 0.01]), yi="y", vi="v")

    def test_missing_values_are_nan(self) -> None:
        es = effect_size(_BYO.assign(y=[0.2, np.nan, 0.4]), yi="y", vi="v")
        assert np.isnan(es.yi[1])

    def test_meta(self) -> None:
        import glassdelta as gd

        m = gd.meta(effect_size(_BYO, yi="y", vi="v", labels="study"), method="FE")
        w = 1.0 / _BYO["v"]
        assert m.estimate == pytest.approx(float((w * _BYO["y"]).sum() / w.sum()), rel=1e-12)

    def test_vi_and_sei(self) -> None:
        with pytest.raises(ValueError, match="one of `vi` and `sei` \\(not both\\)"):
            effect_size(_BYO, yi="y", vi="v", sei="se")

    def test_neither_vi_nor_sei(self) -> None:
        with pytest.raises(ValueError, match="one of `vi` and `sei`"):
            effect_size(_BYO, yi="y")

    def test_other_column_args(self) -> None:
        with pytest.raises(ValueError, match="got ai"):
            effect_size(_BYO, yi="y", vi="v", ai="n")

    def test_unknown_measure(self) -> None:
        with pytest.raises(ValueError, match="Unknown measure 'XYZ'.*\"GEN\""):
            effect_size(_BYO, yi="y", vi="v", measure="xyz")

    def test_no_measure_without_yi(self) -> None:
        with pytest.raises(ValueError, match="needs a `measure`, or `yi`"):
            effect_size(_BYO, vi="v")

    def test_gen_without_yi(self) -> None:
        with pytest.raises(ValueError, match='measure="GEN" is for precomputed effects'):
            effect_size(_BYO, measure="GEN", vi="v")


class TestInputsKept:
    def test_inputs_and_cc(self) -> None:
        df = pd.DataFrame({"ai": [0, 6], "bi": [10, 300], "ci": [3, 29], "di": [12, 274]})
        es = effect_size(df, measure="OR", ai="ai", bi="bi", ci="ci", di="di", cc=0.25)
        assert es.cc == 0.25
        assert es.inputs is not None
        # The counts as given, before the continuity correction.
        np.testing.assert_array_equal(es.inputs["ai"], [0.0, 6.0])
        np.testing.assert_array_equal(es.inputs["di"], [12.0, 274.0])

    def test_subset_keeps_inputs(self) -> None:
        df = pd.DataFrame({"xi": [3, 5, 8], "ni": [20, 30, 40], "s": ["a", "b", "c"]})
        es = effect_size(df, measure="PLO", xi="xi", ni="ni", labels="s")
        sub = es._subset(np.array([True, False, True]))
        assert sub.labels == ["a", "c"] and sub.measure == "PLO" and sub.cc == 0.5
        assert sub.inputs is not None
        np.testing.assert_array_equal(sub.inputs["xi"], [3.0, 8.0])
        np.testing.assert_array_equal(sub.yi, es.yi[[0, 2]])

    def test_inputs_length_checked(self) -> None:
        with pytest.raises(ValueError, match="inputs"):
            EffectSizeResult(
                yi=_arr(0.1, 0.2), vi=_arr(0.01, 0.02), inputs={"ai": _arr(1.0, 2.0, 3.0)}
            )

    def test_negative_vi_rejected(self) -> None:
        with pytest.raises(ValueError, match="negative, but `vi` is in studies 2, 3"):
            EffectSizeResult(yi=_arr(0.1, 0.2, 0.3), vi=_arr(0.01, -0.02, -np.inf))
        # NaN is missing, for meta() to drop, and 0 is allowed here.
        es = EffectSizeResult(yi=_arr(0.1, 0.2, 0.3), vi=_arr(np.nan, 0.0, 0.01))
        assert es.k == 3

    def test_default_measure(self) -> None:
        assert EffectSizeResult(yi=_arr(0.1), vi=_arr(0.01)).measure == "GEN"
