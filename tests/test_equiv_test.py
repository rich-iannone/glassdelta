"""Tests for equiv_test / EquivResult (TOST equivalence testing).

Numeric parity with metafor's `rma()` is tested in tests/test_rparity.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm
from scipy.stats import t as t_dist

import glassdelta as gd
from glassdelta import EquivResult, equiv_test
from glassdelta._effect_sizes import EffectSizeResult


@pytest.fixture(scope="module")
def bcg_es():
    bcg = pd.DataFrame(
        {
            "tpos": [4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27],
            "tneg": [119, 300, 228, 13536, 5036, 1361, 2537, 87886, 7470, 1699, 50448, 2493, 16886],
            "cpos": [11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29],
            "cneg": [128, 274, 209, 12619, 5761, 1079, 619, 87892, 7232, 1600, 27197, 2338, 17825],
        }
    )
    return gd.effect_size(bcg, measure="OR", ai="tpos", bi="tneg", ci="cpos", di="cneg")


@pytest.fixture(scope="module")
def bcg_result(bcg_es):
    return gd.meta(bcg_es)


@pytest.fixture(scope="module")
def bcg_hk(bcg_es):
    return gd.meta(bcg_es, hartung_knapp=True)


class TestEquivTest:
    def test_returns_equiv_result(self, bcg_es, bcg_result):
        out = equiv_test(bcg_result, lower=-np.log(2), upper=np.log(2))
        assert isinstance(out, EquivResult)

    def test_not_equivalent_wide_effect(self, bcg_es, bcg_result):
        out = equiv_test(bcg_result, lower=-0.1, upper=0.1)
        assert not out.equivalent

    def test_equivalent_with_very_wide_bounds(self, bcg_es, bcg_result):
        out = equiv_test(bcg_result, lower=-5.0, upper=5.0)
        assert out.equivalent
        assert out.pval < 0.05

    def test_p_tost_is_max(self, bcg_es, bcg_result):
        out = equiv_test(bcg_result, lower=-np.log(2), upper=np.log(2))
        assert 0.0 <= out.pval_lower <= 1.0
        assert 0.0 <= out.pval_upper <= 1.0
        assert out.pval == max(out.pval_lower, out.pval_upper)

    def test_ci_level_is_one_minus_2alpha(self, bcg_es, bcg_result):
        out = equiv_test(bcg_result, lower=-1.0, upper=1.0, alpha=0.025)
        assert out.conf_level == pytest.approx(0.95)
        refit = gd.meta(bcg_es, conf_level=0.95)
        assert out.ci_low == pytest.approx(refit.ci_low, rel=1e-12)
        assert out.ci_high == pytest.approx(refit.ci_high, rel=1e-12)

    def test_ci_rule_agrees_with_p_tost(self, bcg_es, bcg_result):
        for lower, upper in [(-1.5, 0.0), (-1.0, -0.5), (-0.9, 0.2), (-2.0, -0.40)]:
            out = equiv_test(bcg_result, lower=lower, upper=upper)
            inside = lower < out.ci_low and out.ci_high < upper
            assert out.equivalent == inside

    def test_normal_reference_without_hk(self, bcg_es, bcg_result):
        out = equiv_test(bcg_result, lower=-1.0, upper=0.0)
        assert out.df is None
        stat = (bcg_result.estimate + 1.0) / bcg_result.se
        assert out.stat_lower == pytest.approx(stat, rel=1e-12)
        assert out.pval_lower == pytest.approx(norm.sf(stat), rel=1e-12)


class TestHartungKnapp:
    def test_t_reference_with_k_minus_1_df(self, bcg_es, bcg_hk):
        out = equiv_test(bcg_hk, lower=-1.0, upper=0.0)
        assert out.df == 12
        assert out.se == bcg_hk.se
        stat_lo = (bcg_hk.estimate + 1.0) / bcg_hk.se
        stat_hi = bcg_hk.estimate / bcg_hk.se
        assert out.pval_lower == pytest.approx(t_dist.sf(stat_lo, 12), rel=1e-12)
        assert out.pval_upper == pytest.approx(t_dist.cdf(stat_hi, 12), rel=1e-12)
        crit = t_dist.isf(0.05, 12)
        assert out.ci_low == pytest.approx(bcg_hk.estimate - crit * bcg_hk.se, rel=1e-12)

    def test_ci_matches_meta_at_1_minus_2alpha(self, bcg_es):
        hk90 = gd.meta(bcg_es, hartung_knapp=True, conf_level=0.90)
        out = equiv_test(gd.meta(bcg_es, hartung_knapp=True), lower=-2.0, upper=1.0)
        assert out.ci_low == pytest.approx(hk90.ci_low, rel=1e-12)
        assert out.ci_high == pytest.approx(hk90.ci_high, rel=1e-12)

    def test_t_tails_are_heavier_than_normal_on_small_k(self):
        es = EffectSizeResult(
            yi=np.array([0.05, 0.08, 0.03, 0.10, 0.06]),
            vi=np.array([0.02, 0.03, 0.015, 0.025, 0.02]),
            measure="SMD",
        )
        out = equiv_test(gd.meta(es, method="DL", hartung_knapp=True), lower=-0.2, upper=0.2)
        assert out.df == 4
        # The old code used the HK SE with normal quantiles.
        assert out.pval_lower > norm.sf(out.stat_lower)
        assert out.pval_upper > norm.cdf(out.stat_upper)
        assert out.ci_high - out.ci_low > 2 * norm.isf(0.05) * out.se

    def test_fe_uses_hk(self, bcg_es):
        fe_hk = gd.meta(bcg_es, method="FE", hartung_knapp=True)
        out = equiv_test(fe_hk, lower=-1.0, upper=0.0)
        assert out.df == fe_hk.k - 1
        assert out.se == fe_hk.se

    def test_zero_se(self):
        # Identical effects give a Hartung-Knapp scale, and so an SE, of 0.
        es = EffectSizeResult(yi=np.full(4, 0.2), vi=np.full(4, 0.04), measure="SMD")
        m = gd.meta(es, hartung_knapp=True)
        assert m.se == 0.0
        out = equiv_test(m, lower=-0.5, upper=0.5)
        assert out.stat_lower == np.inf and out.stat_upper == -np.inf
        assert out.pval == 0.0 and out.equivalent
        # At a bound the statistic is 0 / 0.
        at_bound = equiv_test(m, lower=0.2, upper=0.5)
        assert np.isnan(at_bound.stat_lower) and np.isnan(at_bound.pval)
        assert not at_bound.equivalent


class TestValidation:
    def test_lower_must_be_below_upper(self, bcg_es, bcg_result):
        with pytest.raises(ValueError, match="less than"):
            equiv_test(bcg_result, lower=0.5, upper=-0.5)
        with pytest.raises(ValueError, match="less than"):
            equiv_test(bcg_result, lower=0.2, upper=0.2)

    @pytest.mark.parametrize("bounds", [(-np.inf, 0.0), (0.0, np.nan)])
    def test_bounds_must_be_finite(self, bcg_es, bcg_result, bounds):
        with pytest.raises(ValueError, match="finite"):
            equiv_test(bcg_result, lower=bounds[0], upper=bounds[1])

    @pytest.mark.parametrize("alpha", [0.0, 0.5, 0.7, -0.1])
    def test_alpha_out_of_range(self, bcg_es, bcg_result, alpha):
        with pytest.raises(ValueError, match="alpha"):
            equiv_test(bcg_result, lower=-1.0, upper=1.0, alpha=alpha)


class TestReprAndAccess:
    def test_repr(self, bcg_es, bcg_result, bcg_hk):
        r = repr(equiv_test(bcg_result, lower=-5.0, upper=5.0))
        assert r.startswith("EquivResult(bounds=[-5.0000, 5.0000], α=0.05)")
        assert "EQUIVALENT" in r
        assert "(z)" in r
        assert "90% CI" in r
        r_hk = repr(equiv_test(bcg_hk, lower=-0.1, upper=0.1, alpha=0.025))
        assert "not established" in r_hk
        assert "(t, df = 12)" in r_hk
        assert "95% CI" in r_hk

    def test_method_on_meta_result(self, bcg_es, bcg_result):
        out = bcg_result.equiv_test(lower=-np.log(2), upper=np.log(2))
        assert isinstance(out, EquivResult)
        assert out.original is bcg_result

    def test_accessible_from_top_level(self, bcg_es, bcg_result):
        out = gd.equiv_test(bcg_result, lower=-np.log(2), upper=np.log(2))
        assert isinstance(out, gd.EquivResult)
