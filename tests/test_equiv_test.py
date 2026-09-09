"""Tests for equiv_test / EquivResult (TOST equivalence testing)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import glassdelta as gd
from glassdelta import EquivResult, equiv_test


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


class TestEquivTest:
    def test_returns_equiv_result(self, bcg_es, bcg_result):
        out = equiv_test(bcg_es, bcg_result, lower=-np.log(2), upper=np.log(2))
        assert isinstance(out, EquivResult)

    def test_not_equivalent_wide_effect(self, bcg_es, bcg_result):
        out = equiv_test(bcg_es, bcg_result, lower=-0.1, upper=0.1)
        assert not out.equivalent

    def test_equivalent_with_very_wide_bounds(self, bcg_es, bcg_result):
        out = equiv_test(bcg_es, bcg_result, lower=-5.0, upper=5.0)
        assert out.equivalent
        assert out.p_tost < 0.05

    def test_p_lower_in_unit_interval(self, bcg_es, bcg_result):
        out = equiv_test(bcg_es, bcg_result, lower=-np.log(2), upper=np.log(2))
        assert 0.0 <= out.p_lower <= 1.0

    def test_p_upper_in_unit_interval(self, bcg_es, bcg_result):
        out = equiv_test(bcg_es, bcg_result, lower=-np.log(2), upper=np.log(2))
        assert 0.0 <= out.p_upper <= 1.0

    def test_p_tost_is_max(self, bcg_es, bcg_result):
        out = equiv_test(bcg_es, bcg_result, lower=-np.log(2), upper=np.log(2))
        assert out.p_tost == max(out.p_lower, out.p_upper)

    def test_ci_level_is_one_minus_2alpha(self, bcg_es, bcg_result):
        alpha = 0.05
        out = equiv_test(bcg_es, bcg_result, lower=-1.0, upper=1.0, alpha=alpha)
        assert abs(out.ci_level - (1.0 - 2.0 * alpha)) < 1e-12

    def test_ci_ordered(self, bcg_es, bcg_result):
        out = equiv_test(bcg_es, bcg_result, lower=-1.0, upper=1.0)
        assert out.ci_low < out.ci_high

    def test_repr_contains_verdict(self, bcg_es, bcg_result):
        out = equiv_test(bcg_es, bcg_result, lower=-5.0, upper=5.0)
        r = repr(out)
        assert "EQUIVALENT" in r or "not established" in r

    def test_repr_contains_bounds(self, bcg_es, bcg_result):
        out = equiv_test(bcg_es, bcg_result, lower=-1.0, upper=1.0)
        r = repr(out)
        assert "-1" in r and "1" in r

    def test_method_on_meta_result(self, bcg_es, bcg_result):
        out = bcg_result.equiv_test(bcg_es, lower=-np.log(2), upper=np.log(2))
        assert isinstance(out, EquivResult)

    def test_accessible_from_top_level(self, bcg_es, bcg_result):
        out = gd.equiv_test(bcg_es, bcg_result, lower=-np.log(2), upper=np.log(2))
        assert isinstance(out, gd.EquivResult)
