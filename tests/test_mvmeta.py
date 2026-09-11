"""Tests for multivariate meta-analysis."""

from __future__ import annotations

import numpy as np
import pytest

import glassdelta as gd

_YI = np.array(
    [
        [0.10, 0.25],
        [-0.15, 0.05],
        [0.30, 0.45],
        [0.00, 0.20],
        [0.25, 0.35],
        [-0.05, 0.10],
        [0.40, 0.55],
        [0.15, 0.30],
    ]
)
_VI = np.array(
    [
        [0.02, 0.03],
        [0.04, 0.05],
        [0.03, 0.04],
        [0.05, 0.06],
        [0.02, 0.03],
        [0.04, 0.05],
        [0.03, 0.04],
        [0.02, 0.03],
    ]
)
_S = [np.diag(_VI[i]) for i in range(len(_VI))]


@pytest.fixture(scope="module")
def mv_result():
    return gd.mvmeta(_YI, _S)


class TestMvmeta:
    def test_returns_mvmeta_result(self, mv_result):
        assert isinstance(mv_result, gd.MvmetaResult)

    def test_k_correct(self, mv_result):
        assert mv_result.k == 8

    def test_p_correct(self, mv_result):
        assert mv_result.p == 2

    def test_estimates_shape(self, mv_result):
        assert mv_result.estimates.shape == (2,)

    def test_se_shape(self, mv_result):
        assert mv_result.se.shape == (2,)

    def test_ci_ordered(self, mv_result):
        assert all(
            mv_result.ci_low[j] < mv_result.estimates[j] < mv_result.ci_high[j]
            for j in range(mv_result.p)
        )

    def test_T_symmetric(self, mv_result):
        np.testing.assert_allclose(mv_result.T, mv_result.T.T, atol=1e-10)

    def test_T_psd(self, mv_result):
        eigvals = np.linalg.eigvalsh(mv_result.T)
        assert all(v >= -1e-10 for v in eigvals)

    def test_ml_method(self):
        result = gd.mvmeta(_YI, _S, method="ML")
        assert result.method == "ML"
        assert isinstance(result, gd.MvmetaResult)

    def test_repr_contains_outcomes(self, mv_result):
        assert "outcome" in repr(mv_result)

    def test_repr_contains_tau(self, mv_result):
        r = repr(mv_result)
        assert "τ" in r or "tau" in r.lower()

    def test_array_S_input(self):
        S_arr = np.array([np.diag(_VI[i]) for i in range(len(_VI))])
        result = gd.mvmeta(_YI, S_arr)
        assert isinstance(result, gd.MvmetaResult)

    def test_1d_yi_raises(self):
        with pytest.raises(ValueError, match="2-D"):
            gd.mvmeta(np.array([0.1, 0.2, 0.3]), _S[:3])

    def test_accessible_from_top_level(self):
        assert hasattr(gd, "mvmeta")
        assert hasattr(gd, "MvmetaResult")
