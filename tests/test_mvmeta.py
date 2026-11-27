"""Tests for multivariate meta-analysis."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

import glassdelta as gd
from glassdelta import _models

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


def _cov2(v: np.ndarray, r: float) -> np.ndarray:
    c12 = r * np.sqrt(v[0] * v[1])
    return np.array([[v[0], c12], [c12, v[1]]])


class TestMvmetaFit:
    @pytest.mark.parametrize("method", ["REML", "ML"])
    def test_one_outcome_is_meta(self, method):
        es = gd.EffectSizeResult(yi=_YI[:, 0], vi=_VI[:, 0], measure="MD")
        m = gd.meta(es, method=method)
        r = gd.mvmeta(_YI[:, :1], _VI[:, :1, None], method=method)
        assert r.tau2[0] == pytest.approx(m.tau2, rel=1e-8, abs=1e-12)
        assert r.estimates[0] == pytest.approx(m.estimate, rel=1e-8)
        assert r.se[0] == pytest.approx(m.se, rel=1e-8)
        assert r.pval[0] == pytest.approx(m.pval, rel=1e-6)
        assert r.q == pytest.approx(m.q, rel=1e-12)
        assert r.q_pvalue == pytest.approx(m.q_pvalue, rel=1e-12)
        assert r.qm == pytest.approx(r.zval[0] ** 2, rel=1e-12)

    def test_zval_pval_ci(self, mv_result):
        r = mv_result
        np.testing.assert_allclose(r.zval, r.estimates / r.se)
        np.testing.assert_allclose(r.pval, 2 * norm.sf(np.abs(r.zval)))
        np.testing.assert_allclose(r.ci_high - r.ci_low, 2 * norm.ppf(0.975) * r.se)

    def test_tau2_and_rho_from_T(self, mv_result):
        r = mv_result
        np.testing.assert_array_equal(r.tau2, np.diag(r.T))
        tau = np.sqrt(r.tau2)
        np.testing.assert_allclose(r.rho, r.T / np.outer(tau, tau))
        np.testing.assert_array_equal(np.diag(r.rho), 1.0)

    def test_heterogeneity_q_is_the_fixed_effects_fit(self, mv_result):
        # Diagonal S: the FE fit is a separate inverse-variance mean per outcome.
        q = 0.0
        for j in range(2):
            w = 1 / _VI[:, j]
            mu = np.sum(w * _YI[:, j]) / w.sum()
            q += np.sum(w * (_YI[:, j] - mu) ** 2)
        assert mv_result.q == pytest.approx(q, rel=1e-12)
        assert mv_result.q_df == 2 * 8 - 2
        assert mv_result.qm_df == 2

    def test_singular_T_rho_is_one(self, mv_result):
        # The guide's example: the true effects on the two outcomes are perfectly correlated.
        assert mv_result.rho[0, 1] == pytest.approx(1.0, abs=1e-8)
        assert np.linalg.eigvalsh(mv_result.T)[0] == pytest.approx(0.0, abs=1e-10)

    def test_zero_T_is_exactly_zero(self):
        S = np.array([_cov2(_VI[i], 0.5) for i in range(8)])
        r = gd.mvmeta(_YI, S)
        np.testing.assert_array_equal(r.T, 0.0)
        assert np.isnan(r.rho[0, 1])
        assert "nan" in repr(r)

    def test_scale_invariant(self, mv_result):
        r = gd.mvmeta(100 * _YI, 1e4 * np.array(_S))
        np.testing.assert_allclose(r.estimates, 100 * mv_result.estimates, rtol=1e-7)
        np.testing.assert_allclose(r.T, 1e4 * mv_result.T, rtol=1e-6, atol=1e-8)

    def test_study_order_invariant(self, mv_result):
        order = np.array([3, 0, 7, 5, 1, 6, 2, 4])
        r = gd.mvmeta(_YI[order], np.array(_S)[order])
        np.testing.assert_allclose(r.estimates, mv_result.estimates, rtol=1e-7)
        np.testing.assert_allclose(r.loglik, mv_result.loglik, rtol=1e-12)

    def test_reml_loglik_below_ml(self, mv_result):
        assert gd.mvmeta(_YI, _S, method="ML").loglik > mv_result.loglik

    def test_lowercase_method(self):
        assert gd.mvmeta(_YI, _S, method="ml").method == "ML"

    def test_conf_level(self, mv_result):
        r = gd.mvmeta(_YI, _S, conf_level=0.9)
        np.testing.assert_allclose(r.ci_high - r.ci_low, 2 * norm.ppf(0.95) * r.se)

    def test_not_converged_warns(self, monkeypatch):
        real = _models.minimize

        def one_step(*args, **kwargs):
            kwargs["options"] = {"maxiter": 1}
            return real(*args, **kwargs)

        monkeypatch.setattr(_models, "minimize", one_step)
        with pytest.warns(RuntimeWarning, match="did not converge"):
            r = gd.mvmeta(_YI, _S)
        assert not r.converged
        assert "did not converge" in repr(r)

    def test_repr_shows_tests(self, mv_result):
        r = repr(mv_result)
        assert "Q(14)" in r and "QM(2)" in r and "ρ" in r


class TestMvmetaValidation:
    def test_unknown_method_raises(self):
        with pytest.raises(ValueError, match="method"):
            gd.mvmeta(_YI, _S, method="DL")

    @pytest.mark.parametrize("level", [0.0, 1.0, 95])
    def test_bad_conf_level_raises(self, level):
        with pytest.raises(ValueError, match="conf_level"):
            gd.mvmeta(_YI, _S, conf_level=level)

    def test_one_study_raises(self):
        with pytest.raises(ValueError, match="at least 2 studies"):
            gd.mvmeta(_YI[:1], _S[:1])

    def test_missing_outcome_raises(self):
        yi = _YI.copy()
        yi[2, 1] = np.nan
        with pytest.raises(ValueError, match="complete data"):
            gd.mvmeta(yi, _S)

    def test_wrong_S_shape_raises(self):
        with pytest.raises(ValueError, match="shape"):
            gd.mvmeta(_YI, _S[:7])

    def test_asymmetric_S_raises(self):
        S = np.array(_S)
        S[0, 0, 1] = 0.01
        with pytest.raises(ValueError, match="symmetric"):
            gd.mvmeta(_YI, S)

    def test_non_positive_definite_S_raises(self):
        S = np.array([_cov2(_VI[i], 0.5) for i in range(8)])
        S[0] = [[0.02, 0.05], [0.05, 0.03]]
        with pytest.raises(ValueError, match="positive definite"):
            gd.mvmeta(_YI, S)

    def test_non_finite_S_raises(self):
        S = np.array(_S)
        S[0, 0, 0] = np.inf
        with pytest.raises(ValueError, match="finite"):
            gd.mvmeta(_YI, S)
