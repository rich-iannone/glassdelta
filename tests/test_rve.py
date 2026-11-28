"""Tests for rve() and RveResult (glassdelta._models)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import glassdelta as gd
from glassdelta._effect_sizes import EffectSizeResult
from glassdelta._models import RveResult, rve

# ── Shared fixtures ───────────────────────────────────────────────────────────

_RNG = np.random.default_rng(23)
_K = 20
_YI = _RNG.normal(0.3, 0.4, _K)
_VI = _RNG.uniform(0.02, 0.08, _K)
_CLUSTER = np.repeat(np.arange(1, 6), 4)
_MOD = np.random.default_rng(7).normal(0, 1, _K)
_X = np.column_stack([np.ones(_K), _MOD])

# Unbalanced clusters for the model-specific checks.
_RNG2 = np.random.default_rng(3)
_CL2 = np.repeat(np.arange(12), [1, 2, 3, 4, 1, 2, 5, 3, 2, 1, 4, 2])
_K2 = len(_CL2)
_YI2 = _RNG2.normal(0.4, 0.3, _K2) + _RNG2.normal(0, 0.3, 12)[_CL2]
_VI2 = _RNG2.uniform(0.01, 0.1, _K2)
_X2 = np.column_stack([np.ones(_K2), _RNG2.normal(0, 1, _K2)])


def _es() -> EffectSizeResult:
    return EffectSizeResult(yi=_YI.copy(), vi=_VI.copy(), measure="SMD")


def _es2(yi=None, vi=None) -> EffectSizeResult:
    yi = _YI2 if yi is None else yi
    vi = _VI2 if vi is None else vi
    return EffectSizeResult(yi=np.array(yi, float), vi=np.array(vi, float), measure="GEN")


def _wls(X, y, w):
    Q = np.linalg.inv(X.T @ (w[:, None] * X))
    return Q @ (X.T @ (w * y))


# ── Basic results ─────────────────────────────────────────────────────────────


class TestResult:
    def test_returns_rve_result(self) -> None:
        result = rve(_es(), _CLUSTER)
        assert isinstance(result, RveResult)
        assert (result.k, result.n_clusters) == (_K, 5)
        assert (result.model, result.rho, result.small_sample) == ("CORR", 0.8, True)

    def test_shapes(self) -> None:
        result = rve(_es(), _CLUSTER, X=_X)
        for attr in ("coefficients", "se", "ci_low", "ci_high", "t_stats", "p_values", "df"):
            assert getattr(result, attr).shape == (2,)
        assert result.V_robust.shape == (2, 2)
        assert result.weights.shape == (_K,)

    @pytest.mark.parametrize("model", ["CORR", "HIER"])
    @pytest.mark.parametrize("small", [True, False])
    def test_inference_is_consistent(self, model, small) -> None:
        from scipy.stats import t

        r = rve(_es2(), _CL2, X=_X2, model=model, small_sample=small, conf_level=0.9)
        assert np.allclose(r.se, np.sqrt(np.diag(r.V_robust)))
        assert np.allclose(r.t_stats, r.coefficients / r.se)
        assert np.allclose(r.p_values, 2 * t.sf(np.abs(r.t_stats), r.df))
        half = t.ppf(0.95, r.df) * r.se
        assert np.allclose(r.ci_low, r.coefficients - half)
        assert np.allclose(r.ci_high, r.coefficients + half)

    def test_no_small_sample_df(self) -> None:
        r = rve(_es2(), _CL2, X=_X2, small_sample=False)
        assert np.all(r.df == 12 - 2)

    def test_small_sample_df_differ_by_coefficient(self) -> None:
        r = rve(_es2(), _CL2, X=_X2)
        assert r.df[0] != r.df[1]
        assert np.all(r.df > 0)

    def test_cr2_vs_cr1_differ(self) -> None:
        cr2 = rve(_es(), _CLUSTER, small_sample=True)
        cr1 = rve(_es(), _CLUSTER, small_sample=False)
        assert cr2.coefficients == pytest.approx(cr1.coefficients, abs=1e-14)
        assert not np.allclose(cr2.se, cr1.se)

    def test_coef_names(self) -> None:
        assert rve(_es(), _CLUSTER, X=_X).coef_names == ["intercept", "x1"]
        result = rve(_es(), _CLUSTER, coef_names=["mu"])
        assert result.coef_names == ["mu"]
        assert "mu" in repr(result)

    def test_1d_x_reshaped(self) -> None:
        result = rve(_es(), _CLUSTER, X=_MOD)
        assert len(result.coefficients) == 1

    def test_string_cluster_labels(self) -> None:
        labels = np.array([f"study {c}" for c in _CL2])
        a = rve(_es2(), labels, X=_X2)
        b = rve(_es2(), _CL2, X=_X2)
        assert np.allclose(a.se, b.se, rtol=1e-13) and np.allclose(a.df, b.df, rtol=1e-13)

    def test_repr(self) -> None:
        text = repr(rve(_es2(), _CL2, X=_X2))
        for part in ("model='CORR'", "CR2", "τ²", "I²", "rho=0.8", "intercept", "df="):
            assert part in text
        text = repr(rve(_es2(), _CL2, model="HIER", small_sample=False))
        assert "ω²" in text and "CR1p" in text and "I²" not in text

    def test_repr_notes_small_df(self) -> None:
        r = rve(_es(), _CLUSTER, X=_X)  # 5 clusters
        assert np.any(r.df < 4)
        assert "df < 4" in repr(r)

    def test_accessible_from_top_level(self) -> None:
        assert gd.rve is rve
        assert gd.RveResult is RveResult


# ── Weights and variance components ───────────────────────────────────────────


class TestWeights:
    def test_corr_weights(self) -> None:
        r = rve(_es2(), _CL2, X=_X2)
        k_j = np.bincount(_CL2)[_CL2]
        vbar = (np.bincount(_CL2, _VI2) / np.bincount(_CL2))[_CL2]
        assert np.allclose(r.weights, 1 / (k_j * (vbar + r.tau2)), rtol=1e-14)
        assert np.allclose(r.coefficients, _wls(_X2, _YI2, r.weights), rtol=1e-12)
        assert np.isnan(r.omega2)
        assert 0.0 <= r.i2 <= 100.0

    def test_hier_weights(self) -> None:
        r = rve(_es2(), _CL2, X=_X2, model="HIER")
        assert np.allclose(r.weights, 1 / (_VI2 + r.tau2 + r.omega2), rtol=1e-14)
        assert np.allclose(r.coefficients, _wls(_X2, _YI2, r.weights), rtol=1e-12)
        assert r.tau2 >= 0 and r.omega2 >= 0
        assert np.isnan(r.i2)

    @pytest.mark.parametrize("X", [None, "mod"])
    def test_corr_tau2_is_dl_with_single_effect_clusters(self, X) -> None:
        # With one effect per cluster, robumeta's CORR estimator is DerSimonian-Laird, and rho
        # drops out.
        es = _es2()
        cl = np.arange(_K2)
        Xm = np.ones((_K2, 1)) if X is None else _X2
        r = rve(es, cl, X=Xm)
        w = 1.0 / _VI2
        Q = np.linalg.inv(Xm.T @ (w[:, None] * Xm))
        q_e = float(np.sum(w * (_YI2 - Xm @ _wls(Xm, _YI2, w)) ** 2))
        dl = (q_e - (_K2 - Xm.shape[1])) / (w.sum() - np.trace(Q @ Xm.T @ ((w**2)[:, None] * Xm)))
        assert r.tau2 == pytest.approx(max(0.0, dl), rel=1e-10)
        if X is None:
            assert r.tau2 == pytest.approx(gd.meta(es, method="DL").tau2, rel=1e-10)
        assert rve(es, cl, X=Xm, rho=0.0).tau2 == pytest.approx(r.tau2, rel=1e-12)

    def test_rho_changes_only_corr_tau2(self) -> None:
        r0 = rve(_es2(), _CL2, rho=0.0)
        r1 = rve(_es2(), _CL2, rho=1.0)
        assert r0.tau2 != r1.tau2
        assert r0.i2 != r1.i2
        h0 = rve(_es2(), _CL2, model="HIER", rho=0.0)
        h1 = rve(_es2(), _CL2, model="HIER", rho=1.0)
        assert h0.se == pytest.approx(h1.se, abs=0)

    def test_fixed_tau2(self) -> None:
        est = rve(_es2(), _CL2, X=_X2)
        fixed = rve(_es2(), _CL2, X=_X2, tau2=est.tau2)
        assert np.allclose(fixed.se, est.se, rtol=1e-14)
        zero = rve(_es2(), _CL2, X=_X2, tau2=0.0)
        assert zero.tau2 == 0.0
        k_j = np.bincount(_CL2)[_CL2]
        vbar = (np.bincount(_CL2, _VI2) / np.bincount(_CL2))[_CL2]
        assert np.allclose(zero.weights, 1 / (k_j * vbar), rtol=1e-14)

    @pytest.mark.parametrize("model", ["CORR", "HIER"])
    def test_identical_effects(self, model) -> None:
        # No residual variation: se = 0, so the t-test is undefined; I² is 0 (robumeta: -Inf → 0).
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            r = rve(_es2(yi=np.zeros(_K2)), _CL2, model=model)
        assert r.coefficients[0] == 0.0 and r.se[0] == 0.0
        assert np.isnan(r.t_stats[0])
        assert r.tau2 == 0.0
        if model == "CORR":
            assert r.i2 == 0.0

    def test_tau2_truncated_at_zero(self) -> None:
        # Homogeneous effects: the moment estimates are negative and truncated.
        yi = np.full(_K2, 0.3) + np.random.default_rng(0).normal(0, 0.01, _K2)
        for model in ("CORR", "HIER"):
            r = rve(_es2(yi=yi), _CL2, model=model)
            assert r.tau2 == 0.0
        assert rve(_es2(yi=yi), _CL2, model="HIER").omega2 == 0.0
        assert rve(_es2(yi=yi), _CL2).i2 == 0.0


# ── Invariances ───────────────────────────────────────────────────────────────


class TestInvariance:
    @pytest.mark.parametrize("model", ["CORR", "HIER"])
    @pytest.mark.parametrize("small", [True, False])
    def test_order_of_effects(self, model, small) -> None:
        perm = np.random.default_rng(1).permutation(_K2)
        a = rve(_es2(), _CL2, X=_X2, model=model, small_sample=small)
        b = rve(
            _es2(_YI2[perm], _VI2[perm]), _CL2[perm], X=_X2[perm], model=model, small_sample=small
        )
        for attr in ("coefficients", "se", "df", "p_values"):
            assert np.allclose(getattr(a, attr), getattr(b, attr), rtol=1e-11)
        assert a.tau2 == pytest.approx(b.tau2, rel=1e-11)

    @pytest.mark.parametrize("model", ["CORR", "HIER"])
    def test_scale(self, model) -> None:
        c = 3.0
        a = rve(_es2(), _CL2, X=_X2, model=model)
        b = rve(_es2(c * _YI2, c**2 * _VI2), _CL2, X=_X2, model=model)
        assert np.allclose(b.coefficients, c * a.coefficients, rtol=1e-11)
        assert np.allclose(b.se, c * a.se, rtol=1e-11)
        assert np.allclose(b.df, a.df, rtol=1e-11)
        assert b.tau2 == pytest.approx(c**2 * a.tau2, rel=1e-11)

    def test_reparametrized_design(self) -> None:
        # Shifting the moderator changes the intercept only.
        a = rve(_es2(), _CL2, X=_X2)
        X_shift = _X2.copy()
        X_shift[:, 1] += 5.0
        b = rve(_es2(), _CL2, X=X_shift)
        assert b.coefficients[1] == pytest.approx(a.coefficients[1], rel=1e-10)
        assert b.se[1] == pytest.approx(a.se[1], rel=1e-10)
        assert b.df[1] == pytest.approx(a.df[1], rel=1e-10)


# ── Warnings ──────────────────────────────────────────────────────────────────


class TestWarnings:
    def test_cluster_specific_covariate_warns(self) -> None:
        X = np.column_stack([_X2, (_CL2 == 6).astype(float)])
        with pytest.warns(RuntimeWarning, match="cluster.*6.*generalized inverse"):
            r = rve(_es2(), _CL2, X=X)
        assert np.all(np.isfinite(r.se)) and np.all(np.isfinite(r.df))

    def test_no_warning_without_small_sample(self) -> None:
        X = np.column_stack([_X2, (_CL2 == 6).astype(float)])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            rve(_es2(), _CL2, X=X, small_sample=False)

    @pytest.mark.parametrize("model", ["CORR", "HIER"])
    def test_no_warnings_on_regular_data(self, model) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            rve(_es2(), _CL2, X=_X2, model=model)


# ── Validation ────────────────────────────────────────────────────────────────


class TestValidation:
    def test_bad_model(self) -> None:
        with pytest.raises(ValueError, match="Unknown model"):
            rve(_es(), _CLUSTER, model="corr")

    @pytest.mark.parametrize("rho", [-0.1, 1.1])
    def test_bad_rho(self, rho) -> None:
        with pytest.raises(ValueError, match="rho"):
            rve(_es(), _CLUSTER, rho=rho)

    @pytest.mark.parametrize("tau2", [-0.1, float("nan"), float("inf")])
    def test_bad_tau2(self, tau2) -> None:
        with pytest.raises(ValueError, match="tau2"):
            rve(_es(), _CLUSTER, tau2=tau2)

    def test_tau2_only_for_corr(self) -> None:
        with pytest.raises(ValueError, match="CORR"):
            rve(_es(), _CLUSTER, model="HIER", tau2=0.1)

    @pytest.mark.parametrize("conf_level", [0.0, 1.0, 95.0])
    def test_bad_conf_level(self, conf_level) -> None:
        with pytest.raises(ValueError, match="conf_level"):
            rve(_es(), _CLUSTER, conf_level=conf_level)

    def test_hier_needs_a_repeated_cluster(self) -> None:
        # One effect size per cluster leaves ω² unidentified (robumeta: singular matrix).
        es = _es()
        with pytest.raises(ValueError, match="more than one effect size"):
            rve(es, np.arange(es.k), model="HIER")
        rve(es, np.arange(es.k), model="CORR")  # fine: CORR has no ω²

    def test_cluster_length(self) -> None:
        with pytest.raises(ValueError, match="one label per effect size"):
            rve(_es(), _CLUSTER[:-1])

    def test_x_rows(self) -> None:
        with pytest.raises(ValueError, match="one row per effect size"):
            rve(_es(), _CLUSTER, X=_X[:-1])

    def test_x_not_finite(self) -> None:
        X = _X.copy()
        X[3, 1] = np.nan
        with pytest.raises(ValueError, match="finite"):
            rve(_es(), _CLUSTER, X=X)

    def test_x_rank_deficient(self) -> None:
        X = np.column_stack([_X, 2 * _X[:, 1]])
        with pytest.raises(ValueError, match="full column rank"):
            rve(_es(), _CLUSTER, X=X)

    def test_too_few_clusters(self) -> None:
        X = np.column_stack([_X, _RNG.normal(size=(_K, 3))])  # 5 coefficients, 5 clusters
        with pytest.raises(ValueError, match="more clusters"):
            rve(_es(), _CLUSTER, X=X)

    def test_coef_names_length(self) -> None:
        with pytest.raises(ValueError, match="coef_names"):
            rve(_es(), _CLUSTER, X=_X, coef_names=["mu"])

    def test_nonpositive_variance(self) -> None:
        vi = _VI.copy()
        vi[0] = 0.0
        with pytest.raises(ValueError, match="positive sampling variances"):
            rve(EffectSizeResult(yi=_YI.copy(), vi=vi, measure="SMD"), _CLUSTER)

    def test_nonfinite_effect(self) -> None:
        yi = _YI.copy()
        yi[0] = np.inf
        with pytest.raises(ValueError, match="finite"):
            rve(EffectSizeResult(yi=yi, vi=_VI.copy(), measure="SMD"), _CLUSTER)

    def test_nan_effect_omitted(self) -> None:
        # The study is dropped together with its cluster label and row of `X`, as robu() does.
        yi = _YI.copy()
        yi[0] = np.nan
        x = np.column_stack([np.ones(_K), np.arange(_K, dtype=float)])
        with pytest.warns(UserWarning, match="1 study with a NaN yi or vi omitted from rve"):
            res = rve(EffectSizeResult(yi=yi, vi=_VI.copy(), measure="SMD"), _CLUSTER, X=x)
        expected = rve(
            EffectSizeResult(yi=_YI[1:], vi=_VI[1:], measure="SMD"), _CLUSTER[1:], X=x[1:]
        )
        np.testing.assert_array_equal(res.coefficients, expected.coefficients)
        np.testing.assert_array_equal(res.se, expected.se)
