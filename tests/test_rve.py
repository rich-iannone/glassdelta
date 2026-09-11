"""Tests for rve() and RveResult (glassdelta._models)."""

from __future__ import annotations

import numpy as np

import glassdelta as gd
from glassdelta._effect_sizes import EffectSizeResult
from glassdelta._models import RveResult, rve

# ── Shared fixtures ───────────────────────────────────────────────────────────

_RNG = np.random.default_rng(42)
_K = 20
_YI = _RNG.normal(0.3, 0.4, _K)
_VI = _RNG.uniform(0.02, 0.08, _K)
_CLUSTER = np.repeat(np.arange(1, 6), 4)


def _es() -> EffectSizeResult:
    return EffectSizeResult(yi=_YI.copy(), vi=_VI.copy(), measure="SMD")


# ── TestRve ───────────────────────────────────────────────────────────────────


class TestRve:
    def test_returns_rve_result(self) -> None:
        result = rve(_es(), _CLUSTER)
        assert isinstance(result, RveResult)

    def test_intercept_only_estimate_finite(self) -> None:
        result = rve(_es(), _CLUSTER)
        assert np.isfinite(result.coefficients[0])

    def test_n_clusters_correct(self) -> None:
        result = rve(_es(), _CLUSTER)
        assert result.n_clusters == 5

    def test_k_correct(self) -> None:
        result = rve(_es(), _CLUSTER)
        assert result.k == _K

    def test_se_positive(self) -> None:
        result = rve(_es(), _CLUSTER)
        assert np.all(result.se > 0)

    def test_ci_ordered(self) -> None:
        result = rve(_es(), _CLUSTER)
        assert result.ci_low[0] < result.coefficients[0] < result.ci_high[0]

    def test_p_values_in_unit_interval(self) -> None:
        result = rve(_es(), _CLUSTER)
        assert np.all(result.p_values >= 0) and np.all(result.p_values <= 1)

    def test_cr0_vs_cr2_differ(self) -> None:
        cr2 = rve(_es(), _CLUSTER, small_sample=True)
        cr0 = rve(_es(), _CLUSTER, small_sample=False)
        assert not np.allclose(cr2.se, cr0.se)

    def test_with_moderator_X(self) -> None:
        rng = np.random.default_rng(7)
        mod = rng.normal(0, 1, _K)
        X = np.column_stack([np.ones(_K), mod])
        result = rve(_es(), _CLUSTER, X=X)
        assert len(result.coefficients) == 2
        assert len(result.coef_names) == 2

    def test_tau2_shifts_estimate_slightly(self) -> None:
        r0 = rve(_es(), _CLUSTER, tau2=0.0)
        r1 = rve(_es(), _CLUSTER, tau2=0.1)
        assert not np.allclose(r0.coefficients, r1.coefficients)

    def test_repr_contains_intercept(self) -> None:
        result = rve(_es(), _CLUSTER)
        assert "intercept" in repr(result)

    def test_coef_names_used(self) -> None:
        result = rve(_es(), _CLUSTER, coef_names=["mu"])
        assert result.coef_names[0] == "mu"
        assert "mu" in repr(result)

    def test_1d_x_reshaped(self) -> None:
        mod = np.random.default_rng(7).normal(0, 1, _K)
        result = rve(_es(), _CLUSTER, X=mod)
        assert len(result.coefficients) == 1

    def test_accessible_from_top_level(self) -> None:
        assert hasattr(gd, "rve")
        assert callable(gd.rve)
        assert hasattr(gd, "RveResult")
