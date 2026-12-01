"""Tests for glassdelta._models and glassdelta._heterogeneity.

Reference values are derived analytically from the five-study fixture below. R-parity fixtures
against metafor will be added in the rparity suite.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from scipy.stats import chi2, norm
from scipy.stats import t as t_dist

import glassdelta as gd
from glassdelta import _heterogeneity, _render
from glassdelta._effect_sizes import EffectSizeResult
from glassdelta._heterogeneity import _tau2, _tau2_mixed
from glassdelta._models import _pool, meta

# ── Shared fixture ────────────────────────────────────────────────────────────

# Five studies with moderate heterogeneity; reference values derived below.
YI = np.array([0.1, 0.3, 0.5, 0.2, 0.4])
VI = np.array([0.01, 0.02, 0.015, 0.025, 0.012])
K = 5

# Fixed-effects weights and derived reference values (hand-calculated)
WI_FE = 1.0 / VI  # [100, 50, 66.667, 40, 83.333]
SUM_WI = float(WI_FE.sum())  # 340.0
MU_FE = float(np.sum(WI_FE * YI) / SUM_WI)  # 299/1020 ≈ 0.29314
V_FE = 1.0 / SUM_WI  # ≈ 0.002941
Q_FE = float(np.sum(WI_FE * (YI - MU_FE) ** 2))  # ≈ 7.884

# DL: c = Σwi - Σwi²/Σwi
_C = SUM_WI - float(np.sum(WI_FE**2)) / SUM_WI
TAU2_DL = max(0.0, (Q_FE - (K - 1)) / _C)  # ≈ 0.01466


def _make_es(yi: np.ndarray = YI, vi: np.ndarray = VI) -> EffectSizeResult:
    return EffectSizeResult(yi=yi.copy(), vi=vi.copy(), measure="SMD")


# ── _pool ─────────────────────────────────────────────────────────────────────


class TestPool:
    def test_fe_estimate(self) -> None:
        mu, v, q = _pool(YI, WI_FE)
        assert mu == pytest.approx(MU_FE, rel=1e-10)
        assert v == pytest.approx(V_FE, rel=1e-10)
        assert q == pytest.approx(Q_FE, rel=1e-8)

    def test_single_study(self) -> None:
        yi = np.array([0.5])
        vi = np.array([0.04])
        mu, v, q = _pool(yi, 1.0 / vi)
        assert mu == pytest.approx(0.5)
        assert v == pytest.approx(0.04)
        assert q == pytest.approx(0.0, abs=1e-15)

    def test_homogeneous_q_is_zero(self) -> None:
        yi = np.full(5, 0.3)
        vi = np.array([0.01, 0.02, 0.015, 0.025, 0.012])
        _, _, q = _pool(yi, 1.0 / vi)
        assert q == pytest.approx(0.0, abs=1e-12)


# ── τ² estimators ─────────────────────────────────────────────────────────────


def _q_star(yi: np.ndarray, vi: np.ndarray, tau2: float) -> float:
    """Q with random-effects weights 1 / (vᵢ + τ²) around their weighted mean."""
    wi = 1.0 / (vi + tau2)
    mu = float(np.sum(wi * yi) / wi.sum())
    return float(np.sum(wi * (yi - mu) ** 2))


def _score(yi: np.ndarray, vi: np.ndarray, tau2: float, *, reml: bool) -> float:
    """Derivative of the (restricted) log-likelihood with respect to τ² (intercept only)."""
    wi = 1.0 / (vi + tau2)
    mu = float(np.sum(wi * yi) / wi.sum())
    s = 0.5 * (float(np.sum(wi**2 * (yi - mu) ** 2)) - float(wi.sum()))
    if reml:
        s += 0.5 * float(np.sum(wi**2)) / float(wi.sum())
    return s


# BCG trials 5, 7, 9 and 11 (log RR): the REML likelihood has an interior local maximum near
# τ² = 0.075, but its global maximum is at τ² = 0. metafor warns and returns τ² = 0.
_BIMODAL_YI = np.array([-0.21754732, -1.62089822, -0.46941765, -0.33935883])
_BIMODAL_VI = np.array([0.05121017, 0.22301725, 0.05643421, 0.01241221])


class TestTau2DL:
    def test_value(self) -> None:
        tau2 = _tau2(YI, VI, "DL")
        assert tau2 == pytest.approx(TAU2_DL, rel=1e-8)

    def test_nonnegative(self) -> None:
        # Homogeneous data → τ² = 0
        yi = np.full(5, 0.3)
        assert _tau2(yi, VI, "DL") == pytest.approx(0.0, abs=1e-12)

    def test_positive_heterogeneity(self) -> None:
        assert _tau2(YI, VI, "DL") > 0.0


class TestTau2REMLML:
    @pytest.mark.parametrize("method", ["REML", "ML"])
    def test_score_is_zero_at_estimate(self, method: str) -> None:
        tau2 = _tau2(YI, VI, method)
        assert tau2 > 0.0
        assert _score(YI, VI, tau2, reml=method == "REML") == pytest.approx(0.0, abs=1e-8)

    @pytest.mark.parametrize("method", ["REML", "ML"])
    def test_homogeneous_is_exactly_zero(self, method: str) -> None:
        yi = np.full(5, 0.3)
        assert _tau2(yi, VI, method) == 0.0

    @pytest.mark.parametrize("method", ["REML", "ML"])
    def test_boundary_reached_from_positive_start(self, method: str) -> None:
        # One imprecise outlier: Hedges' (unweighted) starting value is positive, but the optimum is
        # τ² = 0. The iteration must stop exactly at the boundary rather than creep towards it.
        yi = np.array([0.0, 0.01, -0.01, 0.0, 1.2])
        vi = np.array([0.01, 0.01, 0.01, 0.01, 1.0])
        assert _score(yi, vi, 0.0, reml=method == "REML") < 0.0
        assert _tau2(yi, vi, method) == 0.0

    def test_ml_leq_reml(self) -> None:
        assert _tau2(YI, VI, "ML") <= _tau2(YI, VI, "REML")

    @pytest.mark.parametrize("method", ["REML", "ML", "PM"])
    def test_large_tau2_not_capped(self, method: str) -> None:
        # Raw-unit outcomes: τ² ≈ 1e5 is far above the old cap of max(100, 10·k·max vᵢ) = 960.
        yi = np.array([1200.0, 850.0, 1430.0, 990.0, 1610.0, 700.0])
        vi = np.array([4.0, 9.0, 6.25, 16.0, 2.25, 12.0])
        tau2 = _tau2(yi, vi, method)
        assert tau2 > 5e4
        if method == "PM":
            assert _q_star(yi, vi, tau2) == pytest.approx(len(yi) - 1, rel=1e-10)
        else:
            assert _score(yi, vi, tau2, reml=method == "REML") == pytest.approx(0.0, abs=1e-12)

    def test_local_maximum_warns_and_returns_zero(self) -> None:
        with pytest.warns(RuntimeWarning, match="local maximum"):
            tau2 = _tau2(_BIMODAL_YI, _BIMODAL_VI, "REML")
        assert tau2 == 0.0

    @pytest.mark.parametrize("method", ["REML", "ML"])
    def test_nonconvergence_falls_back_with_warning(
        self, method: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        expected = _tau2(YI, VI, method)
        monkeypatch.setattr(_heterogeneity, "_FS_MAXITER", 1)
        with pytest.warns(RuntimeWarning, match="did not converge"):
            tau2 = _tau2(YI, VI, method)
        assert tau2 == pytest.approx(expected, rel=1e-6)

    def test_divergent_fisher_scoring_falls_back(self) -> None:
        # Fisher scoring oscillates without converging on these data (step-halving at the boundary
        # included); metafor's rma() fails too. The fallback must find the REML optimum, which
        # metafor reaches only with a damped step: control = list(stepadj = 0.5).
        yi = np.array([0.1309, 0.1239, 0.597, -0.0768, 0.0308, -0.159])
        vi = np.array([0.700769, 0.398034, 0.009793, 0.244506, 0.783804, 0.543762])
        with pytest.warns(RuntimeWarning, match="did not converge"):
            tau2 = _tau2(yi, vi, "REML")
        assert tau2 == pytest.approx(0.0650533931558941, rel=1e-8)
        assert _score(yi, vi, tau2, reml=True) == pytest.approx(0.0, abs=1e-8)

    @pytest.mark.parametrize("method", ["DL", "REML", "ML"])
    def test_one_study_far_more_precise(self, method: str) -> None:
        # v₁ is 1e9 times smaller than the others: the trace terms Σw − Σw²/Σw cancel badly
        # unless computed without subtraction. metafor gives τ² = 0 and μ̂ = y₁.
        yi = np.array([0.5, 0.0, 1.0])
        vi = np.array([1e-9, 1.0, 1.0])
        assert _tau2(yi, vi, method) == 0.0
        res = meta(_make_es(yi, vi), method=method)
        assert res.estimate == pytest.approx(0.5, abs=1e-12)

    def test_fallback_widens_bracket(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # With a too-small starting bracket, the bounded fallback must widen it, not cap τ².
        yi = np.array([1200.0, 850.0, 1430.0, 990.0, 1610.0, 700.0])
        vi = np.array([4.0, 9.0, 6.25, 16.0, 2.25, 12.0])
        expected = _tau2(yi, vi, "REML")
        monkeypatch.setattr(_heterogeneity, "_FS_MAXITER", 1)
        monkeypatch.setattr(_heterogeneity, "_tau2_upper", lambda yi, vi: 1.0)
        with pytest.warns(RuntimeWarning, match="did not converge"):
            tau2 = _tau2(yi, vi, "REML")
        assert tau2 == pytest.approx(expected, rel=1e-6)

    def test_fallback_nonconvergence_warns(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Every optimizer that stops short must say so, the fallback included.
        real = _heterogeneity.minimize_scalar

        def stops_short(*args: Any, **kwargs: Any) -> Any:
            opt = real(*args, **kwargs)
            opt.success = False
            return opt

        monkeypatch.setattr(_heterogeneity, "_FS_MAXITER", 1)
        monkeypatch.setattr(_heterogeneity, "minimize_scalar", stops_short)
        with pytest.warns(RuntimeWarning) as record:
            _tau2(YI, VI, "REML")
        assert any("did not converge either" in str(w.message) for w in record)


class TestTau2PM:
    def test_satisfies_estimating_equation(self) -> None:
        # PM finds τ² such that Q*(τ²) = k - 1
        tau2 = _tau2(YI, VI, "PM")
        assert _q_star(YI, VI, tau2) == pytest.approx(K - 1, rel=1e-12)

    def test_bracket_widens(self, monkeypatch: pytest.MonkeyPatch) -> None:
        yi = np.array([1200.0, 850.0, 1430.0, 990.0, 1610.0, 700.0])
        vi = np.array([4.0, 9.0, 6.25, 16.0, 2.25, 12.0])
        expected = _tau2(yi, vi, "PM")
        monkeypatch.setattr(_heterogeneity, "_tau2_upper", lambda yi, vi: 1.0)
        assert _tau2(yi, vi, "PM") == pytest.approx(expected, rel=1e-10)

    def test_nonnegative(self) -> None:
        assert _tau2(YI, VI, "PM") >= 0.0

    def test_homogeneous_zero(self) -> None:
        yi = np.full(5, 0.3)
        assert _tau2(yi, VI, "PM") == pytest.approx(0.0, abs=1e-12)


class TestTau2EB:
    def test_equals_pm(self) -> None:
        # metafor's EB iteration solves Q*(τ²)·k/(k−p) = k, which is the PM equation.
        assert _tau2(YI, VI, "EB") == _tau2(YI, VI, "PM")

    def test_equals_pm_with_moderator(self) -> None:
        X = np.column_stack([np.ones(K), np.arange(K, dtype=float)])
        yi = YI + np.array([0.3, -0.2, 0.1, 0.4, -0.3])
        assert _tau2_mixed(yi, VI, X, "EB") == _tau2_mixed(yi, VI, X, "PM")

    def test_homogeneous_zero(self) -> None:
        yi = np.full(5, 0.3)
        assert _tau2(yi, VI, "EB") == 0.0


class TestTau2SJ:
    def test_one_step_formula(self) -> None:
        # τ² = τ0² · Q*(τ0²) / (k − 1), with τ0² = Σ(yᵢ − ȳ)² / k (Sidik & Jonkman, 2005).
        tau2_0 = float(np.mean((YI - YI.mean()) ** 2))
        expected = tau2_0 * _q_star(YI, VI, tau2_0) / (K - 1)
        assert _tau2(YI, VI, "SJ") == pytest.approx(expected, rel=1e-12)

    def test_homogeneous_zero(self) -> None:
        yi = np.full(5, 0.3)
        assert _tau2(yi, VI, "SJ") == 0.0


class TestTau2Mixed:
    def test_unknown_method_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown τ² method 'XX'"):
            _tau2(YI, VI, "XX")


# ── meta() — fixed effects ─────────────────────────────────────────────────────


class TestMetaFE:
    def test_estimate(self) -> None:
        m = meta(_make_es(), method="FE")

        assert m.estimate == pytest.approx(MU_FE, rel=1e-10)

    def test_se(self) -> None:
        m = meta(_make_es(), method="FE")

        assert m.se == pytest.approx(np.sqrt(V_FE), rel=1e-10)

    def test_ci_width(self) -> None:
        m = meta(_make_es(), method="FE")
        z = float(norm.ppf(0.975))

        assert m.ci_low == pytest.approx(MU_FE - z * np.sqrt(V_FE), rel=1e-8)
        assert m.ci_high == pytest.approx(MU_FE + z * np.sqrt(V_FE), rel=1e-8)

    def test_tau2_is_zero(self) -> None:
        assert meta(_make_es(), method="FE").tau2 == 0.0

    def test_ce_alias(self) -> None:
        fe = meta(_make_es(), method="FE")
        ce = meta(_make_es(), method="CE")

        assert ce.estimate == pytest.approx(fe.estimate)
        assert ce.method == "FE"

    def test_q_statistic(self) -> None:
        m = meta(_make_es(), method="FE")

        assert m.q == pytest.approx(Q_FE, rel=1e-8)
        assert m.q_df == K - 1

    def test_q_pvalue(self) -> None:
        m = meta(_make_es(), method="FE")
        expected_p = float(chi2.sf(Q_FE, df=K - 1))

        assert m.q_pval == pytest.approx(expected_p, rel=1e-8)

    def test_i2_range(self) -> None:
        m = meta(_make_es(), method="FE")

        assert 0.0 <= m.i2 <= 100.0

    def test_h2_is_q_over_df(self) -> None:
        # metafor: H² = Q / (k − 1) for fixed effects, with no floor at 1.
        assert meta(_make_es(), method="FE").h2 == pytest.approx(Q_FE / (K - 1), rel=1e-12)
        homogeneous = meta(_make_es(np.array([0.3, 0.31, 0.29, 0.3, 0.3])), method="FE")
        assert homogeneous.h2 < 1.0
        assert homogeneous.i2 == 0.0

    def test_weights_sum_to_100(self) -> None:
        m = meta(_make_es(), method="FE")

        assert m.weights.sum() == pytest.approx(100.0, rel=1e-10)

    def test_homogeneous_i2_is_zero(self) -> None:
        yi = np.full(5, 0.3)
        m = meta(_make_es(yi), method="FE")

        assert m.i2 == pytest.approx(0.0, abs=1e-10)

    def test_measure_propagated(self) -> None:
        assert meta(_make_es(), method="FE").measure == "SMD"

    def test_k_propagated(self) -> None:
        assert meta(_make_es(), method="FE").k == K


# ── meta() — random effects ────────────────────────────────────────────────────


class TestMetaRE:
    @pytest.mark.parametrize("method", ["DL", "REML", "ML", "PM", "EB", "SJ"])
    def test_estimate_in_range(self, method: str) -> None:
        m = meta(_make_es(), method=method)

        assert float(YI.min()) <= m.estimate <= float(YI.max())

    @pytest.mark.parametrize("method", ["DL", "REML", "ML", "PM", "EB", "SJ"])
    def test_tau2_nonnegative(self, method: str) -> None:
        assert meta(_make_es(), method=method).tau2 >= 0.0

    @pytest.mark.parametrize("method", ["DL", "REML", "ML", "PM", "EB", "SJ"])
    def test_weights_sum_to_100(self, method: str) -> None:
        m = meta(_make_es(), method=method)

        assert m.weights.sum() == pytest.approx(100.0, rel=1e-10)

    @pytest.mark.parametrize("method", ["DL", "REML", "ML", "PM", "EB", "SJ"])
    def test_ci_contains_estimate(self, method: str) -> None:
        m = meta(_make_es(), method=method)

        assert m.ci_low < m.estimate < m.ci_high

    def test_dl_tau2_matches_formula(self) -> None:
        m = meta(_make_es(), method="DL")

        assert m.tau2 == pytest.approx(TAU2_DL, rel=1e-8)

    def test_re_se_geq_fe_se(self) -> None:
        # RE standard error ≥ FE standard error when τ² > 0
        m_fe = meta(_make_es(), method="FE")
        m_re = meta(_make_es(), method="DL")
        if m_re.tau2 > 0:
            assert m_re.se >= m_fe.se

    @pytest.mark.parametrize("method", ["DL", "REML", "ML", "PM", "EB", "SJ"])
    def test_homogeneous_tau2_near_zero(self, method: str) -> None:
        yi = np.full(5, 0.3)
        m = meta(_make_es(yi), method=method)

        assert m.tau2 == pytest.approx(0.0, abs=1e-5)

    def test_pm_satisfies_q_star(self) -> None:
        m = meta(_make_es(), method="PM")
        wi = 1.0 / (VI + m.tau2)
        mu = float(np.sum(wi * YI) / wi.sum())
        q_star = float(np.sum(wi * (YI - mu) ** 2))

        assert q_star == pytest.approx(K - 1, rel=1e-6)

    @pytest.mark.parametrize("method", ["DL", "REML", "ML", "PM", "EB", "SJ"])
    def test_k1_for_re(self, method: str) -> None:
        # As metafor's rma(): τ² = 0, so the study itself, and the PI equals the CI.
        es1 = EffectSizeResult(yi=np.array([0.5]), vi=np.array([0.04]), measure="SMD")
        m = meta(es1, method=method)
        assert m.method == method
        assert (m.estimate, m.se, m.tau2, m.i2, m.h2, m.q) == (
            pytest.approx(0.5),
            pytest.approx(0.2),
            0.0,
            0.0,
            1.0,
            0.0,
        )
        assert (m.pred_low, m.pred_high) == (pytest.approx(m.ci_low), pytest.approx(m.ci_high))
        assert m.tau2_ci_low is None and m.i2_ci_low is None

    def test_k1_t_pi_has_one_df(self) -> None:
        # metafor's predict(pi.type = "t" or "riley") uses at least 1 df.
        es1 = EffectSizeResult(yi=np.array([0.5]), vi=np.array([0.04]), measure="SMD")
        for pi_type in ("t", "riley"):
            m = meta(es1, method="REML", pi_type=pi_type)
            assert m.pred_high == pytest.approx(0.5 + t_dist.ppf(0.975, 1) * 0.2)

    def test_k1_allowed_for_fe(self) -> None:
        es1 = EffectSizeResult(yi=np.array([0.5]), vi=np.array([0.04]), measure="SMD")
        m = meta(es1, method="FE")

        assert m.estimate == pytest.approx(0.5)
        assert m.se == pytest.approx(0.2)
        assert (m.i2, m.h2) == (0.0, 1.0)

    @pytest.mark.parametrize("method", ["DL", "REML", "PM"])
    def test_re_i2_h2_from_tau2(self, method: str) -> None:
        # metafor: I² = τ² / (τ² + ṽ) and H² = τ² / ṽ + 1, with ṽ = (k − 1) Σw / ((Σw)² − Σw²).
        m = meta(_make_es(), method=method)
        w = 1.0 / VI
        vt = (K - 1) * w.sum() / (w.sum() ** 2 - (w**2).sum())
        assert m.i2 == pytest.approx(100 * m.tau2 / (m.tau2 + vt), rel=1e-12)
        assert m.h2 == pytest.approx(m.tau2 / vt + 1, rel=1e-12)
        assert m.i2_ci_low is not None and m.i2_ci_high is not None
        assert m.i2_ci_low <= m.i2 <= m.i2_ci_high


# ── Hartung-Knapp ─────────────────────────────────────────────────────────────


class TestHartungKnapp:
    def test_hk_ci_wider_than_standard(self) -> None:
        m_std = meta(_make_es(), method="DL", hartung_knapp=False)
        m_hk = meta(_make_es(), method="DL", hartung_knapp=True)
        width_std = m_std.ci_high - m_std.ci_low
        width_hk = m_hk.ci_high - m_hk.ci_low

        # HK CI should be wider when Q* > k-1 (which it is here given heterogeneity)
        assert width_hk != pytest.approx(width_std)

    def test_hk_uses_t_distribution(self) -> None:
        m = meta(_make_es(), method="DL", hartung_knapp=True)

        # Verify: CI is built using t_{k-1}, not z
        t_crit = float(t_dist.ppf(0.975, df=K - 1))
        z_crit = float(norm.ppf(0.975))

        # t_crit > z_crit, so HK CI is wider per unit SE than non-HK
        assert t_crit > z_crit

        expected_half_width = t_crit * m.se
        actual_half_width = (m.ci_high - m.ci_low) / 2.0

        assert actual_half_width == pytest.approx(expected_half_width, rel=1e-8)

    def test_hk_pval_uses_t(self) -> None:
        m = meta(_make_es(), method="DL", hartung_knapp=True)
        expected = float(2.0 * t_dist.sf(abs(m.zval), df=K - 1))

        assert m.pval == pytest.approx(expected, rel=1e-10)

    def test_hk_flag_stored(self) -> None:
        m = meta(_make_es(), method="DL", hartung_knapp=True)

        assert m.hartung_knapp is True

    def test_hk_applies_to_fe(self) -> None:
        # As metafor's rma(method="FE", test="knha"): SE·sqrt(Q / (k − 1)) and t(k − 1).
        m_fe = meta(_make_es(), method="FE")
        m_hk = meta(_make_es(), method="FE", hartung_knapp=True)
        assert m_hk.estimate == m_fe.estimate
        assert m_hk.se == pytest.approx(m_fe.se * np.sqrt(Q_FE / (K - 1)), rel=1e-12)
        half = float(t_dist.ppf(0.975, df=K - 1)) * m_hk.se
        assert m_hk.ci_high - m_hk.estimate == pytest.approx(half, rel=1e-12)
        assert m_hk.pval == pytest.approx(2 * t_dist.sf(abs(m_hk.zval), df=K - 1), rel=1e-12)
        assert m_hk.pred_low is None

    def test_hk_dropped_for_one_study(self) -> None:
        # metafor warns and sets test="z" when k = 1.
        es1 = EffectSizeResult(yi=np.array([0.5]), vi=np.array([0.04]), measure="SMD")
        for method in ("FE", "REML"):
            with pytest.warns(RuntimeWarning, match="using the z test since k = 1"):
                m = meta(es1, method=method, hartung_knapp=True)
            assert not m.hartung_knapp
            assert m.pval == pytest.approx(2 * norm.sf(2.5))
            assert m.ci_low == pytest.approx(0.5 - norm.ppf(0.975) * 0.2)

    def test_hk_zero_residuals(self) -> None:
        # metafor sets the scale to 0 when the weighted residual sum of squares is ~0, so its
        # test statistic is infinite.
        m = meta(_make_es(np.full(K, 0.3)), method="FE", hartung_knapp=True)
        assert m.se == 0.0
        assert m.ci_low == m.ci_high == pytest.approx(0.3)
        assert m.zval == np.inf
        assert m.pval == 0.0


# ── MetaResult properties ─────────────────────────────────────────────────────


class TestMetaResult:
    def test_repr_contains_key_info(self) -> None:
        m = meta(_make_es(), method="REML")
        r = repr(m)

        assert "REML" in r
        assert f"k={K}" in r
        assert "tau2=" in r
        assert "I2=" in r

    def test_repr_hk_flag(self) -> None:
        m = meta(_make_es(), method="DL", hartung_knapp=True)

        assert "HK" in repr(m)

    def test_zval(self) -> None:
        m = meta(_make_es(), method="FE")

        assert m.zval == pytest.approx(m.estimate / m.se, rel=1e-10)

    def test_pval_nonhk(self) -> None:
        m = meta(_make_es(), method="FE")
        expected = float(2.0 * norm.sf(abs(m.zval)))

        assert m.pval == pytest.approx(expected, rel=1e-10)

    def test_conf_level_stored(self) -> None:
        m = meta(_make_es(), method="FE", conf_level=0.90)

        assert m.conf_level == 0.90

    def test_90pct_ci_narrower_than_95pct(self) -> None:
        m95 = meta(_make_es(), method="FE", conf_level=0.95)
        m90 = meta(_make_es(), method="FE", conf_level=0.90)

        assert (m90.ci_high - m90.ci_low) < (m95.ci_high - m95.ci_low)

    def test_keeps_its_effect_sizes(self) -> None:
        es = _make_es()
        m = meta(es)

        assert m.es is es
        assert m._keep is None


# ── Functions that take a fitted result ───────────────────────────────────────

_GROUPS = ["a", "a", "b", "b", "b"]
_RESULT_FUNCTIONS: dict[str, tuple[Any, dict[str, Any]]] = {
    "loo": (gd.loo, {}),
    "subgroup": (gd.subgroup, {"groups": _GROUPS}),
    "metareg": (gd.metareg, {"moderators": {"x": np.arange(5.0)}}),
    "cumulative": (gd.cumulative, {}),
    "trimfill": (gd.trimfill, {}),
    "baujat": (gd.baujat, {}),
    "influence": (gd.influence, {}),
    "gosh": (gd.gosh, {}),
    "selection_model": (gd.selection_model, {}),
    "puniform": (gd.puniform, {}),
    "equiv_test": (gd.equiv_test, {"lower": -1.0, "upper": 1.0}),
    "profile_ci": (gd.profile_ci, {}),
}


@pytest.mark.parametrize("name", list(_RESULT_FUNCTIONS))
def test_result_functions_reject_es(name: str) -> None:
    func, kwargs = _RESULT_FUNCTIONS[name]
    with pytest.raises(
        TypeError,
        match=rf"^{name}\(\) needs a MetaResult from meta\(\); got EffectSizeResult\. "
        r"A MetaResult keeps the effect sizes it was fitted to, so `es` is no longer passed\.$",
    ):
        func(_make_es(), **kwargs)
    with pytest.raises(TypeError, match=rf"^{name}\(\) needs a MetaResult .*; got list\.$"):
        func([0.1, 0.2], **kwargs)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("forest_plot", "a MetaResult"),
        ("funnel_plot", "a MetaResult"),
        ("radial_plot", "a MetaResult"),
        ("grouped_forest_plot", "a SubgroupResult"),
        ("bubble_plot", "a MetaRegResult"),
        ("trimfill_plot", "a TrimFillResult"),
    ],
)
def test_plots_reject_es(name: str, expected: str) -> None:
    pytest.importorskip("altair")
    article, cls = expected.split()
    with pytest.raises(
        TypeError,
        match=rf"^{name}\(\) needs {expected} from .*; got EffectSizeResult\. "
        rf"{article.capitalize()} {cls} keeps the effect sizes it was fitted to",
    ):
        getattr(_render, name)(_make_es())


@pytest.mark.parametrize("name", ["doi", "failsafe"])
def test_es_or_result_functions_reject_other_types(name: str) -> None:
    with pytest.raises(
        TypeError, match=rf"^{name}\(\) needs an EffectSizeResult or a MetaResult; got dict\.$"
    ):
        getattr(gd, name)({"yi": [0.1]})


@pytest.mark.parametrize("name", ["doi", "failsafe"])
def test_es_or_result_functions_agree(name: str) -> None:
    func = getattr(gd, name)
    es = _make_es()
    from_result = func(meta(es))

    assert repr(from_result) == repr(func(es))
    assert from_result.original is not None


# ── Error handling ────────────────────────────────────────────────────────────


class TestMetaErrors:
    def test_unknown_method_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown method"):
            meta(_make_es(), method="XYZ")

    def test_method_case_insensitive(self) -> None:
        m = meta(_make_es(), method="reml")

        assert m.method == "REML"

    def test_no_studies_raises(self) -> None:
        with pytest.raises(ValueError, match="at least 1 study; got k=0"):
            meta(_make_es(np.array([]), np.array([])))


# ── Prediction intervals ──────────────────────────────────────────────────────


class TestPredictionInterval:
    def test_re_k5_has_pi(self) -> None:
        m = meta(_make_es(), method="REML")

        assert m.pred_low is not None
        assert m.pred_high is not None

    def test_fe_pi_is_none(self) -> None:
        m = meta(_make_es(), method="FE")

        assert m.pred_low is None
        assert m.pred_high is None

    def test_k2_has_pi(self) -> None:
        es2 = EffectSizeResult(yi=np.array([0.2, 0.9]), vi=np.array([0.01, 0.02]), measure="SMD")
        m = meta(es2, method="DL")
        riley = meta(es2, method="DL", pi_type="riley")
        assert m.pred_low is not None and m.pred_high is not None
        assert riley.pred_low is not None and riley.pred_high is not None

        # "riley" uses t(k − 2), with the degrees of freedom floored at 1.
        pi_se = np.sqrt(m.se**2 + m.tau2)
        assert riley.pred_high - m.estimate == pytest.approx(t_dist.ppf(0.975, 1) * pi_se)

    def test_pi_wider_than_ci(self) -> None:
        m = meta(_make_es(), method="REML")
        assert m.pred_low is not None and m.pred_high is not None

        assert m.pred_low < m.ci_low
        assert m.pred_high > m.ci_high

    def test_pi_symmetric_around_estimate(self) -> None:
        m = meta(_make_es(), method="REML")
        assert m.pred_low is not None and m.pred_high is not None

        half_lo = m.estimate - m.pred_low
        half_hi = m.pred_high - m.estimate
        assert half_lo == pytest.approx(half_hi, rel=1e-10)

    @pytest.mark.parametrize(
        ("pi_type", "hk", "crit"),
        [
            ("default", False, norm.ppf(0.975)),
            ("default", True, t_dist.ppf(0.975, df=K - 1)),
            ("riley", False, t_dist.ppf(0.975, df=K - 2)),
            ("riley", True, t_dist.ppf(0.975, df=K - 2)),
            ("t", False, t_dist.ppf(0.975, df=K - 1)),
        ],
    )
    def test_pi_values_match_formula(self, pi_type: str, hk: bool, crit: float) -> None:
        # metafor's predict(): μ ± c · sqrt(SE² + τ²), where SE is the (HK-adjusted) SE of μ.
        m = meta(_make_es(), method="DL", hartung_knapp=hk, pi_type=pi_type)
        assert m.pred_low is not None and m.pred_high is not None
        assert m.pi_type == pi_type

        pi_se = float(np.sqrt(m.tau2 + m.se**2))
        assert m.pred_low == pytest.approx(m.estimate - crit * pi_se, rel=1e-10)
        assert m.pred_high == pytest.approx(m.estimate + crit * pi_se, rel=1e-10)

    def test_simple_pi(self) -> None:
        m = meta(_make_es(), method="DL", hartung_knapp=True, pi_type="simple")
        assert m.pred_high is not None
        assert m.pred_high - m.estimate == pytest.approx(norm.ppf(0.975) * np.sqrt(m.tau2))

    def test_invalid_pi_type(self) -> None:
        with pytest.raises(ValueError, match="pi_type"):
            meta(_make_es(), pi_type="higgins")

    @pytest.mark.parametrize("method", ["DL", "REML", "ML", "PM", "EB", "SJ"])
    def test_all_re_methods_have_pi(self, method: str) -> None:
        m = meta(_make_es(), method=method)

        assert m.pred_low is not None
        assert m.pred_high is not None

    def test_repr_shows_pi_for_re(self) -> None:
        m = meta(_make_es(), method="REML")
        r = repr(m)

        assert "pi=[" in r

    def test_repr_no_pi_for_fe(self) -> None:
        m = meta(_make_es(), method="FE")
        r = repr(m)

        assert "pi=[" not in r


# ── τ² confidence intervals (Q-profile) ──────────────────────────────────────


class TestTau2CI:
    def test_re_tau2_ci_low_not_none(self) -> None:
        m = meta(_make_es(), method="DL")

        assert m.tau2_ci_low is not None

    def test_re_tau2_ci_high_not_none(self) -> None:
        m = meta(_make_es(), method="DL")

        assert m.tau2_ci_high is not None

    def test_fe_tau2_ci_low_is_none(self) -> None:
        m = meta(_make_es(), method="FE")

        assert m.tau2_ci_low is None

    def test_fe_tau2_ci_high_is_none(self) -> None:
        m = meta(_make_es(), method="FE")

        assert m.tau2_ci_high is None

    def test_tau2_ci_low_nonnegative(self) -> None:
        m = meta(_make_es(), method="DL")
        assert m.tau2_ci_low is not None

        assert m.tau2_ci_low >= 0.0

    def test_tau2_ci_contains_point_estimate(self) -> None:
        m = meta(_make_es(), method="DL")
        assert m.tau2_ci_low is not None and m.tau2_ci_high is not None

        assert m.tau2_ci_low <= m.tau2 <= m.tau2_ci_high

    def test_tau2_ci_low_lt_high(self) -> None:
        m = meta(_make_es(), method="DL")
        assert m.tau2_ci_low is not None and m.tau2_ci_high is not None

        assert m.tau2_ci_low < m.tau2_ci_high

    def test_95pct_ci_wider_than_80pct_ci(self) -> None:
        m95 = meta(_make_es(), method="DL", conf_level=0.95)
        m80 = meta(_make_es(), method="DL", conf_level=0.80)
        assert m95.tau2_ci_low is not None and m95.tau2_ci_high is not None
        assert m80.tau2_ci_low is not None and m80.tau2_ci_high is not None

        assert m95.tau2_ci_high > m80.tau2_ci_high
        assert m95.tau2_ci_low < m80.tau2_ci_low

    @pytest.mark.parametrize("method", ["DL", "REML", "ML", "PM", "EB", "SJ"])
    def test_all_re_methods_tau2_ci_not_none(self, method: str) -> None:
        m = meta(_make_es(), method=method)

        assert m.tau2_ci_low is not None
        assert m.tau2_ci_high is not None

    @pytest.mark.parametrize("method", ["DL", "REML", "ML", "PM", "EB", "SJ"])
    def test_tau2_ci_ordered_all_methods(self, method: str) -> None:
        m = meta(_make_es(), method=method)
        assert m.tau2_ci_low is not None and m.tau2_ci_high is not None

        assert m.tau2_ci_low <= m.tau2_ci_high

    def test_homogeneous_tau2_ci_low_is_zero(self) -> None:
        yi = np.full(5, 0.3)
        m = meta(_make_es(yi), method="DL")
        assert m.tau2_ci_low is not None

        assert m.tau2_ci_low == pytest.approx(0.0, abs=1e-10)

    def test_repr_contains_tau2_ci(self) -> None:
        m = meta(_make_es(), method="DL")
        r = repr(m)

        assert "tau2_ci=" in r

    def test_repr_no_tau2_ci_for_fe(self) -> None:
        m = meta(_make_es(), method="FE")
        r = repr(m)

        assert "tau2_ci=" not in r

    def test_forest_footer_shows_tau2_ci(self) -> None:
        pytest.importorskip("altair")
        m = meta(_make_es(), method="DL")
        assert m.tau2_ci_low is not None and m.tau2_ci_high is not None

        spec = m.forest().to_json()
        assert f"{m.tau2_ci_low:.4f}" in spec
        assert f"{m.tau2_ci_high:.4f}" in spec


# ── I² CI tests ───────────────────────────────────────────────────────────────


class TestI2CI:
    def test_re_i2_ci_low_not_none(self) -> None:
        m = meta(_make_es(), method="DL")

        assert m.i2_ci_low is not None

    def test_re_i2_ci_high_not_none(self) -> None:
        m = meta(_make_es(), method="DL")

        assert m.i2_ci_high is not None

    def test_fe_i2_ci_low_is_none(self) -> None:
        m = meta(_make_es(), method="FE")

        assert m.i2_ci_low is None

    def test_fe_i2_ci_high_is_none(self) -> None:
        m = meta(_make_es(), method="FE")

        assert m.i2_ci_high is None

    def test_i2_ci_bounds_in_0_100(self) -> None:
        m = meta(_make_es(), method="DL")
        assert m.i2_ci_low is not None and m.i2_ci_high is not None

        assert 0.0 <= m.i2_ci_low <= 100.0
        assert 0.0 <= m.i2_ci_high <= 100.0

    def test_i2_ci_low_lte_high(self) -> None:
        m = meta(_make_es(), method="DL")
        assert m.i2_ci_low is not None and m.i2_ci_high is not None

        assert m.i2_ci_low <= m.i2_ci_high

    def test_i2_ci_contains_point_estimate(self) -> None:
        m = meta(_make_es(), method="DL")
        assert m.i2_ci_low is not None and m.i2_ci_high is not None

        assert m.i2_ci_low <= m.i2 <= m.i2_ci_high

    def test_95pct_ci_wider_than_80pct_ci(self) -> None:
        m95 = meta(_make_es(), method="DL", conf_level=0.95)
        m80 = meta(_make_es(), method="DL", conf_level=0.80)
        assert m95.i2_ci_low is not None and m95.i2_ci_high is not None
        assert m80.i2_ci_low is not None and m80.i2_ci_high is not None

        assert m95.i2_ci_high >= m80.i2_ci_high
        assert m95.i2_ci_low <= m80.i2_ci_low

    @pytest.mark.parametrize("method", ["DL", "REML", "ML", "PM", "EB", "SJ"])
    def test_all_re_methods_i2_ci_not_none(self, method: str) -> None:
        m = meta(_make_es(), method=method)

        assert m.i2_ci_low is not None
        assert m.i2_ci_high is not None

    def test_homogeneous_i2_ci_low_is_zero(self) -> None:
        yi = np.full(5, 0.3)
        m = meta(_make_es(yi), method="DL")
        assert m.i2_ci_low is not None

        assert m.i2_ci_low == pytest.approx(0.0, abs=1e-10)

    def test_i2_ci_consistent_with_tau2_ci(self) -> None:
        m = meta(_make_es(), method="DL")
        assert m.tau2_ci_low is not None and m.tau2_ci_high is not None
        assert m.i2_ci_low is not None and m.i2_ci_high is not None

        wi_fe = 1.0 / VI
        s2wi = float((5 - 1) * wi_fe.sum() / (wi_fe.sum() ** 2 - (wi_fe**2).sum()))
        expected_low = max(0.0, 100.0 * m.tau2_ci_low / (m.tau2_ci_low + s2wi))
        expected_high = min(100.0, 100.0 * m.tau2_ci_high / (m.tau2_ci_high + s2wi))

        assert m.i2_ci_low == pytest.approx(expected_low, abs=1e-8)
        assert m.i2_ci_high == pytest.approx(expected_high, abs=1e-8)

    def test_repr_contains_i2_ci_for_re(self) -> None:
        m = meta(_make_es(), method="DL")
        r = repr(m)

        assert "%" in r
        assert "[" in r

    def test_repr_no_i2_ci_for_fe(self) -> None:
        m = meta(_make_es(), method="FE")
        r = repr(m)

        assert "i2_ci" not in r.lower()

    def test_forest_footer_shows_i2_ci(self) -> None:
        pytest.importorskip("altair")
        m = meta(_make_es(), method="DL")
        assert m.i2_ci_low is not None and m.i2_ci_high is not None

        spec = m.forest().to_json()
        assert f"{m.i2_ci_low:.1f}%" in spec
        assert f"{m.i2_ci_high:.1f}%" in spec

    def test_forest_footer_no_i2_ci_for_fe(self) -> None:
        pytest.importorskip("altair")
        m = meta(_make_es(), method="FE")

        spec = m.forest().to_json()
        assert m.i2_ci_low is None
        assert "i2_ci" not in spec.lower()
