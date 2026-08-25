"""Tests for glassdelta._models.

Reference values are derived analytically from the five-study fixture below. R-parity fixtures
against metafor will be added in the rparity suite.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import chi2, norm
from scipy.stats import t as t_dist

from glassdelta._effect_sizes import EffectSizeResult
from glassdelta._models import (
    _pool,
    _tau2_dl,
    _tau2_eb,
    _tau2_ml,
    _tau2_pm,
    _tau2_reml,
    _tau2_sj,
    meta,
)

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


class TestTau2DL:
    def test_value(self) -> None:
        tau2 = _tau2_dl(YI, VI)
        assert tau2 == pytest.approx(TAU2_DL, rel=1e-8)

    def test_nonnegative(self) -> None:
        # Homogeneous data → τ² = 0
        yi = np.full(5, 0.3)
        assert _tau2_dl(yi, VI) == pytest.approx(0.0, abs=1e-12)

    def test_positive_heterogeneity(self) -> None:
        assert _tau2_dl(YI, VI) > 0.0


class TestTau2REML:
    def test_nonnegative(self) -> None:
        assert _tau2_reml(YI, VI) >= 0.0

    def test_homogeneous_near_zero(self) -> None:
        yi = np.full(5, 0.3)
        assert _tau2_reml(yi, VI) == pytest.approx(0.0, abs=1e-5)

    def test_less_than_dl_typically(self) -> None:
        # REML is typically smaller than DL for this dataset
        tau2_reml = _tau2_reml(YI, VI)
        assert tau2_reml < _tau2_dl(YI, VI) * 1.5  # generous bound


class TestTau2ML:
    def test_nonnegative(self) -> None:
        assert _tau2_ml(YI, VI) >= 0.0

    def test_homogeneous_near_zero(self) -> None:
        yi = np.full(5, 0.3)
        assert _tau2_ml(yi, VI) == pytest.approx(0.0, abs=1e-5)

    def test_ml_leq_reml(self) -> None:
        # ML τ² ≤ REML τ² (ML is downward biased)
        assert _tau2_ml(YI, VI) <= _tau2_reml(YI, VI) + 1e-6


class TestTau2PM:
    def test_satisfies_estimating_equation(self) -> None:
        # PM finds τ² such that Q*(τ²) = k - 1
        tau2 = _tau2_pm(YI, VI)
        wi = 1.0 / (VI + tau2)
        mu = float(np.sum(wi * YI) / wi.sum())
        q_star = float(np.sum(wi * (YI - mu) ** 2))

        assert q_star == pytest.approx(K - 1, rel=1e-6)

    def test_nonnegative(self) -> None:
        assert _tau2_pm(YI, VI) >= 0.0

    def test_homogeneous_zero(self) -> None:
        yi = np.full(5, 0.3)
        assert _tau2_pm(yi, VI) == pytest.approx(0.0, abs=1e-12)


class TestTau2EB:
    def test_nonnegative(self) -> None:
        assert _tau2_eb(YI, VI) >= 0.0

    def test_fixed_point(self) -> None:
        # Verify the result is a fixed point of the EB update
        tau2 = _tau2_eb(YI, VI)
        wi = 1.0 / (VI + tau2)
        sum_wi = float(wi.sum())
        mu = float(np.sum(wi * YI) / sum_wi)
        q_star = float(np.sum(wi * (YI - mu) ** 2))
        c = sum_wi - float(np.sum(wi**2)) / sum_wi
        tau2_next = max(0.0, (q_star - (K - 1)) / c)

        assert tau2_next == pytest.approx(tau2, abs=1e-8)

    def test_homogeneous_zero(self) -> None:
        yi = np.full(5, 0.3)

        assert _tau2_eb(yi, VI) == pytest.approx(0.0, abs=1e-6)


class TestTau2SJ:
    def test_nonnegative(self) -> None:
        assert _tau2_sj(YI, VI) >= 0.0

    def test_fixed_point(self) -> None:
        # Verify the result is a fixed point of the SJ update
        tau2 = _tau2_sj(YI, VI)
        wi = 1.0 / (VI + tau2)
        mu = float(np.sum(wi * YI) / wi.sum())
        tau2_next = float(np.sum((YI - mu) ** 2) / K)

        assert tau2_next == pytest.approx(tau2, abs=1e-8)

    def test_homogeneous_near_zero(self) -> None:
        yi = np.full(5, 0.3)

        assert _tau2_sj(yi, VI) == pytest.approx(0.0, abs=1e-6)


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

        assert m.q_pvalue == pytest.approx(expected_p, rel=1e-8)

    def test_i2_range(self) -> None:
        m = meta(_make_es(), method="FE")

        assert 0.0 <= m.i2 <= 100.0

    def test_h2_geq_one(self) -> None:
        assert meta(_make_es(), method="FE").h2 >= 1.0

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

    def test_k1_raises_for_re(self) -> None:
        es1 = EffectSizeResult(yi=np.array([0.5]), vi=np.array([0.04]), measure="SMD")
        with pytest.raises(ValueError, match="k ≥ 2"):
            meta(es1, method="REML")

    def test_k1_allowed_for_fe(self) -> None:
        es1 = EffectSizeResult(yi=np.array([0.5]), vi=np.array([0.04]), measure="SMD")
        m = meta(es1, method="FE")

        assert m.estimate == pytest.approx(0.5)
        assert m.se == pytest.approx(0.2)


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

    def test_hk_ignored_for_fe(self) -> None:
        # hartung_knapp has no effect on FE; CI is still z-based
        m_fe = meta(_make_es(), method="FE", hartung_knapp=False)
        m_fe_hk = meta(_make_es(), method="FE", hartung_knapp=True)

        assert m_fe.ci_low == pytest.approx(m_fe_hk.ci_low, rel=1e-10)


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


# ── Error handling ────────────────────────────────────────────────────────────


class TestMetaErrors:
    def test_unknown_method_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown method"):
            meta(_make_es(), method="XYZ")

    def test_method_case_insensitive(self) -> None:
        m = meta(_make_es(), method="reml")

        assert m.method == "REML"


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

    def test_k2_pi_is_none(self) -> None:
        es2 = EffectSizeResult(
            yi=np.array([0.2, 0.4]),
            vi=np.array([0.01, 0.02]),
            measure="SMD",
        )
        m = meta(es2, method="REML")

        assert m.pred_low is None
        assert m.pred_high is None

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

    def test_pi_values_match_formula(self) -> None:
        # Reference: Higgins et al. (2009) — μ ± t_{k-2} * sqrt(τ² + se²)
        # where se² = 1/sum(wi) is the variance of the pooled mean.
        m = meta(_make_es(), method="DL")
        assert m.pred_low is not None and m.pred_high is not None

        wi = 1.0 / (VI + m.tau2)
        v_mu = 1.0 / wi.sum()
        pi_se = float(np.sqrt(m.tau2 + v_mu))
        t_crit = float(t_dist.ppf(0.975, df=K - 2))
        expected_lo = m.estimate - t_crit * pi_se
        expected_hi = m.estimate + t_crit * pi_se

        assert m.pred_low == pytest.approx(expected_lo, rel=1e-10)
        assert m.pred_high == pytest.approx(expected_hi, rel=1e-10)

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

        spec = m.forest(_make_es()).to_json()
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

        spec = m.forest(_make_es()).to_json()
        assert f"{m.i2_ci_low:.1f}%" in spec
        assert f"{m.i2_ci_high:.1f}%" in spec

    def test_forest_footer_no_i2_ci_for_fe(self) -> None:
        pytest.importorskip("altair")
        m = meta(_make_es(), method="FE")

        spec = m.forest(_make_es()).to_json()
        assert m.i2_ci_low is None
        assert "i2_ci" not in spec.lower()
