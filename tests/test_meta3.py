"""Tests for meta3() and Meta3Result (glassdelta._multilevel)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

import glassdelta as gd
from glassdelta._effect_sizes import EffectSizeResult
from glassdelta._multilevel import Meta3Result, meta3

# ── Shared synthetic data ─────────────────────────────────────────────────────

_YI = np.array([-0.33, -0.55, 0.40, -0.60, -0.12, -0.60, -0.25, -0.76, -0.17, -0.22, -0.30, -0.14])
_VI = np.array([0.05, 0.08, 0.09, 0.07, 0.10, 0.09, 0.12, 0.08, 0.06, 0.05, 0.07, 0.09])
_CLUSTER = np.array([1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4])


def _es() -> EffectSizeResult:
    return EffectSizeResult(yi=_YI.copy(), vi=_VI.copy(), measure="SMD")


# ── TestMeta3 ─────────────────────────────────────────────────────────────────


class TestMeta3:
    def test_returns_meta3_result(self) -> None:
        es = _es()
        r = meta3(es, _CLUSTER)
        assert isinstance(r, Meta3Result)

    def test_k_correct(self) -> None:
        es = _es()
        r = meta3(es, _CLUSTER)
        assert r.k == 12

    def test_n_clusters_correct(self) -> None:
        es = _es()
        r = meta3(es, _CLUSTER)
        assert r.n_clusters == 4

    def test_estimate_finite(self) -> None:
        es = _es()
        r = meta3(es, _CLUSTER)
        assert np.isfinite(r.estimate)

    def test_ci_ordered(self) -> None:
        es = _es()
        r = meta3(es, _CLUSTER)
        assert r.ci_low < r.estimate < r.ci_high

    def test_tau2_within_nonneg(self) -> None:
        es = _es()
        r = meta3(es, _CLUSTER)
        assert r.tau2_within >= 0.0

    def test_tau2_between_nonneg(self) -> None:
        es = _es()
        r = meta3(es, _CLUSTER)
        assert r.tau2_between >= 0.0

    def test_i2_in_range(self) -> None:
        es = _es()
        r = meta3(es, _CLUSTER)
        assert 0.0 <= r.i2_within <= 100.0
        assert 0.0 <= r.i2_between <= 100.0

    def test_ml_method(self) -> None:
        es = _es()
        r = meta3(es, _CLUSTER, method="ML")
        assert r.method == "ML"

    def test_hk_scales_se_by_rss(self) -> None:
        # metafor's knha: SE × √(RSS/(k − 1)), with no floor at 1. At τ² = 0 the RSS is the FE Q.
        r_plain = meta3(_es(), _CLUSTER)
        r_hk = meta3(_es(), _CLUSTER, hartung_knapp=True)
        assert r_plain.tau2_between == r_plain.tau2_within == 0.0
        assert r_hk.se == pytest.approx(r_plain.se * np.sqrt(r_plain.q / (r_plain.k - 1)))
        crit = stats.t.ppf(0.975, df=11)
        assert r_hk.ci_high - r_hk.estimate == pytest.approx(crit * r_hk.se)
        assert r_hk.pval == pytest.approx(2 * stats.t.sf(abs(r_hk.zval), df=11))
        assert r_hk.hartung_knapp and not r_plain.hartung_knapp

    def test_hk_can_narrow_ci(self) -> None:
        # Effects that agree more closely than their variances imply: RSS/(k − 1) < 1, and the
        # former ad hoc floor at 1 no longer applies.
        yi = _YI * 0.2
        es = EffectSizeResult(yi=yi, vi=_VI.copy(), measure="SMD")
        r_plain = meta3(es, _CLUSTER)
        r_hk = meta3(es, _CLUSTER, hartung_knapp=True)
        assert r_plain.q / (r_plain.k - 1) < 1
        assert r_hk.se < r_plain.se

    def test_boundary_components_exactly_zero(self) -> None:
        r = meta3(_es(), _CLUSTER)
        assert r.converged
        assert r.tau2_between == 0.0
        assert r.tau2_within == 0.0
        assert r.i2_between == r.i2_within == 0.0
        # With both components at 0, the fit is the fixed-effects one.
        w = 1 / _VI
        assert r.estimate == pytest.approx(np.sum(w * _YI) / np.sum(w))
        assert r.se == pytest.approx(1 / np.sqrt(np.sum(w)))

    def test_z_test(self) -> None:
        r = meta3(_es(), _CLUSTER)
        assert r.zval == pytest.approx(r.estimate / r.se)
        assert r.pval == pytest.approx(2 * stats.norm.sf(abs(r.zval)))

    def test_q_is_fixed_effects_q(self) -> None:
        r = meta3(_es(), _CLUSTER)
        w = 1 / _VI
        mu = np.sum(w * _YI) / np.sum(w)
        assert r.q == pytest.approx(np.sum(w * (_YI - mu) ** 2))
        assert r.q_df == 11
        assert r.q_pval == pytest.approx(stats.chi2.sf(r.q, 11))

    def test_i2_uses_p_matrix(self) -> None:
        # Viechtbauer's multilevel I²: σ²/(Σσ² + (k − 1)/tr(P)), P = W − W1(1'W1)⁻¹1'W.
        yi = np.array([0.1, 0.15, 0.12, 2.0, 2.1, 1.9, 4.0, 4.2, 3.8, 6.0, 5.8, 6.2])
        es = EffectSizeResult(yi=yi, vi=_VI.copy(), measure="SMD")
        r = meta3(es, _CLUSTER)
        w = np.diag(1 / _VI)
        one = np.ones((12, 1))
        p = w - w @ one @ np.linalg.inv(one.T @ w @ one) @ one.T @ w
        denom = r.tau2_between + r.tau2_within + 11 / np.trace(p)
        assert r.i2_between == pytest.approx(100 * r.tau2_between / denom)
        assert r.i2_within == pytest.approx(100 * r.tau2_within / denom)

    def test_invalid_method_raises(self) -> None:
        with pytest.raises(ValueError, match="REML"):
            meta3(_es(), _CLUSTER, method="DL")

    def test_method_case_insensitive(self) -> None:
        assert meta3(_es(), _CLUSTER, method="reml").method == "REML"

    def test_too_few_effects_raises(self) -> None:
        es = EffectSizeResult(yi=_YI[:1].copy(), vi=_VI[:1].copy(), measure="SMD")
        with pytest.raises(ValueError, match="at least 2"):
            meta3(es, _CLUSTER[:1])

    def test_cluster_length_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="one label per effect size"):
            meta3(_es(), _CLUSTER[:-1])

    def test_nonconvergence_warns(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import glassdelta._multilevel as multilevel

        monkeypatch.setattr(
            multilevel, "_meta3_fit", lambda *a, **kw: (np.array([0.1, 0.1]), False)
        )
        with pytest.warns(RuntimeWarning, match="did not converge"):
            r = meta3(_es(), _CLUSTER)
        assert not r.converged
        assert "[did not converge]" in repr(r)

    def test_one_effect_per_cluster(self) -> None:
        # τ²_w is not identified; the model is the 2-level REML model.
        es = _es()
        r = meta3(es, np.arange(12))
        assert r.tau2_within == 0.0
        re = gd.meta(es, method="REML")
        assert r.tau2_between == pytest.approx(re.tau2, abs=1e-10)
        assert r.estimate == pytest.approx(re.estimate)

    def test_repr_contains_tau2(self) -> None:
        es = _es()
        r = meta3(es, _CLUSTER)
        text = repr(r)
        assert "τ²_within" in text
        assert "z = " in text and "Q(11)" in text
        assert "t(11) = " in repr(meta3(es, _CLUSTER, hartung_knapp=True))

    def test_single_cluster_degrades_to_re(self) -> None:
        es = _es()
        single_cluster = np.ones(12, dtype=int)
        r = meta3(es, single_cluster)
        assert r.tau2_between == 0.0
        assert r.tau2_within == pytest.approx(gd.meta(es, method="REML").tau2, abs=1e-10)

    def test_string_cluster_labels(self) -> None:
        es = _es()
        str_cluster = np.array(["A", "A", "A", "B", "B", "B", "C", "C", "C", "D", "D", "D"])
        r = meta3(es, str_cluster)
        assert isinstance(r, Meta3Result)
        assert r.n_clusters == 4

    def test_heterogeneous_clusters_tau2_between_positive(self) -> None:
        yi = np.array([0.1, 0.15, 0.12, 2.0, 2.1, 1.9, 4.0, 4.2, 3.8, 6.0, 5.8, 6.2])
        vi = np.full(12, 0.05)
        cluster = np.array([1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4])
        es = EffectSizeResult(yi=yi, vi=vi, measure="SMD")
        r = meta3(es, cluster)
        assert r.tau2_between > 0.0

    def test_heterogeneous_clusters_hk(self) -> None:
        yi = np.array([0.1, 0.15, 0.12, 2.0, 2.1, 1.9, 4.0, 4.2, 3.8, 6.0, 5.8, 6.2])
        vi = np.full(12, 0.05)
        cluster = np.array([1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4])
        es = EffectSizeResult(yi=yi, vi=vi, measure="SMD")
        r = meta3(es, cluster, hartung_knapp=True)
        assert r.tau2_between > 0.0
        assert r.ci_low < r.estimate < r.ci_high

    def test_accessible_from_top_level(self) -> None:
        assert hasattr(gd, "meta3")
        assert hasattr(gd, "Meta3Result")
