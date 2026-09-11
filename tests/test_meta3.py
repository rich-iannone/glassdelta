"""Tests for meta3() and Meta3Result (glassdelta._models)."""

from __future__ import annotations

import numpy as np
import pytest

import glassdelta as gd
from glassdelta._effect_sizes import EffectSizeResult
from glassdelta._models import Meta3Result, meta3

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

    def test_hk_widens_ci(self) -> None:
        es = _es()
        r_plain = meta3(es, _CLUSTER)
        r_hk = meta3(es, _CLUSTER, hk=True)
        width_plain = r_plain.ci_high - r_plain.ci_low
        width_hk = r_hk.ci_high - r_hk.ci_low
        assert width_hk >= width_plain

    def test_repr_contains_tau2(self) -> None:
        es = _es()
        r = meta3(es, _CLUSTER)
        assert "τ²_within" in repr(r)

    def test_single_cluster_degrades_to_re(self) -> None:
        es = _es()
        single_cluster = np.ones(12, dtype=int)
        r = meta3(es, single_cluster)
        assert r.tau2_between == pytest.approx(0.0, abs=1e-4)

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
        r = meta3(es, cluster, hk=True)
        assert r.tau2_between > 0.0
        assert r.ci_low < r.estimate < r.ci_high

    def test_accessible_from_top_level(self) -> None:
        assert hasattr(gd, "meta3")
        assert hasattr(gd, "Meta3Result")
