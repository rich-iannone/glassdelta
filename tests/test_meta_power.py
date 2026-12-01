import numpy as np
import pytest
from scipy import stats

import glassdelta as gd
from glassdelta._inference import MetaPowerResult, meta_power


class TestMetaPower:
    def test_returns_meta_power_result(self):
        result = meta_power(k=20, avg_vi=0.05, mu=0.5, tau2=0.02)
        assert isinstance(result, MetaPowerResult)

    def test_power_increases_with_k(self):
        low = meta_power(k=10, avg_vi=0.05, mu=0.5, tau2=0.02)
        high = meta_power(k=50, avg_vi=0.05, mu=0.5, tau2=0.02)
        assert high.power > low.power

    def test_power_increases_with_mu(self):
        small = meta_power(k=20, avg_vi=0.05, mu=0.2, tau2=0.0)
        large = meta_power(k=20, avg_vi=0.05, mu=0.8, tau2=0.0)
        assert large.power > small.power

    def test_fe_higher_power_than_re(self):
        fe = meta_power(k=20, avg_vi=0.05, mu=0.5, tau2=0.0)
        re = meta_power(k=20, avg_vi=0.05, mu=0.5, tau2=0.05)
        assert fe.power > re.power

    def test_two_tailed_less_power_than_one_tailed(self):
        two = meta_power(k=20, avg_vi=0.05, mu=0.5, tau2=0.02, two_tailed=True)
        one = meta_power(k=20, avg_vi=0.05, mu=0.5, tau2=0.02, two_tailed=False)
        assert two.power < one.power

    def test_power_at_large_k_near_one(self):
        result = meta_power(k=1000, avg_vi=0.05, mu=0.5, tau2=0.0)
        assert result.power > 0.99

    def test_target_power_returns_min_k(self):
        result = meta_power(avg_vi=0.05, mu=0.5, tau2=0.02, target_power=0.80)
        assert result.power >= 0.80

    def test_target_power_k_minus_one_below(self):
        result = meta_power(avg_vi=0.05, mu=0.5, tau2=0.02, target_power=0.80)
        if result.k > 2:
            below = meta_power(k=result.k - 1, avg_vi=0.05, mu=0.5, tau2=0.02)
            assert below.power < 0.80

    def test_hk_lower_power_than_z(self):
        z_result = meta_power(k=5, avg_vi=0.05, mu=0.3, tau2=0.02, hartung_knapp=False)
        hk_result = meta_power(k=5, avg_vi=0.05, mu=0.3, tau2=0.02, hartung_knapp=True)
        assert z_result.power > hk_result.power
        assert hk_result.hartung_knapp and not z_result.hartung_knapp

    def test_hk_is_noncentral_t(self):
        # The HK statistic is noncentral t on k − 1 df, not a central t shifted by the ncp.
        r = meta_power(k=5, avg_vi=0.05, mu=0.3, tau2=0.02, hartung_knapp=True)
        ncp = 0.3 / np.sqrt(0.07 / 5)
        crit = stats.t.ppf(0.975, 4)
        assert r.ncp == pytest.approx(ncp)
        assert r.power == pytest.approx(stats.nct.sf(crit, 4, ncp) + stats.nct.cdf(-crit, 4, ncp))
        shifted = stats.t.sf(crit - ncp, 4) + stats.t.cdf(-crit - ncp, 4)
        assert r.power > shifted + 0.05

    def test_hk_needs_two_studies(self):
        with pytest.raises(ValueError, match="at least 2 under Hartung-Knapp"):
            meta_power(k=1, avg_vi=0.05, mu=0.5, hartung_knapp=True)

    def test_z_allows_one_study(self):
        r = meta_power(k=1, avg_vi=0.05, mu=0.5)
        assert r.power == pytest.approx(
            stats.norm.sf(1.959963984540054 - 0.5 / np.sqrt(0.05))
            + stats.norm.cdf(-1.959963984540054 - 0.5 / np.sqrt(0.05))
        )

    def test_target_search_starts_at_one_for_z(self):
        assert meta_power(avg_vi=0.01, mu=0.5, target_power=0.8).k == 1
        assert meta_power(avg_vi=0.01, mu=0.5, target_power=0.8, hartung_knapp=True).k >= 2

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"k": 0}, "at least 1"),
            ({"k": 5, "avg_vi": 0.0}, "avg_vi"),
            ({"k": 5, "tau2": -0.1}, "tau2"),
            ({"k": 5, "alpha": 1.0}, "alpha"),
            ({"target_power": 1.0}, "target_power"),
        ],
    )
    def test_invalid_arguments_raise(self, kwargs, match):
        args = {"avg_vi": 0.05, "mu": 0.5, **kwargs}
        with pytest.raises(ValueError, match=match):
            meta_power(**args)

    def test_raises_when_neither_k_nor_target(self):
        with pytest.raises(ValueError, match="Provide either"):
            meta_power(avg_vi=0.05, mu=0.5)

    def test_raises_when_both_k_and_target(self):
        with pytest.raises(ValueError, match="not both"):
            meta_power(k=20, avg_vi=0.05, mu=0.5, target_power=0.80)

    def test_repr_contains_power(self):
        result = meta_power(k=20, avg_vi=0.05, mu=0.5, tau2=0.02)
        assert "power" in repr(result)

    def test_repr_shows_target(self):
        result = meta_power(avg_vi=0.05, mu=0.5, tau2=0.02, target_power=0.80)
        assert "minimum k for target power 80%" in repr(result)

    def test_repr_contains_k(self):
        result = meta_power(k=20, avg_vi=0.05, mu=0.5, tau2=0.02)
        assert "k=20" in repr(result)

    def test_one_tailed_hk_power(self):
        result = meta_power(k=10, avg_vi=0.05, mu=0.5, hartung_knapp=True, two_tailed=False)
        assert 0.0 < result.power < 1.0

    def test_target_power_not_achievable_raises(self):
        with pytest.raises(ValueError, match="not achievable"):
            meta_power(avg_vi=10.0, mu=0.001, tau2=5.0, target_power=0.99, k_max=10)

    def test_accessible_from_top_level(self):
        result = gd.meta_power(k=20, avg_vi=0.05, mu=0.5, tau2=0.02)
        assert isinstance(result, gd.MetaPowerResult)
