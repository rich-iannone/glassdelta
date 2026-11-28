"""Tests for profile_ci / ProfileCIResult.

Numeric parity with an R implementation anchored at metafor's ML fit is tested in
tests/test_rparity.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2

import glassdelta as gd
from glassdelta import ProfileCIResult, profile_ci
from glassdelta._effect_sizes import EffectSizeResult
from glassdelta._models import _ml_profile_loglik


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
def reml_result(bcg_es):
    return gd.meta(bcg_es, method="REML")


@pytest.fixture(scope="module")
def ml_result(bcg_es):
    return gd.meta(bcg_es, method="ML")


@pytest.fixture(scope="module")
def fe_result(bcg_es):
    return gd.meta(bcg_es, method="FE")


class TestProfileCI:
    def test_returns_profile_ci_result(self, bcg_es, ml_result):
        assert isinstance(profile_ci(bcg_es, ml_result), ProfileCIResult)

    def test_ci_contains_estimate(self, bcg_es, ml_result):
        out = profile_ci(bcg_es, ml_result)
        assert out.ci_low < out.estimate < out.ci_high

    def test_anchored_at_ml_estimate(self, bcg_es, ml_result):
        out = profile_ci(bcg_es, ml_result)
        assert out.method == "ML"
        assert out.estimate == pytest.approx(ml_result.estimate, rel=1e-10)
        assert out.tau2 == pytest.approx(ml_result.tau2, rel=1e-8)
        assert out.se == pytest.approx(ml_result.se, rel=1e-8)

    def test_estimate_is_the_profile_maximum(self, bcg_es, ml_result):
        out = profile_ci(bcg_es, ml_result)
        for shift in (-1e-3, 1e-3):
            assert _ml_profile_loglik(out.estimate + shift, bcg_es.yi, bcg_es.vi) < out.loglik

    def test_limits_are_at_the_chi2_drop(self, bcg_es, ml_result):
        out = profile_ci(bcg_es, ml_result)
        drop = chi2.ppf(0.95, 1) / 2.0
        for limit in (out.ci_low, out.ci_high):
            ll = _ml_profile_loglik(limit, bcg_es.yi, bcg_es.vi)
            assert ll == pytest.approx(out.loglik - drop, abs=1e-9)

    @pytest.mark.parametrize("method", ["REML", "DL", "PM", "EB", "SJ"])
    def test_every_re_method_profiles_ml(self, bcg_es, ml_result, method):
        ref = profile_ci(bcg_es, ml_result)
        out = profile_ci(bcg_es, gd.meta(bcg_es, method=method))
        assert out.method == "ML"
        assert out.estimate == pytest.approx(ref.estimate, rel=1e-12)
        assert out.ci_low == pytest.approx(ref.ci_low, rel=1e-12)
        assert out.ci_high == pytest.approx(ref.ci_high, rel=1e-12)

    def test_wald_ci_is_of_the_ml_fit(self, bcg_es, ml_result):
        out = profile_ci(bcg_es, ml_result)
        assert out.wald_ci_low == pytest.approx(ml_result.ci_low, rel=1e-8)
        assert out.wald_ci_high == pytest.approx(ml_result.ci_high, rel=1e-8)

    def test_bcg_wider_than_wald(self, bcg_es, ml_result):
        out = profile_ci(bcg_es, ml_result)
        assert out.ci_low < out.wald_ci_low
        assert out.ci_high > out.wald_ci_high
        assert not out.symmetric

    def test_custom_conf_level(self, bcg_es, ml_result):
        out_90 = profile_ci(bcg_es, ml_result, conf_level=0.90)
        out_95 = profile_ci(bcg_es, ml_result)
        assert out_90.conf_level == 0.90
        assert out_95.conf_level == ml_result.conf_level
        assert out_90.ci_high - out_90.ci_low < out_95.ci_high - out_95.ci_low

    def test_homogeneous_data_gives_wald(self):
        es = EffectSizeResult(
            yi=np.array([0.30, 0.31, 0.29, 0.30]),
            vi=np.array([0.04, 0.05, 0.03, 0.04]),
            measure="SMD",
        )
        out = profile_ci(es, gd.meta(es, method="ML"))
        assert out.tau2 == 0.0
        # τ² stays at 0 near the estimate, so the profile is the fixed-effect quadratic.
        assert out.symmetric


class TestFixedEffect:
    def test_fe_returns_wald_ci(self, bcg_es, fe_result):
        out = profile_ci(bcg_es, fe_result)
        assert out.method == "FE"
        assert out.tau2 == 0.0
        assert out.ci_low == pytest.approx(fe_result.ci_low, rel=1e-12)
        assert out.ci_high == pytest.approx(fe_result.ci_high, rel=1e-12)
        assert out.symmetric

    def test_fe_uses_the_requested_level(self, bcg_es, fe_result):
        out = profile_ci(bcg_es, fe_result, conf_level=0.90)
        fe90 = gd.meta(bcg_es, method="FE", conf_level=0.90)
        assert out.ci_low == pytest.approx(fe90.ci_low, rel=1e-12)
        assert out.ci_high == pytest.approx(fe90.ci_high, rel=1e-12)


class TestValidation:
    @pytest.mark.parametrize("level", [0.0, 1.0, 1.5])
    def test_conf_level_out_of_range(self, bcg_es, ml_result, level):
        with pytest.raises(ValueError, match="conf_level"):
            profile_ci(bcg_es, ml_result, conf_level=level)

    def test_es_must_match_result(self, bcg_es, ml_result):
        other = EffectSizeResult(yi=bcg_es.yi[:5], vi=bcg_es.vi[:5], measure="OR")
        with pytest.raises(ValueError, match="fitted to"):
            profile_ci(other, ml_result)

    @pytest.mark.parametrize(
        ("yi", "vi", "match"),
        [
            (np.nan, 0.1, "without its NaN studies"),
            (0.1, np.inf, "finite effect sizes"),
            (0.1, 0.0, "positive sampling variances"),
        ],
    )
    def test_bad_study(self, bcg_es, ml_result, yi, vi, match):
        # A result fitted to other data with the same k gets past the check of `es`.
        yis, vis = bcg_es.yi.copy(), bcg_es.vi.copy()
        yis[0], vis[0] = yi, vi
        with pytest.raises(ValueError, match=match):
            profile_ci(EffectSizeResult(yi=yis, vi=vis, measure="OR"), ml_result)


class TestReprAndAccess:
    def test_repr(self, bcg_es, ml_result, reml_result):
        r = repr(profile_ci(bcg_es, ml_result))
        assert r.startswith("ProfileCIResult(method='ML', k=13)")
        assert "profile CI = [-1.1318, -0.3728]  (95%)" in r
        assert "Wald CI" in r
        assert "REML estimate" not in r
        r_reml = repr(profile_ci(bcg_es, reml_result))
        assert "(ML profile; the REML estimate is -0.7452)" in r_reml

    def test_repr_fe(self, bcg_es, fe_result):
        assert "(≈ Wald)" in repr(profile_ci(bcg_es, fe_result))

    def test_method_on_meta_result(self, bcg_es, reml_result):
        out = reml_result.profile_ci(bcg_es)
        assert isinstance(out, ProfileCIResult)
        assert out.original is reml_result

    def test_accessible_from_top_level(self, bcg_es, reml_result):
        out = gd.profile_ci(bcg_es, reml_result)
        assert isinstance(out, gd.ProfileCIResult)
