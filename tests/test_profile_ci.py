"""Tests for profile_ci / ProfileCIResult."""

from __future__ import annotations

import pandas as pd
import pytest

import glassdelta as gd
from glassdelta import ProfileCIResult, profile_ci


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
def fe_result(bcg_es):
    return gd.meta(bcg_es, method="FE")


@pytest.fixture(scope="module")
def dl_result(bcg_es):
    return gd.meta(bcg_es, method="DL")


class TestProfileCI:
    def test_returns_profile_ci_result(self, bcg_es, reml_result):
        out = profile_ci(bcg_es, reml_result)
        assert isinstance(out, ProfileCIResult)

    def test_ci_ordered(self, bcg_es, reml_result):
        out = profile_ci(bcg_es, reml_result)
        assert out.ci_low < out.estimate < out.ci_high

    def test_ci_contains_estimate(self, bcg_es, reml_result):
        out = profile_ci(bcg_es, reml_result)
        assert out.ci_low <= out.estimate <= out.ci_high

    def test_wald_ci_stored(self, bcg_es, reml_result):
        out = profile_ci(bcg_es, reml_result)
        assert abs(out.wald_ci_low - reml_result.ci_low) < 1e-8
        assert abs(out.wald_ci_high - reml_result.ci_high) < 1e-8

    def test_fe_returns_wald_ci(self, bcg_es, fe_result):
        out = profile_ci(bcg_es, fe_result)
        assert abs(out.ci_low - fe_result.ci_low) < 1e-8
        assert abs(out.ci_high - fe_result.ci_high) < 1e-8
        assert out.symmetric

    def test_reml_ci_close_to_wald(self, bcg_es, reml_result):
        out = profile_ci(bcg_es, reml_result)
        assert abs(out.ci_low - out.wald_ci_low) < 0.05
        assert abs(out.ci_high - out.wald_ci_high) < 0.05

    def test_dl_method_works(self, bcg_es, dl_result):
        out = profile_ci(bcg_es, dl_result)
        assert isinstance(out, ProfileCIResult)
        assert out.ci_low < out.ci_high

    def test_custom_conf_level(self, bcg_es, reml_result):
        out_90 = profile_ci(bcg_es, reml_result, conf_level=0.90)
        out_95 = profile_ci(bcg_es, reml_result, conf_level=0.95)
        width_90 = out_90.ci_high - out_90.ci_low
        width_95 = out_95.ci_high - out_95.ci_low
        assert width_90 < width_95

    def test_repr_contains_profile(self, bcg_es, reml_result):
        out = profile_ci(bcg_es, reml_result)
        assert "profile CI" in repr(out)

    def test_repr_contains_wald(self, bcg_es, reml_result):
        out = profile_ci(bcg_es, reml_result)
        assert "Wald CI" in repr(out)

    def test_method_on_meta_result(self, bcg_es, reml_result):
        out = reml_result.profile_ci(bcg_es)
        assert isinstance(out, ProfileCIResult)

    def test_accessible_from_top_level(self, bcg_es, reml_result):
        out = gd.profile_ci(bcg_es, reml_result)
        assert isinstance(out, gd.ProfileCIResult)
