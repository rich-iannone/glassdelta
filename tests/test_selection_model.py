"""Tests for the step-function selection model (parity with metafor is in test_rparity.py)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

import glassdelta as gd
from glassdelta import _models
from glassdelta._effect_sizes import EffectSizeResult
from glassdelta._models import _norm_loglik, _sel_negll, _sel_pvalues, _sel_ranges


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
    return gd.effect_size(bcg, measure="RR", ai="tpos", bi="tneg", ci="cpos", di="cneg")


@pytest.fixture(scope="module")
def bcg_meta(bcg_es):
    return gd.meta(bcg_es)


@pytest.fixture(scope="module")
def sel_result(bcg_es, bcg_meta):
    return gd.selection_model(bcg_es, bcg_meta, alternative="less")


def _es(yi, vi) -> EffectSizeResult:
    return EffectSizeResult(
        yi=np.asarray(yi, dtype=float), vi=np.asarray(vi, dtype=float), measure="GEN"
    )


@pytest.fixture(scope="module")
def sim_es():
    rng = np.random.default_rng(1)
    vi = rng.uniform(0.01, 0.2, 30)
    return _es(rng.normal(0.3, np.sqrt(vi + 0.02)), vi)


class TestSelectionModel:
    def test_returns_selection_result(self, sel_result):
        assert isinstance(sel_result, gd.SelectionResult)

    def test_k_correct(self, sel_result, bcg_es):
        assert sel_result.k == bcg_es.k

    def test_default_is_three_parameter_model(self, sel_result):
        assert sel_result.cuts == (0.025, 1.0)
        assert sel_result.alternative == "less"
        assert sel_result.lrt_df == 1

    def test_weights_length_matches_cuts(self, sel_result):
        assert len(sel_result.weights) == len(sel_result.cuts)
        assert len(sel_result.weights_se) == len(sel_result.cuts)
        assert len(sel_result.n_per_interval) == len(sel_result.cuts)

    def test_first_weight_is_fixed_at_one(self, sel_result):
        assert sel_result.weights[0] == 1.0
        assert math.isnan(sel_result.weights_se[0])

    def test_studies_per_interval(self, sel_result, bcg_es):
        assert sel_result.n_per_interval.sum() == bcg_es.k
        assert list(sel_result.n_per_interval) == [8, 5]

    def test_ci_ordered(self, sel_result):
        assert sel_result.ci_low < sel_result.estimate < sel_result.ci_high

    def test_weight_ci_clipped(self, sel_result):
        assert np.all(sel_result.weights_ci_low[1:] >= 0.0)
        assert np.all(sel_result.weights_ci_high[1:] <= 100.0)

    def test_tau2_nonneg(self, sel_result):
        assert sel_result.tau2 >= 0.0

    def test_lrt(self, sel_result):
        assert sel_result.lrt == pytest.approx(2 * (sel_result.loglik - sel_result.loglik0))
        assert 0.0 <= sel_result.lrt_pval <= 1.0
        assert sel_result.lrt_tau2 is not None and sel_result.lrt_tau2 >= 0.0

    def test_conf_level(self, bcg_es, bcg_meta, sel_result):
        sm90 = gd.selection_model(bcg_es, bcg_meta, alternative="less", conf_level=0.90)
        assert sm90.estimate == pytest.approx(sel_result.estimate)
        assert sm90.ci_high - sm90.ci_low < sel_result.ci_high - sel_result.ci_low

    def test_repr(self, sel_result):
        text = repr(sel_result)
        for part in ("adjusted", "unadjusted", "weights", "LRT", "alternative='less'"):
            assert part in text

    def test_method_on_meta_result(self, bcg_es, bcg_meta, sel_result):
        result = bcg_meta.selection_model(bcg_es, alternative="less")
        assert result.estimate == sel_result.estimate

    def test_accessible_from_top_level(self):
        assert hasattr(gd, "selection_model")
        assert hasattr(gd, "SelectionResult")


class TestFixedEffects:
    def test_tau2_fixed_at_zero(self, bcg_es):
        sm = gd.selection_model(bcg_es, gd.meta(bcg_es, method="FE"), alternative="less")
        assert sm.tau2 == 0.0
        assert math.isnan(sm.se_tau2)
        assert sm.lrt_tau2 is None and sm.lrt_tau2_pval is None
        assert sm.converged


class TestCuts:
    def test_scalar_cut_gets_one_appended(self, sim_es):
        sm = gd.selection_model(sim_es, gd.meta(sim_es), cuts=0.025)
        assert sm.cuts == (0.025, 1.0)

    def test_cuts_sorted_and_deduplicated(self, sim_es):
        sm = gd.selection_model(sim_es, gd.meta(sim_es), cuts=(0.5, 0.025, 0.5))
        assert sm.cuts == (0.025, 0.5, 1.0)
        assert sm.lrt_df == 2

    @pytest.mark.parametrize("cuts", [(0.0, 0.5), (0.05, 1.5), (-0.1,), (float("nan"),), ()])
    def test_invalid_cuts(self, sim_es, cuts):
        with pytest.raises(ValueError, match="cuts"):
            gd.selection_model(sim_es, gd.meta(sim_es), cuts=cuts)

    def test_only_one_interval(self, sim_es):
        with pytest.raises(ValueError, match="at least one cutpoint"):
            gd.selection_model(sim_es, gd.meta(sim_es), cuts=1.0)


class TestValidation:
    def test_invalid_alternative(self, sim_es):
        with pytest.raises(ValueError, match="alternative"):
            gd.selection_model(sim_es, gd.meta(sim_es), alternative="two-sided")

    def test_nonpositive_variance(self, sim_es):
        es = _es(sim_es.yi, np.r_[0.0, sim_es.vi[1:]])
        with pytest.raises(ValueError, match="positive sampling variances"):
            gd.selection_model(es, gd.meta(sim_es))

    def test_too_few_studies(self):
        es = _es([0.5, 0.1, 0.3], [0.01, 0.04, 0.02])
        with pytest.raises(ValueError, match="Too few studies"):
            gd.selection_model(es, gd.meta(es), cuts=(0.025, 0.5))


class TestWarnings:
    def test_empty_interval(self, bcg_es, bcg_meta):
        # No BCG trial is significant in the positive direction, so the first interval is empty
        # and the other weight runs to its upper bound, as in metafor.
        with pytest.warns(RuntimeWarning) as record:
            sm = gd.selection_model(bcg_es, bcg_meta)
        messages = " ".join(str(w.message) for w in record)
        assert "contain no studies" in messages
        assert "bound" in messages
        assert sm.n_per_interval[0] == 0
        assert sm.weights[1] == pytest.approx(100.0)

    def test_hessian_failure(self, sim_es, monkeypatch):
        def fail(_):
            raise np.linalg.LinAlgError

        monkeypatch.setattr(_models.np.linalg, "cholesky", fail)
        with pytest.warns(RuntimeWarning, match="Hessian"):
            sm = gd.selection_model(sim_es, gd.meta(sim_es))
        assert math.isnan(sm.se) and math.isnan(sm.ci_low)
        assert np.all(np.isnan(sm.weights_se))

    def test_no_convergence(self, sim_es, monkeypatch):
        optimize = _models._sel_optimize

        def stalled(*args):
            x, ll, _ = optimize(*args)
            return x, ll, False

        monkeypatch.setattr(_models, "_sel_optimize", stalled)
        with pytest.warns(RuntimeWarning, match="did not converge"):
            sm = gd.selection_model(sim_es, gd.meta(sim_es))
        assert not sm.converged
        assert "did not converge" in repr(sm)


class TestSymmetry:
    def test_less_mirrors_greater(self, sim_es):
        flipped = _es(-sim_es.yi, sim_es.vi)
        g = gd.selection_model(sim_es, gd.meta(sim_es), cuts=(0.025, 0.5))
        lo = gd.selection_model(flipped, gd.meta(flipped), cuts=(0.025, 0.5), alternative="less")
        assert lo.estimate == pytest.approx(-g.estimate, abs=1e-7)
        assert lo.se == pytest.approx(g.se, rel=1e-5)
        np.testing.assert_allclose(lo.weights, g.weights, rtol=1e-5)
        assert lo.loglik == pytest.approx(g.loglik, abs=1e-9)

    def test_two_sided_ignores_direction(self, sim_es):
        flipped = _es(-sim_es.yi, sim_es.vi)
        a = gd.selection_model(sim_es, gd.meta(sim_es), cuts=0.05, alternative="two.sided")
        b = gd.selection_model(flipped, gd.meta(flipped), cuts=0.05, alternative="two.sided")
        assert b.estimate == pytest.approx(-a.estimate, abs=1e-7)
        np.testing.assert_allclose(b.weights, a.weights, rtol=1e-5)


class TestLikelihood:
    @pytest.mark.parametrize("alternative", ["greater", "less", "two.sided"])
    def test_unit_weights_give_normal_likelihood(self, sim_es, alternative):
        # With every weight 1 the normalizing constant is 1, so the selection likelihood is the
        # ordinary normal likelihood.
        steps = np.array([0.025, 0.1, 0.5, 1.0])
        yi, vi = sim_es.yi, sim_es.vi
        grp = np.searchsorted(steps, _sel_pvalues(yi, vi, alternative), side="left")
        counts = np.bincount(grp, minlength=steps.size)
        lo, hi = _sel_ranges(vi, steps, alternative)
        x = np.array([0.2, 0.03, 1.0, 1.0, 1.0])
        negll, _ = _sel_negll(x, yi, vi, lo, hi, grp, counts, None)
        assert -negll == pytest.approx(_norm_loglik(yi, vi, 0.2, 0.03), rel=1e-12)

    @pytest.mark.parametrize("alternative", ["greater", "less", "two.sided"])
    @pytest.mark.parametrize("tau2_fixed", [None, 0.0])
    def test_gradient(self, sim_es, alternative, tau2_fixed):
        steps = np.array([0.025, 0.1, 0.5, 1.0])
        yi, vi = sim_es.yi, sim_es.vi
        grp = np.searchsorted(steps, _sel_pvalues(yi, vi, alternative), side="left")
        counts = np.bincount(grp, minlength=steps.size)
        lo, hi = _sel_ranges(vi, steps, alternative)
        args = (yi, vi, lo, hi, grp, counts, tau2_fixed)
        x = np.array([0.2, 0.03, 0.7, 0.4, 0.9])
        if tau2_fixed is not None:
            x = np.delete(x, 1)
        _, grad = _sel_negll(x, *args)
        numeric = np.empty_like(x)
        for i in range(x.size):
            h = 1e-6
            xp, xm = x.copy(), x.copy()
            xp[i] += h
            xm[i] -= h
            numeric[i] = (_sel_negll(xp, *args)[0] - _sel_negll(xm, *args)[0]) / (2 * h)
        np.testing.assert_allclose(grad, numeric, rtol=1e-6, atol=1e-6)
