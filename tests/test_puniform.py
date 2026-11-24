import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

import glassdelta as gd
import glassdelta._models as models
from glassdelta._effect_sizes import EffectSizeResult, effect_size
from glassdelta._models import PuniformResult, meta, puniform

_BCG = pd.DataFrame(
    {
        "tpos": [4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27],
        "tneg": [119, 300, 228, 13536, 5036, 1361, 2537, 87886, 7470, 1699, 50448, 2493, 16886],
        "cpos": [11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29],
        "cneg": [128, 274, 209, 12619, 5761, 1079, 619, 87892, 7232, 1600, 27197, 2338, 17825],
    }
)

METHODS = ("P", "LNP", "LN1MINP", "ML")

# A funnel with imprecise, non-significant studies suppressed (as in tests/rparity).
_SEL_YI = np.array(
    [0.396, 0.198, 0.571, 0.221, 0.211, 0.576, 0.628, 1.19, 0.312, 0.054, 0.24, 0.188, 0.393]
)
_SEL_SEI = np.array(
    [0.185, 0.052, 0.42, 0.186, 0.175, 0.277, 0.498, 0.495, 0.147, 0.122, 0.07, 0.066, 0.282]
)


def _es(yi, vi) -> EffectSizeResult:
    return EffectSizeResult(yi=np.asarray(yi, float), vi=np.asarray(vi, float), measure="GEN")


@pytest.fixture(scope="module")
def bcg_es():
    # Log risk ratios: the vaccine lowers the risk, so the effects are negative.
    return effect_size(_BCG, measure="RR", ai="tpos", bi="tneg", ci="cpos", di="cneg")


@pytest.fixture(scope="module")
def bcg_meta(bcg_es):
    return meta(bcg_es)


@pytest.fixture(scope="module")
def sel_es():
    return _es(_SEL_YI, _SEL_SEI**2)


@pytest.fixture(scope="module")
def sel_meta(sel_es):
    return meta(sel_es)


# ── Basic results ─────────────────────────────────────────────────────────────


class TestResult:
    @pytest.mark.parametrize("method", METHODS)
    def test_estimate_inside_ci(self, sel_es, sel_meta, method):
        pu = puniform(sel_es, sel_meta, method=method)
        assert isinstance(pu, PuniformResult)
        assert pu.method == method
        assert pu.ci_low < pu.estimate < pu.ci_high

    @pytest.mark.parametrize("method", METHODS)
    def test_p_values_in_unit_interval(self, sel_es, sel_meta, method):
        pu = puniform(sel_es, sel_meta, method=method)
        assert 0.0 <= pu.p_effect <= 1.0
        assert 0.0 <= pu.p_bias <= 1.0

    def test_counts(self, sel_es, sel_meta):
        pu = puniform(sel_es, sel_meta)
        z = _SEL_YI / _SEL_SEI
        assert pu.k == 13
        assert pu.k_sig == int(np.sum(z > norm.isf(0.025)))

    def test_larger_alpha_takes_more_studies(self, sel_es, sel_meta):
        k05 = puniform(sel_es, sel_meta, alpha=0.05).k_sig
        k20 = puniform(sel_es, sel_meta, alpha=0.20).k_sig
        assert k20 > k05

    @pytest.mark.parametrize("method", METHODS)
    def test_wider_ci_at_higher_conf_level(self, sel_es, sel_meta, method):
        p95 = puniform(sel_es, sel_meta, method=method)
        p99 = puniform(sel_es, sel_meta, method=method, conf_level=0.99)
        assert p99.estimate == pytest.approx(p95.estimate, abs=1e-12)
        assert p99.ci_low < p95.ci_low and p99.ci_high > p95.ci_high
        assert p99.fe_ci_low < p95.fe_ci_low and p99.fe_ci_high > p95.fe_ci_high

    def test_fixed_effect_fields(self, sel_es, sel_meta):
        pu = puniform(sel_es, sel_meta)
        fe = meta(sel_es, method="FE")
        assert pu.fe_estimate == pytest.approx(fe.estimate, abs=1e-12)
        assert pu.fe_se == pytest.approx(fe.se, abs=1e-12)
        z = norm.ppf(0.975)
        assert pu.fe_ci_low == pytest.approx(pu.fe_estimate - z * pu.fe_se, abs=1e-12)
        assert pu.fe_ci_high == pytest.approx(pu.fe_estimate + z * pu.fe_se, abs=1e-12)

    def test_stores_inputs(self, sel_es, sel_meta):
        pu = puniform(sel_es, sel_meta, alpha=0.10, conf_level=0.90)
        assert (pu.alpha, pu.conf_level, pu.side) == (0.10, 0.90, "right")
        assert pu.original is sel_meta

    def test_repr(self, sel_es, sel_meta):
        text = repr(puniform(sel_es, sel_meta, method="LNP"))
        for part in ("'LNP'", "'right'", "unadjusted", "adjusted", "effect test", "bias test"):
            assert part in text

    def test_method_on_meta_result(self, bcg_es, bcg_meta):
        direct = puniform(bcg_es, bcg_meta, side="left", method="ML", alpha=0.10)
        via = bcg_meta.puniform(bcg_es, side="left", method="ML", alpha=0.10)
        assert via.estimate == direct.estimate
        assert via.method == "ML"

    def test_accessible_from_top_level(self, bcg_es, bcg_meta):
        assert isinstance(gd.puniform(bcg_es, bcg_meta), gd.PuniformResult)


# ── Side ──────────────────────────────────────────────────────────────────────


class TestSide:
    def test_inferred_from_negative_estimate(self, bcg_es, bcg_meta):
        pu = puniform(bcg_es, bcg_meta)
        assert pu.side == "left"
        assert pu.estimate < 0.0
        explicit = puniform(bcg_es, bcg_meta, side="left")
        assert pu.estimate == explicit.estimate

    def test_inferred_from_positive_estimate(self, sel_es, sel_meta):
        assert puniform(sel_es, sel_meta).side == "right"

    @pytest.mark.parametrize("method", METHODS)
    def test_left_mirrors_right(self, sel_es, sel_meta, method):
        right = puniform(sel_es, sel_meta, side="right", method=method)
        flipped = _es(-_SEL_YI, _SEL_SEI**2)
        left = puniform(flipped, meta(flipped), side="left", method=method)
        assert left.k_sig == right.k_sig
        assert left.estimate == pytest.approx(-right.estimate, abs=1e-12)
        assert left.ci_low == pytest.approx(-right.ci_high, abs=1e-12)
        assert left.ci_high == pytest.approx(-right.ci_low, abs=1e-12)
        assert left.fe_estimate == pytest.approx(-right.fe_estimate, abs=1e-12)
        assert left.fe_ci_low == pytest.approx(-right.fe_ci_high, abs=1e-12)
        for attr in ("effect_stat", "p_effect", "bias_stat", "p_bias", "fe_se"):
            assert getattr(left, attr) == pytest.approx(getattr(right, attr), abs=1e-12)

    def test_only_selected_side_counts(self):
        # Two significant positive studies and one significant negative one.
        es = _es([1.0, 1.2, -1.5, 0.1], [0.04, 0.04, 0.04, 0.04])
        m = meta(es)
        assert puniform(es, m, side="right").k_sig == 2
        assert puniform(es, m, side="left").k_sig == 1


# ── Tests of effect and of bias ───────────────────────────────────────────────


class TestTests:
    @pytest.mark.parametrize("method", ["P", "LNP", "LN1MINP"])
    def test_bias_test_uses_fixed_effect_estimate(self, method):
        # The fixed-effect estimate is 0, so both tests evaluate the statistic at 0, and their
        # one-sided p-values point in opposite directions.
        es = _es([2.0, -2.0], [0.25, 0.25])
        pu = puniform(es, meta(es), side="right", method=method)
        assert pu.fe_estimate == pytest.approx(0.0, abs=1e-15)
        assert pu.bias_stat == pytest.approx(pu.effect_stat, abs=1e-12)
        assert pu.p_bias == pytest.approx(1.0 - pu.p_effect, abs=1e-12)

    def test_ml_tests_are_likelihood_ratios(self, sel_es, sel_meta):
        pu = puniform(sel_es, sel_meta, method="ML")
        assert pu.effect_stat >= 0.0 and pu.bias_stat >= 0.0
        from scipy.stats import chi2

        assert pu.p_effect == pytest.approx(chi2.sf(pu.effect_stat, 1), abs=1e-15)
        assert pu.p_bias == pytest.approx(chi2.sf(pu.bias_stat, 1), abs=1e-15)

    def test_ml_ci_has_lr_at_critical_value(self, sel_es, sel_meta):
        pu = puniform(sel_es, sel_meta, method="ML")
        z, zcv = _SEL_YI / _SEL_SEI, norm.isf(0.025)
        zi, si = z[z > zcv], _SEL_SEI[z > zcv]
        ll_max = models._pu_loglik(pu.estimate, zi, si, zcv)
        for bound in (pu.ci_low, pu.ci_high):
            lr = 2.0 * (ll_max - models._pu_loglik(bound, zi, si, zcv))
            assert lr == pytest.approx(3.841458820694124, abs=1e-8)

    def test_p_estimate_makes_mean_q_one_half(self, sel_es, sel_meta):
        pu = puniform(sel_es, sel_meta, method="P")
        z, zcv = _SEL_YI / _SEL_SEI, norm.isf(0.025)
        zi, si = z[z > zcv], _SEL_SEI[z > zcv]
        stat = models._pu_stat(pu.estimate, zi, si, zcv, "P")
        assert stat == pytest.approx(pu.k_sig / 2.0, abs=1e-10)


# ── Edge cases ────────────────────────────────────────────────────────────────


class TestEdgeCases:
    @pytest.mark.parametrize("method", METHODS)
    def test_single_significant_study(self, method):
        es = _es([0.8, 0.1, -0.2], [0.09, 0.09, 0.09])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            pu = puniform(es, meta(es), side="right", method=method)
        assert pu.k_sig == 1
        assert pu.ci_low < pu.estimate < pu.ci_high

    @pytest.mark.parametrize("method", METHODS)
    def test_extremely_significant_studies(self, method):
        # z-values near 60, where puniform switches to an asymptotic approximation. Far from the
        # threshold, truncation hardly matters, so the estimate is near the mean.
        yi = np.array([5.95, 6.0, 6.05])
        vi = np.full(3, 0.01)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            pu = puniform(_es(yi, vi), meta(_es(yi, vi)), method=method)
        assert np.isfinite([pu.estimate, pu.ci_low, pu.ci_high, pu.p_effect, pu.p_bias]).all()
        assert pu.estimate == pytest.approx(np.mean(yi), abs=0.2)

    def test_studies_just_past_threshold(self):
        # Barely significant studies: q is near 1 for every plausible effect, so the estimate
        # is pulled far below them.
        zcv = norm.isf(0.025)
        yi = (zcv + np.array([0.01, 0.02, 0.03])) * 0.1
        es = _es(yi, np.full(3, 0.01))
        pu = puniform(es, meta(es))
        assert np.isfinite(pu.estimate)
        assert pu.estimate < 0.0

    def test_log_q_is_stable_in_both_tails(self):
        zi, si = np.array([3.0]), np.array([1.0])
        zcv = norm.isf(0.025)
        # Far below: q is tiny but its log is finite; far above: 1 − q is tiny.
        log_q, log_1mq = models._pu_logq(-40.0, zi, si, zcv)
        assert np.isfinite(log_q).all() and log_q[0] < -30.0
        log_q, log_1mq = models._pu_logq(60.0, zi, si, zcv)
        assert np.isfinite(log_1mq).all() and log_1mq[0] < -30.0
        # In the middle the logs agree with direct computation.
        log_q, log_1mq = models._pu_logq(1.0, zi, si, zcv)
        q = norm.sf(zi - 1.0) / norm.sf(zcv - 1.0)
        assert np.exp(log_q) == pytest.approx(q, rel=1e-13)
        assert np.exp(log_1mq) == pytest.approx(1.0 - q, rel=1e-13)

    def test_irwin_hall_quantiles(self):
        assert models._irwin_hall_ppf(0.025, 1) == pytest.approx(0.025, abs=1e-14)
        assert models._irwin_hall_ppf(0.025, 2) == pytest.approx(np.sqrt(0.05), abs=1e-14)
        for k in (3, 7, 40):
            lo, hi = models._irwin_hall_ppf(0.025, k), models._irwin_hall_ppf(0.975, k)
            assert lo + hi == pytest.approx(k, abs=1e-10)
        big = models._irwin_hall_ppf(0.025, 150)
        assert big == pytest.approx(norm.ppf(0.025, 75.0, np.sqrt(150 / 12)), abs=1e-12)

    def test_large_effects_on_or_scale(self):
        df = pd.DataFrame(
            {
                "ai": [100, 95, 90, 85, 80],
                "bi": [10, 15, 20, 25, 30],
                "ci": [10, 15, 20, 25, 30],
                "di": [100, 95, 90, 85, 80],
            }
        )
        es = effect_size(df, measure="OR", ai="ai", bi="bi", ci="ci", di="di")
        assert np.isfinite(puniform(es, meta(es)).estimate)


# ── Warnings ──────────────────────────────────────────────────────────────────


class TestWarnings:
    def test_warns_when_estimate_not_found(self, sel_es, sel_meta, monkeypatch):
        monkeypatch.setattr(models, "_pu_expand_root", lambda *a, **k: float("nan"))
        with pytest.warns(RuntimeWarning, match="estimate"):
            pu = puniform(sel_es, sel_meta)
        assert np.isnan(pu.estimate)

    def test_warns_when_ci_bound_not_found(self, sel_es, sel_meta, monkeypatch):
        # A target below every attainable value of Σq: the lower bound has no root.
        real = models._irwin_hall_ppf
        monkeypatch.setattr(models, "_irwin_hall_ppf", lambda p, k: -1.0 if p < 0.5 else real(p, k))
        with pytest.warns(RuntimeWarning, match="confidence bound"):
            pu = puniform(sel_es, sel_meta)
        assert np.isnan(pu.ci_low)
        assert np.isfinite(pu.estimate) and np.isfinite(pu.ci_high)

    @pytest.mark.parametrize("method", METHODS)
    def test_no_warnings_on_regular_data(self, bcg_es, bcg_meta, method):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            puniform(bcg_es, bcg_meta, method=method)


# ── Validation ────────────────────────────────────────────────────────────────


class TestValidation:
    def test_no_significant_study(self):
        es = _es([0.1, 0.2, 0.15], [0.1, 0.1, 0.1])
        with pytest.raises(ValueError, match="No study is significant on the right side"):
            puniform(es, meta(es))

    def test_no_significant_study_on_chosen_side(self, bcg_es, bcg_meta):
        with pytest.raises(ValueError, match="right side"):
            puniform(bcg_es, bcg_meta, side="right")

    @pytest.mark.parametrize("side", ["both", "Right", ""])
    def test_bad_side(self, sel_es, sel_meta, side):
        with pytest.raises(ValueError, match="Unknown side"):
            puniform(sel_es, sel_meta, side=side)

    @pytest.mark.parametrize("method", ["KS", "AD", "p", "REML"])
    def test_bad_method(self, sel_es, sel_meta, method):
        with pytest.raises(ValueError, match="Unknown method"):
            puniform(sel_es, sel_meta, method=method)

    @pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 1.5])
    def test_bad_alpha(self, sel_es, sel_meta, alpha):
        with pytest.raises(ValueError, match="alpha"):
            puniform(sel_es, sel_meta, alpha=alpha)

    @pytest.mark.parametrize("conf_level", [0.0, 1.0, 95.0])
    def test_bad_conf_level(self, sel_es, sel_meta, conf_level):
        with pytest.raises(ValueError, match="conf_level"):
            puniform(sel_es, sel_meta, conf_level=conf_level)

    def test_nonpositive_variance(self, sel_meta):
        es = _es([0.5, 0.6, 0.7], [0.01, 0.0, 0.02])
        with pytest.raises(ValueError, match="positive sampling variances"):
            puniform(es, sel_meta)
