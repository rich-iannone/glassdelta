"""Tests for failsafe() and FailsafeResult (glassdelta._pubbias).

Numeric parity with metafor's `fsn()` is tested in tests/test_rparity.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

import glassdelta as gd
from glassdelta._effect_sizes import EffectSizeResult
from glassdelta._models import MetaResult, meta
from glassdelta._pubbias import FailsafeResult, _round_fsn, failsafe

# ── BCG shared data ───────────────────────────────────────────────────────────

_TPOS = [4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27]
_TNEG = [119, 300, 228, 13536, 5036, 1361, 2537, 87886, 7470, 1699, 50448, 2493, 16886]
_CPOS = [11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29]
_CNEG = [128, 274, 209, 12619, 5761, 1079, 619, 87892, 7232, 1600, 27197, 2338, 17825]


def _bcg_es() -> EffectSizeResult:
    bcg = pd.DataFrame({"tpos": _TPOS, "tneg": _TNEG, "cpos": _CPOS, "cneg": _CNEG})
    return gd.effect_size(bcg, measure="OR", ai="tpos", bi="tneg", ci="cpos", di="cneg")


def _bcg_result(es: EffectSizeResult | None = None) -> MetaResult:
    if es is None:
        es = _bcg_es()
    return meta(es)


def _es(yi: list[float], vi: list[float]) -> EffectSizeResult:
    return EffectSizeResult(yi=np.array(yi), vi=np.array(vi), measure="SMD")


def _small_es() -> EffectSizeResult:
    return _es([0.01, -0.01, 0.005], [0.1, 0.1, 0.1])


def _positive_es() -> EffectSizeResult:
    return _es([0.4, 0.6, 0.5, 0.5], [0.05, 0.05, 0.05, 0.05])


# ── Basic behaviour ───────────────────────────────────────────────────────────


class TestFailsafe:
    def test_returns_failsafe_result(self) -> None:
        assert isinstance(failsafe(_bcg_es()), FailsafeResult)

    def test_bcg_matches_metafor(self) -> None:
        # fsn(yi, vi) with type = "Rosenthal", "Orwin" and "Rosenberg" in metafor 5.2-1.
        fr = failsafe(_bcg_es())
        assert fr.n_rosenthal == 607
        assert fr.n_orwin == 13
        assert fr.n_rosenberg == 348
        assert failsafe(_bcg_es(), alpha=0.01).n_rosenthal == 297

    def test_result_is_optional_and_stored(self) -> None:
        es = _bcg_es()
        result = _bcg_result(es)
        with_result = failsafe(result)
        without = failsafe(es)
        assert with_result.original is result
        assert without.original is None
        assert with_result.n_rosenthal == without.n_rosenthal
        assert with_result.n_orwin == without.n_orwin
        assert with_result.n_rosenberg == without.n_rosenberg

    def test_zero_for_nonsignificant(self) -> None:
        fr = failsafe(_small_es())
        assert fr.n_rosenthal == 0
        assert fr.n_rosenberg == 0

    def test_k_alpha_measure_stored(self) -> None:
        es = _bcg_es()
        fr = failsafe(es, alpha=0.01)
        assert fr.k == es.k
        assert fr.alpha == 0.01
        assert fr.measure == "OR"

    def test_counts_are_ints(self) -> None:
        fr = failsafe(_bcg_es())
        assert isinstance(fr.n_rosenthal, int)
        assert isinstance(fr.n_orwin, int)
        assert isinstance(fr.n_rosenberg, int)


# ── Rosenthal ─────────────────────────────────────────────────────────────────


class TestRosenthal:
    def test_one_sided_formula(self) -> None:
        es = _bcg_es()
        z = es.yi / np.sqrt(es.vi)
        expected = z.sum() ** 2 / norm.isf(0.05) ** 2 - es.k
        assert failsafe(es).n_rosenthal == int(np.ceil(expected))

    def test_p_value_is_one_sided_stouffer(self) -> None:
        es = _bcg_es()
        z_avg = abs(np.sum(es.yi / np.sqrt(es.vi))) / np.sqrt(es.k)
        assert failsafe(es).rosenthal_pval == pytest.approx(norm.sf(z_avg), rel=1e-12)

    def test_does_not_depend_on_sign(self) -> None:
        es = _positive_es()
        flipped = EffectSizeResult(yi=-es.yi, vi=es.vi, measure="SMD")
        assert failsafe(es).n_rosenthal == failsafe(flipped).n_rosenthal

    def test_smaller_alpha_needs_fewer_studies(self) -> None:
        es = _bcg_es()
        assert failsafe(es, alpha=0.01).n_rosenthal < failsafe(es).n_rosenthal


# ── Orwin ─────────────────────────────────────────────────────────────────────


class TestOrwin:
    def test_default_target_is_half_the_weighted_mean(self) -> None:
        es = _bcg_es()
        fr = failsafe(es)
        w = 1.0 / es.vi
        mean = np.sum(w * es.yi) / np.sum(w)
        assert fr.orwin_estimate == pytest.approx(mean, rel=1e-12)
        assert fr.d_target == pytest.approx(mean / 2.0, rel=1e-12)
        assert fr.d_target < 0.0
        # k(est - est/2)/(est/2) is k up to rounding error, and is rounded to it, not up.
        assert fr.n_orwin == es.k

    def test_estimate_is_not_the_pooled_estimate(self) -> None:
        es = _bcg_es()
        result = _bcg_result(es)
        fr = failsafe(result)
        assert fr.orwin_estimate != pytest.approx(result.estimate, rel=1e-3)

    def test_unweighted_uses_the_plain_mean(self) -> None:
        es = _bcg_es()
        fr = failsafe(es, weighted=False)
        assert fr.weighted is False
        assert fr.orwin_estimate == pytest.approx(np.mean(es.yi), rel=1e-12)

    def test_target_sign_aligned_with_mean(self) -> None:
        es = _bcg_es()
        pos = failsafe(es, d_target=0.1)
        neg = failsafe(es, d_target=-0.1)
        assert pos.d_target == neg.d_target == -0.1
        assert pos.n_orwin == neg.n_orwin

    def test_formula(self) -> None:
        es = _positive_es()  # mean 0.5
        fr = failsafe(es, d_target=0.15)
        assert fr.n_orwin == int(np.ceil(4 * (0.5 - 0.15) / 0.15))

    def test_d_missing_on_the_far_side_of_the_target(self) -> None:
        es = _positive_es()
        fr = failsafe(es, d_target=0.1, d_missing=-0.1)
        assert fr.d_missing == -0.1
        assert fr.n_orwin == int(np.ceil(4 * (0.5 - 0.1) / (0.1 + 0.1)))

    def test_zero_when_mean_already_at_or_below_target(self) -> None:
        es = _es([0.05, 0.06, 0.04], [0.01, 0.01, 0.01])
        assert failsafe(es, d_target=0.5).n_orwin == 0
        assert failsafe(_positive_es(), d_target=0.5).n_orwin == 0

    def test_inf_for_target_zero(self) -> None:
        fr = failsafe(_positive_es(), d_target=0.0)
        assert fr.n_orwin == float("inf")

    def test_inf_when_d_missing_does_not_lower_the_mean_enough(self) -> None:
        es = _positive_es()
        assert failsafe(es, d_target=0.2, d_missing=0.2).n_orwin == float("inf")
        assert failsafe(es, d_target=0.2, d_missing=0.3).n_orwin == float("inf")

    def test_negative_mean(self) -> None:
        es = _positive_es()
        neg = EffectSizeResult(yi=-es.yi, vi=es.vi, measure="SMD")
        pos_fr = failsafe(es, d_target=0.1, d_missing=-0.05)
        neg_fr = failsafe(neg, d_target=0.1, d_missing=0.05)
        assert neg_fr.d_target == -0.1
        assert neg_fr.n_orwin == pos_fr.n_orwin


# ── Rosenberg ─────────────────────────────────────────────────────────────────


class TestRosenberg:
    def test_formula(self) -> None:
        es = _bcg_es()
        w = 1.0 / es.vi
        z_half = norm.isf(0.025)
        expected = ((np.sum(w * es.yi) / z_half) ** 2 - np.sum(w)) * es.k / np.sum(w)
        assert failsafe(es).n_rosenberg == int(np.ceil(expected))

    def test_p_value_is_two_sided_fixed_effect(self) -> None:
        es = _bcg_es()
        w = 1.0 / es.vi
        z = np.sum(w * es.yi) / np.sqrt(np.sum(w))
        assert failsafe(es).rosenberg_pval == pytest.approx(2 * norm.sf(abs(z)), rel=1e-12)


# ── Rounding ──────────────────────────────────────────────────────────────────


class TestRoundFsn:
    def test_rounds_up(self) -> None:
        assert _round_fsn(3.001) == 4
        assert _round_fsn(3.5) == 4

    def test_near_integer_is_rounded_to_it(self) -> None:
        assert _round_fsn(3.0) == 3
        assert _round_fsn(3.0 + 1e-12) == 3
        assert _round_fsn(3.0 - 1e-12) == 3

    def test_inf_kept(self) -> None:
        assert _round_fsn(float("inf")) == float("inf")


# ── Validation ────────────────────────────────────────────────────────────────


class TestValidation:
    @pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 1.5])
    def test_alpha_out_of_range(self, alpha: float) -> None:
        with pytest.raises(ValueError, match="alpha"):
            failsafe(_bcg_es(), alpha=alpha)

    @pytest.mark.parametrize("value", [np.nan, np.inf])
    def test_d_target_not_finite(self, value: float) -> None:
        with pytest.raises(ValueError, match="d_target"):
            failsafe(_bcg_es(), d_target=value)

    @pytest.mark.parametrize("value", [np.nan, -np.inf])
    def test_d_missing_not_finite(self, value: float) -> None:
        with pytest.raises(ValueError, match="d_missing"):
            failsafe(_bcg_es(), d_missing=value)

    def test_single_study(self) -> None:
        with pytest.raises(ValueError, match="two studies"):
            failsafe(_es([0.5], [0.1]))

    def test_non_finite_inputs(self) -> None:
        with pytest.raises(ValueError, match="finite"):
            failsafe(_es([0.5, 0.4], [0.1, np.inf]))

    def test_nan_study_omitted(self) -> None:
        # As fsn() does: "1 study with NAs omitted."
        with pytest.warns(UserWarning, match="1 study with a NaN yi or vi omitted from failsafe"):
            res = failsafe(_es([0.5, np.nan, 0.4], [0.1, 0.1, 0.2]))
        expected = failsafe(_es([0.5, 0.4], [0.1, 0.2]))
        assert res.k == 2
        assert res.n_rosenthal == expected.n_rosenthal
        assert res.n_rosenberg == expected.n_rosenberg

    def test_non_positive_variance(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            failsafe(_es([0.5, 0.4], [0.1, 0.0]))


# ── Repr, wrapper and exports ─────────────────────────────────────────────────


class TestReprAndAccess:
    def test_repr_lists_all_three(self) -> None:
        text = repr(failsafe(_bcg_es()))
        assert text.startswith("FailsafeResult(k=13, alpha=0.05)")
        assert "Rosenthal's N = 607" in text
        assert "one-sided p=<0.0001" in text
        assert "Orwin's N     = 13" in text
        assert "weighted mean -0.4361 to target -0.2181" in text
        assert "Rosenberg's N = 348" in text
        assert "two-sided p=<0.0001" in text

    def test_repr_inf_and_unweighted(self) -> None:
        text = repr(failsafe(_positive_es(), d_target=0.0, weighted=False))
        assert "Orwin's N     = inf" in text
        assert "unweighted mean" in text

    def test_method_on_meta_result(self) -> None:
        es = _bcg_es()
        result = _bcg_result(es)
        fr = result.failsafe(alpha=0.01, d_target=0.1, weighted=False)
        direct = failsafe(result, alpha=0.01, d_target=0.1, weighted=False)
        assert fr.original is result
        assert fr.n_rosenthal == direct.n_rosenthal
        assert fr.n_orwin == direct.n_orwin
        assert fr.weighted is False

    def test_accessible_from_top_level(self) -> None:
        assert gd.failsafe is failsafe
        assert gd.FailsafeResult is FailsafeResult
