"""Tests for failsafe() and FailsafeResult (glassdelta._models)."""

from __future__ import annotations

import numpy as np
import pytest

import glassdelta as gd
from glassdelta._effect_sizes import EffectSizeResult
from glassdelta._models import FailsafeResult, MetaResult, failsafe, meta

# ── BCG shared data ───────────────────────────────────────────────────────────

_TPOS = [4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27]
_TNEG = [119, 300, 228, 13536, 5036, 1361, 2537, 87886, 7470, 1699, 50448, 2493, 16886]
_CPOS = [11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29]
_CNEG = [128, 274, 209, 12619, 5761, 1079, 619, 87892, 7232, 1600, 27197, 2338, 17825]


def _bcg_es() -> EffectSizeResult:
    import pandas as pd

    bcg = pd.DataFrame(
        {
            "tpos": _TPOS,
            "tneg": _TNEG,
            "cpos": _CPOS,
            "cneg": _CNEG,
        }
    )
    return gd.effect_size(bcg, measure="OR", ai="tpos", bi="tneg", ci="cpos", di="cneg")


def _bcg_result(es: EffectSizeResult | None = None) -> MetaResult:
    if es is None:
        es = _bcg_es()
    return meta(es)


def _small_es() -> EffectSizeResult:
    yi = np.array([0.01, -0.01, 0.005])
    vi = np.array([0.1, 0.1, 0.1])
    return EffectSizeResult(yi=yi, vi=vi, measure="SMD")


# ── TestFailsafe ──────────────────────────────────────────────────────────────


class TestFailsafe:
    def test_returns_failsafe_result(self) -> None:
        es = _bcg_es()
        fr = failsafe(es, _bcg_result(es))
        assert isinstance(fr, FailsafeResult)

    def test_rosenthal_positive(self) -> None:
        es = _bcg_es()
        fr = failsafe(es, _bcg_result(es))
        assert fr.n_rosenthal > 0

    def test_orwin_positive(self) -> None:
        es = _bcg_es()
        fr = failsafe(es, _bcg_result(es))
        assert fr.n_orwin > 0

    def test_rosenthal_zero_for_nonsig(self) -> None:
        es = _small_es()
        result = meta(es)
        fr = failsafe(es, result)
        assert fr.n_rosenthal == 0

    def test_orwin_zero_when_trivial(self) -> None:
        yi = np.array([0.05, 0.06, 0.04])
        vi = np.array([0.01, 0.01, 0.01])
        es = EffectSizeResult(yi=yi, vi=vi, measure="SMD")
        result = meta(es)
        fr = failsafe(es, result, d_target=0.5)
        assert fr.n_orwin == 0

    def test_k_correct(self) -> None:
        es = _bcg_es()
        fr = failsafe(es, _bcg_result(es))
        assert fr.k == es.k

    def test_alpha_stored(self) -> None:
        es = _bcg_es()
        fr = failsafe(es, _bcg_result(es), alpha=0.01)
        assert fr.alpha == 0.01

    def test_d_target_defaults_to_half_estimate(self) -> None:
        es = _bcg_es()
        result = _bcg_result(es)
        fr = failsafe(es, result)
        assert fr.d_target == pytest.approx(abs(result.estimate) / 2.0)

    def test_repr_contains_rosenthal(self) -> None:
        es = _bcg_es()
        fr = failsafe(es, _bcg_result(es))
        assert "Rosenthal" in repr(fr)

    def test_method_on_meta_result(self) -> None:
        es = _bcg_es()
        result = _bcg_result(es)
        fr = result.failsafe(es)
        assert isinstance(fr, FailsafeResult)

    def test_accessible_from_top_level(self) -> None:
        assert hasattr(gd, "failsafe")
        assert hasattr(gd, "FailsafeResult")
