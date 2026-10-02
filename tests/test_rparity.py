"""Numeric parity with metafor (R), using fixtures from tests/rparity/make_fixtures.R.

Tolerances: closed-form results (classic Egger, k0 and its SE) must match to ~1e-10. Results that
depend on an iteratively estimated τ² are compared at 1e-4, because metafor stops its τ²
iterations at a change of 1e-5 by default; glassdelta solves the estimating equations more
tightly (for PM, the generalized Q equals k - p to ~1e-12, against ~1e-4 for metafor).
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import glassdelta as gd
from glassdelta._effect_sizes import EffectSizeResult

pytestmark = pytest.mark.rparity

_FIXTURE = Path(__file__).parent / "fixtures" / "metafor_pubbias.csv"


def _load() -> dict[str, dict[str, str]]:
    ref: dict[str, dict[str, str]] = defaultdict(dict)
    with _FIXTURE.open(newline="") as fh:
        for row in csv.DictReader(fh):
            ref[row["case"]][row["key"]] = row["value"]
    return ref


REF = _load()

_BCG = pd.DataFrame(
    {
        "tpos": [4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27],
        "tneg": [119, 300, 228, 13536, 5036, 1361, 2537, 87886, 7470, 1699, 50448, 2493, 16886],
        "cpos": [11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29],
        "cneg": [128, 274, 209, 12619, 5761, 1079, 619, 87892, 7232, 1600, 27197, 2338, 17825],
    }
)
_SEL_YI = np.array(
    [0.396, 0.198, 0.571, 0.221, 0.211, 0.576, 0.628, 1.19, 0.312, 0.054, 0.24, 0.188, 0.393]
    + [0.509, 0.679]
)
_SEL_SEI = np.array(
    [0.185, 0.052, 0.42, 0.186, 0.175, 0.277, 0.498, 0.495, 0.147, 0.122, 0.07, 0.066, 0.282]
    + [0.463, 0.333]
)


def _dataset(name: str) -> EffectSizeResult:
    if name == "sel":
        return EffectSizeResult(yi=_SEL_YI.copy(), vi=_SEL_SEI**2, measure="SMD")
    measure = {"bcg_rr": "RR", "bcg_or": "OR"}[name]
    return gd.effect_size(_BCG, measure=measure, ai="tpos", bi="tneg", ci="cpos", di="cneg")


def _cases(prefix: str) -> list[str]:
    return sorted(c for c in REF if c.split("|")[0] == prefix)


TOL_EXACT = 1e-10
TOL_ITER = 1e-4


def _check(case: str, key: str, actual: float, tol: float) -> None:
    expected = float(REF[case][key])
    assert actual == pytest.approx(expected, abs=tol), f"{case} {key}"


# ── Egger / regtest ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("case", _cases("egger_lm"))
def test_egger_lm(case: str) -> None:
    _, dname = case.split("|")
    eg = gd.egger_test(_dataset(dname), model="lm")
    _check(case, "stat", eg.stat, TOL_EXACT)
    _check(case, "pval", eg.pval, TOL_EXACT)
    _check(case, "limit", eg.limit_estimate, TOL_EXACT)
    _check(case, "lo", eg.limit_ci_low, TOL_EXACT)
    _check(case, "hi", eg.limit_ci_high, TOL_EXACT)


@pytest.mark.parametrize("case", _cases("egger") + _cases("egger_hk"))
def test_egger_rma(case: str) -> None:
    prefix, dname, method = case.split("|")
    eg = gd.egger_test(_dataset(dname), method=method, hartung_knapp=prefix == "egger_hk")
    _check(case, "tau2", eg.tau2, TOL_ITER)
    _check(case, "stat", eg.stat, TOL_ITER)
    _check(case, "pval", eg.pval, TOL_ITER)
    _check(case, "limit", eg.limit_estimate, TOL_ITER)
    _check(case, "lo", eg.limit_ci_low, TOL_ITER)
    _check(case, "hi", eg.limit_ci_high, TOL_ITER)


# ── Trim-and-fill ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("case", _cases("trimfill"))
def test_trimfill(case: str) -> None:
    _, dname, method, side, estimator = case.split("|")
    es = _dataset(dname)
    m = gd.meta(es, method=method)
    if "error" in REF[case]:
        with pytest.raises(RuntimeError):
            gd.trimfill(es, m, side=side, estimator=estimator)
        return
    tf = gd.trimfill(es, m, side=side, estimator=estimator)
    assert tf.k0 == int(REF[case]["k0"])
    if REF[case]["se_k0"] == "NaN":
        assert np.isnan(tf.se_k0), case
    else:
        _check(case, "se_k0", tf.se_k0, TOL_EXACT)
    _check(case, "estimate", tf.adjusted.estimate, TOL_ITER)
    _check(case, "tau2", tf.adjusted.tau2, TOL_ITER)


def test_fixture_is_complete() -> None:
    assert REF["meta"]["metafor_version"]
    assert len(_cases("trimfill")) == 3 * 5 * 2 * 3
    assert len(_cases("egger")) == 3 * 5
