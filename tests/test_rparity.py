"""Numeric parity with R (metafor, metasens, puniform and robumeta), using fixtures from
tests/rparity/make_fixtures.R.

The fixtures are generated with tight convergence settings (a τ² change of 1e-12 rather than
metafor's default 1e-5), so they hold the exact solutions. Closed-form results must match to
1e-10; results that depend on an iteratively estimated τ² must match to 1e-9, absolute or
relative, whichever is larger. Selection models are fitted by numerical optimization in both
libraries, and their fixtures are stable to only ~1e-8 (see `TOL_SEL`). Where the R package has
no equivalent (TOST and the profile-likelihood CI for μ), the fixtures are computed in R from
metafor's fits, and the comments in make_fixtures.R say how.
"""

from __future__ import annotations

import csv
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.stats import rankdata

import glassdelta as gd
from glassdelta._effect_sizes import EffectSizeResult
from glassdelta._heterogeneity import _tau2_mixed, _wls_fit
from glassdelta._metareg import _rstandard
from glassdelta._multilevel import _meta3_loglik
from glassdelta._render._metareg import _normal_quantiles

pytestmark = pytest.mark.rparity

_FIXTURES = Path(__file__).parent / "fixtures"

Ref = dict[str, dict[str, str]]


def _load(family: str) -> Ref:
    ref: Ref = defaultdict(dict)
    with (_FIXTURES / f"metafor_{family}.csv").open(newline="") as fh:
        for row in csv.DictReader(fh):
            ref[row["case"]][row["key"]] = row["value"]
    return ref


def _load_data() -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    cols: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    with (_FIXTURES / "metafor_data.csv").open(newline="") as fh:
        for row in csv.DictReader(fh):
            cols[row["dataset"]].append((float(row["yi"]), float(row["vi"]), float(row["x"])))
    arrays = {name: np.array(rows) for name, rows in cols.items()}
    return {name: (a[:, 0], a[:, 1], a[:, 2]) for name, a in arrays.items()}


REF = _load("pubbias")
TAU2 = _load("tau2")
SEL = _load("selmodel")
PU = _load("puniform")
RVE = _load("rve")
FSN = _load("fsn")
EQUIV = _load("equiv")
PROFILE = _load("profile")
LFK = _load("lfk")
META = _load("meta")
GOSH = _load("gosh")
METAREG = _load("metareg")
SUBGROUP = _load("subgroup")
INFLUENCE = _load("influence")
RANKTEST = _load("ranktest")
SENS = _load("sens")
MH = _load("mh")
META3 = _load("meta3")
MVMETA = _load("mvmeta")
POWER = _load("power")
NA = _load("na")
DATA = _load_data()


def _load_rve_data() -> dict[str, pd.DataFrame]:
    frame = pd.read_csv(_FIXTURES / "robumeta_data.csv", dtype={"study": str})
    return {name: d.dropna(axis=1, how="all") for name, d in frame.groupby("dataset")}


RVE_DATA = _load_rve_data()

# The bundled copy, which `test_dat_bcg` checks against metafor's.
_BCG = gd.dat_bcg(backend="pandas")[["tpos", "tneg", "cpos", "cneg"]]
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


def _cases(prefix: str, ref: Ref = REF) -> list[str]:
    return sorted(c for c in ref if c.split("|")[0] == prefix)


TOL_EXACT = 1e-10
TOL_ITER = 1e-9


def _check(case: str, key: str, actual: float, tol: float, ref: Ref = REF) -> None:
    expected = float(ref[case][key])
    assert actual == pytest.approx(expected, rel=tol, abs=tol), f"{case} {key}"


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
    es = _dataset(dname)
    hk = prefix == "egger_hk"
    # The fixtures are regtest(res), which inherits the settings of `res`, as the method does.
    m = gd.meta(es, method=method, hartung_knapp=hk)
    for eg in (gd.egger_test(es, method=method, hartung_knapp=hk), m.egger_test()):
        _check(case, "tau2", eg.tau2, TOL_ITER)
        _check(case, "stat", eg.stat, TOL_ITER)
        _check(case, "pval", eg.pval, TOL_ITER)
        _check(case, "limit", eg.limit_estimate, TOL_ITER)
        _check(case, "lo", eg.limit_ci_low, TOL_ITER)
        _check(case, "hi", eg.limit_ci_high, TOL_ITER)


@pytest.mark.parametrize("case", _cases("egger_pred"))
def test_egger_predictor(case: str) -> None:
    _, dname, predictor, fit = case.split("|")
    es = _dataset(dname)
    if fit == "lm":
        kwargs: dict[str, Any] = {"model": "lm"}
    else:
        kwargs = {"method": fit.removesuffix("-knha"), "hartung_knapp": fit.endswith("-knha")}
    if "error" in REF[case]:  # no sample sizes
        with pytest.raises(ValueError, match="sample sizes"):
            gd.egger_test(es, predictor=predictor, **kwargs)
        return
    eg = gd.egger_test(es, predictor=predictor, **kwargs)
    assert eg.predictor == predictor
    for key, value in [
        ("bias", eg.bias),
        ("se", eg.se),
        ("stat", eg.stat),
        ("pval", eg.pval),
        ("tau2", eg.tau2),
    ]:
        _check(case, key, value, TOL_ITER)
    if "limit" in REF[case]:
        _check(case, "limit", eg.limit_estimate, TOL_ITER)
        _check(case, "lo", eg.limit_ci_low, TOL_ITER)
        _check(case, "hi", eg.limit_ci_high, TOL_ITER)
    else:
        assert np.isnan([eg.limit_estimate, eg.limit_ci_low, eg.limit_ci_high]).all()


# ── Trim-and-fill ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("case", _cases("trimfill"))
def test_trimfill(case: str) -> None:
    _, dname, method, side_key, estimator = case.split("|")
    side = None if side_key == "auto" else side_key  # "auto": metafor chooses the side
    es = _dataset(dname)
    m = gd.meta(es, method=method)
    if "error" in REF[case]:
        with pytest.raises(RuntimeError):
            gd.trimfill(m, side=side, estimator=estimator)
        return
    tf = gd.trimfill(m, side=side, estimator=estimator)
    assert tf.side == REF[case]["side"]
    assert tf.k0 == int(REF[case]["k0"])
    if REF[case]["se_k0"] == "NaN":
        assert np.isnan(tf.se_k0), case
    else:
        _check(case, "se_k0", tf.se_k0, TOL_EXACT)
    _check(case, "estimate", tf.adjusted.estimate, TOL_ITER)
    _check(case, "tau2", tf.adjusted.tau2, TOL_ITER)


# ── τ² estimators ─────────────────────────────────────────────────────────────


def _data_es(dname: str) -> EffectSizeResult:
    yi, vi, _ = DATA[dname]
    return EffectSizeResult(yi=yi.copy(), vi=vi.copy(), measure="MD")


# On the "bimodal" dataset REML and ML warn about a local maximum, as metafor does; that warning is
# tested in tests/test_models.py.
_IGNORE_LOCAL_MAX = pytest.mark.filterwarnings("ignore:.*local maximum:RuntimeWarning")
# On "fs_cycle_reml" and "fs_cycle_ml" Fisher scoring oscillates, and glassdelta warns that it
# falls back to bounded optimisation (metafor stops with an error unless `stepadj` is set).
_IGNORE_FS_FALLBACK = pytest.mark.filterwarnings("ignore:Fisher scoring .*:RuntimeWarning")


@_IGNORE_LOCAL_MAX
@_IGNORE_FS_FALLBACK
@pytest.mark.parametrize("case", _cases("tau2", TAU2))
def test_tau2(case: str) -> None:
    _, dname, method = case.split("|")
    es = _data_es(dname)
    m = gd.meta(es, method=method)
    _check(case, "tau2", m.tau2, TOL_ITER, TAU2)
    _check(case, "estimate", m.estimate, TOL_ITER, TAU2)
    _check(case, "se", m.se, TOL_ITER, TAU2)
    m_hk = gd.meta(es, method=method, hartung_knapp=True)
    _check(case, "se_hk", m_hk.se, TOL_ITER, TAU2)


@_IGNORE_FS_FALLBACK
@pytest.mark.parametrize("case", _cases("tau2_mods", TAU2))
def test_tau2_mods(case: str) -> None:
    _, dname, method = case.split("|")
    yi, vi, x = DATA[dname]
    X = np.column_stack([np.ones(len(yi)), x])
    tau2 = _tau2_mixed(yi, vi, X, method)
    beta, _, _ = _wls_fit(yi, X, 1.0 / (vi + tau2))
    _check(case, "tau2", tau2, TOL_ITER, TAU2)
    _check(case, "b0", float(beta[0]), TOL_ITER, TAU2)
    _check(case, "b1", float(beta[1]), TOL_ITER, TAU2)


@_IGNORE_LOCAL_MAX
@_IGNORE_FS_FALLBACK
@pytest.mark.parametrize("case", _cases("tau2_ci", TAU2))
def test_tau2_qprofile_ci(case: str) -> None:
    _, dname = case.split("|")
    m = gd.meta(_data_es(dname), method="REML")
    assert m.tau2_ci_low is not None and m.tau2_ci_high is not None
    assert m.i2_ci_low is not None and m.i2_ci_high is not None
    _check(case, "tau2_lo", m.tau2_ci_low, TOL_ITER, TAU2)
    _check(case, "tau2_hi", m.tau2_ci_high, TOL_ITER, TAU2)
    # On "tiny_vi" metafor's typical variance ṽ = (k − 1)/tr(P) is off by ~1e-7 relative
    # (0.4999999555 against the exact 0.50000000075): its tr(P) cancels when one weight is 1e9
    # times the others. glassdelta's ṽ is exact, so the I² bounds differ by ~5e-9 relative.
    tol_i2 = 1e-7 if dname == "tiny_vi" else TOL_ITER
    _check(case, "i2_lo", m.i2_ci_low, tol_i2, TAU2)
    _check(case, "i2_hi", m.i2_ci_high, tol_i2, TAU2)


# ── Effect sizes ──────────────────────────────────────────────────────────────


def _load_es() -> dict[str, pd.DataFrame]:
    rows: dict[str, list[dict[str, str]]] = defaultdict(list)
    with (_FIXTURES / "metafor_es.csv").open(newline="") as fh:
        for row in csv.DictReader(fh):
            rows[row["case"]].append(row)
    return {
        case: pd.DataFrame(
            {
                col: [float(r[col]) for r in rs]
                for col in rs[0]
                if col not in ("case", "study") and rs[0][col] != ""
            }
        )
        for case, rs in rows.items()
    }


ES = _load_es()

_MEANS = {"m1i": "m1i", "m2i": "m2i", "sd1i": "sd1i", "sd2i": "sd2i", "n1i": "n1i", "n2i": "n2i"}
_TWO_BY_TWO = {"ai": "ai", "bi": "bi", "ci": "ci", "di": "di"}

# glassdelta column argument → fixture column, per measure. Both are metafor's argument names.
_ES_ARGS: dict[str, dict[str, str]] = {
    "SMD": _MEANS,
    "MD": _MEANS,
    "OR": _TWO_BY_TWO,
    "RR": _TWO_BY_TWO,
    "RD": _TWO_BY_TWO,
    "PETO": _TWO_BY_TWO,
    "COR": {"ri": "ri", "ni": "ni"},
    "ZCOR": {"ri": "ri", "ni": "ni"},
    "PLO": {"xi": "xi", "ni": "ni"},
    "PR": {"xi": "xi", "ni": "ni"},
    "PFT": {"xi": "xi", "ni": "ni"},
    "IRR": {"x1i": "x1i", "t1i": "t1i", "x2i": "x2i", "t2i": "t2i"},
    "IRLN": {"xi": "xi", "ti": "ti"},
    "SMCR": {"m1i": "m1i", "m2i": "m2i", "sd1i": "sd1i", "ni": "ni", "ri": "ri"},
    "SMCC": {"m1i": "m1i", "m2i": "m2i", "sd1i": "sd1i", "sd2i": "sd2i", "ni": "ni", "ri": "ri"},
    "ROM": _MEANS,
    "CVR": _MEANS,
    "VR": {"sd1i": "sd1i", "sd2i": "sd2i", "n1i": "n1i", "n2i": "n2i"},
    "MN": {"mi": "mi", "sdi": "sdi", "ni": "ni"},
}


@pytest.mark.parametrize("case", list(ES))
def test_effect_size(case: str) -> None:
    measure = case.split("|")[0]
    df = ES[case].copy()
    if case.endswith("|small"):  # n <= 3 and r = 1, where metafor gives NA
        with pytest.warns(UserWarning) as record:
            es = gd.effect_size(df, measure=measure, **_ES_ARGS[measure])
        assert any("ni <= 3" in str(w.message) for w in record)
    else:
        es = gd.effect_size(df, measure=measure, **_ES_ARGS[measure])
    np.testing.assert_allclose(es.yi, df["yi"], rtol=TOL_EXACT, atol=TOL_EXACT)
    np.testing.assert_allclose(es.vi, df["vi"], rtol=TOL_EXACT, atol=TOL_EXACT)
    assert es.ni is not None
    np.testing.assert_array_equal(es.ni, df["ni_attr"])


# ── Selection models ──────────────────────────────────────────────────────────

# metafor fits selmodel() with optim(), whose estimates and finite-difference SEs are good to
# ~1e-8 even at the tight settings of the fixtures.
TOL_SEL = 1e-7
# metafor optimizes τ² on the log scale and the weights through a logistic map, so it can only
# approach a boundary solution (τ² = 0 or a weight of 0), and its log-likelihood falls short of
# the supremum by up to ~3e-7.
TOL_SEL_BOUNDARY = 1e-6

_SEL_CUTS = {"3psm": None, "4step": (0.025, 0.10, 0.50)}


@pytest.mark.parametrize("case", _cases("selmodel", SEL))
def test_selection_model(case: str) -> None:
    _, dname, alternative, model, method = case.split("|")
    yi, vi, _ = DATA[dname]
    es = EffectSizeResult(yi=yi.copy(), vi=vi.copy(), measure="GEN")
    cuts = _SEL_CUTS[model] or (0.05 if alternative == "two.sided" else 0.025)
    ref = SEL[case]
    n_ref = [int(n) for n in ref["n"].split(";")]
    with warnings.catch_warnings():
        if 0 in n_ref:  # the empty interval's weight runs to 0
            warnings.simplefilter("ignore", RuntimeWarning)
        sm = gd.selection_model(gd.meta(es, method=method), cuts=cuts, alternative=alternative)

    assert sm.converged
    assert list(sm.n_per_interval) == n_ref
    assert sm.lrt_df == int(ref["lrt_df"])
    _check(case, "estimate", sm.estimate, TOL_SEL, SEL)
    _check(case, "se", sm.se, TOL_SEL, SEL)
    _check(case, "tau2", sm.tau2, TOL_SEL, SEL)
    _check(case, "ll0", sm.loglik0, TOL_ITER, SEL)
    boundary = (method != "FE" and float(ref["tau2"]) < 1e-6) or 0 in n_ref
    tol_ll = TOL_SEL_BOUNDARY if boundary else TOL_SEL
    _check(case, "ll", sm.loglik, tol_ll, SEL)
    _check(case, "lrt", sm.lrt, tol_ll, SEL)
    _check(case, "lrt_pval", sm.lrt_pval, tol_ll, SEL)
    for key, actual in [("se_tau2", sm.se_tau2), ("lrt_tau2", sm.lrt_tau2)]:
        if ref[key] == "NA":
            assert actual is None or np.isnan(actual), f"{case} {key}"
        else:
            _check(case, key, actual, tol_ll, SEL)
    for j in range(len(n_ref)):
        _check(case, f"delta{j + 1}", sm.weights[j], TOL_SEL, SEL)
        if ref[f"se_delta{j + 1}"] == "NA":
            assert np.isnan(sm.weights_se[j]), f"{case} se_delta{j + 1}"
        else:
            _check(case, f"se_delta{j + 1}", sm.weights_se[j], TOL_SEL, SEL)


# The fixtures are puniform() run to tight tolerances (see make_fixtures.R). For method "P",
# puniform reads the Irwin-Hall quantiles of its CI from a table rounded to 8 digits; glassdelta
# computes them exactly.
TOL_PU_IRWIN = 1e-7

_PU_KEYS = {
    "estimate": "estimate",
    "ci_lb": "ci_low",
    "ci_ub": "ci_high",
    "L0": "effect_stat",
    "pval0": "effect_pval",
    "Lpb": "bias_stat",
    "pvalpb": "bias_pval",
    "est_fe": "fe_estimate",
    "se_fe": "fe_se",
    "ci_lb_fe": "fe_ci_low",
    "ci_ub_fe": "fe_ci_high",
}


@pytest.mark.parametrize("case", _cases("puniform", PU))
def test_puniform(case: str) -> None:
    _, dname, side, alpha, method = case.split("|")
    yi, vi, _ = DATA[dname]
    es = EffectSizeResult(yi=yi.copy(), vi=vi.copy(), measure="GEN")
    pu = gd.puniform(gd.meta(es), side=side, method=method, alpha=float(alpha))

    assert pu.k_sig == int(PU[case]["ksig"])
    for key, attr in _PU_KEYS.items():
        tol = TOL_PU_IRWIN if method == "P" and key in ("ci_lb", "ci_ub") else TOL_ITER
        _check(case, key, getattr(pu, attr), tol, PU)


# robu() is closed form, so its results must match to TOL_EXACT. For small = TRUE, the fixtures
# were checked in R against clubSandwich's CR2 SEs and Satterthwaite df.
@pytest.mark.parametrize("case", _cases("rve", RVE))
def test_rve(case: str) -> None:
    _, dname, model, rho, small = case.split("|")
    d = RVE_DATA[dname]
    xs = [c for c in ("x1", "x2", "x3", "x4") if c in d]
    X = np.column_stack([np.ones(len(d))] + [d[c].to_numpy() for c in xs])
    es = EffectSizeResult(yi=d["yi"].to_numpy(), vi=d["vi"].to_numpy(), measure="GEN")
    with warnings.catch_warnings():
        if dname == "corr_only1":  # the CR2 adjustment needs a generalized inverse
            warnings.simplefilter("ignore", RuntimeWarning)
        res = gd.rve(
            es,
            d["study"].to_numpy(),
            X=X,
            model=model,
            rho=float(rho),
            small_sample=small == "small",
        )

    ref = RVE[case]
    assert len(res.coef) == int(ref["p"])
    assert res.n_clusters == int(ref["n_clusters"])
    assert res.k == int(ref["k"])
    _check(case, "tau2", res.tau2, TOL_EXACT, RVE)
    if model == "HIER":
        _check(case, "omega2", res.omega2, TOL_EXACT, RVE)
    else:
        _check(case, "i2", res.i2, TOL_EXACT, RVE)
    for j in range(len(res.coef)):
        for key, values in [
            ("b", res.coef),
            ("se", res.se),
            ("df", res.df),
            ("pval", res.pval),
            ("ci_lb", res.ci_low),
            ("ci_ub", res.ci_high),
        ]:
            _check(case, f"{key}{j + 1}", values[j], TOL_EXACT, RVE)


# ── Fail-safe N ─────────────────────────────────────────────────────────────


# The non-significant `null` dataset of the fsn section in make_fixtures.R.
_FSN_NULL = EffectSizeResult(
    yi=np.array([0.12, -0.20, 0.05, -0.08, 0.15, 0.02]),
    vi=np.array([0.04, 0.05, 0.03, 0.06, 0.04, 0.05]),
    measure="MD",
)


def _fsn_es(dname: str) -> EffectSizeResult:
    if dname == "null":
        return _FSN_NULL
    return _dataset(dname) if dname in ("bcg_or", "bcg_rr", "sel") else _data_es(dname)


@pytest.mark.parametrize(
    "case", _cases("fsn_rosenthal", FSN) + _cases("fsn_rosenberg", FSN) + _cases("fsn_orwin", FSN)
)
def test_fsn(case: str) -> None:
    prefix, dname, variant = case.split("|")
    ref = FSN[case]
    es = _fsn_es(dname)
    if prefix == "fsn_orwin":
        kwargs = {} if variant == "default" else {"d_target": float(ref["target_in"])}
        fs = gd.failsafe(es, weighted=variant != "unweighted", **kwargs)
        assert fs.n_orwin == int(ref["fsnum"])
        _check(case, "est", fs.orwin_estimate, TOL_EXACT, FSN)
        _check(case, "target", fs.d_target, TOL_EXACT, FSN)
        return
    fs = gd.failsafe(es, alpha=float(variant))
    if prefix == "fsn_rosenthal":
        assert fs.n_rosenthal == int(ref["fsnum"])
        _check(case, "pval", fs.rosenthal_pval, TOL_EXACT, FSN)
    else:
        assert fs.n_rosenberg == int(ref["fsnum"])
        _check(case, "pval", fs.rosenberg_pval, TOL_EXACT, FSN)


# ── Equivalence (TOST) ──────────────────────────────────────────────────────


# The p-values were checked in R against rma()'s own tests of the shifted data yi − bound.
@_IGNORE_LOCAL_MAX
@pytest.mark.parametrize("case", _cases("equiv", EQUIV))
def test_equiv(case: str) -> None:
    _, dname, method, test, alpha, _bounds = case.split("|")
    ref = EQUIV[case]
    es = _fsn_es(dname)
    m = gd.meta(es, method=method, hartung_knapp=test == "knha")
    eq = gd.equiv_test(m, lower=float(ref["lower"]), upper=float(ref["upper"]), alpha=float(alpha))
    assert eq.df == (None if test == "z" else int(float(ref["df"])))
    assert eq.equivalent == bool(int(ref["equivalent"]))
    for key, value in [
        ("est", eq.estimate),
        ("se", eq.se),
        ("stat_lo", eq.stat_lower),
        ("stat_hi", eq.stat_upper),
        ("p_lo", eq.pval_lower),
        ("p_hi", eq.pval_upper),
        ("ci_lb", eq.ci_low),
        ("ci_ub", eq.ci_high),
    ]:
        _check(case, key, value, TOL_ITER, EQUIV)


# ── Profile-likelihood CI ─────────────────────────────────────────────────────


# metafor has no profile CI for μ: the fixtures come from an independent R implementation whose
# maximum reproduces rma(method = "ML")'s estimate and logLik().
@_IGNORE_LOCAL_MAX
@pytest.mark.parametrize("case", _cases("profile", PROFILE))
def test_profile_ci(case: str) -> None:
    _, dname, level = case.split("|")
    es = _fsn_es(dname)
    pc = gd.profile_ci(gd.meta(es, method="REML"), conf_level=float(level))
    assert pc.method == "ML"
    for key, value in [
        ("est", pc.estimate),
        ("se", pc.se),
        ("tau2", pc.tau2),
        ("ll", pc.loglik),
        ("ci_lb", pc.ci_low),
        ("ci_ub", pc.ci_high),
        ("wald_lb", pc.wald_ci_low),
        ("wald_ub", pc.wald_ci_high),
    ]:
        _check(case, key, value, TOL_ITER, PROFILE)


@pytest.mark.parametrize("case", _cases("profile_fe", PROFILE))
def test_profile_ci_fe(case: str) -> None:
    _, dname, level = case.split("|")
    es = _fsn_es(dname)
    pc = gd.profile_ci(gd.meta(es, method="FE"), conf_level=float(level))
    assert pc.method == "FE"
    _check(case, "est", pc.estimate, TOL_EXACT, PROFILE)
    _check(case, "ci_lb", pc.ci_low, TOL_EXACT, PROFILE)
    _check(case, "ci_ub", pc.ci_high, TOL_EXACT, PROFILE)


# ── LFK index ─────────────────────────────────────────────────────────────────

_LFK_EXTRA = {
    "ties": EffectSizeResult(
        yi=np.array([0.2, 0.2, 0.5, 0.1, 0.2, 0.35]),
        vi=np.array([0.04, 0.01, 0.02, 0.03, 0.05, 0.02]),
        measure="MD",
    ),
    "k2": EffectSizeResult(yi=np.array([-0.3, 0.4]), vi=np.array([0.05, 0.02]), measure="MD"),
}


@pytest.mark.parametrize("case", _cases("lfk", LFK))
def test_lfk(case: str) -> None:
    _, dname = case.split("|")
    ref = LFK[case]
    es = _LFK_EXTRA[dname] if dname in _LFK_EXTRA else _fsn_es(dname)
    d = gd.doi(es)
    _check(case, "lfk", d.lfk, TOL_EXACT, LFK)
    assert d.lfk_interpretation == ref["interp"]
    order = [int(ref[f"ord{j + 1}"]) - 1 for j in range(es.k)]
    np.testing.assert_array_equal(d.yi, es.yi[order])
    for j in range(es.k):
        _check(case, f"z{j + 1}", d.zscore[j], TOL_EXACT, LFK)
        _check(case, f"pct{j + 1}", d.percentile[j], TOL_EXACT, LFK)


# ── Pooled estimate ───────────────────────────────────────────────────────────


@_IGNORE_LOCAL_MAX
@pytest.mark.parametrize("case", _cases("pool", META))
def test_meta(case: str) -> None:
    _, dname, method, test, level = case.split("|")
    es = _LFK_EXTRA[dname] if dname in _LFK_EXTRA else _fsn_es(dname)
    kw = {"method": method, "conf_level": float(level) / 100, "hartung_knapp": test == "knha"}
    m = gd.meta(es, **kw)
    for key, value in [
        ("est", m.estimate),
        ("se", m.se),
        ("ci_lb", m.ci_low),
        ("ci_ub", m.ci_high),
        ("pval", m.pval),
        ("tau2", m.tau2),
        ("I2", m.i2),
        ("H2", m.h2),
        ("QE", m.q),
    ]:
        _check(case, key, value, TOL_ITER, META)
    if method == "FE":
        assert m.pred_low is None and m.pred_high is None
        return
    for pi_type in ("default", "simple", "riley", "t"):
        p = m if pi_type == "default" else gd.meta(es, pi_type=pi_type, **kw)
        _check(case, f"pi_lb_{pi_type}", p.pred_low, TOL_ITER, META)
        _check(case, f"pi_ub_{pi_type}", p.pred_high, TOL_ITER, META)


# ── Missing values ────────────────────────────────────────────────────────────

_OMITTED = "2 studies with a NaN yi or vi omitted"


def _bcg_na() -> EffectSizeResult:
    """BCG log risk ratios with yi of study 3 and vi of study 7 missing."""
    es = _dataset("bcg_rr")
    yi, vi = es.yi.copy(), es.vi.copy()
    yi[2] = np.nan
    vi[6] = np.nan
    return EffectSizeResult(yi=yi, vi=vi, measure="RR", ni=es.ni)


@pytest.mark.parametrize("case", _cases("na_pool", NA))
def test_meta_na(case: str) -> None:
    _, method, test = case.split("|")
    with pytest.warns(UserWarning, match=_OMITTED):
        m = gd.meta(_bcg_na(), method=method, hartung_knapp=test == "knha")
    assert m.k == int(NA[case]["k"])
    for key, value in [
        ("est", m.estimate),
        ("se", m.se),
        ("ci_lb", m.ci_low),
        ("ci_ub", m.ci_high),
        ("pval", m.pval),
        ("tau2", m.tau2),
        ("I2", m.i2),
        ("QE", m.q),
    ]:
        _check(case, key, value, TOL_ITER, NA)


def test_pubbias_na() -> None:
    es = _bcg_na()
    with pytest.warns(UserWarning, match=_OMITTED):
        m = gd.meta(es)
    with pytest.warns(UserWarning, match=_OMITTED):
        eg = gd.egger_test(es)
    for e in (eg, m.egger_test()):  # the method omits silently
        _check("na_regtest", "stat", e.stat, TOL_ITER, NA)
        _check("na_regtest", "pval", e.pval, TOL_ITER, NA)
    with pytest.warns(UserWarning, match=_OMITTED):
        bg = gd.begg_test(es)
    _check("na_ranktest", "tau", bg.tau, TOL_EXACT, NA)
    _check("na_ranktest", "pval", bg.pval, TOL_EXACT, NA)
    with pytest.warns(UserWarning, match=_OMITTED):
        fs = gd.failsafe(es)
    assert fs.n_rosenthal == int(NA["na_fsn"]["fsnum"])
    _check("na_fsn", "pval", fs.rosenthal_pval, TOL_EXACT, NA)
    tf = gd.trimfill(m)
    assert tf.k0 == int(NA["na_trimfill"]["k0"])
    # metafor refits the filled data at its default threshold, so this is looser than TOL_ITER.
    _check("na_trimfill", "est", tf.adjusted.estimate, 1e-6, NA)
    _check("na_trimfill", "tau2", tf.adjusted.tau2, 1e-6, NA)


@pytest.mark.parametrize("case", _cases("na_mh", NA))
def test_meta_mh_na(case: str) -> None:
    measure = case.split("|")[1]
    tab = _BCG.astype(float)
    tab.loc[2, "tpos"] = np.nan
    with pytest.warns(UserWarning, match="1 study with NaN counts omitted from meta_mh"):
        res = gd.meta_mh(tab, ai="tpos", bi="tneg", ci="cpos", di="cneg", measure=measure)
    assert res.k == int(NA[case]["k"])
    _check(case, "est", res.estimate, TOL_EXACT, NA)
    _check(case, "se", res.se, TOL_EXACT, NA)
    _check(case, "QE", res.q, TOL_EXACT, NA)


# ── GOSH ──────────────────────────────────────────────────────────────────────


@_IGNORE_LOCAL_MAX
@pytest.mark.parametrize("case", _cases("gosh", GOSH))
def test_gosh(case: str) -> None:
    _, dname, method = case.split("|")
    es = _LFK_EXTRA[dname] if dname in _LFK_EXTRA else _fsn_es(dname)
    g = gd.gosh(gd.meta(es, method=method))
    assert not g.sampled
    assert g.n_subsets == len(GOSH[case]) // 2 == 2**es.k - 1
    for j in range(g.n_subsets):
        _check(case, f"est{j + 1}", g.estimates[j], TOL_ITER, GOSH)
        # I² is in percent. Where REML's τ² is 0, metafor stops at τ² ~ 1e-9, which is within
        # TOL_ITER, and I² carries that error times ~100.
        i2_ref = float(GOSH[case][f"i2_{j + 1}"])
        assert g.i2s[j] == pytest.approx(i2_ref, rel=TOL_ITER, abs=100 * TOL_ITER), case


# ── Meta-regression ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("case", _cases("metareg", METAREG))
def test_metareg(case: str) -> None:
    _, dname, method, test, mods = case.split("|")
    es = _data_es(dname)
    x = DATA[dname][2]
    moderators = {"1": {}, "x": {"x": x}, "x2": {"x": x, "x2": x**2}}[mods]
    m = gd.meta(es, method=method, hartung_knapp=test == "knha")
    mr = gd.metareg(m, moderators)
    assert mr.df == (mr.k - mr.p if test == "knha" else None)
    for key, value in [
        ("tau2", mr.tau2),
        ("QM", mr.q_model),
        ("QMp", mr.q_model_pval),
        ("QE", mr.q_residual),
        ("QEp", mr.q_residual_pval),
        ("H2", mr.h2),
    ]:
        _check(case, key, value, TOL_ITER, METAREG)
    # I² and R² are in percent; see test_gosh for why I² gets 100 · TOL_ITER.
    # Without moderators (`1`), R² is NULL in metafor (NaN in the fixture).
    for key, value in [("I2", mr.i2), ("R2", 100 * mr.r2)]:
        expected = float(METAREG[case][key])
        assert value == pytest.approx(expected, rel=TOL_ITER, abs=100 * TOL_ITER, nan_ok=True), (
            f"{case} {key}"
        )
    for j, name in enumerate(mr.predictor_names):
        for key, value in [
            ("b", mr.coef[name]),
            ("se", mr.se[name]),
            ("stat", mr.stat[name]),
            ("pval", mr.pval[name]),
            ("ci_lb", mr.ci_low[name]),
            ("ci_ub", mr.ci_high[name]),
        ]:
            _check(case, f"{key}{j}", value, TOL_ITER, METAREG)
    # The residual and Q-Q plots: fitted values, standardized residuals and normal quantiles.
    fitted, z = _rstandard(mr)
    qq = np.empty(mr.k)
    qq[np.argsort(z, kind="stable")] = _normal_quantiles(mr.k)
    for i in range(mr.k):
        _check(case, f"fitted{i + 1}", fitted[i], TOL_ITER, METAREG)
        _check(case, f"rstd{i + 1}", z[i], TOL_ITER, METAREG)
        _check(case, f"qq{i + 1}", qq[i], TOL_EXACT, METAREG)


_BCG_ABLAT = np.array([44, 55, 42, 52, 13, 44, 19, 13, 27, 42, 18, 33, 33], dtype=float)
_BCG_ALLOC = ["random"] * 4 + ["alternate"] * 2 + ["random"] * 3 + ["systematic"] * 4
_DECLARED = ["systematic", "random", "alternate"]


def _alloc(levels: str, backend: str) -> Any:
    """BCG's `alloc` as plain strings ("sorted") or as a categorical with `_DECLARED` levels."""
    if backend == "numpy":
        return np.array(_BCG_ALLOC)
    if backend == "pandas":
        dtype = pd.CategoricalDtype(_DECLARED) if levels == "declared" else None
        return pd.Series(_BCG_ALLOC, dtype=dtype)
    pl = pytest.importorskip("polars")
    return pl.Series(_BCG_ALLOC, dtype=pl.Enum(_DECLARED) if levels == "declared" else None)


@pytest.mark.parametrize(
    ("case", "backend"),
    [
        (case, backend)
        for case in _cases("metareg_factor", METAREG)
        for backend in ["numpy", "pandas", "polars"]
        if not (backend == "numpy" and "|declared|" in case)  # NumPy has no declared levels
    ],
)
def test_metareg_factor_levels(case: str, backend: str) -> None:
    # The levels are sorted as R's factor() sorts them, or in the declared order of a pandas
    # Categorical or polars Enum, and the first level is the reference.
    _, levels, method = case.split("|")
    m = gd.meta(_dataset("bcg_or"), method=method)
    mr = gd.metareg(m, {"ablat": _BCG_ABLAT, "alloc": _alloc(levels, backend)})
    for key, value in [("tau2", mr.tau2), ("QM", mr.q_model), ("QE", mr.q_residual)]:
        _check(case, key, value, TOL_ITER, METAREG)
    for j, name in enumerate(mr.predictor_names):
        expected = METAREG[case][f"name{j}"]
        assert name.replace("[", "").replace("]", "") == expected.replace("intrcpt", "intercept")
        _check(case, f"b{j}", mr.coef[name], TOL_ITER, METAREG)
        _check(case, f"se{j}", mr.se[name], TOL_ITER, METAREG)


# ── Subgroups ─────────────────────────────────────────────────────────────────


@_IGNORE_LOCAL_MAX
@pytest.mark.parametrize("case", _cases("subgroup", SUBGROUP))
def test_subgroup(case: str) -> None:
    _, dname, split, method, test = case.split("|")
    es = _data_es(dname)
    x = DATA[dname][2]
    if split == "halves":
        groups = np.where(x > np.median(x), "hi", "lo")
    else:
        groups = np.ceil(3 * rankdata(x, method="ordinal") / len(x)).astype(int).astype(str)
    m = gd.meta(es, method=method, hartung_knapp=test == "knha")
    sg = gd.subgroup(m, groups)
    assert sg.q_between_df == len(set(groups)) - 1
    _check(case, "QM", sg.q_between, TOL_ITER, SUBGROUP)
    _check(case, "QMp", sg.q_between_pval, TOL_ITER, SUBGROUP)


# ── Influence diagnostics ─────────────────────────────────────────────────────


@_IGNORE_LOCAL_MAX
@pytest.mark.parametrize("case", _cases("influence", INFLUENCE))
def test_influence(case: str) -> None:
    _, dname, method, test = case.split("|")
    es = _data_es(dname)
    m = gd.meta(es, method=method, hartung_knapp=test == "knha")
    inf = gd.influence(m)
    b = gd.baujat(m)
    for i in range(es.k):
        for key, value in [
            ("rstudent", inf.rstudent[i]),
            ("dffits", inf.dffits[i]),
            ("cook", inf.cook_d[i]),
            ("covr", inf.cov_r[i]),
            ("tau2del", inf.tau2_del[i]),
            ("QEdel", inf.q_del[i]),
            ("hat", inf.hat[i]),
            ("weight", inf.weight[i]),
            ("dfbs", inf.dfbetas[i]),
            ("baujat_x", b.heterogeneity[i]),
            ("baujat_y", b.influence[i]),
        ]:
            _check(case, f"{key}{i + 1}", value, TOL_ITER, INFLUENCE)
        assert inf.is_influential[i] == (INFLUENCE[case][f"inf{i + 1}"] == "1"), f"{case} {i}"


# ── Rank correlation test ─────────────────────────────────────────────────────


_VTIES = EffectSizeResult(
    yi=np.array([0.12, -0.05, 0.31, 0.44, 0.08, 0.27, 0.6, -0.1, 0.35, 0.19]),
    vi=np.array([0.02, 0.04, 0.02, 0.06, 0.04, 0.02, 0.08, 0.06, 0.04, 0.02]),
    measure="MD",
)


@pytest.mark.parametrize("case", _cases("ranktest", RANKTEST))
def test_ranktest(case: str) -> None:
    _, dname = case.split("|")
    if dname == "vties":
        es = _VTIES
    else:
        es = _LFK_EXTRA[dname] if dname in _LFK_EXTRA else _fsn_es(dname)
    bg = gd.begg_test(es)
    _check(case, "tau", bg.tau, TOL_EXACT, RANKTEST)
    _check(case, "pval", bg.pval, TOL_EXACT, RANKTEST)


# ── Leave-one-out and cumulative ──────────────────────────────────────────────


def _check_sens(case: str, r: Any, re: bool) -> None:
    fields = [
        ("est", r.estimates),
        ("se", r.ses),
        ("pval", r.pvals),
        ("ci_lb", r.ci_lows),
        ("ci_ub", r.ci_highs),
        ("Q", r.qs),
        ("I2", r.i2s),
        ("H2", r.h2s),
    ]
    if re:
        fields.append(("tau2", r.tau2s))
    for i in range(r.k):
        for key, values in fields:
            # I² is in percent, so it carries τ²'s error times ~100 (see test_gosh).
            tol = 100 * TOL_ITER if key == "I2" else TOL_ITER
            expected = float(SENS[case][f"{key}{i + 1}"])
            assert values[i] == pytest.approx(expected, rel=TOL_ITER, abs=tol), f"{case} {key}{i}"


@_IGNORE_LOCAL_MAX
@pytest.mark.parametrize("case", _cases("leave1out", SENS))
def test_leave1out(case: str) -> None:
    _, dname, method, test = case.split("|")
    es = _LFK_EXTRA[dname] if dname in _LFK_EXTRA else _fsn_es(dname)
    r = gd.loo(gd.meta(es, method=method, hartung_knapp=test == "knha"))
    _check_sens(case, r, method != "FE")


@_IGNORE_LOCAL_MAX
@pytest.mark.parametrize("case", _cases("cumul", SENS))
def test_cumul(case: str) -> None:
    _, dname, method, test, _ = case.split("|")
    es = _LFK_EXTRA[dname] if dname in _LFK_EXTRA else _fsn_es(dname)
    order = [int(SENS[case][f"ord{i + 1}"]) - 1 for i in range(es.k)]
    r = gd.cumulative(gd.meta(es, method=method, hartung_knapp=test == "knha"), order=order)
    _check_sens(case, r, method != "FE")


# ── Mantel-Haenszel ───────────────────────────────────────────────────────────


MH_DATA = {
    name: d.drop(columns="dataset")
    for name, d in pd.read_csv(_FIXTURES / "metafor_mh_data.csv").groupby("dataset")
}
_MH_VARIANTS: dict[str, dict[str, Any]] = {
    "default": {},
    "add0": {"cc": None},
    "keep00": {"drop00": False},
    "nocorrect": {"correct": False},
    "level90": {"conf_level": 0.90},
}


def _check_nan(case: str, key: str, actual: float, ref: Ref) -> None:
    expected = float(ref[case][key])
    if np.isnan(expected):
        assert np.isnan(actual), f"{case} {key}"
    else:
        assert actual == pytest.approx(expected, rel=TOL_EXACT, abs=TOL_EXACT), f"{case} {key}"


@pytest.mark.parametrize("case", _cases("mh", MH))
def test_meta_mh(case: str) -> None:
    _, dname, measure, variant = case.split("|")
    tab = MH_DATA[dname]
    res = gd.meta_mh(
        tab, ai="ai", bi="bi", ci="ci", di="di", measure=measure, **_MH_VARIANTS[variant]
    )
    for key, value in [
        ("est", res.estimate),
        ("se", res.se),
        ("zval", res.zval),
        ("pval", res.pval),
        ("ci_lb", res.ci_low),
        ("ci_ub", res.ci_high),
        ("QE", res.q),
        ("QEp", res.q_pval),
        ("I2", res.i2),
        ("H2", res.h2),
    ]:
        _check_nan(case, key, value, MH)
    assert res.k == int(MH[case]["k"])
    assert res.q_df == max(0, int(MH[case]["k_yi"]) - 1)
    if measure == "OR":
        for key, value in [
            ("MH", res.cmh),
            ("MHp", res.cmh_pval),
            ("TA", res.tarone),
            ("TAp", res.tarone_pval),
        ]:
            _check_nan(case, key, value, MH)
        assert res.tarone_df == max(0, int(float(MH[case]["k_pos"])) - 1)
    else:
        assert np.isnan(res.cmh) and np.isnan(res.tarone)


# ── L'Abbé plot ───────────────────────────────────────────────────────────────

LABBE = _load("labbe")
_LABBE_RATES = {"hart": ES["IRR|hart"], "rate_zeros": ES["IRR|zeros"]}


def _labbe_model(dname: str, measure: str, model: str) -> Any:
    if measure == "IRR":
        cols = {"x1i": "x1i", "t1i": "t1i", "x2i": "x2i", "t2i": "t2i"}
        tab = _LABBE_RATES[dname]
    else:
        cols = _TWO_BY_TWO
        tab = MH_DATA[dname]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if model.startswith("MH"):
            return gd.meta_mh(tab, measure=measure, cc=None if model == "MH0" else 0.5, **cols)
        es = gd.effect_size(tab, measure=measure, **cols)
        return gd.meta(es, method="FE" if model == "EE" else model)


@pytest.mark.parametrize("case", _cases("labbe", LABBE))
def test_labbe(case: str) -> None:
    from glassdelta._render._diagnostics import _labbe_data

    _, dname, measure, model = case.split("|")
    m = _labbe_model(dname, measure, model)
    if "error" in LABBE[case]:
        with pytest.raises(ValueError, match="finite pooled estimate"):
            _labbe_data(m)
        return
    _check(case, "est", m.estimate, TOL_ITER, LABBE)
    data = _labbe_data(m)
    n = int(float(LABBE[case]["n"]))
    assert len(data["x"]) == n
    for i in range(n):
        _check(case, f"x_{i + 1}", data["x"][i], TOL_EXACT, LABBE)
        _check(case, f"y_{i + 1}", data["y"][i], TOL_EXACT, LABBE)
        _check(case, f"cex_{i + 1}", data["cex"][i], TOL_ITER, LABBE)
        assert data["ids"][i] + 1 == int(float(LABBE[case][f"id_{i + 1}"]))
    _check(case, "xlo", data["x_vals"][0], TOL_ITER, LABBE)
    _check(case, "xhi", data["x_vals"][1], TOL_ITER, LABBE)


# ── Three-level model ─────────────────────────────────────────────────────────


META3_DATA = {
    name: d.drop(columns="dataset")
    for name, d in pd.read_csv(_FIXTURES / "metafor_meta3_data.csv").groupby("dataset")
}
# metafor's nlminb stops short of the optimum: its own optimizers disagree in σ² at ~1e-7.
TOL_META3 = 1e-6


def _meta3_ll(
    yi: np.ndarray, vi: np.ndarray, cluster: np.ndarray, theta: np.ndarray, reml: bool
) -> float:
    """metafor's logLik() for the 3-level model at θ = (σ²_between, σ²_within)."""
    _, ids = np.unique(cluster, return_inverse=True)
    groups = [np.flatnonzero(ids == j) for j in range(int(ids.max()) + 1)]
    k = len(yi)
    ll = _meta3_loglik(yi, vi, groups, theta, reml)
    if reml:  # metafor keeps the constant 0.5 log|X'X| = 0.5 log k
        return ll - 0.5 * (k - 1) * np.log(2 * np.pi) + 0.5 * np.log(k)
    return ll - 0.5 * k * np.log(2 * np.pi)


@pytest.mark.parametrize("case", _cases("meta3", META3))
def test_meta3(case: str) -> None:
    _, dname, method, test = case.split("|")
    dat = META3_DATA[dname]
    yi, vi, cluster = dat["yi"].to_numpy(), dat["vi"].to_numpy(), dat["cluster"].to_numpy()
    es = EffectSizeResult(yi=yi, vi=vi, measure="SMD")
    res = gd.meta3(es, cluster, method=method, hartung_knapp=test == "knha")
    ref = META3[case]
    assert res.converged
    assert res.k == int(ref["k"])
    assert res.n_clusters == int(ref["n_clusters"])
    for key, value in [
        ("est", res.estimate),
        ("se", res.se),
        ("zval", res.zval),
        ("pval", res.pval),
        ("ci_lb", res.ci_low),
        ("ci_ub", res.ci_high),
        ("sigma2_between", res.tau2_between),
        ("sigma2_within", res.tau2_within),
        ("I2_between", res.i2_between),
        ("I2_within", res.i2_within),
    ]:
        _check(case, key, value, TOL_META3, META3)
    _check(case, "QE", res.q, TOL_EXACT, META3)
    _check(case, "QEp", res.q_pval, TOL_EXACT, META3)
    # The likelihood matches metafor's at metafor's estimates, and glassdelta's optimum is at
    # least as high.
    reml = method == "REML"
    r_theta = np.array([float(ref["sigma2_between"]), float(ref["sigma2_within"])])
    r_ll = float(ref["ll"])
    _check(case, "ll", _meta3_ll(yi, vi, cluster, r_theta, reml), TOL_EXACT, META3)
    ours = np.array([res.tau2_between, res.tau2_within])
    assert _meta3_ll(yi, vi, cluster, ours, reml) >= r_ll - 1e-12 * abs(r_ll)


# ── Multivariate model ────────────────────────────────────────────────────────


def _mv_data(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    p = int(d["outcome"].max())
    studies = [g for _, g in d.sort_values(["study", "outcome"]).groupby("study")]
    yi = np.array([g["yi"].to_numpy() for g in studies])
    S = np.array([g[[f"v{j + 1}" for j in range(p)]].to_numpy() for g in studies])
    return yi, S


MVMETA_DATA = {
    name: _mv_data(d)
    for name, d in pd.read_csv(_FIXTURES / "metafor_mvmeta_data.csv").groupby("dataset")
}


def _mvmeta_ll(yi: np.ndarray, S: np.ndarray, T: np.ndarray, reml: bool) -> float:
    """metafor's logLik() for the multivariate model at the between-study covariance T."""
    k, p = yi.shape
    V_inv = np.linalg.inv(S + T)
    W = V_inv.sum(axis=0)
    r = yi - np.linalg.solve(W, np.einsum("kab,kb->a", V_inv, yi))
    ll = -0.5 * np.linalg.slogdet(S + T)[1].sum() - 0.5 * np.einsum("ka,kab,kb->", r, V_inv, r)
    if reml:  # metafor keeps the constant 0.5 log|X'X| = 0.5 p log k
        return (
            ll
            - 0.5 * (k * p - p) * np.log(2 * np.pi)
            + 0.5 * p * np.log(k)
            - 0.5 * (np.linalg.slogdet(W)[1])
        )
    return ll - 0.5 * k * p * np.log(2 * np.pi)


@pytest.mark.parametrize("case", _cases("mvmeta", MVMETA))
def test_mvmeta(case: str) -> None:
    _, dname, method = case.split("|")
    yi, S = MVMETA_DATA[dname]
    res = gd.mvmeta(yi, S, method=method)
    ref = MVMETA[case]
    p = int(ref["p"])
    assert res.converged
    assert (res.k, res.p) == (int(ref["k"]), p)
    for j in range(p):
        for key, values in [
            ("est", res.estimates),
            ("se", res.se),
            ("zval", res.zval),
            ("pval", res.pval),
            ("ci_lb", res.ci_low),
            ("ci_ub", res.ci_high),
        ]:
            _check(case, f"{key}{j + 1}", values[j], TOL_META3, MVMETA)
        for m in range(p):
            _check(case, f"T_{j + 1}_{m + 1}", res.T[j, m], TOL_META3, MVMETA)
    _check(case, "QE", res.q, TOL_EXACT, MVMETA)
    _check(case, "QEp", res.q_pval, TOL_EXACT, MVMETA)
    _check(case, "QM", res.qm, TOL_META3, MVMETA)
    _check(case, "QMp", res.qm_pval, TOL_META3, MVMETA)
    # As for meta3: the likelihood matches metafor's at metafor's T, and glassdelta's optimum is
    # at least as high.
    reml = method == "REML"
    r_T = np.array([[float(ref[f"T_{j + 1}_{m + 1}"]) for m in range(p)] for j in range(p)])
    r_ll = float(ref["ll"])
    _check(case, "ll", _mvmeta_ll(yi, S, r_T, reml), TOL_EXACT, MVMETA)
    _check(case, "ll", res.loglik, TOL_META3, MVMETA)
    assert res.loglik >= r_ll - 1e-12 * abs(r_ll)
    assert res.loglik == pytest.approx(_mvmeta_ll(yi, S, res.T, reml), rel=1e-12)


# ── Power ─────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("case", _cases("power", POWER))
def test_meta_power(case: str) -> None:
    _, _, alpha, tails, test = case.split("|")
    ref = POWER[case]
    res = gd.meta_power(
        k=int(ref["k"]),
        avg_vi=float(ref["avg_vi"]),
        mu=float(ref["mu"]),
        tau2=float(ref["tau2"]),
        alpha=float(alpha),
        two_tailed=tails == "two",
        hartung_knapp=test == "knha",
    )
    _check(case, "power", res.power, TOL_EXACT, POWER)
    _check(case, "ncp", res.ncp, TOL_EXACT, POWER)


@pytest.mark.parametrize("case", _cases("power_k", POWER))
def test_meta_power_k(case: str) -> None:
    _, sc, target, test = case.split("|")
    scenario = POWER[f"power|{sc}|0.05|two|z"]
    res = gd.meta_power(
        avg_vi=float(scenario["avg_vi"]),
        mu=float(scenario["mu"]),
        tau2=float(scenario["tau2"]),
        target_power=float(target),
        hartung_knapp=test == "knha",
    )
    assert res.k == int(POWER[case]["k"])
    _check(case, "power", res.power, TOL_EXACT, POWER)


def test_fixture_is_complete() -> None:
    assert REF["meta"]["metafor_version"]
    assert len(_cases("trimfill")) == 3 * 7 * 3 * 3
    assert len(_cases("egger")) == 3 * 7
    assert len(_cases("egger_pred")) == 3 * 5 * 5
    assert TAU2["meta"]["metafor_version"]
    assert len(_cases("tau2", TAU2)) == (6 + 3) * 6
    assert len(_cases("tau2_mods", TAU2)) == (5 + 2) * 6
    assert len(_cases("tau2_ci", TAU2)) == 6 + 3
    assert {case.split("|")[0] for case in ES} == set(_ES_ARGS)
    assert len(ES) == 35
    assert SEL["meta"]["metafor_version"]
    assert len(_cases("selmodel", SEL)) == 8 * 2
    assert PU["meta"]["puniform_version"]
    assert len(_cases("puniform", PU)) == 7 * 4
    assert RVE["meta"]["robumeta_version"]
    assert RVE["meta"]["clubSandwich_version"]
    assert len(_cases("rve", RVE)) == 14
    assert set(RVE_DATA) == {"corr", "corr_only1", "hier", "hedges", "sm", "osw"}
    assert FSN["meta"]["metafor_version"]
    assert len(_cases("fsn_rosenthal", FSN)) == len(_cases("fsn_rosenberg", FSN)) == 9 * 2
    assert len(_cases("fsn_orwin", FSN)) == 9 * 4
    assert EQUIV["meta"]["metafor_version"]
    assert len(_cases("equiv", EQUIV)) == 8 * 6 * 2 * 2
    assert PROFILE["meta"]["metafor_version"]
    assert len(_cases("profile", PROFILE)) == len(_cases("profile_fe", PROFILE)) == 8 * 2
    assert LFK["meta"]["metasens_version"]
    assert len(_cases("lfk", LFK)) == 8 + 2
    assert META["meta"]["metafor_version"]
    assert len(_cases("pool", META)) == 10 * 4 * 2 * 2
    assert NA["meta"]["metafor_version"]
    assert len(_cases("na_pool", NA)) == 4 * 2
    assert len(_cases("na_mh", NA)) == 3
    assert GOSH["meta"]["metafor_version"]
    assert len(_cases("gosh", GOSH)) == 4 * 3
    assert METAREG["meta"]["metafor_version"]
    assert len(_cases("metareg", METAREG)) == 5 * 6 * 2 * 3
    assert len(_cases("metareg_factor", METAREG)) == 2 * 2
    assert SUBGROUP["meta"]["metafor_version"]
    assert SUBGROUP["meta"]["meta_version"]
    assert len(_cases("subgroup", SUBGROUP)) == (6 + 5) * 4 * 2
    assert INFLUENCE["meta"]["metafor_version"]
    assert len(_cases("influence", INFLUENCE)) == 6 * 6 * 2
    assert RANKTEST["meta"]["metafor_version"]
    assert len(_cases("ranktest", RANKTEST)) == 10 + 1
    assert SENS["meta"]["metafor_version"]
    assert len(_cases("leave1out", SENS)) == 10 * 4 * 2
    assert len(_cases("cumul", SENS)) == 10 * 4 * 2 * 2
    assert MH["meta"]["metafor_version"]
    assert len(_cases("mh", MH)) == 4 * 3 * 5
    assert set(MH_DATA) == {"bcg", "nissen_mi", "nissen_death", "zero_ctrl"}
    assert META3["meta"]["metafor_version"]
    assert len(_cases("meta3", META3)) == 2 * 2 * 2
    assert set(META3_DATA) == {"konstantopoulos2011", "assink2016"}
    assert len(_cases("mvmeta", MVMETA)) == 4 * 2
    assert set(MVMETA_DATA) == {"berkey1998", "guide_diag", "guide_rho", "sim3"}
    assert POWER["meta"]["metapower_version"]
    assert len(_cases("power", POWER)) == 5 * 2 * 2 * 2
    assert len(_cases("power_k", POWER)) == 3 * 2 * 2


# ── Bundled datasets ──────────────────────────────────────────────────────────


def test_dat_bcg() -> None:
    expected = pd.read_csv(_FIXTURES / "metafor_dat_bcg.csv")
    pd.testing.assert_frame_equal(gd.dat_bcg(backend="pandas"), expected)
