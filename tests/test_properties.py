"""Property-based tests: invariances and bounds that must hold for any data.

The examples are generated deterministically (`derandomize=True`), so a failure is reproducible
and the suite is not flaky. The data stay in ranges where every estimator is well defined:
effects in [-3, 3] and sampling variances in [0.005, 2].
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

import glassdelta as gd
from glassdelta import EffectSizeResult
from glassdelta._pubbias import _norm_mass, _sel_ranges

PROPS = settings(max_examples=40, deadline=None, derandomize=True, database=None)

# glassdelta's own convergence warnings are legitimate outcomes for some generated data (metafor
# warns on the same data). Any other RuntimeWarning, e.g. from numpy, still fails the test.
pytestmark = [
    pytest.mark.filterwarnings(
        "ignore:The .* estimate converged to a local maximum:RuntimeWarning"
    ),
    pytest.mark.filterwarnings("ignore:Fisher scoring .* did not converge:RuntimeWarning"),
    pytest.mark.filterwarnings("ignore:The .* estimate of k0 exceeded:RuntimeWarning"),
]

METHODS = ["FE", "DL", "REML", "ML", "PM", "EB", "SJ"]
RE_METHODS = [m for m in METHODS if m != "FE"]

_effect = st.floats(-3.0, 3.0, allow_nan=False, allow_infinity=False)
_variance = st.floats(0.005, 2.0, allow_nan=False, allow_infinity=False)


@st.composite
def studies(
    draw, min_k: int = 2, max_k: int = 25, distinct_yi: bool = False, varied_vi: bool = False
) -> EffectSizeResult:
    """k studies with effects in [-3, 3] and sampling variances in [0.005, 2].

    `distinct_yi` rules out tied effects; `varied_vi` rules out all-equal sampling variances.
    """
    k = draw(st.integers(min_k, max_k))
    yi = np.array(draw(st.lists(_effect, min_size=k, max_size=k, unique=distinct_yi)))
    vi = np.array(draw(st.lists(_variance, min_size=k, max_size=k)))
    assume(not varied_vi or np.ptp(vi) > 0.0)
    return EffectSizeResult(yi=yi, vi=vi, measure="MD")


def _es(yi: np.ndarray, vi: np.ndarray) -> EffectSizeResult:
    return EffectSizeResult(yi=np.asarray(yi, float), vi=np.asarray(vi, float), measure="MD")


def _approx(x: float | None, rel: float = 1e-8, abs: float = 1e-10):  # noqa: A002
    return None if x is None else pytest.approx(x, rel=rel, abs=abs, nan_ok=True)


def _summary(m) -> dict[str, float | None]:
    return {
        "estimate": m.estimate,
        "se": m.se,
        "ci_low": m.ci_low,
        "ci_high": m.ci_high,
        "tau2": m.tau2,
        "i2": m.i2,
        "h2": m.h2,
        "q": m.q,
        "pval": m.pval,
        "pred_low": m.pred_low,
        "pred_high": m.pred_high,
        "tau2_ci_low": m.tau2_ci_low,
        "tau2_ci_high": m.tau2_ci_high,
    }


# ── meta(): invariances ───────────────────────────────────────────────────────


@pytest.mark.parametrize("hk", [False, True])
@pytest.mark.parametrize("method", METHODS)
@PROPS
@given(es=studies(), seed=st.integers(0, 2**32 - 1))
def test_meta_study_order_invariant(method, hk, es, seed):
    order = np.random.default_rng(seed).permutation(es.k)
    a = _summary(gd.meta(es, method=method, hartung_knapp=hk))
    b = _summary(gd.meta(_es(es.yi[order], es.vi[order]), method=method, hartung_knapp=hk))
    assert b == {key: _approx(value) for key, value in a.items()}


@pytest.mark.parametrize("method", METHODS)
@PROPS
@given(es=studies(), shift=st.floats(-10.0, 10.0))
def test_meta_location_equivariant(method, es, shift):
    a = gd.meta(es, method=method)
    b = gd.meta(_es(es.yi + shift, es.vi), method=method)
    assert b.estimate == pytest.approx(a.estimate + shift, rel=1e-8, abs=1e-9)
    assert b.ci_low == pytest.approx(a.ci_low + shift, rel=1e-8, abs=1e-9)
    for key in ("se", "tau2", "i2", "h2", "q"):
        assert getattr(b, key) == pytest.approx(getattr(a, key), rel=1e-7, abs=1e-9), key


@pytest.mark.parametrize("hk", [False, True])
@pytest.mark.parametrize("method", METHODS)
@PROPS
@given(es=studies(), log10_scale=st.floats(-3.0, 3.0))
def test_meta_scale_equivariant(method, hk, es, log10_scale):
    # Effects × a and variances × a²: a change of units. Nothing may depend on the units.
    a = 10.0**log10_scale
    m = gd.meta(es, method=method, hartung_knapp=hk)
    s = gd.meta(_es(a * es.yi, a**2 * es.vi), method=method, hartung_knapp=hk)
    for key in ("estimate", "se", "ci_low", "ci_high", "pred_low", "pred_high"):
        x, y = getattr(m, key), getattr(s, key)
        assert (x is None) == (y is None)
        if x is not None:
            assert y == pytest.approx(a * x, rel=1e-7, abs=1e-9 * a), key
    for key in ("tau2", "tau2_ci_low", "tau2_ci_high"):
        x, y = getattr(m, key), getattr(s, key)
        if x is not None:
            assert y == pytest.approx(a**2 * x, rel=1e-6, abs=1e-9 * a**2), key
    for key in ("i2", "h2", "q", "pval"):
        assert getattr(s, key) == pytest.approx(getattr(m, key), rel=1e-6, abs=1e-8, nan_ok=True)


@pytest.mark.parametrize("method", METHODS)
@PROPS
@given(es=studies())
def test_meta_reflection(method, es):
    a = gd.meta(es, method=method)
    b = gd.meta(_es(-es.yi, es.vi), method=method)
    assert b.estimate == pytest.approx(-a.estimate, rel=1e-9, abs=1e-12)
    assert b.ci_low == pytest.approx(-a.ci_high, rel=1e-9, abs=1e-12)
    assert b.tau2 == pytest.approx(a.tau2, rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("method", METHODS)
@PROPS
@given(
    yi=st.lists(_effect, min_size=2, max_size=25),
    v=_variance,
)
def test_meta_equal_variances_give_unweighted_mean(method, yi, v):
    yi = np.array(yi)
    m = gd.meta(_es(yi, np.full(len(yi), v)), method=method)
    assert m.estimate == pytest.approx(yi.mean(), rel=1e-10, abs=1e-12)
    np.testing.assert_allclose(m.weights, 100.0 / len(yi))


# ── meta(): bounds ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("hk", [False, True])
@pytest.mark.parametrize("method", METHODS)
@PROPS
@given(es=studies())
def test_meta_bounds(method, hk, es):
    m = gd.meta(es, method=method, hartung_knapp=hk)
    assert m.tau2 >= 0.0
    assert m.ci_low <= m.estimate <= m.ci_high
    assert es.yi.min() - 1e-12 <= m.estimate <= es.yi.max() + 1e-12
    assert 0.0 <= m.i2 <= 100.0
    assert m.q >= 0.0
    assert 0.0 <= m.q_pval <= 1.0
    if m.se == 0.0:  # Hartung-Knapp with identical effects: z = ±Inf (p 0) or 0/0, as in metafor
        assert hk
        assert np.isnan(m.pval) if m.estimate == 0.0 else m.pval == 0.0
    else:
        assert 0.0 <= m.pval <= 1.0
    assert m.weights.sum() == pytest.approx(100.0)
    if method == "FE":
        assert m.pred_low is None
        assert m.tau2_ci_low is None
    else:
        assert m.h2 >= 1.0
        # The prediction interval adds τ² to the variance, so it contains the CI.
        assert m.pred_low is not None and m.pred_high is not None
        assert m.pred_low <= m.ci_low and m.ci_high <= m.pred_high
        assert m.tau2_ci_low is not None and m.tau2_ci_high is not None
        assert 0.0 <= m.tau2_ci_low <= m.tau2_ci_high
        assert m.i2_ci_low is not None and m.i2_ci_high is not None
        assert 0.0 <= m.i2_ci_low <= m.i2_ci_high <= 100.0


@PROPS
@given(es=studies())
def test_pm_estimate_lies_in_q_profile_ci(es):
    # PM solves Q(τ²) = k − 1, which lies between the χ²(k − 1) quantiles the CI inverts.
    m = gd.meta(es, method="PM")
    assert m.tau2_ci_low is not None and m.tau2_ci_high is not None
    assert m.tau2_ci_low - 1e-8 <= m.tau2 <= m.tau2_ci_high + 1e-8


@pytest.mark.parametrize("method", RE_METHODS)
@PROPS
@given(es=studies())
def test_re_se_at_least_fe_se(method, es):
    # τ² ≥ 0 only adds variance, so the RE standard error is never below the FE one.
    assert gd.meta(es, method=method).se >= gd.meta(es, method="FE").se * (1 - 1e-12)


# ── Edge cases: k = 1, k = 2, vᵢ → 0 ──────────────────────────────────────────


@pytest.mark.parametrize("method", METHODS)
@PROPS
@given(y=_effect, v=_variance)
def test_one_study_is_that_study(method, y, v):
    m = gd.meta(_es([y], [v]), method=method)
    assert m.estimate == pytest.approx(y, rel=1e-15, abs=1e-15)
    assert m.se == pytest.approx(np.sqrt(v))
    assert (m.tau2, m.i2, m.h2) == (0.0, 0.0, 1.0)


@pytest.mark.parametrize("method", METHODS)
@PROPS
@given(es=studies(min_k=2, max_k=2))
def test_two_studies_are_finite(method, es):
    m = gd.meta(es, method=method, hartung_knapp=True)
    assert np.isfinite([m.estimate, m.ci_low, m.ci_high, m.tau2, m.i2, m.q]).all()


@pytest.mark.parametrize("method", METHODS)
@PROPS
@given(es=studies(min_k=3), log10_v=st.floats(-14.0, -8.0))
def test_near_exact_study_dominates(method, es, log10_v):
    # One study with a near-zero sampling variance: the pooled estimate tends to it.
    vi = es.vi.copy()
    vi[0] = 10.0**log10_v
    m = gd.meta(_es(es.yi, vi), method=method)
    assert np.isfinite([m.estimate, m.se, m.tau2, m.i2, m.q]).all()
    # θ̂ − y₁ = Σ wᵢ(yᵢ − y₁) / Σ wᵢ, so |θ̂ − y₁| ≤ v₁ Σ_{i>1} |yᵢ − y₁| / vᵢ under FE.
    bound = vi[0] * float(np.sum(np.abs(es.yi[1:] - es.yi[0]) / vi[1:]))
    if method == "FE":
        assert abs(m.estimate - es.yi[0]) <= bound * (1 + 1e-9) + 1e-15


# ── Selection model ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("alternative", ["greater", "less", "two.sided"])
@PROPS
@given(
    es=studies(min_k=1, max_k=10),
    mu=st.floats(-3.0, 3.0),
    tau2=st.floats(0.0, 2.0),
    cuts=st.lists(st.floats(0.001, 0.999), min_size=1, max_size=4, unique=True),
)
def test_selection_normalizer_is_one_with_unit_weights(alternative, es, mu, tau2, cuts):
    # With every weight 1, the probabilities of the p-value intervals sum to 1 for each study.
    steps = np.array(sorted(cuts) + [1.0])
    lo, hi = _sel_ranges(es.vi, steps, alternative)
    s = np.sqrt(es.vi + tau2)[:, None]
    prob = _norm_mass((lo - mu) / s, (hi - mu) / s).sum(axis=0)
    np.testing.assert_allclose(prob.sum(axis=1), 1.0, rtol=1e-12)


# ── Effect sizes: swapping the groups ─────────────────────────────────────────


_count = st.integers(0, 60)


@st.composite
def two_by_two(draw) -> pd.DataFrame:
    k = draw(st.integers(1, 8))
    rows = []
    for _ in range(k):
        ai, ci = draw(_count), draw(_count)
        bi, di = draw(st.integers(1, 60)), draw(st.integers(1, 60))
        rows.append({"ai": ai, "bi": bi, "ci": ci, "di": di})
    return pd.DataFrame(rows)


_TABLE = {"ai": "ai", "bi": "bi", "ci": "ci", "di": "di"}
_SWAPPED = {"ai": "ci", "bi": "di", "ci": "ai", "di": "bi"}


@pytest.mark.parametrize("measure", ["OR", "RR", "RD", "PETO"])
@PROPS
@given(df=two_by_two())
def test_swapping_groups_flips_sign(measure, df):
    a = gd.effect_size(df, measure=measure, **_TABLE)
    b = gd.effect_size(df, measure=measure, **_SWAPPED)
    np.testing.assert_allclose(b.yi, -a.yi, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(b.vi, a.vi, rtol=1e-12)


@PROPS
@given(df=two_by_two())
def test_swapping_outcomes_flips_log_odds_ratio(df):
    a = gd.effect_size(df, measure="OR", **_TABLE)
    b = gd.effect_size(df, measure="OR", ai="bi", bi="ai", ci="di", di="ci")
    np.testing.assert_allclose(b.yi, -a.yi, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(b.vi, a.vi, rtol=1e-12)


@st.composite
def two_groups(draw) -> pd.DataFrame:
    k = draw(st.integers(1, 8))
    pos = st.floats(0.1, 10.0)
    rows = [
        {
            "m1i": draw(_effect),
            "sd1i": draw(pos),
            "n1i": draw(st.integers(2, 200)),
            "m2i": draw(_effect),
            "sd2i": draw(pos),
            "n2i": draw(st.integers(2, 200)),
        }
        for _ in range(k)
    ]
    return pd.DataFrame(rows)


@pytest.mark.parametrize("measure", ["MD", "SMD"])
@PROPS
@given(df=two_groups())
def test_swapping_groups_flips_mean_difference(measure, df):
    cols = {c: c for c in ("m1i", "sd1i", "n1i", "m2i", "sd2i", "n2i")}
    swapped = {
        "m1i": "m2i",
        "sd1i": "sd2i",
        "n1i": "n2i",
        "m2i": "m1i",
        "sd2i": "sd1i",
        "n2i": "n1i",
    }
    a = gd.effect_size(df, measure=measure, **cols)
    b = gd.effect_size(df, measure=measure, **swapped)
    np.testing.assert_allclose(b.yi, -a.yi, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(b.vi, a.vi, rtol=1e-12)


@pytest.mark.parametrize("measure", ["PLO", "PRAW", "PFT"])
@PROPS
@given(
    xn=st.lists(
        st.integers(1, 200).flatmap(lambda n: st.tuples(st.integers(0, n), st.just(n))),
        min_size=1,
        max_size=8,
    )
)
def test_complementary_proportion(measure, xn):
    # The proportion of non-events: −logit p, 1 − p, and π/2 − the Freeman-Tukey arcsine.
    df = pd.DataFrame({"xi": [x for x, _ in xn], "ni": [n for _, n in xn]})
    df["yi_c"] = df["ni"] - df["xi"]
    a = gd.effect_size(df, measure=measure, xi="xi", ni="ni")
    b = gd.effect_size(df, measure=measure, xi="yi_c", ni="ni")
    expected = {"PLO": -a.yi, "PRAW": 1.0 - a.yi, "PFT": np.pi / 2 - a.yi}[measure]
    np.testing.assert_allclose(b.yi, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(b.vi, a.vi, rtol=1e-12)


# ── Publication bias ──────────────────────────────────────────────────────────


def _permuted(es: EffectSizeResult, seed: int) -> tuple[np.ndarray, EffectSizeResult]:
    order = np.random.default_rng(seed).permutation(es.k)
    return order, _es(es.yi[order], es.vi[order])


def _reflected(es: EffectSizeResult) -> EffectSizeResult:
    return _es(-es.yi, es.vi)


def _try(fn, *args, **kwargs):
    """`fn(*args, **kwargs)`, or the type of the documented error it raises."""
    try:
        return fn(*args, **kwargs)
    except (ValueError, RuntimeError) as err:
        return type(err)


@pytest.mark.parametrize("model", ["lm", "rma"])
@PROPS
@given(es=studies(min_k=3, varied_vi=True), seed=st.integers(0, 2**32 - 1))
def test_egger_order_invariant_and_reflects(model, es, seed):
    # Equal effects fit exactly, which leaves only rounding error to test.
    assume(np.ptp(es.yi) > 0.0)
    a = gd.egger_test(es, model=model)
    b = gd.egger_test(_permuted(es, seed)[1], model=model)
    c = gd.egger_test(_reflected(es), model=model)
    assert b.bias == pytest.approx(a.bias, rel=1e-7, abs=1e-9)
    assert b.pval == pytest.approx(a.pval, rel=1e-7, abs=1e-9)
    assert c.bias == pytest.approx(-a.bias, rel=1e-7, abs=1e-9)
    assert c.limit_estimate == pytest.approx(-a.limit_estimate, rel=1e-7, abs=1e-9)
    assert c.pval == pytest.approx(a.pval, rel=1e-7, abs=1e-9)


@PROPS
@given(es=studies(min_k=3), seed=st.integers(0, 2**32 - 1))
def test_begg_order_invariant_and_reflects(es, seed):
    # τ is NaN when all effects (or all variances) are equal, as in metafor.
    a = gd.begg_test(es)
    b = gd.begg_test(_permuted(es, seed)[1])
    c = gd.begg_test(_reflected(es))
    assert b.tau == pytest.approx(a.tau, abs=1e-12, nan_ok=True)
    assert b.pval == pytest.approx(a.pval, nan_ok=True)
    assert c.tau == pytest.approx(-a.tau, abs=1e-12, nan_ok=True)
    assert c.pval == pytest.approx(a.pval, nan_ok=True)


# With tied effects (and unequal variances) trimfill depends on the input order, as in metafor.
@pytest.mark.parametrize("estimator", ["L0", "R0", "Q0"])
@PROPS
@given(es=studies(min_k=3, distinct_yi=True, varied_vi=True), seed=st.integers(0, 2**32 - 1))
def test_trimfill_order_invariant(estimator, es, seed):
    a = _try(gd.trimfill, gd.meta(es), estimator=estimator)
    pes = _permuted(es, seed)[1]
    b = _try(gd.trimfill, gd.meta(pes), estimator=estimator)
    if isinstance(a, type):  # e.g. Q0 undefined for these data
        assert b is a
        return
    assert not isinstance(b, type)
    assert (b.k0, b.side) == (a.k0, a.side)
    assert b.adjusted.estimate == pytest.approx(a.adjusted.estimate, rel=1e-7, abs=1e-9)


@pytest.mark.parametrize("estimator", ["L0", "R0", "Q0"])
@PROPS
@given(es=studies(min_k=3, distinct_yi=True))
def test_trimfill_reflection(estimator, es):
    # Mirroring the effects mirrors the funnel plot: the same studies are imputed on the other side.
    a = _try(gd.trimfill, gd.meta(es), side="left", estimator=estimator)
    res = _reflected(es)
    b = _try(gd.trimfill, gd.meta(res), side="right", estimator=estimator)
    if isinstance(a, type):
        assert b is a
        return
    assert not isinstance(b, type)
    assert b.k0 == a.k0
    assert b.adjusted.estimate == pytest.approx(-a.adjusted.estimate, rel=1e-7, abs=1e-9)
    np.testing.assert_allclose(np.sort(b.filled_yi), np.sort(-a.filled_yi), rtol=1e-7, atol=1e-9)


@PROPS
@given(es=studies(min_k=3), seed=st.integers(0, 2**32 - 1))
def test_failsafe_order_invariant(es, seed):
    pes = _permuted(es, seed)[1]
    a, b = gd.failsafe(gd.meta(es)), gd.failsafe(gd.meta(pes))
    assert (b.n_rosenthal, b.n_orwin, b.n_rosenberg) == (a.n_rosenthal, a.n_orwin, a.n_rosenberg)


# With tied effects the LFK index depends on the input order, as in metasens (see `doi()`). It is
# not exactly antisymmetric under y → −y either: the percentiles (mᵢ − 0.5)/Σn are not.
@PROPS
@given(es=studies(min_k=3, distinct_yi=True), seed=st.integers(0, 2**32 - 1))
def test_lfk_order_invariant(es, seed):
    lfk = gd.doi(es).lfk
    assert gd.doi(_permuted(es, seed)[1]).lfk == pytest.approx(lfk, rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("method", ["P", "LNP"])
@PROPS
@given(es=studies(min_k=3), seed=st.integers(0, 2**32 - 1))
def test_puniform_order_invariant_and_reflects(method, es, seed):
    m = gd.meta(es)
    try:
        a = gd.puniform(m, side="right", method=method)
    except ValueError:  # no significant studies on that side
        with pytest.raises(ValueError):
            gd.puniform(gd.meta(_reflected(es)), side="left", method=method)
        return
    pes = _permuted(es, seed)[1]
    b = gd.puniform(gd.meta(pes), side="right", method=method)
    res = _reflected(es)
    c = gd.puniform(gd.meta(res), side="left", method=method)
    assert b.k_sig == c.k_sig == a.k_sig
    assert b.estimate == pytest.approx(a.estimate, rel=1e-6, abs=1e-8)
    assert c.estimate == pytest.approx(-a.estimate, rel=1e-6, abs=1e-8)


# ── Meta-regression, subgroups, sequential and influence analyses ─────────────


@st.composite
def studies_with_moderator(draw) -> tuple[EffectSizeResult, np.ndarray]:
    es = draw(studies(min_k=4))
    x = draw(st.lists(st.floats(-5.0, 5.0), min_size=es.k, max_size=es.k, unique=True))
    return es, np.array(x)


@pytest.mark.parametrize("method", ["FE", "DL", "REML", "ML", "PM"])
@PROPS
@given(data=studies_with_moderator(), shift=st.floats(-10.0, 10.0), seed=st.integers(0, 2**32 - 1))
def test_metareg_invariances(method, data, shift, seed):
    es, x = data
    m = gd.meta(es, method=method)
    a = gd.metareg(m, x)
    # Shifting the moderator changes only the intercept, by −slope · shift.
    b = gd.metareg(m, x + shift)
    assert b.coef["x"] == pytest.approx(a.coef["x"], rel=1e-6, abs=1e-8)
    assert b.coef["intercept"] == pytest.approx(
        a.coef["intercept"] - a.coef["x"] * shift, rel=1e-6, abs=1e-7
    )
    assert b.tau2 == pytest.approx(a.tau2, rel=1e-6, abs=1e-9)
    assert b.q_model == pytest.approx(a.q_model, rel=1e-6, abs=1e-8)
    # And the order of the studies does not matter.
    order, pes = _permuted(es, seed)
    c = gd.metareg(gd.meta(pes, method=method), x[order])
    assert c.coef == {key: pytest.approx(v, rel=1e-7, abs=1e-9) for key, v in a.coef.items()}
    assert c.tau2 == pytest.approx(a.tau2, rel=1e-7, abs=1e-10)


@pytest.mark.parametrize("hk", [False, True])
@pytest.mark.parametrize("method", METHODS)
@PROPS
@given(es=studies())
def test_cumulative_ends_at_full_model(method, hk, es):
    m = gd.meta(es, method=method, hartung_knapp=hk)
    cum = gd.cumulative(m)
    assert cum.estimates[-1] == pytest.approx(m.estimate, rel=1e-9, abs=1e-12)
    assert cum.ci_lows[-1] == pytest.approx(m.ci_low, rel=1e-9, abs=1e-12)
    assert cum.tau2s[-1] == pytest.approx(m.tau2, rel=1e-9, abs=1e-12)
    assert cum.estimates[0] == pytest.approx(es.yi[0], rel=1e-12, abs=1e-15)


@pytest.mark.parametrize("method", METHODS)
@PROPS
@given(es=studies(min_k=4), split=st.lists(st.booleans(), min_size=25, max_size=25))
def test_subgroups_are_separate_fits(method, es, split):
    # Each subgroup is meta() on its own studies (separate τ², as in metafor), whatever the order.
    groups = np.where(np.array(split[: es.k]), "b", "a")
    assume(2 <= np.sum(groups == "b") <= es.k - 2)
    sub = gd.subgroup(gd.meta(es, method=method), list(groups))
    for g in ("a", "b"):
        alone = gd.meta(_es(es.yi[groups == g], es.vi[groups == g]), method=method)
        assert sub.results[g].estimate == pytest.approx(alone.estimate, rel=1e-9, abs=1e-12)
        assert sub.results[g].tau2 == pytest.approx(alone.tau2, rel=1e-9, abs=1e-12)
    order = np.argsort(groups, kind="stable")[::-1]
    pes = _es(es.yi[order], es.vi[order])
    flipped = gd.subgroup(gd.meta(pes, method=method), list(groups[order]))
    assert flipped.q_between == pytest.approx(sub.q_between, rel=1e-8, abs=1e-10)


@pytest.mark.parametrize("method", ["DL", "REML"])
@PROPS
@given(es=studies(min_k=3), seed=st.integers(0, 2**32 - 1))
def test_per_study_diagnostics_follow_the_studies(method, es, seed):
    # Leave-one-out, influence and Baujat results belong to studies, not to positions.
    order, pes = _permuted(es, seed)
    m, pm = gd.meta(es, method=method), gd.meta(pes, method=method)
    a, b = gd.loo(m), gd.loo(pm)
    np.testing.assert_allclose(b.estimates, a.estimates[order], rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(b.tau2s, a.tau2s[order], rtol=1e-6, atol=1e-9)
    ia, ib = gd.influence(m), gd.influence(pm)
    for key in ("hat", "weight", "rstudent", "cook_d", "tau2_del"):
        np.testing.assert_allclose(
            getattr(ib, key), getattr(ia, key)[order], rtol=1e-6, atol=1e-9, err_msg=key
        )
    ba, bb = gd.baujat(m), gd.baujat(pm)
    np.testing.assert_allclose(bb.heterogeneity, ba.heterogeneity[order], rtol=1e-7, atol=1e-10)
    np.testing.assert_allclose(bb.influence, ba.influence[order], rtol=1e-7, atol=1e-10)


# ── Dependent effects ─────────────────────────────────────────────────────────


@PROPS
@given(es=studies(min_k=3, max_k=15))
def test_meta3_with_singleton_clusters_is_meta(es):
    # One effect per cluster: only the sum of the two variance components is identified, and the
    # model is the two-level random-effects model.
    m3 = gd.meta3(es, np.arange(es.k))
    m = gd.meta(es, method="REML")
    assert m3.estimate == pytest.approx(m.estimate, rel=1e-6, abs=1e-6)
    assert m3.tau2_within + m3.tau2_between == pytest.approx(m.tau2, rel=1e-5, abs=1e-6)


@st.composite
def clustered(draw) -> tuple[EffectSizeResult, np.ndarray]:
    sizes = draw(st.lists(st.integers(1, 4), min_size=3, max_size=8))
    cluster = np.repeat(np.arange(len(sizes)), sizes)
    es = draw(studies(min_k=len(cluster), max_k=len(cluster)))
    return es, cluster


@pytest.mark.parametrize("model", ["CORR", "HIER"])
@PROPS
@given(data=clustered(), seed=st.integers(0, 2**32 - 1))
def test_rve_order_invariant(model, data, seed):
    es, cluster = data
    assume(model == "CORR" or np.bincount(cluster).max() > 1)  # HIER needs a repeated cluster
    a = gd.rve(es, cluster, model=model)
    order, pes = _permuted(es, seed)
    b = gd.rve(pes, cluster[order], model=model)
    np.testing.assert_allclose(b.coef, a.coef, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(b.se, a.se, rtol=1e-7, atol=1e-10)
    assert b.tau2 == pytest.approx(a.tau2, rel=1e-8, abs=1e-12)


@PROPS
@given(data=clustered(), seed=st.integers(0, 2**32 - 1))
def test_meta3_order_invariant(data, seed):
    es, cluster = data
    a = gd.meta3(es, cluster)
    order, pes = _permuted(es, seed)
    b = gd.meta3(pes, cluster[order])
    assert b.estimate == pytest.approx(a.estimate, rel=1e-6, abs=1e-7)
    assert b.tau2_within == pytest.approx(a.tau2_within, rel=1e-5, abs=1e-7)
    assert b.tau2_between == pytest.approx(a.tau2_between, rel=1e-5, abs=1e-7)


@st.composite
def bivariate(draw) -> tuple[np.ndarray, np.ndarray]:
    k = draw(st.integers(3, 10))
    yi = np.array(draw(st.lists(st.tuples(_effect, _effect), min_size=k, max_size=k)))
    S = np.empty((k, 2, 2))
    for i in range(k):
        v1, v2 = draw(_variance), draw(_variance)
        r = draw(st.floats(-0.9, 0.9))
        S[i] = [[v1, r * np.sqrt(v1 * v2)], [r * np.sqrt(v1 * v2), v2]]
    return yi, S


@pytest.mark.parametrize("method", ["REML", "ML"])
@PROPS
@given(data=bivariate(), seed=st.integers(0, 2**32 - 1))
def test_mvmeta_order_invariant_and_reflects(method, data, seed):
    yi, S = data
    a = gd.mvmeta(yi, S, method=method)
    order = np.random.default_rng(seed).permutation(len(yi))
    b = gd.mvmeta(yi[order], S[order], method=method)
    assert b.loglik == pytest.approx(a.loglik, rel=1e-9, abs=1e-9)
    np.testing.assert_allclose(b.estimates, a.estimates, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(b.T, a.T, rtol=1e-4, atol=1e-6)
    # Negating both outcomes leaves every covariance unchanged.
    c = gd.mvmeta(-yi, S, method=method)
    assert c.loglik == pytest.approx(a.loglik, rel=1e-9, abs=1e-9)
    np.testing.assert_allclose(c.estimates, -a.estimates, rtol=1e-5, atol=1e-6)


# ── Mantel-Haenszel ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("measure", ["OR", "RR", "RD"])
@PROPS
@given(df=two_by_two(), seed=st.integers(0, 2**32 - 1))
def test_mh_order_invariant_and_group_swap(measure, df, seed):
    # With no events in any study the OR and RR are NaN, as in metafor.
    a = gd.meta_mh(df, measure=measure, **_TABLE)
    order = np.random.default_rng(seed).permutation(len(df))
    b = gd.meta_mh(df.iloc[order].reset_index(drop=True), measure=measure, **_TABLE)
    c = gd.meta_mh(df, measure=measure, **_SWAPPED)
    assert b.estimate == pytest.approx(a.estimate, rel=1e-9, abs=1e-12, nan_ok=True)
    assert b.q == pytest.approx(a.q, rel=1e-9, abs=1e-12, nan_ok=True)
    assert c.estimate == pytest.approx(-a.estimate, rel=1e-9, abs=1e-12, nan_ok=True)
    assert c.se == pytest.approx(a.se, rel=1e-9, nan_ok=True)
    assert c.q == pytest.approx(a.q, rel=1e-9, abs=1e-12, nan_ok=True)
