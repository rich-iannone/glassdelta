"""Input validation in `effect_size()` and the omission of studies with a NaN yi or vi.

metafor's `escalc()` stops on impossible inputs and gives NA where an effect or variance is
undefined; its models then drop the studies with a missing yi or vi (`na.action = "na.omit"`).
The values are checked against R in tests/test_rparity.py (`metafor_na.csv` and the
`COR|small`/`ZCOR|small` cases of `metafor_es.csv`).
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest

import glassdelta as gd
from glassdelta._effect_sizes import EffectSizeResult

_LABELS = ["A", "B", "C", "D", "E", "F", "G", "H"]
_YI = np.array([0.10, 0.32, np.nan, 0.51, 0.22, 0.40, -0.08, 0.27])
_VI = np.array([0.020, 0.031, 0.040, 0.052, 0.018, np.nan, 0.060, 0.025])
_KEEP = ~(np.isnan(_YI) | np.isnan(_VI))
_OMITTED = "2 studies with a NaN yi or vi omitted"


def _with_nan(**kwargs: Any) -> EffectSizeResult:
    return EffectSizeResult(yi=_YI.copy(), vi=_VI.copy(), measure="MD", labels=_LABELS, **kwargs)


def _complete() -> EffectSizeResult:
    return EffectSizeResult(
        yi=_YI[_KEEP],
        vi=_VI[_KEEP],
        measure="MD",
        labels=[lab for lab, keep in zip(_LABELS, _KEEP, strict=True) if keep],
    )


def _es(measure: str, labels: list[str] | None = None, cc: float | None = 0.5, **cols: Any):
    data = pd.DataFrame(cols)
    kwargs: dict[str, Any] = {key: key for key in cols}
    if labels is not None:
        data["study"] = labels
        kwargs["labels"] = "study"
    return gd.effect_size(data, measure=measure, cc=cc, **kwargs)


# ── effect_size(): impossible inputs ──────────────────────────────────────────


@pytest.mark.parametrize(
    ("measure", "cols", "message"),
    [
        ("OR", {"ai": [3, -1], "bi": [10, 9], "ci": [4, 5], "di": [9, 8]}, "counts are negative"),
        ("IRR", {"x1i": [3, 2], "t1i": [10, 9], "x2i": [4, -5], "t2i": [9, 8]}, "counts"),
        (
            "SMD",
            {
                "m1i": [1, 2],
                "sd1i": [1, -1],
                "n1i": [10, 9],
                "m2i": [0, 1],
                "sd2i": [1, 1],
                "n2i": [9, 8],
            },
            "standard deviations are negative",
        ),
        ("MN", {"mi": [1.0, 2.0], "sdi": [0.2, -0.1], "ni": [10, 10]}, "deviations are negative"),
        ("IRR", {"x1i": [3, 2], "t1i": [10, 0], "x2i": [4, 5], "t2i": [9, 8]}, "person-times"),
        (
            "MD",
            {
                "m1i": [1, 2],
                "sd1i": [1, 1],
                "n1i": [10, 0],
                "m2i": [0, 1],
                "sd2i": [1, 1],
                "n2i": [9, 8],
            },
            "group sizes are <= 0",
        ),
        ("PLO", {"xi": [3, 0], "ni": [10, 0]}, "group sizes are <= 0"),
        ("COR", {"ri": [0.3, 0.2], "ni": [10, 0]}, "sample sizes are <= 0"),
        ("PRAW", {"xi": [3, 12], "ni": [10, 11]}, "larger than the corresponding group sizes"),
        ("ZCOR", {"ri": [0.3, -1.2], "ni": [10, 20]}, "correlations are > 1 or < -1"),
    ],
)
def test_impossible_inputs_raise(measure: str, cols: dict[str, list[float]], message: str) -> None:
    with pytest.raises(ValueError, match=f"{message}.*: Study 2\\.$"):
        _es(measure, **cols)


def test_impossible_inputs_name_labelled_studies() -> None:
    with pytest.raises(ValueError, match=r"counts are negative: Lee, Kim\.$"):
        _es(
            "OR",
            labels=["Park", "Lee", "Kim"],
            ai=[3, -1, 2],
            bi=[10, 9, 8],
            ci=[4, 5, -6],
            di=[9, 8, 7],
        )


def test_missing_labels_raise() -> None:
    data = pd.DataFrame({"ri": [0.3, 0.2], "ni": [10, 20], "study": ["A", None]})
    with pytest.raises(ValueError, match="`labels` column 'study' has missing values"):
        gd.effect_size(data, measure="COR", ri="ri", ni="ni", labels="study")


# ── effect_size(): undefined values ───────────────────────────────────────────


def test_nan_inputs_are_silent() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        es = _es("OR", ai=[3, np.nan], bi=[10, 9], ci=[4, 5], di=[9, 8])
    assert np.isnan(es.yi[1]) and np.isnan(es.vi[1])
    assert np.isfinite(es.yi[0]) and np.isfinite(es.vi[0])


@pytest.mark.parametrize("measure", ["COR", "ZCOR"])
def test_correlation_with_few_studies_has_nan_variance(measure: str) -> None:
    with pytest.warns(UserWarning, match=r"ni <= 3, so vi is NaN: B, C\.$"):
        es = _es(measure, labels=["A", "B", "C"], ri=[0.3, 0.5, 0.2], ni=[20, 3, 2])
    assert np.isnan(es.vi[1:]).all()
    assert np.isfinite(es.yi).all()
    assert es.vi[0] > 0


def test_infinite_values_become_nan() -> None:
    # ZCOR of r = 1 is infinite; escalc() recodes both yi and vi to NA.
    with pytest.warns(UserWarning, match=r"Undefined or infinite yi or vi, set to NaN.*: Study 2"):
        es = _es("ZCOR", ri=[0.3, 1.0], ni=[20, 30])
    assert np.isnan(es.yi[1]) and np.isnan(es.vi[1])


def test_undefined_values_become_nan() -> None:
    # The log of a negative ratio of means.
    with pytest.warns(UserWarning, match="Undefined or infinite"):
        es = _es(
            "ROM",
            m1i=[5.0, -2.0],
            m2i=[4.0, 3.0],
            sd1i=[1.0, 1.0],
            sd2i=[1.0, 1.0],
            n1i=[10, 10],
            n2i=[10, 10],
        )
    assert np.isnan(es.yi[1])
    assert np.isfinite(es.yi[0])


@pytest.mark.parametrize(
    ("measure", "cols", "cc"),
    [
        ("PRAW", {"xi": [3, 0], "ni": [10, 12]}, None),  # p = 0 without a correction
        ("MN", {"mi": [1.0, 2.0], "sdi": [0.2, 0.0], "ni": [10, 10]}, 0.5),
    ],
)
def test_zero_variance_warns(measure: str, cols: dict[str, list[float]], cc: float | None) -> None:
    with pytest.warns(UserWarning, match=r"Zero or negative sampling variances.*: Study 2\.$"):
        es = _es(measure, cc=cc, **cols)
    assert es.vi[1] == 0


def test_empty_group_warns() -> None:
    with pytest.warns(UserWarning, match=r"Empty groups .*: Study 2\.$"):
        es = _es("OR", ai=[3, 0], bi=[10, 0], ci=[4, 5], di=[9, 8])
    assert np.isfinite(es.yi).all()


def test_empty_group_silent_without_correction() -> None:
    # Without a correction the effect is NaN, and the undefined-value warning covers it.
    with pytest.warns(UserWarning) as record:
        es = _es("OR", cc=None, ai=[3, 0], bi=[10, 0], ci=[4, 5], di=[9, 8])
    assert np.isnan(es.yi[1])
    assert not any("Empty groups" in str(w.message) for w in record)


# ── EffectSizeResult ──────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"yi": [0.1, 0.2], "vi": [0.1]}, "`yi` and `vi` must be 1-D arrays of the same length"),
        ({"yi": [[0.1, 0.2]], "vi": [[0.1, 0.1]]}, "must be 1-D"),
        ({"yi": [0.1, 0.2], "vi": [0.1, 0.1], "labels": ["A"]}, "one entry per study"),
        ({"yi": [0.1, 0.2], "vi": [0.1, 0.1], "ni": [10, 20, 30]}, "`ni` must have one value"),
    ],
)
def test_result_shapes_validated(kwargs: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        EffectSizeResult(measure="MD", **kwargs)


def test_repr_ignores_nan() -> None:
    assert "yi_mean=0.2000" in repr(
        EffectSizeResult(yi=[0.1, np.nan, 0.3], vi=[1, 1, 1], measure="MD")
    )
    assert "yi_mean=nan" in repr(EffectSizeResult(yi=[np.nan], vi=[1.0], measure="MD"))


# ── meta() and the other functions that take only `es` ────────────────────────


@pytest.mark.parametrize("method", ["FE", "DL", "REML"])
def test_meta_omits_with_warning(method: str) -> None:
    with pytest.warns(UserWarning, match=f"{_OMITTED} from meta\\(\\): C, F\\.$"):
        m = gd.meta(_with_nan(), method=method)
    ref = gd.meta(_complete(), method=method)
    assert m.k == ref.k == 6
    assert m.estimate == ref.estimate
    assert m.se == ref.se
    assert m.tau2 == ref.tau2


def test_meta_omission_names_unlabelled_studies() -> None:
    es = EffectSizeResult(yi=[0.1, np.nan, 0.3], vi=[0.1, 0.1, 0.1], measure="MD")
    with pytest.warns(UserWarning, match=r"1 study with a NaN yi or vi omitted .*: Study 2\.$"):
        m = gd.meta(es)
    assert m.k == 2


@pytest.mark.parametrize(
    ("yi", "vi", "message"),
    [
        ([np.nan, np.nan], [0.1, 0.1], "all are NaN"),
        ([0.1, np.inf], [0.1, 0.1], "needs finite effect sizes"),
        ([0.1, 0.2], [0.1, -np.inf], "needs finite effect sizes"),
        ([0.1, 0.2], [0.1, 0.0], "needs positive sampling variances"),
    ],
)
def test_meta_rejects_unusable_data(yi: list[float], vi: list[float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        gd.meta(EffectSizeResult(yi=yi, vi=vi, measure="MD"))


def test_egger_omits_nan_and_ni() -> None:
    ni = np.array([40, 52, 30, 61, 80, 25, 33, 70])
    with pytest.warns(UserWarning, match=f"{_OMITTED} from egger_test"):
        eg = gd.egger_test(_with_nan(), predictor="ni", ni=ni)
    ref = gd.egger_test(_complete(), predictor="ni", ni=ni[_KEEP])
    assert eg.stat == pytest.approx(ref.stat, rel=1e-12)
    # A full-length `ni` from the result's es, through the method, which omits silently.
    with pytest.warns(UserWarning, match=_OMITTED):
        m = gd.meta(_with_nan(ni=ni))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        eg_m = m.egger_test(predictor="ni")
        # A given `ni` may have one value per study or per complete study.
        eg_full = m.egger_test(predictor="ni", ni=ni)
        eg_kept = m.egger_test(predictor="ni", ni=ni[_KEEP])
    for e in (eg_m, eg_full, eg_kept):
        assert e.stat == pytest.approx(ref.stat, rel=1e-12)


def test_begg_omits_with_warning() -> None:
    with pytest.warns(UserWarning, match=f"{_OMITTED} from begg_test"):
        bg = gd.begg_test(_with_nan())
    assert bg.tau == gd.begg_test(_complete()).tau


def test_meta3_omits_cluster_rows() -> None:
    cluster = [1, 1, 2, 2, 3, 3, 4, 4]
    with pytest.warns(UserWarning, match=f"{_OMITTED} from meta3"):
        fit = gd.meta3(_with_nan(), cluster)
    ref = gd.meta3(_complete(), [c for c, keep in zip(cluster, _KEEP, strict=True) if keep])
    assert fit.k == 6
    assert fit.estimate == pytest.approx(ref.estimate, rel=1e-12)


# ── Functions that take a fitted result ───────────────────────────────────────


def _fit() -> gd.MetaResult:
    with pytest.warns(UserWarning, match=_OMITTED):
        return gd.meta(_with_nan())


def test_result_keeps_the_complete_studies() -> None:
    m = _fit()
    assert m.es.labels == ["A", "B", "D", "E", "G", "H"]
    np.testing.assert_array_equal(m.es.yi, _YI[_KEEP])
    np.testing.assert_array_equal(m._keep, _KEEP)
    es = _complete()
    m = gd.meta(es)
    assert m.es is es and m._keep is None


def test_result_functions_omit_silently() -> None:
    m = _fit()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lo = gd.loo(m)
        inf = gd.influence(m)
        bj = gd.baujat(m)
        gd.trimfill(m)
        gd.failsafe(m)
        gd.doi(m)
        gd.profile_ci(m)
        gd.gosh(m, max_subsets=50)
    assert lo.labels == inf.labels == bj.labels == ["A", "B", "D", "E", "G", "H"]
    ref = gd.loo(gd.meta(_complete()))
    np.testing.assert_array_equal(lo.estimates, ref.estimates)


@pytest.mark.parametrize("fn", ["doi", "failsafe"])
def test_es_or_result_functions_warn_only_for_es(fn: str) -> None:
    func = getattr(gd, fn)
    with pytest.warns(UserWarning, match=f"{_OMITTED} from {fn}\\(\\): C, F\\.$"):
        from_es = func(_with_nan())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        from_result = func(_fit_quietly())
    assert repr(from_es) == repr(func(_complete()))
    assert from_result.k == from_es.k == 6


def _fit_quietly() -> gd.MetaResult:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return gd.meta(_with_nan())


@pytest.mark.parametrize("complete_length", [False, True])
def test_subgroup_drops_group_rows(complete_length: bool) -> None:
    groups = ["x", "x", "y", "y", "x", "y", "y", "x"]
    kept = [g for g, keep in zip(groups, _KEEP, strict=True) if keep]
    sg = gd.subgroup(_fit(), kept if complete_length else groups)
    ref = gd.subgroup(gd.meta(_complete()), kept)
    assert sg.groups == kept
    assert sg.results["x"].k == ref.results["x"].k == 4
    assert sg.q_between == ref.q_between


@pytest.mark.parametrize("complete_length", [False, True])
def test_metareg_drops_moderator_rows(complete_length: bool) -> None:
    # Level "z" appears only in an omitted study, so it must not become a column of zeros.
    region = ["x", "x", "z", "y", "x", "y", "y", "x"]
    dose = np.arange(8.0)
    kept = {"region": [r for r, k in zip(region, _KEEP, strict=True) if k], "dose": dose[_KEEP]}
    m = _fit()
    reg = gd.metareg(m, kept if complete_length else {"region": region, "dose": dose})
    ref = gd.metareg(gd.meta(_complete()), kept)
    assert reg.original is m
    assert reg.predictor_names == ref.predictor_names
    assert not any("z" in name for name in reg.predictor_names)
    assert reg.coef == pytest.approx(ref.coef, rel=1e-12)


def test_cumulative_order_refers_to_all_or_complete_studies() -> None:
    order = [7, 2, 0, 5, 1, 3, 6, 4]  # studies 2 and 5 are omitted
    cu = gd.cumulative(_fit(), order=order)
    assert cu.labels == ["H", "A", "B", "D", "G", "E"]
    # The same order, by position among the complete studies.
    cu = gd.cumulative(_fit(), order=[5, 0, 1, 2, 4, 3])
    assert cu.labels == ["H", "A", "B", "D", "G", "E"]
    with pytest.raises(ValueError, match=r"or of range\(8\) for all studies"):
        gd.cumulative(_fit(), order=[0, 1, 2])


def test_plots_accept_nan_studies() -> None:
    m = _fit()
    groups = ["x", "x", "y", "y", "x", "y", "y", "x"]
    sg = gd.subgroup(m, groups)
    reg = gd.metareg(m, {"dose": np.arange(8.0)})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m.forest()
        m.funnel()
        gd.radial_plot(m)
        gd.grouped_forest_plot(sg)
        gd.trimfill(m).plot()
        gd.bubble_plot(reg)
        gd.residual_plot(reg)
        gd.qq_plot(reg)


# ── meta_mh() ─────────────────────────────────────────────────────────────────

_TABLE = pd.DataFrame(
    {
        "ai": [4.0, 6, 3, 62, 33, np.nan],
        "bi": [119.0, 300, 228, 13536, 5036, 1361],
        "ci": [11.0, 29, 11, 248, 47, 372],
        "di": [128.0, 274, 209, 12619, 5761, 1079],
        "study": ["P", "Q", "R", "S", "T", "U"],
    }
)


def test_meta_mh_omits_nan_counts() -> None:
    cols = {"ai": "ai", "bi": "bi", "ci": "ci", "di": "di"}
    with pytest.warns(UserWarning, match=r"1 study with NaN counts omitted from meta_mh\(\): U\.$"):
        res = gd.meta_mh(_TABLE, labels="study", **cols)
    ref = gd.meta_mh(_TABLE.iloc[:5], labels="study", **cols)
    assert res.k == ref.k == 5
    assert res.estimate == ref.estimate
    assert res.q == ref.q
    all_nan = _TABLE.assign(ai=np.nan)
    with (
        pytest.raises(ValueError, match="at least one study without NaN counts"),
        pytest.warns(UserWarning),
    ):
        gd.meta_mh(all_nan, **cols)
