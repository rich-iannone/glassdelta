"""The shared result interface: data frames, dictionaries, JSON, summaries and notebook display."""

from __future__ import annotations

import inspect
import json
import math
import sys
import warnings
from collections.abc import Callable
from html import escape
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

import glassdelta as gd
from glassdelta import Result, Summary
from glassdelta._result import _column, _finite, _jsonable

BCG = pd.DataFrame(
    {
        "tpos": [4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27],
        "tneg": [119, 300, 228, 13536, 5036, 1361, 2537, 87886, 7470, 1699, 50448, 2493, 16886],
        "cpos": [11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29],
        "cneg": [128, 274, 209, 12619, 5761, 1079, 619, 87892, 7232, 1600, 27197, 2338, 17825],
        "ablat": [44, 55, 42, 52, 13, 44, 19, 13, 27, 42, 18, 33, 33],
    }
)
_COUNTS = {"ai": "tpos", "bi": "tneg", "ci": "cpos", "di": "cneg"}
_GROUPS = ["north" if lat > 30 else "south" for lat in BCG["ablat"]]
_CLUSTER = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6]


def _es(data: Any = BCG) -> gd.EffectSizeResult:
    return gd.effect_size(data, measure="OR", **_COUNTS)


def _meta(data: Any = BCG) -> gd.MetaResult:
    return gd.meta(_es(data))


def _mv() -> tuple[np.ndarray, list[np.ndarray]]:
    rng = np.random.default_rng(23)
    yi = rng.normal(0.3, 0.2, size=(10, 2))
    return yi, [np.diag(rng.uniform(0.02, 0.05, size=2)) for _ in range(10)]


# (how to build the result from a frame of BCG, its to_dataframe() columns, its number of rows)
_RESULTS: dict[str, tuple[Callable[[Any], Result], list[str], int]] = {
    "EffectSizeResult": (_es, ["label", "yi", "vi", "sei", "ni"], 13),
    "MetaResult": (
        _meta,
        [
            "estimate", "se", "zval", "pval", "ci_low", "ci_high", "pred_low", "pred_high",
            "tau2", "tau2_ci_low", "tau2_ci_high", "i2", "i2_ci_low", "i2_ci_high", "h2", "q",
            "q_df", "q_pval", "k", "method", "measure", "conf_level", "hartung_knapp", "pi_type",
        ],
        1,
    ),
    "EggerResult": (
        lambda d: gd.egger_test(_es(d)),
        [
            "bias", "se", "stat", "df", "pval", "limit_estimate", "limit_ci_low",
            "limit_ci_high", "tau2", "k", "model", "method", "predictor", "conf_level",
        ],
        1,
    ),
    "BeggResult": (lambda d: gd.begg_test(_es(d)), ["tau", "zval", "pval", "k"], 1),
    "LooResult": (
        lambda d: gd.loo(_meta(d)),
        ["label", "estimate", "se", "pval", "ci_low", "ci_high", "tau2", "i2", "h2", "q"],
        13,
    ),
    "SubgroupResult": (
        lambda d: gd.subgroup(_meta(d), _GROUPS),
        ["group", "k", "estimate", "se", "zval", "pval", "ci_low", "ci_high", "tau2", "i2", "q"],
        2,
    ),
    "MetaRegResult": (
        lambda d: gd.metareg(_meta(d), {"ablat": BCG["ablat"]}),
        ["term", "coef", "se", "stat", "pval", "ci_low", "ci_high"],
        2,
    ),
    "CumulativeResult": (
        lambda d: gd.cumulative(_meta(d)),
        ["label", "k", "estimate", "se", "pval", "ci_low", "ci_high", "tau2", "i2", "h2", "q"],
        13,
    ),
    "TrimFillResult": (
        lambda d: gd.trimfill(_meta(d)),
        [
            "k0", "se_k0", "side", "estimator", "estimate", "se", "zval", "pval", "ci_low",
            "ci_high", "tau2", "i2", "k", "method", "measure", "conf_level",
        ],
        1,
    ),
    "BaujatResult": (
        lambda d: gd.baujat(_meta(d)), ["label", "heterogeneity", "influence"], 13
    ),
    "InfluenceResult": (
        lambda d: gd.influence(_meta(d)),
        [
            "label", "rstudent", "dffits", "cook_d", "cov_r", "tau2_del", "q_del", "hat",
            "weight", "dfbetas", "is_influential",
        ],
        13,
    ),
    "DoiResult": (
        lambda d: gd.doi(_meta(d)),
        ["label", "yi", "vi", "percentile", "zscore", "abs_zscore"],
        13,
    ),
    "GoshResult": (
        lambda d: gd.gosh(_meta(d), max_subsets=40), ["estimate", "i2", "k"], 40
    ),
    "FailsafeResult": (
        lambda d: gd.failsafe(_meta(d)),
        [
            "n_rosenthal", "rosenthal_pval", "n_orwin", "orwin_estimate", "d_target",
            "d_missing", "weighted", "n_rosenberg", "rosenberg_pval", "k", "alpha", "measure",
        ],
        1,
    ),
    "Meta3Result": (
        lambda d: gd.meta3(_es(d), _CLUSTER),
        [
            "estimate", "se", "zval", "pval", "ci_low", "ci_high", "tau2_within",
            "tau2_between", "i2_within", "i2_between", "q", "q_df", "q_pval", "k", "n_clusters",
            "method", "measure", "conf_level", "hartung_knapp", "converged",
        ],
        1,
    ),
    "SelectionResult": (
        lambda d: gd.selection_model(_meta(d), cuts=(0.05, 0.5)),
        ["p_low", "p_high", "k", "weight", "se", "ci_low", "ci_high", "pval"],
        3,
    ),
    "MvmetaResult": (
        lambda d: gd.mvmeta(d, yi=["tpos", "cpos"], vi=["tneg", "cneg"], rho=0.5),
        ["outcome", "estimate", "se", "zval", "pval", "ci_low", "ci_high", "tau2"],
        2,
    ),
    "MetaPowerResult": (
        lambda d: gd.meta_power(avg_vi=0.05, mu=0.3, k=10),
        [
            "power", "k", "avg_vi", "mu", "tau2", "alpha", "two_tailed", "hartung_knapp",
            "ncp", "target_power",
        ],
        1,
    ),
    "PuniformResult": (
        lambda d: gd.puniform(_meta(d)),
        [
            "estimate", "ci_low", "ci_high", "effect_stat", "effect_pval", "bias_stat",
            "bias_pval", "fe_estimate", "fe_se", "fe_ci_low", "fe_ci_high", "k_sig", "k",
            "method", "side", "alpha", "conf_level",
        ],
        1,
    ),
    "RveResult": (
        lambda d: gd.rve(_es(d), _CLUSTER),
        ["term", "coef", "se", "stat", "df", "pval", "ci_low", "ci_high"],
        1,
    ),
    "MetaMHResult": (
        lambda d: gd.meta_mh(d, **_COUNTS),
        [
            "estimate", "se", "zval", "pval", "ci_low", "ci_high", "q", "q_df", "q_pval", "i2",
            "h2", "cmh", "cmh_pval", "tarone", "tarone_df", "tarone_pval", "k", "measure",
            "conf_level",
        ],
        1,
    ),
    "EquivResult": (
        lambda d: gd.equiv_test(_meta(d), lower=-0.5, upper=0.5),
        [
            "estimate", "se", "df", "lower", "upper", "stat_lower", "stat_upper", "pval_lower",
            "pval_upper", "pval", "alpha", "equivalent", "ci_low", "ci_high", "conf_level",
        ],
        1,
    ),
    "ProfileCIResult": (
        lambda d: gd.profile_ci(_meta(d)),
        [
            "estimate", "se", "tau2", "ci_low", "ci_high", "wald_ci_low", "wald_ci_high",
            "loglik", "method", "k", "symmetric", "conf_level",
        ],
        1,
    ),
}  # fmt: skip
_NAMES = list(_RESULTS)


def _build(name: str, data: Any = BCG) -> Result:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the selection model warns about sparse intervals
        return _RESULTS[name][0](data)


# ── Coverage ──────────────────────────────────────────────────────────────────


def test_every_result_class_is_a_result() -> None:
    classes = {
        name
        for name, cls in inspect.getmembers(gd, inspect.isclass)
        if name.endswith("Result") and name != "Result"
    }
    assert classes == set(_RESULTS)
    for name in classes:
        assert issubclass(getattr(gd, name), Result), name


@pytest.mark.parametrize("name", _NAMES)
def test_every_result_builds_each_form(name: str) -> None:
    result = _build(name)
    assert isinstance(result, getattr(gd, name))
    frame = result.to_dataframe()
    _, columns, n_rows = _RESULTS[name]
    assert list(frame.columns) == columns
    assert len(frame) == n_rows
    json.loads(result.to_json())
    summary = result.summary()
    assert isinstance(summary, Summary)
    assert str(summary).startswith(summary.title)
    assert repr(summary) == str(summary)
    html = result._repr_html_()
    assert html is not None and escape(summary.title) in html
    assert type(result.to_gt()).__name__ == "GT"
    assert type(gd.summary_table(result)).__name__ == "GT"


@pytest.mark.parametrize("name", _NAMES)
def test_print_keeps_the_short_text(name: str) -> None:
    result = _build(name)
    assert repr(result).startswith(name)
    assert str(result) == repr(result)


# ── Data frames ───────────────────────────────────────────────────────────────


def test_meta_studies_frame() -> None:
    m = _meta()
    frame = m.to_dataframe(studies=True)
    assert list(frame.columns) == ["label", "yi", "vi", "se", "ci_low", "ci_high", "weight"]
    np.testing.assert_allclose(frame["yi"], m.es.yi)
    np.testing.assert_allclose(frame["ci_high"] - frame["yi"], 1.959964 * m.es.sei, rtol=1e-6)
    assert frame["weight"].sum() == pytest.approx(100.0)
    assert frame["label"].iloc[0] == "Study 1"


def test_meta_studies_frame_follows_conf_level() -> None:
    m = gd.meta(_es(), conf_level=0.9)
    frame = m.to_dataframe(studies=True)
    np.testing.assert_allclose(frame["yi"] - frame["ci_low"], 1.644854 * m.es.sei, rtol=1e-6)


def test_meta_frame_values() -> None:
    m = _meta()
    row = m.to_dataframe().iloc[0]
    assert row["estimate"] == m.estimate
    assert row["pval"] == m.pval
    assert row["method"] == "REML"
    assert row["k"] == 13


def test_fixed_effect_frame_has_nan_for_missing_intervals() -> None:
    frame = gd.meta(_es(), method="FE").to_dataframe()
    assert math.isnan(frame["pred_low"].iloc[0])
    assert math.isnan(frame["tau2_ci_low"].iloc[0])


def test_metareg_frame_values() -> None:
    reg = _build("MetaRegResult")
    frame = reg.to_dataframe()
    assert list(frame["term"]) == ["intercept", "ablat"]
    assert frame["coef"].iloc[1] == reg.coef["ablat"]  # type: ignore[attr-defined]


def test_influence_flag_is_boolean() -> None:
    frame = _build("InfluenceResult").to_dataframe()
    assert frame["is_influential"].dtype == bool


def test_selection_frame_intervals() -> None:
    frame = _build("SelectionResult").to_dataframe()
    assert list(frame["p_low"]) == [0.0, 0.05, 0.5]
    assert list(frame["p_high"]) == [0.05, 0.5, 1.0]
    assert frame["weight"].iloc[0] == 1.0


# ── Backends ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("name", [n for n in _NAMES if n != "MetaPowerResult"])
def test_polars_in_gives_polars_out(name: str) -> None:
    result = _build(name, pl.from_pandas(BCG))
    assert isinstance(result.to_dataframe(), pl.DataFrame)
    assert isinstance(result.summary().to_dataframe(), pl.DataFrame)


def test_pyarrow_in_gives_pyarrow_out() -> None:
    m = _meta(pa.Table.from_pandas(BCG))
    assert isinstance(m.to_dataframe(), pa.Table)
    assert isinstance(m.to_dataframe(studies=True), pa.Table)
    assert type(m.to_gt()).__name__ == "GT"  # built from a pandas frame


def test_lazy_polars_in_gives_polars_out() -> None:
    assert isinstance(_meta(pl.from_pandas(BCG).lazy()).to_dataframe(), pl.DataFrame)


def test_arrays_give_the_first_installed_library() -> None:
    es = gd.EffectSizeResult(yi=[0.1, 0.3, 0.2], vi=[0.01, 0.02, 0.03], measure="SMD")
    assert isinstance(es.to_dataframe(), pd.DataFrame)
    assert isinstance(gd.meta(es).to_dataframe(), pd.DataFrame)
    assert isinstance(gd.meta_power(avg_vi=0.05, mu=0.3, k=10).to_dataframe(), pd.DataFrame)


def test_arrays_without_pandas_give_polars(monkeypatch: pytest.MonkeyPatch) -> None:
    es = gd.EffectSizeResult(yi=[0.1, 0.3, 0.2], vi=[0.01, 0.02, 0.03])
    monkeypatch.setitem(sys.modules, "pandas", None)
    assert isinstance(es.to_dataframe(), pl.DataFrame)


def test_backend_argument_overrides() -> None:
    m = _meta(pl.from_pandas(BCG))
    assert isinstance(m.to_dataframe(backend="pandas"), pd.DataFrame)
    assert isinstance(m.to_dataframe(studies=True, backend="pyarrow"), pa.Table)
    assert isinstance(m.summary().to_dataframe(backend="pandas"), pd.DataFrame)


def test_missing_input_library_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    m = _meta(pl.from_pandas(BCG))
    monkeypatch.setitem(sys.modules, "polars", None)
    assert isinstance(m.to_dataframe(), pd.DataFrame)


def test_derived_results_keep_the_input_library() -> None:
    m = _meta(pl.from_pandas(BCG))
    selection = _build("SelectionResult", pl.from_pandas(BCG))
    for result in (gd.loo(m), gd.trimfill(m), selection, gd.profile_ci(m)):
        assert result._frame_backend() == "polars"
    assert gd.meta(gd.EffectSizeResult(yi=[0.1, 0.2], vi=[0.1, 0.1]))._frame_backend() is None


def test_meta_mh_from_effect_sizes_keeps_their_library() -> None:
    es = _es(pl.from_pandas(BCG))
    assert isinstance(gd.meta_mh(es).to_dataframe(), pl.DataFrame)


def test_rve_with_a_frame_of_moderators() -> None:
    X = pl.DataFrame({"intercept": np.ones(13), "ablat": BCG["ablat"].to_numpy()})
    rv = gd.rve(_es(), _CLUSTER, X=X)
    assert isinstance(rv.to_dataframe(), pl.DataFrame)  # the frame of X
    assert isinstance(gd.rve(_es(), _CLUSTER).to_dataframe(), pd.DataFrame)  # the es


# ── Columns ───────────────────────────────────────────────────────────────────


def test_column_conversion() -> None:
    assert _column([np.float64(1.5), None]) == [1.5, pytest.approx(float("nan"), nan_ok=True)]
    assert _column([1, 2]) == [1, 2]
    assert all(isinstance(v, float) for v in _column([1, 2.5]))
    assert _column(["a", None]) == ["a", None]
    assert all(math.isnan(v) for v in _column([None, None]))
    assert _column([True, False]) == [True, False]
    assert _column(np.array([1, 2])) == [1, 2]


# ── Dictionaries and JSON ─────────────────────────────────────────────────────


def test_to_dict_is_plain_python() -> None:
    m = _meta()
    out = m.to_dict()
    json.dumps(out, allow_nan=True)  # nothing needs a custom encoder
    assert out["estimate"] == m.estimate
    assert isinstance(out["weights"], list)
    assert out["zval"] == m.zval and out["pval"] == m.pval  # properties
    assert isinstance(out["es"], dict) and out["es"]["measure"] == "OR"
    assert not any(name.startswith("_") for name in out)


def test_to_dict_leaves_out_the_original_result() -> None:
    out = gd.loo(_meta()).to_dict()
    assert "original" not in out
    assert len(out["estimates"]) == 13


def test_to_dict_keeps_nested_results() -> None:
    out = _build("SubgroupResult").to_dict()
    assert set(out["results"]) == {"north", "south"}
    assert out["results"]["north"]["k"] == 8


def test_to_dict_includes_properties() -> None:
    assert _build("EggerResult").to_dict()["stat_label"] == "z"
    assert _build("DoiResult").to_dict()["lfk_interpretation"] == "major asymmetry"


def test_to_dict_of_arrays_and_strings() -> None:
    out = _build("MvmetaResult").to_dict()
    assert np.asarray(out["T"]).shape == (2, 2)
    assert out["outcomes"] == ["tpos", "cpos"]


def test_to_json_writes_non_finite_values_as_null() -> None:
    es = gd.EffectSizeResult(yi=[0.1, float("nan")], vi=[0.01, 0.02])
    data = json.loads(es.to_json())
    assert data["yi"] == [0.1, None]
    fe = json.loads(gd.meta(_es(), method="FE").to_json())
    assert fe["pred_low"] is None


def test_to_json_indent() -> None:
    text = _build("BeggResult").to_json(indent=2)
    assert text.startswith("{\n  ")
    assert json.loads(text)["k"] == 13


def test_jsonable() -> None:
    assert _jsonable({1: (np.float64(0.5), np.int64(2))}) == {"1": [0.5, 2]}
    assert _jsonable(np.bool_(True)) is True
    assert _jsonable(slice(1)) == "slice(None, 1, None)"


def test_finite() -> None:
    assert _finite({"a": [1.0, float("inf"), float("nan")], "b": "x"}) == {
        "a": [1.0, None, None],
        "b": "x",
    }


# ── Summaries ─────────────────────────────────────────────────────────────────


def _rows(summary: Summary) -> dict[str, str]:
    assert summary.sections is not None
    return {name: value for _, rows in summary.sections for name, value in rows}


def test_meta_summary_rows() -> None:
    rows = _rows(_meta().summary())
    assert rows["Method"] == "REML"
    assert rows["Estimate (Log Odds Ratio)"] == "-0.7452"
    assert rows["Estimate (Odds Ratio)"] == "0.4746"
    assert rows["95% PI (back-transformed)"] == "[0.1435, 1.5696]"
    assert rows["z"] == "-4.0057"
    assert rows["I² 95% CI"] == "[81.7%, 97.6%]"
    assert rows["τ² 95% CI"] == "[0.1301, 1.1812]"


def test_meta_summary_under_hartung_knapp() -> None:
    rows = _rows(gd.meta(_es(), hartung_knapp=True, conf_level=0.9).summary())
    assert rows["Method"] == "REML (Hartung-Knapp)"
    assert "t(12)" in rows
    assert "90% CI" in rows and "90% PI" in rows


def test_meta_summary_fixed_effect_has_no_intervals_for_tau2() -> None:
    rows = _rows(gd.meta(_es(), method="FE").summary())
    assert "95% PI" not in rows and "τ² 95% CI" not in rows and "I² 95% CI" not in rows


def test_back_transform_off() -> None:
    rows = _rows(_meta().summary(back_transform=False))
    assert "Estimate (Odds Ratio)" not in rows
    columns = gd.loo(_meta()).summary(back_transform=False).columns
    assert columns is not None and "Log Odds Ratio" in columns and "SE" in columns


def test_raw_measures_are_not_back_transformed() -> None:
    es = gd.EffectSizeResult(yi=[0.1, 0.3, 0.2], vi=[0.01, 0.02, 0.03], measure="SMD")
    rows = _rows(gd.meta(es).summary(back_transform=True))
    assert "95% CI (back-transformed)" not in rows
    assert "Estimate (Hedges' g)" in rows


def test_digits() -> None:
    assert _rows(_meta().summary(digits=2))["Estimate (Log Odds Ratio)"] == "-0.75"


def test_summary_text_of_a_table() -> None:
    text = str(_build("MetaRegResult").summary())
    lines = text.splitlines()
    assert lines[0] == "Meta-regression"
    assert any(line.startswith("Term") and line.rstrip().endswith("95% CI") for line in lines)
    assert any(set(line) <= {"─", " "} and "─" in line for line in lines)
    assert lines[-1].startswith("Residual heterogeneity: Q_E(11)")


def test_summary_text_of_sections() -> None:
    assert _build("BeggResult").summary().n_rows == 4
    text = str(_build("BeggResult").summary())
    assert text.splitlines()[2:4] == ["Rank correlation", "  k (studies)      13"]


def test_summary_frame_of_sections() -> None:
    frame = _meta().summary().to_dataframe()
    assert list(frame.columns) == ["Section", "Statistic", "Value"]
    assert list(frame["Section"].unique()) == ["Pooled estimate", "Heterogeneity"]


def test_summary_frame_of_a_table() -> None:
    frame = gd.loo(_meta()).summary().to_dataframe()
    assert list(frame.columns)[:3] == ["Omitted", "Odds Ratio", "95% CI"]
    assert len(frame) == 13


def test_summary_notes() -> None:
    assert gd.loo(_meta()).summary().notes[0].startswith("All studies: 0.4746 [0.3296, 0.6835]")
    assert _build("SubgroupResult").summary().notes == [
        "Test for subgroup differences: Q_between(1) = 4.0608, p = 0.0439."
    ]


def test_baujat_summary_notes_the_highest_studies() -> None:
    b = _build("BaujatResult")
    het = b.labels[int(np.argmax(b.heterogeneity))]  # type: ignore[attr-defined]
    inf = b.labels[int(np.argmax(b.influence))]  # type: ignore[attr-defined]
    note = b.summary(digits=2).notes[0]
    assert note.startswith(f"Highest heterogeneity: {het} (")
    assert f"Highest influence: {inf} (" in note
    assert f"({b.heterogeneity.max():.2f})" in note  # type: ignore[attr-defined]


def test_egger_summary_without_a_limit_estimate() -> None:
    eg = gd.egger_test(_es(), model="lm")
    eg.limit_estimate = float("nan")
    summary = eg.summary()
    assert [name for name, _ in summary.sections or []] == ["Asymmetry test"]
    assert "τ² (residual)" not in _rows(summary)


def test_failsafe_summary_with_an_infinite_n() -> None:
    fs = _build("FailsafeResult")
    fs.n_orwin = float("inf")  # type: ignore[attr-defined]
    orwin = dict(fs.summary().sections[1][1])  # type: ignore[index]
    assert orwin["N"] == "inf"


def test_selection_summary_weights() -> None:
    rows = _rows(_build("SelectionResult").summary())
    assert rows["p ≤ 0.05"].startswith("1 (reference), k = ")
    assert "0.05 < p ≤ 0.5" in rows and "0.5 < p ≤ 1" in rows
    assert "τ² = 0: χ²(1)" in rows


def test_not_converged_notes() -> None:
    for name in ("Meta3Result", "SelectionResult", "MvmetaResult"):
        result = _build(name)
        result.converged = False  # type: ignore[attr-defined]
        assert "The optimizer did not converge." in result.summary().notes


def test_rve_summary_flags_small_df() -> None:
    rng = np.random.default_rng(23)
    es = gd.EffectSizeResult(yi=rng.normal(0.3, 0.4, 20), vi=rng.uniform(0.02, 0.08, 20))
    summary = gd.rve(es, np.repeat(np.arange(1, 6), 4)).summary()
    assert summary.notes == ["df < 4 for some coefficients; their tests are unreliable."]
    hier = gd.rve(es, np.repeat(np.arange(1, 6), 4), model="HIER").summary()
    assert "ω²" in hier.subtitle[1]


def test_meta_mh_tests_only_for_odds_ratios() -> None:
    sections = [
        name for name, _ in gd.meta_mh(BCG, measure="RR", **_COUNTS).summary().sections or []
    ]
    assert "Odds-ratio tests" not in sections
    assert "Odds-ratio tests" in [
        name for name, _ in _build("MetaMHResult").summary().sections or []
    ]


def test_power_summary_with_target_power() -> None:
    summary = gd.meta_power(avg_vi=0.05, mu=0.3, target_power=0.8, hartung_knapp=True).summary()
    rows = _rows(summary)
    assert rows["Target power"] == "80.0%"
    assert rows["Test"] == "two-tailed, Hartung-Knapp"
    assert summary.notes


def test_equiv_summary_with_t_reference() -> None:
    m = gd.meta(_es(), hartung_knapp=True)
    rows = _rows(gd.equiv_test(m, lower=-0.5, upper=0.5).summary())
    assert rows["Reference distribution"] == "t(12)"


def test_profile_summary_notes_the_ml_profile() -> None:
    assert _build("ProfileCIResult").summary().notes[0].startswith("The profile is of the ML")
    assert not gd.profile_ci(gd.meta(_es(), method="ML")).summary().notes


def test_doi_summary_on_the_raw_scale() -> None:
    columns = _build("DoiResult").summary(back_transform=False).columns
    assert columns is not None and "Log Odds Ratio" in columns


def test_summary_needs_sections_or_columns() -> None:
    with pytest.raises(ValueError, match="one of `sections` and `columns`"):
        Summary("x")
    with pytest.raises(ValueError, match="one of `sections` and `columns`"):
        Summary("x", sections=[], columns={})


def test_summary_of_an_empty_table() -> None:
    summary = Summary("Empty", columns={"Study": [], "Value": []})
    assert summary.n_rows == 0
    assert str(summary).splitlines()[2] == "Study  Value"


# ── great_tables ──────────────────────────────────────────────────────────────


def test_gt_with_several_subtitle_lines() -> None:
    html = _build("MetaRegResult").to_gt().as_raw_html()
    assert "method = REML, k = 13<br>τ² = 0.0504" in html
    assert "Test of moderators" in html


def test_gt_from_a_pyarrow_summary() -> None:
    summary = Summary("x", columns={"a": ["1"]}, backend="pyarrow")
    assert type(summary.to_gt()).__name__ == "GT"


def test_to_gt_without_a_frame_library_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    m = _meta()
    m.to_gt()  # great_tables looks pandas up in `sys.modules` while it loads
    for name in ("pandas", "polars", "pyarrow"):
        monkeypatch.setitem(sys.modules, name, None)
    with pytest.raises(ImportError, match=r"^to_gt\(\) needs pandas, polars or pyarrow"):
        m.to_gt()
    with pytest.raises(ImportError, match=r"^to_gt\(\) needs pandas, polars or pyarrow"):
        gd.summary_table(m)
    assert m._repr_html_() is None
    assert m.summary()._repr_html_() is None


def test_summary_table_is_to_gt() -> None:
    loo = gd.loo(_meta(pl.from_pandas(BCG)))
    table = gd.summary_table(loo, back_transform=False, digits=2)
    assert type(table).__name__ == "GT"
    want = loo.to_gt(back_transform=False, digits=2)
    assert table.with_id("t").as_raw_html() == want.with_id("t").as_raw_html()


def test_summary_table_needs_a_result() -> None:
    with pytest.raises(TypeError, match="needs a glassdelta result; got dict"):
        gd.summary_table({})  # type: ignore[arg-type]


def test_notebook_display_truncates_long_tables() -> None:
    rng = np.random.default_rng(23)
    es = gd.EffectSizeResult(yi=rng.normal(0.3, 0.2, 30), vi=rng.uniform(0.02, 0.05, 30))
    html = es._repr_html_()
    assert html is not None
    assert "Study 20" in html and "Study 21" not in html
    assert "Showing 20 of 30 rows" in html
    assert "Study 30" in es.summary().to_gt().as_raw_html()


def test_notebook_display_keeps_short_tables() -> None:
    html = gd.loo(_meta())._repr_html_()
    assert html is not None and "Study 13" in html and "Showing" not in html
