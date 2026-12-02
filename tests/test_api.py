"""The shape of the public API: what `glassdelta` exports, and the methods that wrap functions.

Every plot is a function in `glassdelta._render`, exported from `glassdelta`, and each method
that draws a plot is a thin wrapper around one: the same keyword arguments with the same
defaults, and the same chart. The methods of `MetaResult` that run an analysis wrap the function
of the same name in the same way.
"""

from __future__ import annotations

import inspect
import subprocess
import sys
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest

import glassdelta as gd
from glassdelta import _inference, _influence, _metareg, _models, _multilevel, _pubbias
from glassdelta import _render as R
from glassdelta._render import _diagnostics, _forest, _funnel, _tables
from glassdelta._render import _metareg as _render_metareg

# The modules of the analyses and of the plots, each with an `__all__` of its public names.
_MODEL_MODULES = [_models, _metareg, _pubbias, _influence, _multilevel, _inference]
_RENDER_MODULES = [_forest, _funnel, _diagnostics, _render_metareg, _tables]

BCG = pd.DataFrame(
    {
        "tpos": [4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27],
        "tneg": [119, 300, 228, 13536, 5036, 1361, 2537, 87886, 7470, 1699, 50448, 2493, 16886],
        "cpos": [11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29],
        "cneg": [128, 274, 209, 12619, 5761, 1079, 619, 87892, 7232, 1600, 27197, 2338, 17825],
        "ablat": [44, 55, 42, 52, 13, 44, 19, 13, 27, 42, 18, 33, 33],
    }
)
_GROUPS = ["north" if lat > 30 else "south" for lat in BCG["ablat"]]


def _es() -> gd.EffectSizeResult:
    return gd.effect_size(BCG, measure="OR", ai="tpos", bi="tneg", ci="cpos", di="cneg")


def _meta() -> gd.MetaResult:
    return gd.meta(_es())


def _metareg() -> gd.MetaRegResult:
    return gd.metareg(_meta(), {"ablat": BCG["ablat"]})


# (result class, method, plot function, how to build the result)
_PLOT_METHODS: list[tuple[str, str, str, Callable[[], Any]]] = [
    ("MetaResult", "forest", "forest_plot", _meta),
    ("MetaResult", "funnel", "funnel_plot", _meta),
    ("MetaResult", "radial", "radial_plot", _meta),
    ("MetaResult", "labbe", "labbe_plot", _meta),
    ("MetaMHResult", "labbe", "labbe_plot", lambda: gd.meta_mh(_es())),
    ("LooResult", "plot", "loo_plot", lambda: gd.loo(_meta())),
    ("LooResult", "forest", "loo_forest_plot", lambda: gd.loo(_meta())),
    ("SubgroupResult", "plot", "subgroup_plot", lambda: gd.subgroup(_meta(), _GROUPS)),
    ("SubgroupResult", "forest", "grouped_forest_plot", lambda: gd.subgroup(_meta(), _GROUPS)),
    ("CumulativeResult", "plot", "cumulative_plot", lambda: gd.cumulative(_meta())),
    ("CumulativeResult", "forest", "cumulative_forest_plot", lambda: gd.cumulative(_meta())),
    ("MetaRegResult", "plot", "metareg_plot", _metareg),
    ("MetaRegResult", "bubble", "bubble_plot", _metareg),
    ("MetaRegResult", "residual_plot", "residual_plot", _metareg),
    ("MetaRegResult", "qq_plot", "qq_plot", _metareg),
    ("TrimFillResult", "plot", "trimfill_plot", lambda: gd.trimfill(_meta())),
    ("BaujatResult", "plot", "baujat_plot", lambda: gd.baujat(_meta())),
    ("InfluenceResult", "plot", "influence_plot", lambda: gd.influence(_meta())),
    ("DoiResult", "plot", "doi_plot", lambda: gd.doi(_meta())),
    ("GoshResult", "plot", "gosh_plot", lambda: gd.gosh(_meta(), max_subsets=200)),
]
_IDS = [f"{cls}.{method}" for cls, method, _, _ in _PLOT_METHODS]

_PLOT_METHOD_NAMES = {
    "plot", "forest", "funnel", "radial", "labbe", "bubble", "residual_plot", "qq_plot"
}  # fmt: skip


def _keywords(func: Callable[..., Any], skip: int) -> dict[str, Any]:
    params = list(inspect.signature(func).parameters.values())[skip:]
    return {p.name: (p.kind, p.default) for p in params}


# ── Exports ───────────────────────────────────────────────────────────────────


def test_every_plot_function_is_exported() -> None:
    assert sorted(name for module in _RENDER_MODULES for name in module.__all__) == R.__all__
    for name in R.__all__:
        assert name in gd.__all__
        assert getattr(gd, name) is getattr(R, name)


@pytest.mark.parametrize("module", _MODEL_MODULES, ids=lambda module: module.__name__)
def test_every_model_function_is_exported(module: Any) -> None:
    for name in module.__all__:
        assert name in gd.__all__
        assert getattr(gd, name) is getattr(module, name)


def test_all_names_exist() -> None:
    assert len(gd.__all__) == len(set(gd.__all__))
    for name in gd.__all__:
        assert hasattr(gd, name)


def test_import_loads_no_plot_table_or_frame_library() -> None:
    # Altair and great_tables are core dependencies but load with the first chart or table.
    libraries = {"altair", "great_tables", "pandas", "polars", "pyarrow"}
    code = f"import sys, glassdelta; print(sorted({libraries!r} & set(sys.modules)))"
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert proc.stdout.strip() == "[]"


# ── Plot methods ──────────────────────────────────────────────────────────────


def test_every_plot_method_is_listed() -> None:
    found = {
        (cls_name, name)
        for module in _MODEL_MODULES
        for cls_name, cls in inspect.getmembers(module, inspect.isclass)
        if cls.__module__ == module.__name__
        for name in _PLOT_METHOD_NAMES
        if name in cls.__dict__
    }
    assert found == {(cls, method) for cls, method, _, _ in _PLOT_METHODS}


@pytest.mark.parametrize(("cls", "method", "function", "build"), _PLOT_METHODS, ids=_IDS)
def test_plot_method_has_the_function_signature(
    cls: str, method: str, function: str, build: Callable[[], Any]
) -> None:
    assert _keywords(getattr(getattr(gd, cls), method), 1) == _keywords(getattr(R, function), 1)


@pytest.mark.parametrize(("cls", "method", "function", "build"), _PLOT_METHODS, ids=_IDS)
def test_plot_method_draws_the_function_chart(
    cls: str, method: str, function: str, build: Callable[[], Any]
) -> None:
    result = build()
    assert getattr(result, method)().to_json() == getattr(R, function)(result).to_json()


def test_influence_method_passes_the_single_statistic_options() -> None:
    inf = gd.influence(_meta())
    kwargs = {"stat": "dffits", "width": 520, "height": 30, "threshold": 0.8}
    assert inf.plot(**kwargs).to_json() == gd.influence_plot(inf, **kwargs).to_json()


def test_loo_plot_widths() -> None:
    lo = gd.loo(_meta())
    assert lo.plot().to_json() == gd.loo_plot(lo, width=600).to_json()
    assert lo.forest().to_json() == gd.loo_forest_plot(lo, width=700).to_json()


# ── Analysis methods of MetaResult ────────────────────────────────────────────

_ANALYSES = [
    "loo",
    "subgroup",
    "metareg",
    "cumulative",
    "trimfill",
    "baujat",
    "influence",
    "doi",
    "gosh",
    "failsafe",
    "selection_model",
    "puniform",
    "equiv_test",
    "profile_ci",
    "begg_test",
]


@pytest.mark.parametrize("name", _ANALYSES)
def test_analysis_method_has_the_function_signature(name: str) -> None:
    assert _keywords(getattr(gd.MetaResult, name), 1) == _keywords(getattr(gd, name), 1)


def test_egger_method_inherits_the_settings() -> None:
    # The settings that `egger_test()` takes as arguments come from the result instead.
    method = _keywords(gd.MetaResult.egger_test, 1)
    function = _keywords(gd.egger_test, 1)
    assert set(function) - set(method) == {"method", "hartung_knapp", "conf_level"}
    assert {key: function[key] for key in method} == method


def test_begg_method_ignores_the_settings() -> None:
    # metafor's ranktest() on a fitted model uses the fixed-effects estimate.
    es = _es()
    ref = gd.begg_test(es)
    for m in (gd.meta(es), gd.meta(es, method="DL", hartung_knapp=True)):
        bg = m.begg_test()
        assert bg.tau == ref.tau
        assert bg.pval == ref.pval


def test_begg_method_uses_the_complete_studies() -> None:
    es = _es()
    yi = es.yi.copy()
    yi[2] = np.nan
    gaps = gd.EffectSizeResult(yi=yi, vi=es.vi, measure="OR")
    with pytest.warns(UserWarning, match="omitted from meta"):
        m = gd.meta(gaps)
    complete = gd.EffectSizeResult(yi=np.delete(es.yi, 2), vi=np.delete(es.vi, 2), measure="OR")
    assert m.begg_test().tau == gd.begg_test(complete).tau


# ── Names ─────────────────────────────────────────────────────────────────────

# The naming rule: a result's main test is `pval`, any other is `<test>_pval`, and a z statistic
# is `zval`. `conf_level` is a CI coverage, `alpha` a significance level.
_OLD_NAMES = {"z", "se_log", "log_estimate", "ci_level", "coefficients", "t_stats", "coef_names"}
_OLD_NAMES |= {"hk", "tval", "pvalue", "p_value", "p_values"}


def _result_classes() -> list[type]:
    return [
        cls
        for name, cls in inspect.getmembers(gd, inspect.isclass)
        if name.endswith("Result") and name in gd.__all__
    ]


def test_result_fields_follow_the_naming_rule() -> None:
    for cls in _result_classes():
        for name in inspect.signature(cls.__init__).parameters:
            assert name not in _OLD_NAMES, f"{cls.__name__}.{name}"
            assert not name.startswith("p_"), f"{cls.__name__}.{name}"
            assert not name.endswith(("pvalue", "p_value")), f"{cls.__name__}.{name}"


def test_function_arguments_follow_the_naming_rule() -> None:
    for name in gd.__all__:
        obj = getattr(gd, name)
        if inspect.isfunction(obj):
            assert not set(inspect.signature(obj).parameters) & _OLD_NAMES, name


# ── Argument validation ───────────────────────────────────────────────────────

_CLUSTER = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6]


def _mv() -> tuple[np.ndarray, list[np.ndarray]]:
    rng = np.random.default_rng(23)
    yi = rng.normal(0.3, 0.2, size=(10, 2))
    return yi, [np.diag(rng.uniform(0.02, 0.05, size=2)) for _ in range(10)]


# (call, the spelling it is given, the attribute that holds the choice, its canonical spelling)
_CHOICES: list[tuple[Callable[[str], Any], str, str, str]] = [
    (lambda v: gd.meta(_es(), method=v), "reml", "method", "REML"),
    (lambda v: gd.meta(_es(), method=v), "ce", "method", "FE"),
    (lambda v: gd.meta(_es(), pi_type=v), "Riley", "pi_type", "riley"),
    (lambda v: gd.egger_test(_es(), model=v), "LM", "model", "lm"),
    (lambda v: gd.egger_test(_es(), method=v), "dl", "method", "DL"),
    (lambda v: gd.egger_test(_es(), predictor=v), "VI", "predictor", "vi"),
    (lambda v: gd.trimfill(_meta(), side=v), "Right", "side", "right"),
    (lambda v: gd.trimfill(_meta(), estimator=v), "r0", "estimator", "R0"),
    (lambda v: gd.meta3(_es(), _CLUSTER, method=v), "ml", "method", "ML"),
    (lambda v: gd.mvmeta(*_mv(), method=v), "ml", "method", "ML"),
    (lambda v: gd.rve(_es(), _CLUSTER, model=v), "hier", "model", "HIER"),
    (lambda v: gd.puniform(_meta(), side=v), "LEFT", "side", "left"),
    (lambda v: gd.puniform(_meta(), method=v), "lnp", "method", "LNP"),
    (lambda v: gd.selection_model(_meta(), alternative=v), "LESS", "alternative", "less"),
    (
        lambda v: gd.meta_mh(BCG, ai="tpos", bi="tneg", ci="cpos", di="cneg", measure=v),
        "rr",
        "measure",
        "RR",
    ),
]


@pytest.mark.parametrize(("call", "given", "attr", "canonical"), _CHOICES)
def test_choices_ignore_case(
    call: Callable[[str], Any], given: str, attr: str, canonical: str
) -> None:
    assert repr(call(given)) == repr(call(canonical))
    assert getattr(call(given), attr) == canonical


@pytest.mark.parametrize(("call", "given", "attr", "canonical"), _CHOICES)
def test_unknown_choice_raises(
    call: Callable[[str], Any], given: str, attr: str, canonical: str
) -> None:
    with pytest.raises(ValueError, match=r"Unknown \w+ 'bogus'\. Valid: \""):
        call("bogus")


def test_plot_choices_ignore_case() -> None:
    m = _meta()
    assert m.forest(sort_by="Weight").to_json() == m.forest(sort_by="weight").to_json()
    inf = gd.influence(m)
    assert inf.plot(stat="DFFITS").to_json() == inf.plot(stat="dffits").to_json()
    with pytest.raises(ValueError, match="Unknown sort_by 'size'"):
        m.forest(sort_by="size")


_CONF_LEVEL_CALLS: list[Callable[[float], Any]] = [
    lambda c: gd.meta(_es(), conf_level=c),
    lambda c: gd.egger_test(_es(), conf_level=c),
    lambda c: gd.meta3(_es(), _CLUSTER, conf_level=c),
    lambda c: gd.mvmeta(*_mv(), conf_level=c),
    lambda c: gd.rve(_es(), _CLUSTER, conf_level=c),
    lambda c: gd.selection_model(_meta(), conf_level=c),
    lambda c: gd.puniform(_meta(), conf_level=c),
    lambda c: gd.meta_mh(BCG, ai="tpos", bi="tneg", ci="cpos", di="cneg", conf_level=c),
    lambda c: gd.profile_ci(_meta(), conf_level=c),
]


@pytest.mark.parametrize("call", _CONF_LEVEL_CALLS)
@pytest.mark.parametrize("conf_level", [0.0, 1.0, 1.5, 95, np.nan])
def test_conf_level_outside_zero_one_raises(
    call: Callable[[float], Any], conf_level: float
) -> None:
    with pytest.raises(ValueError, match=r"`conf_level` must be in \(0, 1\)"):
        call(conf_level)
