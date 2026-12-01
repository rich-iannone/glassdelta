"""The public API on each data-frame backend (pandas, polars, pyarrow, lazy frames) and without
pandas."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from typing import Any

import narwhals as nw
import numpy as np
import pandas as pd
import pytest

import glassdelta as gd
from glassdelta._render import summary_table
from glassdelta._render._common import _json_column, _records
from glassdelta._result import _native_frame

pl = pytest.importorskip("polars")
pa = pytest.importorskip("pyarrow")

_ALLOC = ["random"] * 4 + ["alternate"] * 2 + ["random"] * 3 + ["systematic"] * 4
BCG: dict[str, list[Any]] = {
    "trial": [f"T{i}" for i in range(1, 14)],
    "tpos": [4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27],
    "tneg": [119, 300, 228, 13536, 5036, 1361, 2537, 87886, 7470, 1699, 50448, 2493, 16886],
    "cpos": [11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29],
    "cneg": [128, 274, 209, 12619, 5761, 1079, 619, 87892, 7232, 1600, 27197, 2338, 17825],
    "ablat": [44, 55, 42, 52, 13, 44, 19, 13, 27, 42, 18, 33, 33],
    "alloc": _ALLOC,
    "cluster": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7],
}
COUNTS = {"ai": "tpos", "bi": "tneg", "ci": "cpos", "di": "cneg"}
FRAMES = ["pandas", "polars", "pyarrow", "narwhals", "polars-lazy", "duckdb"]
SERIES = ["list", "numpy", "pandas", "polars", "pyarrow"]


def _frame(cols: dict[str, list[Any]], backend: str) -> Any:
    """`cols` as a data frame of `backend`."""
    if backend == "pandas":
        return pd.DataFrame(cols)
    if backend == "polars":
        return pl.DataFrame(cols)
    if backend == "pyarrow":
        return pa.table(cols)
    if backend == "narwhals":
        return nw.from_native(pl.DataFrame(cols))
    if backend == "polars-lazy":
        return pl.DataFrame(cols).lazy()
    duckdb = pytest.importorskip("duckdb")
    return duckdb.from_arrow(pa.table(cols))


def _series(values: list[Any], backend: str) -> Any:
    """`values` as a sequence of `backend`."""
    return {
        "list": lambda: list(values),
        "numpy": lambda: np.array(values),
        "pandas": lambda: pd.Series(values),
        "polars": lambda: pl.Series(values),
        "pyarrow": lambda: pa.chunked_array([values]),
    }[backend]()


def _es() -> gd.EffectSizeResult:
    return gd.effect_size(pd.DataFrame(BCG), measure="OR", **COUNTS, labels="trial")


def _same_es(a: gd.EffectSizeResult, b: gd.EffectSizeResult) -> None:
    np.testing.assert_array_equal(a.yi, b.yi)
    np.testing.assert_array_equal(a.vi, b.vi)
    assert a.labels == b.labels
    assert a.measure == b.measure


def _same_coef(a: Any, b: Any) -> None:
    assert a.predictor_names == b.predictor_names
    for name in a.predictor_names:
        assert a.coef[name] == pytest.approx(b.coef[name], rel=1e-12, abs=1e-14)
        assert a.se[name] == pytest.approx(b.se[name], rel=1e-12, abs=1e-14)


# ── Data frames ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("backend", FRAMES)
class TestFrames:
    def test_effect_size(self, backend: str) -> None:
        es = gd.effect_size(_frame(BCG, backend), measure="OR", **COUNTS, labels="trial")
        _same_es(es, _es())

    def test_effect_size_precomputed(self, backend: str) -> None:
        ref = _es()
        cols = {"y": ref.yi.tolist(), "v": ref.vi.tolist(), "trial": BCG["trial"]}
        es = gd.effect_size(_frame(cols, backend), yi="y", vi="v", measure="OR", labels="trial")
        _same_es(es, ref)

    def test_meta_mh(self, backend: str) -> None:
        mh = gd.meta_mh(_frame(BCG, backend), **COUNTS, labels="trial")
        ref = gd.meta_mh(_es())
        assert mh.estimate == ref.estimate
        assert mh.se == ref.se
        assert mh.es.labels == ref.es.labels == BCG["trial"]

    def test_mvmeta(self, backend: str) -> None:
        es = _es()
        cols = {
            "a": es.yi.tolist(),
            "b": (0.5 * es.yi).tolist(),
            "va": es.vi.tolist(),
            "vb": (2 * es.vi).tolist(),
            "trial": BCG["trial"],
        }
        mv = gd.mvmeta(
            _frame(cols, backend), yi=["a", "b"], vi=["va", "vb"], rho=0.5, labels="trial"
        )
        ref = gd.mvmeta(pd.DataFrame(cols), yi=["a", "b"], vi=["va", "vb"], rho=0.5, labels="trial")
        np.testing.assert_allclose(mv.estimates, ref.estimates, rtol=1e-12)
        assert mv.outcomes == ["a", "b"]
        assert mv.labels == BCG["trial"]

    def test_metareg(self, backend: str) -> None:
        m = gd.meta(_es())
        mods = _frame({"ablat": BCG["ablat"], "alloc": BCG["alloc"]}, backend)
        mr = gd.metareg(m, mods)
        assert mr.predictor_names == ["intercept", "ablat", "alloc[random]", "alloc[systematic]"]
        ref = gd.metareg(m, {"ablat": np.array(BCG["ablat"]), "alloc": np.array(BCG["alloc"])})
        _same_coef(mr, ref)

    def test_rve_design_matrix(self, backend: str) -> None:
        # A data frame `X` names the coefficients after its columns.
        es = _es()
        X = _frame({"const": [1.0] * 13, "ablat": BCG["ablat"]}, backend)
        r = gd.rve(es, BCG["cluster"], X=X)
        assert r.predictor_names == ["const", "ablat"]
        X_arr = np.column_stack([np.ones(13), BCG["ablat"]])
        ref = gd.rve(es, BCG["cluster"], X=X_arr, predictor_names=["const", "ablat"])
        np.testing.assert_allclose(r.coef, ref.coef, rtol=1e-12)
        np.testing.assert_allclose(r.se, ref.se, rtol=1e-12)


def test_rve_predictor_names_override_frame_columns() -> None:
    X = pl.DataFrame({"const": [1.0] * 13, "ablat": BCG["ablat"]})
    r = gd.rve(_es(), BCG["cluster"], X=X, predictor_names=["b0", "b1"])
    assert r.predictor_names == ["b0", "b1"]


def test_not_a_frame_raises() -> None:
    with pytest.raises(TypeError):
        gd.effect_size({"yi": [0.1], "vi": [0.01]}, yi="yi", vi="vi")


# ── Sequences ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("backend", SERIES)
class TestSequences:
    def test_metareg_dict(self, backend: str) -> None:
        m = gd.meta(_es())
        mods = {"ablat": _series(BCG["ablat"], backend), "alloc": _series(BCG["alloc"], backend)}
        ref = gd.metareg(m, {"ablat": np.array(BCG["ablat"]), "alloc": np.array(BCG["alloc"])})
        _same_coef(gd.metareg(m, mods), ref)

    def test_metareg_single(self, backend: str) -> None:
        m = gd.meta(_es())
        mr = gd.metareg(m, _series(BCG["ablat"], backend))
        assert mr.predictor_names == ["intercept", "x"]
        _same_coef(mr, gd.metareg(m, {"x": np.array(BCG["ablat"])}))

    def test_subgroup(self, backend: str) -> None:
        sg = gd.subgroup(gd.meta(_es()), _series(BCG["alloc"], backend))
        ref = gd.subgroup(gd.meta(_es()), BCG["alloc"])
        assert sg.groups == ref.groups
        assert sg.q_between == ref.q_between

    def test_cluster(self, backend: str) -> None:
        es = _es()
        cluster = _series(BCG["cluster"], backend)
        assert gd.meta3(es, cluster).estimate == gd.meta3(es, BCG["cluster"]).estimate
        np.testing.assert_array_equal(gd.rve(es, cluster).coef, gd.rve(es, BCG["cluster"]).coef)

    def test_egger_ni(self, backend: str) -> None:
        es = _es()
        ni = [a + b + c + d for a, b, c, d in zip(*(BCG[c] for c in COUNTS.values()), strict=True)]
        res = gd.egger_test(es, predictor="ni", ni=_series(ni, backend))
        assert res.stat == gd.egger_test(es, predictor="ni", ni=ni).stat


# ── Categorical moderators ────────────────────────────────────────────────────


class TestModeratorLevels:
    """String moderators are coded as R's factor() codes them: sorted levels, first reference."""

    def _names(self, alloc: Any) -> list[str]:
        return gd.metareg(gd.meta(_es()), {"alloc": alloc}).predictor_names

    def test_strings_are_sorted(self) -> None:
        # "random" comes first in the data, but "alternate" sorts first.
        assert self._names(BCG["alloc"]) == ["intercept", "alloc[random]", "alloc[systematic]"]

    def test_pandas_categorical_keeps_declared_order(self) -> None:
        alloc = pd.Categorical(BCG["alloc"], categories=["systematic", "random", "alternate"])
        assert self._names(alloc) == ["intercept", "alloc[random]", "alloc[alternate]"]
        series = pd.Series(alloc)
        assert self._names(series) == ["intercept", "alloc[random]", "alloc[alternate]"]

    def test_polars_enum_keeps_declared_order(self) -> None:
        alloc = pl.Series(BCG["alloc"], dtype=pl.Enum(["systematic", "random", "alternate"]))
        assert self._names(alloc) == ["intercept", "alloc[random]", "alloc[alternate]"]

    def test_polars_categorical_is_sorted(self) -> None:
        # A polars Categorical has no declared order, so its levels are sorted like strings.
        alloc = pl.Series(BCG["alloc"], dtype=pl.Categorical)
        assert self._names(alloc) == ["intercept", "alloc[random]", "alloc[systematic]"]

    def test_unused_levels_are_dropped(self) -> None:
        alloc = pd.Categorical(
            BCG["alloc"], categories=["unused", "alternate", "random", "systematic"]
        )
        assert self._names(alloc) == ["intercept", "alloc[random]", "alloc[systematic]"]

    def test_levels_of_omitted_studies_are_dropped(self) -> None:
        # The only "alternate" studies have no effect, so meta() omits them; the reference is
        # then "random".
        es = _es()
        yi = es.yi.copy()
        yi[4:6] = np.nan
        with pytest.warns(UserWarning, match="omitted"):
            m = gd.meta(gd.EffectSizeResult(yi=yi, vi=es.vi, measure="OR"))
        names = gd.metareg(m, {"alloc": BCG["alloc"]}).predictor_names
        assert names == ["intercept", "alloc[systematic]"]

    def test_two_dimensional_array_raises(self) -> None:
        with pytest.raises(ValueError, match="dict"):
            gd.metareg(gd.meta(_es()), np.ones((13, 2)))


# ── Chart data without a data-frame library ───────────────────────────────────


class TestJsonColumn:
    """Columns convert to the JSON values that Altair makes of the pandas column."""

    @pytest.mark.parametrize(
        ("values", "expected"),
        [
            ([1, 2, 3], [1, 2, 3]),
            ([1, 2.5], [1.0, 2.5]),
            ([1, None], [1.0, None]),
            ([np.int64(1), np.float64(np.inf)], [1.0, None]),
            ([True, False], [True, False]),
            ([True, None], [True, None]),
            (["a", None, float("nan")], ["a", None, None]),
            ([None, None], [None, None]),
            (np.array([1.5, np.nan, -np.inf]), [1.5, None, None]),
            (np.array([1, 2], dtype=np.int32), [1, 2]),
            (np.array([True]), [True]),
            (np.array(["x", "y"]), ["x", "y"]),
        ],
    )
    def test_values(self, values: Any, expected: list[Any]) -> None:
        out = _json_column(values)
        assert out == expected
        assert [type(v) for v in out] == [type(v) for v in expected]

    def test_matches_pandas(self) -> None:
        # The chart data is what `pd.DataFrame(data)` would give.
        import altair as alt

        data = {"i": [1, 2, None], "f": [0.5, np.nan, 2.0], "s": ["a", "b", None], "b": [True] * 3}
        want = alt.Chart(pd.DataFrame(data)).mark_point().to_dict()["datasets"]
        got = alt.Chart(alt.InlineData(values=_records(data))).mark_point().to_dict()["datasets"]
        assert got == want

    def test_rows_with_missing_keys(self) -> None:
        rows = _records([{"a": 1}, {"b": "x", "a": 2}])
        assert rows == [{"a": 1, "b": None}, {"a": 2, "b": "x"}]


# ── summary_table() without great_tables or pandas ────────────────────────────


class TestSummaryTableFallback:
    def test_without_great_tables_gives_a_pandas_frame(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "great_tables", None)
        table = summary_table(gd.meta(_es()))
        assert isinstance(table, pd.DataFrame)
        assert list(table.columns) == ["Section", "Statistic", "Value"]
        assert table["Statistic"].iloc[0] == "Method"

    def test_without_pandas_gives_a_polars_frame(self, monkeypatch: pytest.MonkeyPatch) -> None:
        m = gd.meta(_es())
        monkeypatch.setitem(sys.modules, "great_tables", None)
        monkeypatch.setitem(sys.modules, "pandas", None)
        table = summary_table(m)
        assert isinstance(table, pl.DataFrame)
        assert table["Value"][0] == "REML"

    def test_without_pandas_or_polars_gives_a_pyarrow_table(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for name in ("pandas", "polars"):
            monkeypatch.setitem(sys.modules, name, None)
        assert isinstance(_native_frame({"a": ["x"]}), pa.Table)

    def test_without_any_frame_library_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for name in ("pandas", "polars", "pyarrow"):
            monkeypatch.setitem(sys.modules, name, None)
        with pytest.raises(ImportError, match="pandas, polars or pyarrow"):
            _native_frame({"a": ["x"]})


# ── Without pandas ────────────────────────────────────────────────────────────

_NO_PANDAS = """
import importlib.abc
import sys
import warnings

BLOCKED = sys.argv[1].split(",")


class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ModuleNotFoundError(f"No module named {name!r}")


sys.meta_path.insert(0, Block())
warnings.simplefilter("error")
warnings.filterwarnings("ignore", category=UserWarning)

import glassdelta as gd
import narwhals as nw

cols = {cols!r}
backend = "polars" if "polars" not in BLOCKED else "pyarrow"
data = nw.from_dict(cols, backend=backend).to_native()
counts = dict(ai="tpos", bi="tneg", ci="cpos", di="cneg")
es = gd.effect_size(data, measure="OR", labels="trial", **counts)
m = gd.meta(es)
mods = nw.from_native(data).select("ablat", "alloc").to_native()
reg = gd.metareg(m, mods)
assert reg.predictor_names == ["intercept", "ablat", "alloc[random]", "alloc[systematic]"]
sg = gd.subgroup(m, cols["alloc"])
mh = gd.meta_mh(data, labels="trial", **counts)
mv = gd.mvmeta(data, yi=["tpos", "cpos"], vi=["tneg", "cneg"], rho=0.5)
rv = gd.rve(es, cols["cluster"], X=nw.from_native(data).select("ablat").to_native())
m3 = gd.meta3(es, cols["cluster"])

charts = [
    m.forest(), m.funnel(), m.labbe(), gd.radial_plot(m), mh.labbe(),
    gd.loo(m).plot(), gd.loo(m).forest(), sg.plot(), sg.forest(),
    gd.cumulative(m).plot(), gd.cumulative(m).forest(), gd.trimfill(m).plot(),
    gd.influence(m).plot(), gd.baujat(m).plot(), gd.doi(m).plot(),
    gd.gosh(m, max_subsets=50).plot(), reg.plot(), reg.bubble(moderator="ablat"),
    reg.residual_plot(), reg.qq_plot(),
]
for chart in charts:
    chart.to_dict()
table = gd.summary_table(m)
assert type(table).__name__ == "GT", type(table)
table.as_raw_html()
m.to_gt()
repr(m), repr(reg), repr(mh)
# The tables come in the input's library.
for result in (es, m, reg, sg, mh, mv, rv, m3, gd.loo(m), gd.trimfill(m)):
    frame = result.to_dataframe()
    assert type(frame).__module__.split(".")[0] == backend, type(frame)
    assert type(result.summary().to_dataframe()).__module__.split(".")[0] == backend
    assert "<table" in result._repr_html_()
    result.to_json()
    str(result.summary())
m.to_dataframe(studies=True)
assert "pandas" not in sys.modules
print("ok", len(charts))
"""


@pytest.mark.parametrize("blocked", ["pandas", "pandas,polars"])
def test_public_api_without_pandas(blocked: str) -> None:
    script = textwrap.dedent(_NO_PANDAS).replace("{cols!r}", repr(BCG))
    proc = subprocess.run(
        [sys.executable, "-c", script, blocked], capture_output=True, text=True, timeout=300
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok 20"
