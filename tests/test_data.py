"""The bundled datasets. `test_rparity.py` checks their values against metafor's."""

from __future__ import annotations

import sys

import pandas as pd
import pytest

import glassdelta as gd

pl = pytest.importorskip("polars")
pa = pytest.importorskip("pyarrow")

_BCG_COLUMNS = ["trial", "author", "year", "tpos", "tneg", "cpos", "cneg", "ablat", "alloc"]


@pytest.mark.parametrize(
    ("backend", "frame_type"),
    [("pandas", pd.DataFrame), ("polars", pl.DataFrame), ("pyarrow", pa.Table)],
)
def test_dat_bcg_in_each_library(backend: str, frame_type: type) -> None:
    bcg = gd.dat_bcg(backend=backend)
    assert isinstance(bcg, frame_type)
    assert list(bcg.columns if backend != "pyarrow" else bcg.column_names) == _BCG_COLUMNS
    es = gd.effect_size(bcg, measure="RR", ai="tpos", bi="tneg", ci="cpos", di="cneg")
    assert gd.meta(es).tau2 == pytest.approx(0.3132, abs=5e-5)


def test_dat_bcg_defaults_to_the_first_installed_library(monkeypatch: pytest.MonkeyPatch) -> None:
    assert isinstance(gd.dat_bcg(), pd.DataFrame)
    # pyarrow imports pandas on its first table from a dict, and takes a `None` in
    # `sys.modules` for the module, so that happens before pandas is hidden
    pa.table({"a": ["x"]})
    monkeypatch.setitem(sys.modules, "pandas", None)
    assert isinstance(gd.dat_bcg(), pl.DataFrame)
    monkeypatch.setitem(sys.modules, "polars", None)
    assert isinstance(gd.dat_bcg(), pa.Table)
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    with pytest.raises(ImportError, match=r"^dat_bcg\(\) needs pandas, polars or pyarrow"):
        gd.dat_bcg()


def test_dat_bcg_returns_a_new_frame_each_time() -> None:
    bcg = gd.dat_bcg(backend="pandas")
    bcg.loc[0, "tpos"] = 0
    bcg["extra"] = 1
    assert gd.dat_bcg(backend="pandas").loc[0, "tpos"] == 4
    assert "extra" not in gd.dat_bcg(backend="pandas").columns


def test_dat_bcg_labels_and_moderators() -> None:
    bcg = gd.dat_bcg(backend="polars")
    es = gd.effect_size(
        bcg, measure="RR", ai="tpos", bi="tneg", ci="cpos", di="cneg", labels="author"
    )
    assert es.labels[0] == "Aronson"
    reg = gd.metareg(gd.meta(es), bcg.select("ablat", "alloc"))
    assert reg.predictor_names == ["intercept", "ablat", "alloc[random]", "alloc[systematic]"]
