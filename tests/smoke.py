"""The public API with a single data-frame library.

Run as `python tests/smoke.py [BLOCKED]`, where `BLOCKED` is a comma-separated list of libraries
to hide (by default, none). The script picks the first of polars, pyarrow and pandas that it can
import, fits every model and draws every chart on a frame of that library, and checks that the
results come back in it.

`test_backends.py` runs it with pandas (or pandas and polars, or polars and pyarrow) hidden. CI
runs it after installing glassdelta with only one of the `pd`, `pl` and `pa` extras, which also
checks that no core dependency pulls in pandas.
"""

from __future__ import annotations

import importlib.abc
import importlib.util
import sys
import warnings
from collections.abc import Sequence
from typing import Any

FRAME_LIBRARIES = ("polars", "pyarrow", "pandas")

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
N_CHARTS = 20


class _Block(importlib.abc.MetaPathFinder):
    """Fails the import of the `blocked` libraries, as if they were not installed."""

    def __init__(self, blocked: Sequence[str]) -> None:
        self.blocked = blocked

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> None:
        if fullname.split(".")[0] in self.blocked:
            raise ModuleNotFoundError(f"No module named {fullname!r}")


def main(blocked: Sequence[str]) -> str:
    """Run the API on the first importable frame library that is not `blocked`; returns it."""
    sys.meta_path.insert(0, _Block(blocked))
    warnings.simplefilter("error")
    warnings.filterwarnings("ignore", category=UserWarning)

    import narwhals as nw

    import glassdelta as gd

    available = [
        lib for lib in FRAME_LIBRARIES if lib not in blocked and importlib.util.find_spec(lib)
    ]
    if not available:
        raise SystemExit(f"None of {', '.join(FRAME_LIBRARIES)} is installed and not blocked.")
    backend = available[0]

    cols = BCG
    data = nw.from_dict(cols, backend=backend).to_native()
    counts = {"ai": "tpos", "bi": "tneg", "ci": "cpos", "di": "cneg"}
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
    ]  # fmt: skip
    assert len(charts) == N_CHARTS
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
    assert type(gd.dat_bcg()).__module__.split(".")[0] in available
    assert backend == "pandas" or "pandas" not in sys.modules
    return backend


if __name__ == "__main__":
    blocked = sys.argv[1].split(",") if len(sys.argv) > 1 and sys.argv[1] else []
    print("ok", main(blocked))
