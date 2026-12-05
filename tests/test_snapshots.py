"""Snapshot tests of the Vega-Lite specs of every plot (glassdelta._render).

Each plot's spec is compared with a JSON file in `tests/snapshots/plots/`. A change to a plot,
intended or not, shows up as a diff of that file. After checking that a change is intended,
update the snapshots with

    pytest tests/test_snapshots.py --snapshot-update

and review the diff before committing.

The snapshots are normalized so that they don't depend on the platform or the Altair version.
The `$schema` URL, which names the Vega-Lite version of the installed Altair, is dropped. Altair
names each inline dataset after a hash of its contents, so a difference in the last digit of one
value would rename the dataset and reorder the `datasets` block. The datasets are renamed
`data-0`, `data-1`, … in the order the spec first refers to them, and floats are rounded to 10
significant digits. `test_spec_is_byte_identical` checks the unnormalized specs.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import glassdelta as gd
from glassdelta import _render as R

SNAPSHOT_DIR = Path(__file__).parent / "snapshots" / "plots"

# dat.bcg (Colditz et al., 1994), as in metafor.
BCG = pd.DataFrame(
    {
        "trial": [f"Trial {i}" for i in range(1, 14)],
        "tpos": [4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27],
        "tneg": [119, 300, 228, 13536, 5036, 1361, 2537, 87886, 7470, 1699, 50448, 2493, 16886],
        "cpos": [11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29],
        "cneg": [128, 274, 209, 12619, 5761, 1079, 619, 87892, 7232, 1600, 27197, 2338, 17825],
        "ablat": [44, 55, 42, 52, 13, 44, 19, 13, 27, 42, 18, 33, 33],
        "alloc": ["random"] * 4 + ["alternate"] * 2 + ["random"] * 2 + ["systematic"] * 5,
    }
)
TABLE = {"ai": "tpos", "bi": "tneg", "ci": "cpos", "di": "cneg"}

# Five SMDs, for a plot without back-transformation.
SMD = gd.EffectSizeResult(
    yi=np.array([0.1, 0.3, 0.5, 0.2, 0.4]),
    vi=np.array([0.01, 0.02, 0.015, 0.025, 0.012]),
    measure="SMD",
    labels=["Adams", "Baker", "Clark", "Davis", "Evans"],
)


def _plots() -> dict[str, Callable[[], Any]]:
    """Builders of one chart per plot function, `<function stem>[__<variant>]`."""
    es = gd.effect_size(BCG, measure="RR", **TABLE, labels="trial")
    m = gd.meta(es)
    alloc = BCG["alloc"].to_numpy()
    reg = gd.metareg(m, moderators={"ablat": BCG["ablat"].to_numpy()})
    sg = gd.subgroup(m, alloc)
    # Six studies, so that gosh() fits all 63 subsets rather than a random sample.
    six = gd.EffectSizeResult(yi=es.yi[:6], vi=es.vi[:6], measure="RR", labels=es.labels[:6])
    return {
        "forest": lambda: R.forest_plot(m),
        "forest__smd_fe_by_weight": lambda: R.forest_plot(
            gd.meta(SMD, method="FE"), sort_by="weight"
        ),
        "funnel": lambda: R.funnel_plot(m),
        "funnel__contours": lambda: R.funnel_plot(m, add_contours=True),
        "loo": lambda: R.loo_plot(gd.loo(m)),
        "loo_forest": lambda: R.loo_forest_plot(gd.loo(m)),
        "subgroup": lambda: R.subgroup_plot(sg),
        "grouped_forest": lambda: R.grouped_forest_plot(sg),
        "metareg": lambda: R.metareg_plot(reg),
        "bubble": lambda: R.bubble_plot(reg),
        "residual": lambda: R.residual_plot(reg),
        "qq": lambda: R.qq_plot(reg),
        "cumulative": lambda: R.cumulative_plot(gd.cumulative(m)),
        "cumulative_forest": lambda: R.cumulative_forest_plot(gd.cumulative(m)),
        "trimfill": lambda: R.trimfill_plot(gd.trimfill(m)),
        "baujat": lambda: R.baujat_plot(gd.baujat(m)),
        "influence": lambda: R.influence_plot(gd.influence(m)),
        "influence__cook_d": lambda: R.influence_plot(gd.influence(m), stat="cook_d"),
        "radial": lambda: R.radial_plot(m),
        "labbe": lambda: R.labbe_plot(m, ci=True),
        "labbe__mh_or_back": lambda: R.labbe_plot(
            gd.meta_mh(gd.effect_size(BCG, measure="OR", **TABLE, labels="trial")),
            back_transform=True,
            pi=True,
        ),
        "doi": lambda: R.doi_plot(gd.doi(m)),
        "gosh": lambda: R.gosh_plot(gd.gosh(gd.meta(six))),
    }


PLOTS = _plots()

_DATA_NAME = re.compile(r"data-[0-9a-f]{32}")


def _round(obj: Any) -> Any:
    if isinstance(obj, float):
        return float(f"{obj:.10g}")
    if isinstance(obj, dict):
        return {key: _round(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_round(value) for value in obj]
    return obj


def _normalized(chart: Any) -> str:
    """The chart's spec as sorted, indented JSON, normalized as described above."""
    spec = chart.to_dict()
    del spec["$schema"]
    datasets = spec.pop("datasets", {})
    body = json.dumps(spec, sort_keys=True)
    order = list(dict.fromkeys(_DATA_NAME.findall(body)))
    assert set(order) == set(datasets), "every inline dataset is referenced"
    rename = {old: f"data-{i}" for i, old in enumerate(order)}
    spec = json.loads(_DATA_NAME.sub(lambda match: rename[match.group()], body))
    if datasets:
        spec["datasets"] = {rename[old]: rows for old, rows in datasets.items()}
    return json.dumps(_round(spec), indent=2, sort_keys=True, ensure_ascii=False) + "\n"


@pytest.mark.parametrize("name", sorted(PLOTS))
def test_spec_matches_snapshot(name: str, snapshot: Any) -> None:
    snapshot.snapshot_dir = SNAPSHOT_DIR
    snapshot.assert_match(_normalized(PLOTS[name]()), f"{name}.vl.json")


@pytest.mark.parametrize("name", sorted(PLOTS))
def test_spec_is_byte_identical(name: str) -> None:
    # The same inputs give the same JSON, with no counters or other hidden state.
    assert PLOTS[name]().to_json() == PLOTS[name]().to_json()


def test_every_plot_function_is_covered() -> None:
    plot_functions = {name for name in R.__all__ if name.endswith("_plot")}
    covered = {name.split("__")[0] + "_plot" for name in PLOTS}
    assert plot_functions == covered
