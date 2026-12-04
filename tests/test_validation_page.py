"""The "Validation against metafor" guide page and the README agree with the R-parity tests."""

from __future__ import annotations

import csv
import math
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("pandas")  # tests/test_rparity.py needs it

from tests import test_rparity  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PAGE = (ROOT / "user_guide" / "45-validation.qmd").read_text()
README = (ROOT / "README.md").read_text()

# The test functions behind each row of the page's table.
ROWS: dict[str, list[str]] = {
    "Effect sizes": ["test_effect_size"],
    "Bundled data": ["test_dat_bcg"],
    "Pooling": ["test_meta"],
    "τ² estimators": ["test_tau2", "test_tau2_mods"],
    "CIs for τ² and I²": ["test_tau2_qprofile_ci"],
    "Missing values": ["test_meta_na", "test_meta_mh_na", "test_pubbias_na"],
    "Mantel-Haenszel": ["test_meta_mh"],
    "L'Abbé plot": ["test_labbe"],
    "Profile-likelihood CI": ["test_profile_ci", "test_profile_ci_fe"],
    "Equivalence tests": ["test_equiv"],
    "Power": ["test_meta_power", "test_meta_power_k"],
    "Subgroups": ["test_subgroup"],
    "Meta-regression": ["test_metareg", "test_metareg_factor_levels"],
    "Leave-one-out": ["test_leave1out"],
    "GOSH": ["test_gosh"],
    "Influence diagnostics": ["test_influence"],
    "Cumulative meta-analysis": ["test_cumul"],
    "Egger's test": ["test_egger_lm", "test_egger_rma", "test_egger_predictor"],
    "Begg's test": ["test_ranktest"],
    "Trim-and-fill": ["test_trimfill"],
    "LFK index": ["test_lfk"],
    "Fail-safe N": ["test_fsn"],
    "Selection models": ["test_selection_model"],
    "p-uniform": ["test_puniform"],
    "Three-level models": ["test_meta3"],
    "Multivariate models": ["test_mvmeta"],
    "Robust variance estimation": ["test_rve"],
}
# Checks the fixtures themselves rather than glassdelta.
UNLISTED = {"test_fixture_is_complete"}
# Fixtures that hold R's input data rather than its results.
DATA_FIXTURES = re.compile(r"_data\.csv$|_dat_")


def _table() -> dict[str, int]:
    """The Cases column of the page's table, by analysis."""
    rows = [line.split("|")[1:-1] for line in PAGE.splitlines() if line.startswith("| ")]
    return {cells[0].strip(): int(cells[3]) for cells in rows[1:]}


def _n_cases(func: Callable[..., Any]) -> int:
    """The number of tests that `func` is parametrized into."""
    marks = [m for m in getattr(func, "pytestmark", []) if m.name == "parametrize"]
    return math.prod(len(m.args[1]) for m in marks)


def _tests() -> dict[str, Callable[..., Any]]:
    return {
        name: func
        for name, func in vars(test_rparity).items()
        if name.startswith("test_") and callable(func)
    }


def _n_values() -> int:
    """The number of reference values in the fixtures, less the R package versions."""
    n = 0
    for path in (ROOT / "tests" / "fixtures").glob("*.csv"):
        if DATA_FIXTURES.search(path.name):
            continue
        with path.open() as f:
            n += sum(row["case"] != "meta" for row in csv.DictReader(f))
    return n


def test_every_parity_test_has_a_row() -> None:
    listed = [name for names in ROWS.values() for name in names]
    assert len(listed) == len(set(listed))
    assert sorted(set(_tests()) - UNLISTED - set(listed)) == []
    assert sorted(set(listed) - set(_tests())) == []


def test_table_counts_the_cases() -> None:
    tests = _tests()
    expected = {row: sum(_n_cases(tests[name]) for name in names) for row, names in ROWS.items()}
    assert _table() == expected


def test_totals() -> None:
    n_cases = sum(_table().values())
    assert f"{n_cases:,} cases" in PAGE
    assert f"{n_cases:,} cases" in README
    values = f"about {round(_n_values(), -3):,} values"
    assert values in PAGE
    assert values in README
