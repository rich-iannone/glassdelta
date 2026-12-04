"""Checks of the public docstrings, which Great Docs renders as Markdown."""

from __future__ import annotations

import inspect
import re

import pytest

import glassdelta as gd
from glassdelta._effect_sizes import _REQUIRED_COLS
from glassdelta._result import _LOG_MEASURES

_FUNCTIONS = {n: getattr(gd, n) for n in gd.__all__ if inspect.isfunction(getattr(gd, n))}
_CLASSES = {n: getattr(gd, n) for n in gd.__all__ if inspect.isclass(getattr(gd, n))}

# The functions that implement a published method, which cite it.
_CITED = [
    "baujat",
    "baujat_plot",
    "begg_test",
    "bubble_plot",
    "cumulative",
    "cumulative_forest_plot",
    "cumulative_plot",
    "doi",
    "doi_plot",
    "effect_size",
    "egger_test",
    "equiv_test",
    "failsafe",
    "forest_plot",
    "funnel_plot",
    "gosh",
    "gosh_plot",
    "influence",
    "influence_plot",
    "labbe_plot",
    "loo",
    "meta",
    "meta3",
    "meta_mh",
    "meta_power",
    "metareg",
    "mvmeta",
    "profile_ci",
    "puniform",
    "qq_plot",
    "radial_plot",
    "residual_plot",
    "rve",
    "selection_model",
    "subgroup",
    "trimfill",
    "trimfill_plot",
]

# reStructuredText that Great Docs leaves as it is: directives, roles, literals and tables.
_RST = {
    "directive": re.compile(r"^\s*\.\. \w[\w-]*::", re.M),
    "role": re.compile(r":(?:func|class|meth|attr|mod|obj|ref|math):`"),
    "double-backtick literal": re.compile(r"``\w"),
    "simple table": re.compile(r"^\s*=+(?: +=+)+\s*$", re.M),
}


def _docstrings() -> list[tuple[str, str]]:
    docs = [(n, f.__doc__ or "") for n, f in _FUNCTIONS.items()]
    for n, cls in _CLASSES.items():
        docs.append((n, cls.__doc__ or ""))
        for attr, member in vars(cls).items():
            if attr.startswith("_"):
                continue
            target = member.fget if isinstance(member, property) else member
            doc = getattr(target, "__doc__", None)
            if callable(target) and doc:
                docs.append((f"{n}.{attr}", doc))
    return docs


@pytest.mark.parametrize("name", sorted(_FUNCTIONS))
def test_function_has_an_example(name: str) -> None:
    doc = inspect.getdoc(_FUNCTIONS[name]) or ""
    assert "Examples\n--------" in doc and "```{python}" in doc


@pytest.mark.parametrize("name", _CITED)
def test_method_is_cited(name: str) -> None:
    doc = inspect.getdoc(_FUNCTIONS[name]) or ""
    assert "References\n----------" in doc
    refs = doc.split("References\n----------", 1)[1].split("Examples\n--------", 1)[0]
    assert re.search(r"\(\d{4}[ab]?\)\.", refs), "an author-year reference"


def test_cited_list_is_of_public_functions() -> None:
    assert set(_CITED) <= set(_FUNCTIONS)


@pytest.mark.parametrize("kind", sorted(_RST))
def test_no_restructuredtext(kind: str) -> None:
    found = [n for n, doc in _docstrings() if _RST[kind].search(doc)]
    assert found == []


def test_effect_size_lists_every_measure_with_its_columns() -> None:
    doc = inspect.getdoc(gd.effect_size) or ""
    listed: dict[str, list[str]] = {}
    for line in re.findall(r"^ *\* (`\".*)$", doc, re.M):
        codes, cols = line.split(":", 1)
        for code in re.findall(r'`"(\w+)"`', codes):
            listed[code] = re.findall(r"`(\w+)`", cols)
    assert listed == _REQUIRED_COLS


def test_back_transform_docs_list_the_log_measures() -> None:
    # Every description of `back_transform` that names the log-scale measures names all of them.
    pattern = re.compile(r"exponentiated for log-scale measures \(([^)]*)\)")
    lists = [
        (n, m.group(1)) for n, doc in _docstrings() for m in pattern.finditer(" ".join(doc.split()))
    ]
    assert len(lists) >= 20
    for name, listed in lists:
        assert set(re.findall(r"`(\w+)`", listed)) == _LOG_MEASURES, name
