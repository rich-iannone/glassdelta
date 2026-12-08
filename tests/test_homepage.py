"""The homepage (`index.qmd`): its numbers match the code, and its links go to pages that exist."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from glassdelta import _render
from glassdelta._effect_sizes import _REQUIRED_COLS
from glassdelta._heterogeneity import _METHODS_RE

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[1]
HOMEPAGE = (ROOT / "index.qmd").read_text()
CONFIG = yaml.safe_load((ROOT / "great-docs.yml").read_text())


def _stat(label: str) -> int:
    match = re.search(
        rf'data-count="(\d+)"[^<]*<[^<]*<span class="gdh-stat-label">{label}<', HOMEPAGE
    )
    assert match, label
    return int(match.group(1))


def test_numbers() -> None:
    assert _stat("effect-size measures") == len(_REQUIRED_COLS)
    assert _stat("τ² estimators") == len(_METHODS_RE)
    assert _stat("kinds of plot") == len(
        [name for name in _render.__all__ if name.endswith("_plot")]
    )
    # The functions (not the plots or the result classes) of the reference's publication-bias
    # sections
    methods = [
        item
        for section in CONFIG["reference"]
        if section["title"] in {"Publication bias", "Trim-and-fill"}
        for item in section["contents"]
        if isinstance(item, str) and not item.endswith("_plot")
    ]
    assert _stat("publication-bias methods") == len(methods)


def test_links() -> None:
    names = {
        item if isinstance(item, str) else item["name"]
        for section in CONFIG["reference"]
        for item in section["contents"]
    }
    links = re.findall(r"\]\(([^)#]+\.qmd)(?:#[^)]*)?\)", HOMEPAGE)
    assert links
    missing = []
    for link in links:
        if link.startswith("reference/"):
            # (The reference pages are written when the site is built)
            name = link.removeprefix("reference/").removesuffix(".qmd")
            if name != "index" and name not in names:
                missing.append(link)
        elif not (ROOT / link).is_file():
            missing.append(link)
    assert missing == []
