"""`great-docs.yml` lists the whole API once, its sidebar icons match the sidebar, and the guide
uses only the public API."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

import glassdelta as gd

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[1]
CONFIG: dict[str, Any] = yaml.safe_load((ROOT / "great-docs.yml").read_text())


def _reference_names() -> list[str]:
    return [
        item if isinstance(item, str) else item["name"]
        for section in CONFIG["reference"]
        for item in section["contents"]
    ]


def _front_matter(page: Path) -> dict[str, Any]:
    return yaml.safe_load(page.read_text().split("---\n")[1])


def _sidebar_entries() -> set[str]:
    """The sidebar text of every guide page and section, and of every reference section."""
    pages = [_front_matter(page) for page in (ROOT / "user_guide").glob("*.qmd")]
    entries = {page["title"] for page in pages}
    entries |= {page["guide-section"] for page in pages if "guide-section" in page}
    entries |= {section["title"] for section in CONFIG["reference"]}
    # Quarto curls the apostrophes in titles.
    return {entry.replace("'", "’") for entry in entries} | {"API Index"}


def test_reference_lists_every_public_name_once() -> None:
    names = _reference_names()
    assert [name for name, n in Counter(names).items() if n > 1] == []
    assert sorted(set(gd.__all__) - {"__version__"} - set(names)) == []
    assert sorted(set(names) - set(gd.__all__)) == []


def test_reference_section_titles_are_unique() -> None:
    titles = [section["title"] for section in CONFIG["reference"]]
    assert [title for title, n in Counter(titles).items() if n > 1] == []


def test_every_sidebar_icon_matches_an_entry() -> None:
    icons = CONFIG["nav_icons"]["sidebar"]
    entries = _sidebar_entries()
    assert sorted(set(icons) - entries) == []
    assert sorted(entries - set(icons)) == []


def test_every_sidebar_icon_exists() -> None:
    icons = pytest.importorskip("great_docs._website.icons")
    names = CONFIG["nav_icons"]["sidebar"].values()
    assert [name for name in names if not icons.get_icon_svg(name)] == []


def test_guide_uses_the_public_api() -> None:
    # Readers copy the examples, so they import only what `glassdelta` exports.
    pages = [*sorted((ROOT / "user_guide").glob("*.qmd")), ROOT / "README.md", ROOT / "index.qmd"]
    private = re.compile(r"\bglassdelta\._|from glassdelta\.\w")
    assert [p.name for p in pages if private.search(p.read_text())] == []
