"""The README's examples run, and give the values and outputs the README quotes.

Run as `python tests/test_readme.py` (or `make readme-image`) to redraw
`assets/readme-forest.png` from the example; that needs the `save` extra. The animated figures
come from `assets/readme/make_graphics.py` (`make readme-graphics`).
"""

from __future__ import annotations

import ast
import importlib.util
import math
import re
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
IMAGE = ROOT / "assets" / "readme-forest.png"
GRAPHICS = ROOT / "assets" / "readme"
# An absolute URL, since PyPI shows the README without the repository's files
RAW = "https://raw.githubusercontent.com/rich-iannone/glassdelta/main/"
DOCS = "https://rich-iannone.github.io/glassdelta/"


def _blocks() -> list[tuple[str, str | None]]:
    """The README's Python blocks, each with the `text` block that shows its output, if any."""
    blocks = re.findall(
        r"^```python\n(.*?)^```\n(?:\n```text\n(.*?)^```$)?",
        README.read_text(),
        re.DOTALL | re.MULTILINE,
    )
    return [(code, output or None) for code, output in blocks]


def _run(code: str, namespace: dict[str, Any]) -> Any:
    """Runs a block, and returns the value of its last line if that's an expression."""
    tree = ast.parse(code)
    last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
    exec(compile(tree, str(README), "exec"), namespace)
    if last is None:
        return None
    return eval(compile(ast.Expression(last.value), str(README), "eval"), namespace)


def _run_readme() -> dict[str, Any]:
    """Runs the README's Python blocks in order, and returns their namespace."""
    namespace: dict[str, Any] = {}
    for code, _ in _blocks():
        _run(code, namespace)
    return namespace


def test_readme_example() -> None:
    pytest.importorskip("pandas")
    namespace = _run_readme()
    m = namespace["m"]
    # metafor: rma(measure = "RR", ai = tpos, bi = tneg, ci = cpos, di = cneg, data = dat.bcg)
    assert m.k == 13
    assert math.exp(m.estimate) == pytest.approx(0.4894, abs=5e-5)
    assert math.exp(m.ci_low) == pytest.approx(0.3441, abs=5e-5)
    assert math.exp(m.ci_high) == pytest.approx(0.6962, abs=5e-5)
    assert m.tau2 == pytest.approx(0.3132, abs=5e-5)
    assert m.i2 == pytest.approx(92.22, abs=5e-3)


def test_readme_outputs() -> None:
    # Each `text` block is what the Python block before it shows
    pytest.importorskip("pandas")
    namespace: dict[str, Any] = {}
    shown = 0
    for code, output in _blocks():
        value = _run(code, namespace)
        if output is not None:
            assert str(value) == output.rstrip("\n"), code
            shown += 1
    assert shown >= 5


def test_readme_numbers() -> None:
    # The figures the prose quotes
    pytest.importorskip("pandas")
    import numpy as np

    namespace = _run_readme()
    m = namespace["m"]
    assert f"{math.exp(m.pred_low):.3f} to {math.exp(m.pred_high):.3f}" == "0.155 to 1.549"
    loo = np.exp(m.loo().estimates)
    assert (round(loo.min(), 2), round(loo.max(), 2)) == (0.45, 0.53)
    text = README.read_text()
    assert "between 0.45 and\n0.53" in text
    assert "from 0.155 to 1.549" in text


def test_readme_image() -> None:
    assert f"]({RAW}{IMAGE.relative_to(ROOT).as_posix()})" in README.read_text()
    assert IMAGE.is_file()


def test_readme_graphics_shown() -> None:
    # Each figure is shown in both themes, and each file the README shows exists
    text = README.read_text()
    names = {path.name for path in GRAPHICS.glob("*.svg")}
    assert names
    shown = set(re.findall(rf"{re.escape(RAW)}assets/readme/([\w.]+\.svg)", text))
    assert shown == names
    for name in {name.split(".")[0] for name in names}:
        assert (
            f'srcset="{RAW}assets/readme/{name}.dark.svg"' in text
            and f'src="{RAW}assets/readme/{name}.light.svg"' in text
        ), name


def test_readme_graphics_current() -> None:
    # The figures show glassdelta's current numbers; `make readme-graphics` redraws them
    pytest.importorskip("yaml")
    pytest.importorskip("pandas")
    spec = importlib.util.spec_from_file_location("make_graphics", GRAPHICS / "make_graphics.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    figures: dict[str, str] = module.figures()
    assert set(figures) == {path.name for path in GRAPHICS.glob("*.svg")}
    for name, content in figures.items():
        assert (GRAPHICS / name).read_text(encoding="utf-8") == content, name


def test_readme_doc_links() -> None:
    # Each user-guide link goes to a page that exists
    slugs = {re.sub(r"^\d+-", "", page.stem) for page in (ROOT / "user_guide").glob("*.qmd")}
    links = re.findall(rf"{re.escape(DOCS)}user-guide/([\w-]+)\.html", README.read_text())
    assert links
    assert set(links) <= slugs


if __name__ == "__main__":
    _run_readme()["m"].forest().save(str(IMAGE), scale_factor=2)
    print(f"wrote {IMAGE.relative_to(ROOT)}")
