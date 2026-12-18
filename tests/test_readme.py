"""The README example runs, and gives the values the README quotes.

Run as `python tests/test_readme.py` (or `make readme-image`) to redraw
`assets/readme-forest.png` from the example; that needs the `save` extra.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
IMAGE = ROOT / "assets" / "readme-forest.png"


def _run_readme() -> dict[str, Any]:
    """Runs the README's Python blocks in order, and returns their namespace."""
    blocks = re.findall(r"^```python\n(.*?)^```$", README.read_text(), re.DOTALL | re.MULTILINE)
    namespace: dict[str, Any] = {}
    for block in blocks:
        exec(compile(block, str(README), "exec"), namespace)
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


def test_readme_image() -> None:
    # An absolute URL, since PyPI shows the README without the repository's files
    raw = "https://raw.githubusercontent.com/rich-iannone/glassdelta/main/"
    assert f"]({raw}{IMAGE.relative_to(ROOT).as_posix()})" in README.read_text()
    assert IMAGE.is_file()


if __name__ == "__main__":
    _run_readme()["m"].forest().save(str(IMAGE), scale_factor=2)
    print(f"wrote {IMAGE.relative_to(ROOT)}")
