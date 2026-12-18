"""Draw the README's figures: a light and a dark SVG of each, in this directory.

Run from the repository root, after changing anything here or anything the figures show:

    .venv/bin/python assets/readme/make_graphics.py

- `hero`: the logo drawing itself over a funnel plot of simulated studies, with the tagline and
  what glassdelta has
- `pipeline`: the BCG trials going from 2×2 tables (`dat_bcg()`) to risk ratios
  (`effect_size()`) to a pooled estimate (`meta()`)
- `cumulative`: the pooled risk ratio after each trial, in the order they were published
- `bias`: the funnel plot, the study that trim-and-fill imputes, and six checks for
  publication bias

The numbers are glassdelta's, computed when the script runs, and `tests/test_readme.py` checks
that the files are current. A README can't run scripts, but an SVG shown as an image plays the
CSS animations in its own `<style>`, so that's all these use, with system fonts (an image can't
load any). Every animation ends on the still picture, which is all that shows with reduced
motion.
"""

from __future__ import annotations

import functools
import importlib.util
import math
import re
from html import escape
from pathlib import Path
from types import ModuleType
from typing import Any

import narwhals as nw
import numpy as np
import yaml

import glassdelta as gd
from glassdelta import _render
from glassdelta._effect_sizes import _REQUIRED_COLS
from glassdelta._heterogeneity import _METHODS_RE

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]

SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, 'Liberation Mono', monospace"
Z = 1.959963984540054  # the normal quantile of a 95% CI


def _load_logo() -> ModuleType:
    """`assets/logo/make_logo.py`, for the logo's drawing, palettes and animations."""
    spec = importlib.util.spec_from_file_location("make_logo", ROOT / "assets/logo/make_logo.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


LOGO = _load_logo()

# The logo's colors, with GitHub's for the panel and the text around them
THEMES = {
    "light": {
        **LOGO.PALETTES["light"],
        "panel": "#ffffff",
        "surface": "#f6f8fa",
        "border": "#d0d7de",
        "muted": "#59636e",
        "faint": "#8c959f",
        "grid": "#eaeef2",
    },
    "dark": {
        **LOGO.PALETTES["dark"],
        "panel": "#0d1117",
        "surface": "#161b22",
        "border": "#30363d",
        "muted": "#9198a1",
        "faint": "#6e7681",
        "grid": "#21262d",
    },
}

# The logo's animations (`draw`, `fade`, `drop` and `glint`, timed by `--t` and `--d`), and these.
# `flash` shows a readout for `--d`, then hides it; it's hidden when nothing animates, so that
# only the last readout shows.
CSS = (
    LOGO.CSS
    + f"""
text {{ font-family: {SANS}; }}
.mono {{ font-family: {MONO}; }}
.rise {{ animation: rise .7s cubic-bezier(.2,.8,.2,1) var(--t, 0s) both; }}
@keyframes rise {{ from {{ opacity: 0; transform: translateY(8px); }} }}
.pop {{ transform-box: fill-box; transform-origin: center;
       animation: pop .5s cubic-bezier(.3,1.6,.5,1) var(--t, 0s) both; }}
@keyframes pop {{ from {{ transform: scale(0); }} }}
.ping {{ opacity: 0; transform-box: fill-box; transform-origin: center;
        animation: ping var(--d) ease-out var(--t) infinite; }}
@keyframes ping {{ 0% {{ opacity: .9; transform: scale(1); }}
                  14%, 100% {{ opacity: 0; transform: scale(3.6); }} }}
.travel {{ opacity: 0; animation: travel .45s ease-in var(--t) forwards; }}
@keyframes travel {{ 0%, 85% {{ opacity: 1; }}
                    100% {{ opacity: 0; transform: translateX(var(--dx)); }} }}
.flash {{ opacity: 0; animation: flash var(--d) linear var(--t) forwards; }}
@keyframes flash {{ 0%, 99% {{ opacity: 1; }} 100% {{ opacity: 0; }} }}
"""
)


def at(start: float, duration: float | None = None, **more: str) -> str:
    """A `style` attribute setting when (and for how long) an animation runs."""
    d = f";--d:{duration:.2f}s" if duration is not None else ""
    extra = "".join(f";--{k}:{v}" for k, v in more.items())
    return f' style="--t:{start:.2f}s{d}{extra}"'


def n(v: float) -> str:
    """A coordinate, to a tenth."""
    return f"{v:.1f}".rstrip("0").rstrip(".")


def signed(text: str) -> str:
    """A number with a real minus sign."""
    return text.replace("-", "−")


def svg(t: dict[str, str], width: int, height: int, title: str, defs: str, body: list[str]) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}">\n'
        f"<title>{escape(title)}</title>\n<style>{CSS}</style>\n<defs>{defs}</defs>\n"
        f'<rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="14" '
        f'fill="{t["panel"]}" stroke="{t["border"]}"/>\n' + "\n".join(body) + "\n</svg>\n"
    )


def text(
    x: float,
    y: float,
    s: str,
    *,
    size: float = 12,
    fill: str,
    anchor: str = "start",
    weight: int = 400,
    cls: str = "",
    style: str = "",
) -> str:
    c = f' class="{cls}"' if cls else ""
    a = f' text-anchor="{anchor}"' if anchor != "start" else ""
    w = f' font-weight="{weight}"' if weight != 400 else ""
    return (
        f'<text{c} x="{n(x)}" y="{n(y)}" font-size="{size}"{w}{a} fill="{fill}"{style}>{s}</text>'
    )


# ── The data ──────────────────────────────────────────────────────────────────────────────


@functools.cache
def bcg() -> dict[str, Any]:
    """The BCG trials and their random-effects model, as in the README's Quick Start."""
    data = nw.from_native(gd.dat_bcg(), eager_only=True)
    cols = {name: data[name].to_list() for name in data.columns}
    es = gd.effect_size(gd.dat_bcg(), measure="RR", ai="tpos", bi="tneg", ci="cpos", di="cneg")
    m = gd.meta(es)
    labels = [f"{a}, {y}" for a, y in zip(cols["author"], cols["year"], strict=True)]
    return {"cols": cols, "labels": labels, "es": es, "m": m}


def counts() -> dict[str, int]:
    """The homepage's numbers (`tests/test_homepage.py` counts them the same way)."""
    config = yaml.safe_load((ROOT / "great-docs.yml").read_text())
    bias = [
        item
        for section in config["reference"]
        if section["title"] in {"Publication bias", "Trim-and-fill"}
        for item in section["contents"]
        if isinstance(item, str) and not item.endswith("_plot")
    ]
    return {
        "effect-size measures": len(_REQUIRED_COLS),
        "τ² estimators": len(_METHODS_RE),
        "kinds of plot": len([name for name in _render.__all__ if name.endswith("_plot")]),
        "publication-bias methods": len(bias),
    }


def log_axis(lo: float, hi: float, a: float, b: float):
    """A map from a ratio to x (or y) on a log scale, with `lo` at `a` and `hi` at `b`."""
    return lambda v: a + (math.log(v) - math.log(lo)) / (math.log(hi) - math.log(lo)) * (b - a)


# ── The hero ──────────────────────────────────────────────────────────────────────────────


def wordmark(t: dict[str, str], x: float, y: float, scale: float) -> tuple[str, str]:
    """The animated wordmark's definitions and drawing, its top left at (x, y).

    The name is the outlined path in `assets/logo/wordmark.svg`, so it needs no fonts.
    """
    defs, body = LOGO._logo(t, animated=True, small=False)
    source = (ROOT / "assets/logo/wordmark.svg").read_text()
    name = re.search(r'<g transform="translate\([^)]*\)"><path d="([^"]+)"', source)
    assert name
    body += (
        f'<g transform="translate({LOGO.NAME_X} {LOGO.BASELINE})"><path class="fade" '
        f'd="{name[1]}" fill="{t["ink"]}"{at(0.5)}/></g>'
    )
    return defs, f'<g transform="translate({n(x)} {n(y)}) scale({scale})">{body}</g>'


def hero(t: dict[str, str]) -> str:
    W, H, cx = 960, 340, 480
    top, bottom, half = 20, H - 20, 450
    rng = np.random.default_rng(23)

    # Simulated studies, more of them small (with large standard errors), as in most fields
    se = rng.uniform(0.07, 1.0, 110) ** 0.8
    yi = rng.normal(0, se)
    xs, ys = cx + yi / Z * half, top + se * (bottom - top)

    logo_defs, logo = wordmark(t, cx - 476 * 0.84 / 2, 36, 0.84)
    defs = (
        logo_defs
        + f'<radialGradient id="hush" gradientUnits="userSpaceOnUse" cx="{cx}" cy="176" r="420" '
        f'gradientTransform="translate({cx} 176) scale(1 .42) translate(-{cx} -176)">'
        '<stop offset=".55" stop-color="#fff" stop-opacity=".16"/>'
        '<stop offset=".95" stop-color="#fff"/></radialGradient>'
        f'<mask id="quiet"><rect width="{W}" height="{H}" fill="url(#hush)"/></mask>'
        f'<clipPath id="panel"><rect x="1" y="1" width="{W - 2}" height="{H - 2}" rx="13"/>'
        "</clipPath>"
    )

    # The funnel, behind everything, and quieter behind the words
    funnel = [
        f'<path class="fade" d="M{cx},{top} L{cx - half},{bottom} H{cx + half} Z" '
        f'fill="{t["blue"]}" fill-opacity=".05"{at(0.1)}/>',
        f'<path class="draw" pathLength="1" d="M{cx - half},{bottom} L{cx},{top} L{cx + half},'
        f'{bottom}" fill="none" stroke="{t["blue"]}" stroke-opacity=".5" stroke-width="1.5"'
        f"{at(0.1, 1.2)}/>",
    ]
    order = np.argsort(ys)
    for rank, i in enumerate(order):
        r = 2.2 + 3.2 * (1 - se[i])
        funnel.append(
            f'<circle class="drop" cx="{n(xs[i])}" cy="{n(ys[i])}" r="{n(r)}" '
            f'fill="{t["blue"]}" fill-opacity=".7"{at(0.25 + 1.7 * rank / len(order))}/>'
        )
    # Now and then a study lights up, away from the words
    lit = [i for i in order if abs(xs[i] - cx) > 230 and ys[i] > 60]
    for i in rng.choice(lit, size=min(12, len(lit)), replace=False):
        r = 2.2 + 3.2 * (1 - se[i])
        funnel.append(
            f'<circle class="ping" cx="{n(xs[i])}" cy="{n(ys[i])}" r="{n(r)}" fill="none" '
            f'stroke="{t["orange"]}" stroke-width="1.5"'
            f"{at(3.5 + rng.uniform(0, 7), rng.uniform(6, 11))}/>"
        )
    body = [f'<g clip-path="url(#panel)" mask="url(#quiet)">{"".join(funnel)}</g>', logo]

    body.append(
        text(
            cx,
            184,
            "Meta-analysis in Python, from effect sizes to publication bias",
            size=19,
            weight=500,
            fill=t["muted"],
            anchor="middle",
            cls="rise",
            style=at(1.9),
        )
    )
    for i, (label, value) in enumerate(counts().items()):
        x = cx + (i - 1.5) * 184
        body.append(
            f'<g class="rise"{at(2.1 + 0.08 * i)}>'
            + text(x, 234, str(value), size=26, weight=700, fill=t["blue"], anchor="middle")
            + text(x, 256, label, size=13, fill=t["muted"], anchor="middle")
            + "</g>"
        )
    body.append(
        f'<g class="rise"{at(2.5)}><rect x="{cx - 116}" y="280" width="232" height="34" rx="8" '
        f'fill="{t["surface"]}" stroke="{t["border"]}"/>'
        f'<text class="mono" x="{cx}" y="302" font-size="14" text-anchor="middle" '
        f'fill="{t["ink"]}"><tspan fill="{t["faint"]}">$</tspan> pip install glassdelta</text></g>'
    )
    title = (
        "glassdelta: meta-analysis in Python, from effect sizes to publication bias. "
        + ", ".join(f"{v} {k}" for k, v in counts().items())
        + "."
    )
    return svg(t, W, H, title, defs, body)


# ── From data to a pooled estimate ─────────────────────────────────────────────────────────


def pipeline(t: dict[str, str]) -> str:
    W, H = 960, 404
    d = bcg()
    cols, labels, es, m = d["cols"], d["labels"], d["es"], d["m"]
    yi, sei = np.asarray(es.yi), np.sqrt(np.asarray(es.vi))
    lows, highs = np.exp(yi - Z * sei), np.exp(yi + Z * sei)
    weights = np.asarray(m.weights)

    row = lambda i: 92 + 19 * i  # noqa: E731
    pooled_y, axis_y = 352, 372
    fx = log_axis(min(lows) * 0.8, max(highs) * 1.25, 452, 700)
    number_x = {"tpos": 238, "tneg": 298, "cpos": 346, "cneg": 404}

    body = []
    steps = [
        (28, "gd.dat_bcg()", "13 trials, as 2×2 tables"),
        (452, 'gd.effect_size(…, measure="RR")', "a risk ratio for each"),
        (728, "gd.meta(es)", "random effects, τ² by REML"),
    ]
    for i, (x, call, note) in enumerate(steps):
        body.append(
            f'<g class="rise"{at(0.1 + 0.6 * i)}>'
            + text(x, 32, escape(call), size=13, weight=600, fill=t["blue"], cls="mono")
            + text(x, 50, note, size=12, fill=t["muted"])
            + "</g>"
        )
    for x, start in ((424, 0.6), (710, 1.2)):
        body.append(
            f'<path class="fade" d="M{x},26 l7,6 l-7,6" fill="none" stroke="{t["faint"]}" '
            f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round"{at(start)}/>'
        )

    # The table
    header = text(28, 74, "Trial", size=11, weight=600, fill=t["muted"])
    for name, x in number_x.items():
        header += text(x, 74, name, size=11, weight=600, fill=t["muted"], anchor="end", cls="mono")
    body.append(f'<g class="fade"{at(0.2)}>{header}</g>')
    for i, label in enumerate(labels):
        cells = text(28, row(i), escape(label), size=12, fill=t["ink"])
        for name, x in number_x.items():
            cells += text(
                x, row(i), f"{cols[name][i]}", size=11.5, fill=t["ink"], anchor="end", cls="mono"
            )
        body.append(f'<g class="rise"{at(0.3 + 0.05 * i)}>{cells}</g>')
    body.append(
        f'<line class="fade" x1="28" y1="{pooled_y - 18}" x2="700" y2="{pooled_y - 18}" '
        f'stroke="{t["border"]}"{at(2.6)}/>'
        + text(
            28,
            pooled_y + 4,
            "Pooled",
            size=12,
            weight=700,
            fill=t["ink"],
            cls="fade",
            style=at(2.9),
        )
    )

    # The forest
    grid = [
        f'<line x1="{n(fx(1))}" y1="66" x2="{n(fx(1))}" y2="{axis_y}" stroke="{t["faint"]}" '
        'stroke-dasharray="3 3"/>',
        f'<line x1="452" y1="{axis_y}" x2="700" y2="{axis_y}" stroke="{t["faint"]}"/>',
    ]
    for tick in (0.1, 0.25, 0.5, 1, 2, 5):
        x = fx(tick)
        if 452 <= x <= 700:
            grid.append(
                f'<line x1="{n(x)}" y1="{axis_y}" x2="{n(x)}" y2="{axis_y + 4}" '
                f'stroke="{t["faint"]}"/>'
                + text(x, axis_y + 18, f"{tick:g}", size=11, fill=t["muted"], anchor="middle")
            )
    body.append(f'<g class="fade"{at(1.0)}>{"".join(grid)}</g>')
    for i in range(len(labels)):
        y, x = row(i) - 4, fx(math.exp(yi[i]))
        start = 1.3 + 0.09 * i
        side = 5 + 9 * math.sqrt(weights[i] / weights.max())
        body.append(
            f'<circle class="travel" cx="410" cy="{y}" r="2.6" fill="{t["orange"]}"'
            f"{at(start - 0.45, dx=f'{n(x - 410)}px')}/>"
            f'<line class="draw" pathLength="1" x1="{n(fx(lows[i]))}" y1="{y}" '
            f'x2="{n(fx(highs[i]))}" y2="{y}" stroke="{t["blue"]}" stroke-width="1.6"'
            f"{at(start, 0.4)}/>"
            f'<rect class="pop" x="{n(x - side / 2)}" y="{n(y - side / 2)}" width="{n(side)}" '
            f'height="{n(side)}" fill="{t["blue"]}" fill-opacity=".85"{at(start + 0.15)}/>'
        )
    est, lo, hi = math.exp(m.estimate), math.exp(m.ci_low), math.exp(m.ci_high)
    py = pooled_y
    body.append(
        f'<line class="fade" x1="{n(fx(math.exp(m.pred_low)))}" y1="{py}" '
        f'x2="{n(fx(math.exp(m.pred_high)))}" y2="{py}" stroke="{t["orange"]}" '
        f'stroke-width="1.5" stroke-dasharray="4 3"{at(2.9)}/>'
        f'<polygon class="pop" points="{n(fx(lo))},{py} {n(fx(est))},{py - 8} {n(fx(hi))},{py} '
        f'{n(fx(est))},{py + 8}" fill="{t["orange"]}"{at(3.1)}/>'
    )

    # The result
    x0, x1 = 746, 918
    card = [
        f'<rect x="728" y="64" width="208" height="326" rx="10" fill="{t["surface"]}" '
        f'stroke="{t["border"]}"/>',
        text(x0, 92, "Pooled risk ratio", size=12.5, fill=t["muted"]),
        text(x0, 132, f"{est:.3f}", size=36, weight=700, fill=t["ink"]),
        text(x0, 154, f"95% CI {lo:.3f} to {hi:.3f}", size=12.5, fill=t["muted"]),
    ]
    stats = [
        ("τ²", f"{m.tau2:.3f}"),
        ("I²", f"{m.i2:.1f}%"),
        (f"Q({m.q_df})", f"{m.q:.1f}"),
        ("95% PI", f"{math.exp(m.pred_low):.3f} to {math.exp(m.pred_high):.3f}"),
    ]
    for j, (label, value) in enumerate(stats):
        y = 186 + 22 * j
        card.append(text(x0, y, label, size=12.5, fill=t["muted"]))
        card.append(text(x1, y, value, size=12.5, weight=600, fill=t["ink"], anchor="end"))
    card.append(text(x0, 282, "and then:", size=12, fill=t["muted"]))
    body.append(f'<g class="fade"{at(3.3)}>{"".join(card)}</g>')
    methods = (".forest()", ".funnel()", ".metareg()", ".trimfill()", ".loo()", ".to_gt()")
    for j, method in enumerate(methods):
        x, y = x0 + 88 * (j % 2), 294 + 30 * (j // 2)
        body.append(
            f'<g class="rise"{at(3.7 + 0.08 * j)}><rect x="{x}" y="{y}" width="82" height="24" '
            f'rx="6" fill="{t["panel"]}" stroke="{t["border"]}"/>'
            + text(x + 41, y + 16, method, size=11.5, fill=t["blue"], anchor="middle", cls="mono")
            + "</g>"
        )

    title = (
        "The 13 BCG trials going from 2×2 tables (gd.dat_bcg()) to a risk ratio for each "
        "(gd.effect_size()) to a random-effects model (gd.meta()). Pooled risk ratio "
        f"{est:.3f}, 95% CI {lo:.3f} to {hi:.3f}; τ² = {m.tau2:.3f}, I² = {m.i2:.1f}%."
    )
    return svg(t, W, H, title, "", body)


# ── As the trials came in ──────────────────────────────────────────────────────────────────


def cumulative(t: dict[str, str]) -> str:
    W, H = 960, 320
    d = bcg()
    years = np.asarray(d["cols"]["year"])
    order = np.argsort(years, kind="stable")
    c = d["m"].cumulative(order=order)
    est, lows, highs = (np.exp(np.asarray(v)) for v in (c.estimates, c.ci_lows, c.ci_highs))
    years, labels = years[order], [d["labels"][i] for i in order]

    left, right, top, bottom = 76, 690, 56, 262
    fx = lambda year: left + (year - 1946) / (1982 - 1946) * (right - left)  # noqa: E731
    fy = log_axis(min(lows) * 0.85, max(highs) * 1.15, bottom, top)

    body = [
        text(
            28,
            32,
            "The pooled risk ratio after each trial, in the order they were published",
            size=13.5,
            weight=600,
            fill=t["ink"],
            cls="fade",
            style=at(0.1),
        ),
        text(
            right,
            32,
            "m.cumulative(order=…)",
            size=12,
            fill=t["muted"],
            anchor="end",
            cls="mono fade",
            style=at(0.1),
        ),
    ]
    grid = []
    for tick in (0.2, 0.5, 1):
        y = fy(tick)
        dash = ' stroke-dasharray="4 3"' if tick == 1 else ""
        color = t["faint"] if tick == 1 else t["grid"]
        grid.append(
            f'<line x1="{left}" y1="{n(y)}" x2="{right}" y2="{n(y)}" stroke="{color}"{dash}/>'
            + text(left - 8, y + 4, f"{tick:g}", size=11, fill=t["muted"], anchor="end")
        )
    for year in (1950, 1960, 1970, 1980):
        grid.append(
            text(fx(year), bottom + 20, str(year), size=11, fill=t["muted"], anchor="middle")
        )
    grid.append(
        f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="{t["faint"]}"/>'
    )
    body.append(f'<g class="fade"{at(0.2)}>{"".join(grid)}</g>')
    body.append(
        text(
            left,
            bottom + 42,
            "Risk ratio (log scale), with its 95% CI",
            size=11.5,
            fill=t["muted"],
            cls="fade",
            style=at(0.2),
        )
    )

    step, first = 0.6, 0.6
    k = len(est)
    for i in range(k):
        start = first + step * i
        x0, x1 = fx(years[i]), fx(years[i + 1]) if i + 1 < k else fx(1981.5)
        body.append(
            f'<rect class="fade" x="{n(x0)}" y="{n(fy(highs[i]))}" width="{n(x1 - x0)}" '
            f'height="{n(fy(lows[i]) - fy(highs[i]))}" fill="{t["blue"]}" fill-opacity=".14"'
            f"{at(start)}/>"
        )
        y_from = fy(est[i - 1]) if i else fy(est[i])
        body.append(
            f'<path class="draw" pathLength="1" d="M{n(x0)},{n(y_from)} V{n(fy(est[i]))} '
            f'H{n(x1)}" fill="none" stroke="{t["blue"]}" stroke-width="2.4" '
            f'stroke-linejoin="round"{at(start, 0.4)}/>'
        )
        body.append(
            f'<line class="draw" pathLength="1" x1="{n(x0)}" y1="{bottom}" x2="{n(x0)}" '
            f'y2="{bottom - 7}" stroke="{t["orange"]}" stroke-width="2"{at(start, 0.2)}/>'
        )
    for i in range(k):
        body.append(
            f'<circle class="pop" cx="{n(fx(years[i]))}" cy="{n(fy(est[i]))}" r="3.6" '
            f'fill="{t["panel"]}" stroke="{t["blue"]}" stroke-width="2"'
            f"{at(first + step * i + 0.1)}/>"
        )

    # The readout, one for each step; only the last stays
    body.append(
        f'<rect class="fade" x="718" y="{top - 8}" width="218" height="{bottom - top + 30}" '
        f'rx="10" fill="{t["surface"]}" stroke="{t["border"]}"{at(0.2)}/>'
    )
    x0 = 736
    for i in range(k):
        trials = "trial" if i == 0 else "trials"
        readout = (
            text(x0, 78, "With", size=12, fill=t["muted"])
            + text(x0, 98, escape(labels[i]), size=13, weight=600, fill=t["ink"])
            + text(x0, 116, f"{i + 1} {trials} in all", size=12, fill=t["muted"])
            + text(x0, 160, f"{est[i]:.3f}", size=34, weight=700, fill=t["blue"])
            + text(x0, 182, f"95% CI {lows[i]:.3f} to {highs[i]:.3f}", size=12.5, fill=t["muted"])
            + text(x0, 214, "I²", size=12.5, fill=t["muted"])
            + text(918, 214, f"{c.i2s[i]:.1f}%", size=12.5, weight=600, fill=t["ink"], anchor="end")
            + text(x0, 236, "τ²", size=12.5, fill=t["muted"])
            + text(
                918, 236, f"{c.tau2s[i]:.3f}", size=12.5, weight=600, fill=t["ink"], anchor="end"
            )
        )
        start = first + step * i
        style = at(start) if i == k - 1 else at(start, step)
        body.append(f'<g class="{"rise" if i == k - 1 else "flash"}"{style}>{readout}</g>')

    title = (
        f"A cumulative meta-analysis of the {k} BCG trials, in the order they were published, "
        f"{years[0]} to {years[-1]}: the pooled risk ratio and its 95% CI after each trial. "
        f"It starts at {est[0]:.3f} ({lows[0]:.3f} to {highs[0]:.3f}) with {labels[0]}, "
        f"and ends at {est[-1]:.3f} ({lows[-1]:.3f} to {highs[-1]:.3f}) with all {k}, "
        f"while I² grows from {c.i2s[0]:.0f}% to {c.i2s[-1]:.1f}%."
    )
    return svg(t, W, H, title, "", body)


# ── Publication bias ───────────────────────────────────────────────────────────────────────


def bias(t: dict[str, str]) -> str:
    W, H = 960, 336
    d = bcg()
    es, m = d["es"], d["m"]
    yi, sei = np.asarray(es.yi), np.sqrt(np.asarray(es.vi))
    tf, egger, begg = m.trimfill(), m.egger_test(), m.begg_test()
    fsn, pu, doi = m.failsafe(), m.puniform(), m.doi()

    left, right, top, bottom = 72, 540, 50, 272
    se_max = 0.8
    fx = log_axis(0.09, 2.7, left, right)
    fy = lambda se: top + se / se_max * (bottom - top)  # noqa: E731
    mu = math.exp(m.estimate)

    body = [
        text(
            28, 30, "Funnel plot", size=13.5, weight=600, fill=t["ink"], cls="fade", style=at(0.1)
        ),
        text(
            right,
            30,
            "m.funnel()",
            size=12,
            fill=t["muted"],
            anchor="end",
            cls="mono fade",
            style=at(0.1),
        ),
    ]
    grid = [f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="{t["faint"]}"/>']
    for tick in (0.1, 0.2, 0.5, 1, 2):
        x = fx(tick)
        grid.append(
            f'<line x1="{n(x)}" y1="{bottom}" x2="{n(x)}" y2="{bottom + 4}" stroke="{t["faint"]}"/>'
            + text(x, bottom + 18, f"{tick:g}", size=11, fill=t["muted"], anchor="middle")
        )
    for tick in (0, 0.2, 0.4, 0.6, 0.8):
        grid.append(
            text(left - 8, fy(tick) + 4, f"{tick:g}", size=11, fill=t["muted"], anchor="end")
        )
    grid.append(
        text(
            left,
            bottom + 40,
            "Risk ratio (log scale) against its standard error",
            size=11.5,
            fill=t["muted"],
        )
    )
    body.append(f'<g class="fade"{at(0.2)}>{"".join(grid)}</g>')

    apex, base_y = (fx(mu), fy(0)), fy(se_max)
    lo_x, hi_x = fx(mu * math.exp(-Z * se_max)), fx(mu * math.exp(Z * se_max))
    body.append(
        f'<path class="fade" d="M{n(apex[0])},{n(apex[1])} L{n(lo_x)},{n(base_y)} H{n(hi_x)} Z" '
        f'fill="{t["blue"]}" fill-opacity=".07"{at(0.3)}/>'
        f'<path class="fade" d="M{n(lo_x)},{n(base_y)} L{n(apex[0])},{n(apex[1])} '
        f'L{n(hi_x)},{n(base_y)}" fill="none" stroke="{t["blue"]}" stroke-opacity=".6" '
        f'stroke-dasharray="5 4" stroke-width="1.4"{at(0.3)}/>'
        f'<line class="draw" pathLength="1" x1="{n(apex[0])}" y1="{top}" x2="{n(apex[0])}" '
        f'y2="{bottom}" stroke="{t["ink"]}" stroke-width="1.6"{at(0.5, 0.8)}/>'
    )
    for rank, i in enumerate(np.argsort(sei)):
        body.append(
            f'<circle class="drop" cx="{n(fx(math.exp(yi[i])))}" cy="{n(fy(sei[i]))}" r="5" '
            f'fill="{t["blue"]}" fill-opacity=".85"{at(0.8 + 0.08 * rank)}/>'
        )
    adjusted = math.exp(tf.adjusted.estimate)
    for y, v in zip(tf.filled_yi, tf.filled_vi, strict=True):
        body.append(
            f'<circle class="pop" cx="{n(fx(math.exp(y)))}" cy="{n(fy(math.sqrt(v)))}" r="5" '
            f'fill="{t["panel"]}" stroke="{t["orange"]}" stroke-width="2.2"{at(2.9)}/>'
        )
    body.append(
        f'<line class="draw" pathLength="1" x1="{n(fx(adjusted))}" y1="{top}" '
        f'x2="{n(fx(adjusted))}" y2="{bottom}" stroke="{t["orange"]}" stroke-width="1.8"'
        f"{at(3.1, 0.7)}/>"
    )
    ly = bottom + 36
    legend = (
        f'<circle cx="{right - 204}" cy="{ly}" r="4.5" fill="{t["blue"]}"/>'
        + text(right - 194, ly + 4, "a trial", size=11.5, fill=t["muted"])
        + f'<circle cx="{right - 140}" cy="{ly}" r="4.5" fill="{t["panel"]}" '
        f'stroke="{t["orange"]}" stroke-width="2"/>'
        + text(right - 130, ly + 4, "imputed by trim-and-fill", size=11.5, fill=t["muted"])
    )
    body.append(f'<g class="fade"{at(2.9)}>{legend}</g>')

    # The checks
    x0, x1 = 596, 918
    body.append(
        f'<rect class="fade" x="576" y="44" width="360" height="270" rx="10" '
        f'fill="{t["surface"]}" stroke="{t["border"]}"{at(0.2)}/>'
    )
    k0 = len(tf.filled_yi)
    checks = [
        ("Egger's test", "m.egger_test()", f"p = {egger.pval:.3f}"),
        ("Begg's test", "m.begg_test()", f"p = {begg.pval:.3f}"),
        ("Trim-and-fill", "m.trimfill()", f"{k0} imputed, RR {mu:.3f} → {adjusted:.3f}"),
        ("Fail-safe N", "m.failsafe()", f"{fsn.n_rosenthal:,} studies"),
        ("p-uniform", "m.puniform()", f"RR {math.exp(pu.estimate):.3f}"),
        ("LFK index", "m.doi()", signed(f"{doi.lfk:.2f}, {doi.lfk_interpretation}")),
    ]
    for j, (name, call, result) in enumerate(checks):
        y = 72 + 42 * j
        body.append(
            f'<g class="rise"{at(1.9 + 0.3 * j)}>'
            + text(x0, y, name, size=13.5, weight=600, fill=t["ink"])
            + text(x0, y + 17, call, size=11.5, fill=t["muted"], cls="mono")
            + text(x1, y + 8, escape(result), size=13, fill=t["ink"], anchor="end")
            + "</g>"
        )

    title = (
        f"A funnel plot of the {m.k} BCG trials, with the study that trim-and-fill imputes on "
        f"the right, moving the pooled risk ratio from {mu:.3f} to {adjusted:.3f}. Beside it, "
        "six checks for publication bias: "
        + "; ".join(f"{name}, {result}" for name, _, result in checks)
        + "."
    )
    return svg(t, W, H, title, "", body)


FIGURES = {"hero": hero, "pipeline": pipeline, "cumulative": cumulative, "bias": bias}


def figures() -> dict[str, str]:
    """Each file's name and contents."""
    return {
        f"{name}.{theme}.svg": draw(t)
        for name, draw in FIGURES.items()
        for theme, t in THEMES.items()
    }


def main() -> None:
    for name, content in figures().items():
        path = OUT / name
        path.write_text(content, encoding="utf-8")
        print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
