"""Write the glassdelta logo: a funnel plot drawn as a glass Δ.

Run from the repository root: `python assets/logo/make_logo.py`. It writes, in this directory:

- `logo.svg` and `logo-dark.svg`: the static logo, for light and dark backgrounds
- `logo-hero.svg` and `logo-hero-dark.svg`: the same logo, animated once on load (the homepage
  hero and the README)
- `mark.svg` and `mark-dark.svg`: a simplified logo for 32 px and less (the navbar)
- `favicon.png`: the mark at 512 px with opaque glass, so that it reads on light and dark browser
  tabs; the docs build makes the ICO and the smaller PNGs from it

The PNG is rendered with headless Chrome, found at `$CHROME` or the usual macOS location. The
animated files end on the static picture, and show only that when reduced motion is on.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

OUT = Path(__file__).parent
CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")

PALETTES = {
    "light": {"blue": "#1e6091", "orange": "#e07020", "glass": "#1e6091", "glint": "#ffffff"},
    "dark": {"blue": "#5aa9e6", "orange": "#f0883a", "glass": "#5aa9e6", "glint": "#ffffff"},
    # Opaque facets (`facet_left` and `facet_right`) instead of the tinted glass
    "favicon": {
        "blue": "#1e6091",
        "orange": "#e07020",
        "glass": "#1e6091",
        "glint": "#ffffff",
        "facet_left": "#e9f1f8",
        "facet_right": "#c9dcee",
    },
}

# Elements start hidden only inside their keyframes (`both` fill mode), so with no animation, or
# reduced motion, the static picture shows.
CSS = """
.draw { stroke-dasharray: 1;
        animation: draw var(--d, .8s) var(--t, 0s) cubic-bezier(.6,0,.3,1) both; }
.fade { animation: fade .6s var(--t, 0s) ease-out both; }
.drop { animation: drop .55s var(--t, 0s) cubic-bezier(.3,1.6,.6,1) both; }
.glint { animation: glint 1s var(--t, 0s) ease-in-out both; }
@keyframes draw { from { stroke-dashoffset: 1; } to { stroke-dashoffset: 0; } }
@keyframes fade { from { opacity: 0; } }
@keyframes drop { from { opacity: 0; transform: translateY(-34px); } }
@keyframes glint { from { transform: translateX(-90px); } to { transform: translateX(150px); } }
@media (prefers-reduced-motion: reduce) {
  * { animation: none !important; }
  .glint { display: none; }
}
"""

# The triangle: apex, bottom left and bottom right, in a 120 × 120 view box
AX, AY, LX, RX, BY = 60, 10, 10, 110, 104


def _t(seconds: float, duration: float | None = None) -> str:
    """A `style` attribute setting the start time (and duration) of an animation."""
    d = f"; --d: {duration}s" if duration is not None else ""
    return f' style="--t: {seconds}s{d}"'


def logo(c: dict[str, str], animated: bool = False, small: bool = False) -> str:
    """The logo as SVG: studies inside the funnel, the pooled estimate down the middle.

    The glass has two facets that meet at the pooled estimate, a highlight inside the left edge
    and, when animated, a glint that sweeps across it. `small` draws three larger dots and
    thicker lines, for sizes of 32 px and less.
    """
    pts = f"{AX},{AY} {LX},{BY} {RX},{BY}"
    defs = (
        f'<clipPath id="tri"><polygon points="{pts}"/></clipPath>'
        '<linearGradient id="band" x1="0" x2="1">'
        f'<stop offset="0" stop-color="{c["glint"]}" stop-opacity="0"/>'
        f'<stop offset=".5" stop-color="{c["glint"]}" stop-opacity=".6"/>'
        f'<stop offset="1" stop-color="{c["glint"]}" stop-opacity="0"/></linearGradient>'
    )
    if "facet_left" in c:
        left, right = f'fill="{c["facet_left"]}"', f'fill="{c["facet_right"]}"'
    else:
        left = f'fill="{c["glass"]}" fill-opacity=".1"'
        right = f'fill="{c["glass"]}" fill-opacity=".26"'

    fade = ' class="fade"' + _t(0.5) if animated else ""
    body = (
        f"<g{fade}>"
        f'<polygon points="{AX},{AY} {LX},{BY} {AX},{BY}" {left}/>'
        f'<polygon points="{AX},{AY} {AX},{BY} {RX},{BY}" {right}/>'
        f'<line x1="57" y1="28.8" x2="38" y2="68.3" stroke="{c["glint"]}" stroke-opacity=".75" '
        'stroke-width="3" stroke-linecap="round"/></g>'
    )

    if small:
        dots, r, (y1, y2, w), sw = [(72, 56), (42, 78), (84, 90)], 7, (26, 96, 7), 10
    else:
        dots = [(67, 40), (52, 54), (75, 64), (37, 80), (68, 86), (90, 93), (26, 95)]
        r, (y1, y2, w), sw = 4.2, (20, 100, 3.5), 6
    for i, (x, y) in enumerate(dots):
        a = ' class="drop"' + _t(0.8 + 0.11 * i) if animated else ""
        body += f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c["blue"]}"{a}/>'
    a = ' class="draw" pathLength="1"' + _t(1.75, 0.6) if animated else ""
    body += (
        f'<line x1="{AX}" y1="{y1}" x2="{AX}" y2="{y2}" stroke="{c["orange"]}" '
        f'stroke-width="{w}" stroke-linecap="round"{a}/>'
    )

    # The outline starts at the middle of the base, so the seam of the drawn stroke is on a
    # straight edge rather than at a corner.
    a = ' class="draw" pathLength="1"' + _t(0, 0.9) if animated else ""
    body += (
        f'<path d="M{AX},{BY} L{LX},{BY} L{AX},{AY} L{RX},{BY} Z" fill="none" '
        f'stroke="{c["blue"]}" stroke-width="{sw}" stroke-linejoin="round"{a}/>'
    )
    if animated:
        body += (
            '<g clip-path="url(#tri)"><rect class="glint" x="0" y="-20" width="34" height="160" '
            f'fill="url(#band)" transform="skewX(-20)"{_t(2.3)}/></g>'
        )

    style = f"<style>{CSS}</style>" if animated else ""
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120" role="img" '
        f'aria-label="glassdelta"><title>glassdelta</title>{style}<defs>{defs}</defs>{body}'
        "</svg>\n"
    )


def render_png(svg: str, path: Path, size: int) -> None:
    """Render SVG as a square PNG on a transparent background, with headless Chrome."""
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "page.html"
        page.write_text(
            "<html><body style='margin:0;background:transparent'>"
            f"<div style='width:{size}px;height:{size}px'>{svg}</div></body></html>"
        )
        subprocess.run(
            [
                CHROME,
                "--headless=new",
                "--disable-gpu",
                "--hide-scrollbars",
                "--default-background-color=00000000",
                f"--window-size={size},{size}",
                f"--screenshot={path}",
                page.as_uri(),
            ],
            check=True,
            capture_output=True,
        )


def main() -> None:
    for mode in ("light", "dark"):
        c, suffix = PALETTES[mode], "-dark" if mode == "dark" else ""
        (OUT / f"logo{suffix}.svg").write_text(logo(c))
        (OUT / f"logo-hero{suffix}.svg").write_text(logo(c, animated=True))
        (OUT / f"mark{suffix}.svg").write_text(logo(c, small=True))
    render_png(logo(PALETTES["favicon"], small=True), OUT / "favicon.png", 512)


if __name__ == "__main__":
    main()
