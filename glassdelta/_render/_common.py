"""Helpers the renderers share: result checks, inline chart data and forest-plot encodings."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from glassdelta._result import _LOG_MEASURES, _back_transform

if TYPE_CHECKING:
    from collections.abc import Callable


def _check_result(obj: Any, expected: str, func: str, source: str) -> None:
    """Raise a TypeError unless `obj` is the glassdelta result class named `expected`."""
    import glassdelta
    from glassdelta._effect_sizes import EffectSizeResult

    if not isinstance(obj, getattr(glassdelta, expected)):
        article = "an" if expected[0] in "AEIOU" else "a"
        hint = (
            f" {article.capitalize()} {expected} keeps the effect sizes it was fitted to, so `es`"
            " is no longer passed."
            if isinstance(obj, EffectSizeResult)
            else ""
        )
        raise TypeError(
            f"{func}() needs {article} {expected} from {source}; got {type(obj).__name__}.{hint}"
        )


def _json_column(values: Any) -> list[Any]:
    """Convert one column to JSON values as Altair converts a pandas column.

    The column's type is inferred as pandas infers it: integers stay integers unless the column
    also has floats or missing values, and NumPy scalars become Python ones. Missing and
    non-finite floats become `None` (null), as Altair's `sanitize_dataframe()` makes them.
    """
    if isinstance(values, np.ndarray):
        arr = values
    else:
        items = list(values)
        present = [v for v in items if v is not None]
        numbers = (int, float, np.integer, np.floating)
        if present and all(isinstance(v, (bool, np.bool_)) for v in items):
            arr = np.array(items, dtype=bool)
        elif present and all(
            isinstance(v, numbers) and not isinstance(v, (bool, np.bool_)) for v in present
        ):
            floats = len(present) < len(items) or any(
                isinstance(v, (float, np.floating)) for v in present
            )
            arr = np.array(
                [np.nan if v is None else v for v in items], dtype=float if floats else int
            )
        else:
            arr = np.empty(len(items), dtype=object)
            arr[:] = items
    kind = arr.dtype.kind
    if kind == "f":
        return [float(v) if np.isfinite(v) else None for v in arr]
    if kind in "iu":
        return [int(v) for v in arr]
    if kind == "b":
        return [bool(v) for v in arr]
    return [
        None if v is None or (isinstance(v, float) and not np.isfinite(v)) else v
        for v in arr.tolist()
    ]


def _records(data: dict[str, Any] | list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rows of JSON values from columns or from rows, as `pd.DataFrame(data)` would give them.

    Rows that lack a key get a missing value there, and the columns are in the order the keys
    first appear.
    """
    if isinstance(data, list):
        names = list(dict.fromkeys(key for row in data for key in row))
        data = {name: [row.get(name) for row in data] for name in names}
    columns = {name: _json_column(values) for name, values in data.items()}
    return [dict(zip(columns, row, strict=True)) for row in zip(*columns.values(), strict=True)]


def _inline(data: dict[str, Any] | list[dict[str, Any]]) -> Any:
    """Altair data from columns or rows, without a data-frame library.

    The chart spec is the same as for `alt.Chart(pd.DataFrame(data))`: Altair moves the values
    into the spec's `datasets`, named by a hash of the values. Rows from `_records()` pass through
    unchanged.
    """
    import altair as alt

    return alt.InlineData(values=_records(data))


def _fmt_ci(v: float, lo: float, hi: float) -> str:
    """An estimate with its CI, as a forest plot's statistics column shows it."""
    return f"{v:.3f} [{lo:.3f}, {hi:.3f}]"


def _back_transformer(measure: str, back_transform: bool) -> Callable[[float], float]:
    """A function giving a value back-transformed for `measure`, or as it is, as a float."""

    def bt(v: float) -> float:
        return float(_back_transform(v, measure)) if back_transform else float(v)

    return bt


def _p_eq(p: float) -> str:
    """`p = 0.012`, or `p < 0.001`, as a plot's footer shows a p-value."""
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def _log_axis(measure: str, back_transform: bool) -> bool:
    """Whether a forest-type plot draws its x-axis on a log scale.

    Exponentiated ratios keep their log-scale positions and only the tick labels are ratios, as
    metafor's `atransf = exp` draws them. Other back-transforms (`PLO`, `ZCOR`, `PFT`) move the
    points, as metafor's `transf =` does.
    """
    return back_transform and measure in _LOG_MEASURES


def _ratio_ticks(lo: float, hi: float) -> list[float]:
    """Ticks for a log axis from `lo` to `hi`: powers of ten, or 1, 2 and 5 times them.

    A range too narrow for three of these gets evenly spaced ticks, at a step of 1, 2 or 5 times a
    power of ten.
    """
    decades = range(math.floor(math.log10(lo)), math.ceil(math.log10(hi)) + 1)
    for mantissas in ((1,), (1, 2, 5)):
        ticks = [float(f"{m}e{d}") for d in decades for m in mantissas]
        ticks = [t for t in ticks if lo <= t <= hi]
        if len(ticks) >= 3:
            return ticks
    mag = 10.0 ** math.floor(math.log10((hi - lo) / 5))
    step = next(m * mag for m in (1, 2, 5, 10) if (hi - lo) / (m * mag) < 8.5)
    n = math.ceil(lo / step - 1e-9)
    return [float(f"{t * step:.10g}") for t in range(n, math.floor(hi / step + 1e-9) + 1)]


def _x_scale(values: Any, *, log: bool, pad: float = 0.08) -> Any:
    """The x scale of a forest-type plot: the range of `values`, padded by `pad` of it per side.

    On a log scale the range and its padding are those of the logs of the values.
    """
    import altair as alt

    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v) & (v > 0)] if log else v[np.isfinite(v)]
    if log:
        v = np.log(v)
    if v.size == 0:
        v = np.array([-1.0, 1.0])
    lo, hi = float(v.min()), float(v.max())
    x_pad = max((hi - lo) * pad, 1e-6)
    lo, hi = lo - x_pad, hi + x_pad
    if log:
        return alt.Scale(type="log", domain=[math.exp(lo), math.exp(hi)], nice=False)
    return alt.Scale(domain=[lo, hi])


def _x_axis(x_scale: Any, title: str | None) -> Any:
    """The x-axis for `x_scale`: the ticks of `_ratio_ticks` on a log scale, five otherwise."""
    import altair as alt

    style: dict[str, Any] = {"titleFontSize": 11, "labelFontSize": 10}
    if x_scale.to_dict().get("type") == "log":
        # Vega's log-scale labels use SI prefixes ("200m") and drop some ticks; `~g` doesn't.
        style |= {"labelExpr": "format(datum.value, '~g')", "labelOverlap": "greedy"}
        return alt.Axis(title=title, values=_ratio_ticks(*x_scale.domain), **style)
    return alt.Axis(title=title, tickCount=5, **style)


def _row_encoders(
    x_scale: Any, y_scale: Any, x_label: str
) -> tuple[Callable[[str], Any], Callable[..., Any]]:
    """The x and y encodings of a forest plot's rows, as functions `x(field)` and `y(axis)`.

    `x(field)` puts a quantitative field on `x_scale`, with an axis titled `x_label`; `y(axis)`
    puts the `row` field on `y_scale`, with `axis` (Altair's default axis when `None`).
    """
    import altair as alt

    x_ax = _x_axis(x_scale, x_label)

    def x(field: str) -> Any:
        return alt.X(f"{field}:Q", scale=x_scale, axis=x_ax)

    def y(axis: Any = None) -> Any:
        return alt.Y("row:Q", scale=y_scale, axis=axis)

    return x, y


def _hidden_axis() -> Any:
    """An axis with nothing drawn, for the panels that share a forest plot's rows."""
    import altair as alt

    return alt.Axis(labels=False, ticks=False, domain=False, grid=False, title=None)
