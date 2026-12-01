"""Helpers the renderers share: result checks, inline chart data and forest-plot encodings."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from glassdelta._result import _back_transform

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
    import altair as alt  # pyright: ignore[reportMissingImports]

    return alt.InlineData(values=_records(data))


def _fmt_ci(v: float, lo: float, hi: float) -> str:
    """An estimate with its CI, as a forest plot's statistics column shows it."""
    return f"{v:.3f} [{lo:.3f}, {hi:.3f}]"


def _back_transformer(measure: str, back_transform: bool) -> Callable[[float], float]:
    """A function giving a value back-transformed for `measure`, or as it is, as a float."""

    def bt(v: float) -> float:
        return float(_back_transform(v, measure)) if back_transform else float(v)

    return bt


def _row_encoders(
    x_scale: Any, y_scale: Any, x_label: str
) -> tuple[Callable[[str], Any], Callable[..., Any]]:
    """The x and y encodings of a forest plot's rows, as functions `x(field)` and `y(axis)`.

    `x(field)` puts a quantitative field on `x_scale`, with an axis titled `x_label`; `y(axis)`
    puts the `row` field on `y_scale`, with `axis` (Altair's default axis when `None`).
    """
    import altair as alt  # pyright: ignore[reportMissingImports]

    x_ax = alt.Axis(title=x_label, titleFontSize=11, labelFontSize=10, tickCount=5)

    def x(field: str) -> Any:
        return alt.X(f"{field}:Q", scale=x_scale, axis=x_ax)

    def y(axis: Any = None) -> Any:
        return alt.Y("row:Q", scale=y_scale, axis=axis)

    return x, y


def _hidden_axis() -> Any:
    """An axis with nothing drawn, for the panels that share a forest plot's rows."""
    import altair as alt  # pyright: ignore[reportMissingImports]

    return alt.Axis(labels=False, ticks=False, domain=False, grid=False, title=None)
