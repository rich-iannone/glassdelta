"""The shared base of the result objects: data frames, dictionaries, JSON and summaries.

Every result class subclasses `Result`. A class describes itself through two hooks: `_columns()`,
its values as the columns of one table with a row per natural unit (study, coefficient, group,
or a single row of scalars), and `_summary()`, its formatted `Summary`. The base builds the
public methods on these.
"""

from __future__ import annotations

import html
import importlib
import json
import math
import warnings
from typing import TYPE_CHECKING, Any, cast

import numpy as np

if TYPE_CHECKING:
    from narwhals.typing import EagerAllowed

__all__ = ["Result", "Summary"]

# Measures shown back-transformed by default, by their inverse transform (metafor's `transf`).
_LOG_MEASURES: frozenset[str] = frozenset({"OR", "RR", "IRR", "IRLN", "ROM", "PETO", "CVR", "VR"})
_LOGIT_MEASURES: frozenset[str] = frozenset({"PLO"})
_TANH_MEASURES: frozenset[str] = frozenset({"ZCOR"})
_ASIN2_MEASURES: frozenset[str] = frozenset({"PFT"})
_BT_MEASURES: frozenset[str] = _LOG_MEASURES | _LOGIT_MEASURES | _TANH_MEASURES | _ASIN2_MEASURES

_MEASURE_LABELS: dict[str, tuple[str, str]] = {
    "SMD": ("Standardized Mean Difference (Hedges' g)", "Hedges' g"),
    "MD": ("Mean Difference", "Mean Difference"),
    "OR": ("Odds Ratio", "Log Odds Ratio"),
    "RR": ("Risk Ratio", "Log Risk Ratio"),
    "RD": ("Risk Difference", "Risk Difference"),
    "COR": ("Correlation (r)", "Correlation (r)"),
    "PLO": ("Proportion", "Logit Proportion"),
    "PR": ("Proportion", "Proportion"),
    "IRR": ("Incidence Rate Ratio", "Log Incidence Rate Ratio"),
    "IRLN": ("Incidence Rate", "Log Incidence Rate"),
    "ZCOR": ("Correlation (r)", "Fisher's z"),
    "SMCC": ("Std. Mean Change", "Std. Mean Change"),
    "SMCR": ("Std. Mean Change", "Std. Mean Change"),
    "ROM": ("Ratio of Means", "Log Ratio of Means"),
    "PETO": ("Peto OR", "Log Peto OR"),
    "PFT": ("Proportion", "FT Double Arcsine"),
    "MN": ("Mean", "Mean"),
    "CVR": ("CV Ratio", "Log CV Ratio"),
    "VR": ("Variability Ratio", "Log Variability Ratio"),
}

_FRAME_LIBRARIES = ("pandas", "polars", "pyarrow")

# A notebook shows at most this many rows of a summary table, the first _HTML_HEAD of them.
_HTML_MAX_ROWS = 25
_HTML_HEAD = 20


def _back_transform(x: Any, measure: str) -> Any:
    if measure in _LOGIT_MEASURES:
        return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))  # transf.ilogit
    elif measure in _TANH_MEASURES:
        return np.tanh(x)
    elif measure in _ASIN2_MEASURES:
        # Simple inverse of the Freeman-Tukey transform (metafor scale, range [0, π/2]); metafor's
        # transf.ipft.hm refines this with the harmonic mean of the sample sizes
        return np.sin(np.clip(x, 0.0, np.pi / 2.0)) ** 2
    else:
        return np.exp(x)


def _native_frame(
    data: dict[str, list[Any]],
    *,
    backend: str | None = None,
    preferred: str | None = None,
    func: str = "summary_table",
) -> Any:
    """A data frame of `data` in `backend`, or else in the first of `preferred`, pandas, polars
    and pyarrow that is installed."""
    import narwhals as nw

    # The names come from Narwhals (`_frame_library()`) or `_FRAME_LIBRARIES`.
    if backend is not None:
        return nw.from_dict(data, backend=cast("EagerAllowed", backend)).to_native()
    candidates = dict.fromkeys(name for name in (preferred, *_FRAME_LIBRARIES) if name)
    for name in candidates:
        try:
            importlib.import_module(name)
        except ImportError:
            continue
        return nw.from_dict(data, backend=cast("EagerAllowed", name)).to_native()
    raise ImportError(f"{func}() needs pandas, polars or pyarrow to build its table.")


def _frame_library(frame: Any) -> str:
    """The library of a Narwhals frame, as `nw.from_dict()` names it (`"polars"`, …)."""
    return str(frame.implementation.value)


def _column(values: Any) -> list[Any]:
    """One column as Python values that every frame library takes.

    NumPy scalars become Python ones, and `None` becomes NaN in a column of numbers. A column
    that mixes integers with floats (or NaN) is all floats.
    """
    items = [v.item() if isinstance(v, np.generic) else v for v in values]
    present = [v for v in items if v is not None]
    numbers = [v for v in present if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if not present:
        return [float("nan")] * len(items)
    if len(numbers) == len(present) and (
        len(present) < len(items) or any(isinstance(v, float) for v in numbers)
    ):
        return [float("nan") if v is None else float(v) for v in items]
    return items


def _jsonable(value: Any) -> Any:
    """`value` as plain Python: lists, dicts, numbers, strings, booleans and None."""
    if isinstance(value, Result):
        return value.to_dict()
    if isinstance(value, dict):
        return {str(key): _jsonable(v) for key, v in value.items()}
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def _finite(value: Any) -> Any:
    """`value` with every NaN or infinite float replaced by None, for strict JSON."""
    if isinstance(value, dict):
        return {key: _finite(v) for key, v in value.items()}
    if isinstance(value, list):
        return [_finite(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


class _Format:
    """Formats the numbers of a summary with `digits` decimal places."""

    def __init__(self, digits: int) -> None:
        self.digits = digits

    def num(self, x: Any) -> str:
        return f"{float(x):.{self.digits}f}"

    def ci(self, low: Any, high: Any) -> str:
        return f"[{self.num(low)}, {self.num(high)}]"

    @staticmethod
    def p(p: Any) -> str:
        p = float(p)
        return "< 0.0001" if p < 0.0001 else f"{p:.4f}"

    @classmethod
    def p_eq(cls, p: Any) -> str:
        """`p = 0.0123`, or `p < 0.0001`."""
        text = cls.p(p)
        return f"p {text}" if text.startswith("<") else f"p = {text}"

    @staticmethod
    def pct(x: Any) -> str:
        return f"{float(x):.1f}%"

    @staticmethod
    def pct_ci(low: Any, high: Any) -> str:
        return f"[{float(low):.1f}%, {float(high):.1f}%]"

    @staticmethod
    def count(n: Any) -> str:
        return "inf" if not np.isfinite(n) else f"{int(n):,}"

    @staticmethod
    def level(conf_level: float) -> str:
        """`0.95` as `"95%"`."""
        return f"{100 * conf_level:g}%"


def _row(**values: Any) -> dict[str, list[Any]]:
    """The columns of a one-row table."""
    return {name: [value] for name, value in values.items()}


def _measure_labels(measure: str | None) -> tuple[str, str]:
    """The (back-transformed, raw) labels of a measure's estimates."""
    return _MEASURE_LABELS.get(measure or "", ("Effect", "Effect"))


def _estimate_rows(
    fmt: _Format,
    measure: str | None,
    estimate: float,
    ci_low: float,
    ci_high: float,
    conf_level: float,
    back_transform: bool,
) -> list[tuple[str, str]]:
    """Rows of a pooled estimate and its CI, followed by both back-transformed if asked for."""
    bt_label, raw_label = _measure_labels(measure)
    level = fmt.level(conf_level)
    rows = [
        (f"Estimate ({raw_label})", fmt.num(estimate)),
        (f"{level} CI", fmt.ci(ci_low, ci_high)),
    ]
    if back_transform and measure in _BT_MEASURES:
        bt = [float(_back_transform(x, measure)) for x in (estimate, ci_low, ci_high)]  # type: ignore[arg-type]
        rows += [
            (f"Estimate ({bt_label})", fmt.num(bt[0])),
            (f"{level} CI (back-transformed)", fmt.ci(bt[1], bt[2])),
        ]
    return rows


def _estimate_columns(
    fmt: _Format,
    measure: str | None,
    estimates: Any,
    ses: Any,
    ci_lows: Any,
    ci_highs: Any,
    conf_level: float,
    back_transform: bool,
) -> dict[str, list[str]]:
    """Table columns of estimates with their SEs and CIs, or back-transformed without the SEs."""
    bt_label, raw_label = _measure_labels(measure)
    level = fmt.level(conf_level)
    est, lo, hi = (np.asarray(x, dtype=float) for x in (estimates, ci_lows, ci_highs))
    if back_transform and measure in _BT_MEASURES:
        est, lo, hi = (_back_transform(x, measure) for x in (est, lo, hi))
        return {
            bt_label: [fmt.num(x) for x in est],
            f"{level} CI": [fmt.ci(a, b) for a, b in zip(lo, hi, strict=True)],
        }
    return {
        raw_label: [fmt.num(x) for x in est],
        "SE": [fmt.num(x) for x in ses],
        f"{level} CI": [fmt.ci(a, b) for a, b in zip(lo, hi, strict=True)],
    }


class Summary:
    """A formatted summary of a result, as text, a great_tables table or a data frame.

    `Result.summary()` returns one. Printing it gives aligned text; in a notebook it shows as a
    great_tables table. Its body is either `sections`, named groups of (statistic, value) rows,
    or `columns`, a table whose first column names the rows. The values are formatted strings.

    Attributes
    ----------
    title : str
        The title.
    subtitle : list[str]
        Lines under the title.
    sections : list[tuple[str, list[tuple[str, str]]]] or None
        Named groups of (statistic, value) rows, or `None` for a table body.
    columns : dict[str, list[str]] or None
        The columns of a table body, or `None` for sections.
    notes : list[str]
        Notes under the body.
    """

    def __init__(
        self,
        title: str,
        *,
        subtitle: list[str] | None = None,
        sections: list[tuple[str, list[tuple[str, str]]]] | None = None,
        columns: dict[str, list[str]] | None = None,
        notes: list[str] | None = None,
        backend: str | None = None,
    ) -> None:
        if (sections is None) == (columns is None):
            raise ValueError("A Summary needs one of `sections` and `columns`.")
        self.title = title
        self.subtitle = list(subtitle or [])
        self.sections = sections
        self.columns = columns
        self.notes = list(notes or [])
        self._backend = backend

    @property
    def n_rows(self) -> int:
        """Number of rows in the body."""
        if self.sections is not None:
            return sum(len(rows) for _, rows in self.sections)
        assert self.columns is not None
        return len(next(iter(self.columns.values()), []))

    def _head(self, n: int) -> Summary:
        """The summary with only the first `n` rows of its table body, and a note saying so."""
        assert self.columns is not None
        total = self.n_rows
        return Summary(
            self.title,
            subtitle=self.subtitle,
            columns={name: values[:n] for name, values in self.columns.items()},
            notes=[*self.notes, f"Showing {n} of {total} rows; `.summary()` shows them all."],
            backend=self._backend,
        )

    def _data(self) -> dict[str, list[str]]:
        if self.sections is not None:
            rows = [
                (section, *row) for section, section_rows in self.sections for row in section_rows
            ]
            return {
                name: [row[i] for row in rows]
                for i, name in enumerate(("Section", "Statistic", "Value"))
            }
        assert self.columns is not None
        return self.columns

    def to_dataframe(self, *, backend: str | None = None) -> Any:
        """The formatted summary as a data frame of strings.

        Parameters
        ----------
        backend : str, optional
            The frame library, as narwhals names it (`"pandas"`, `"polars"`, `"pyarrow"`, …).
            Defaults to the library of the data the result came from, or else the first of
            pandas, polars and pyarrow that is installed.

        Returns
        -------
        DataFrame
            For a summary of sections, the columns `Section`, `Statistic` and `Value`; for a
            table, its columns.
        """
        return _native_frame(
            self._data(), backend=backend, preferred=self._backend, func="to_dataframe"
        )

    def to_gt(self) -> Any:
        """The summary as a great_tables table.

        Returns
        -------
        great_tables.GT

        Raises
        ------
        ImportError
            If none of pandas, polars and pyarrow is installed (great_tables needs one of them).
        """
        import great_tables as gt

        # great_tables takes pandas and polars frames, and pyarrow tables experimentally
        preferred = self._backend if self._backend in ("pandas", "polars") else None
        df = _native_frame(self._data(), preferred=preferred, func="to_gt")
        with warnings.catch_warnings():
            # great_tables marks its pyarrow support as experimental; the table is all strings.
            warnings.filterwarnings("ignore", "PyArrow Table support", UserWarning)
            if self.sections is not None:
                table = (
                    gt.GT(df, rowname_col="Statistic", groupname_col="Section")
                    .tab_style(style=gt.style.text(weight="bold"), locations=gt.loc.row_groups())
                    .tab_options(table_width="400px")
                )
            else:
                assert self.columns is not None
                first, *others = self.columns
                table = gt.GT(df, rowname_col=first).tab_stubhead(label=first)
                if others:
                    table = table.cols_align("right", columns=others)
            subtitle: Any = None
            if len(self.subtitle) == 1:
                subtitle = self.subtitle[0]
            elif self.subtitle:
                subtitle = gt.html("<br>".join(html.escape(line) for line in self.subtitle))
            table = table.tab_header(title=self.title, subtitle=subtitle)
            for note in self.notes:
                table = table.tab_source_note(note)
        return table

    def _repr_html_(self) -> str | None:
        try:
            return self.to_gt()._repr_html_()
        except ImportError:
            return None

    def __str__(self) -> str:
        lines = [self.title, *self.subtitle]
        if self.sections is not None:
            rows = [row for _, section_rows in self.sections for row in section_rows]
            name_width = max((len(name) for name, _ in rows), default=0)
            value_width = max((len(value) for _, value in rows), default=0)
            for section, section_rows in self.sections:
                lines += ["", section]
                lines += [
                    f"  {name:<{name_width}}  {value:>{value_width}}"
                    for name, value in section_rows
                ]
        else:
            assert self.columns is not None
            names = list(self.columns)
            widths = [
                max(len(name), *(len(v) for v in values)) if values else len(name)
                for name, values in self.columns.items()
            ]

            def line(cells: list[str]) -> str:
                first = f"{cells[0]:<{widths[0]}}"
                rest = (
                    f"{cell:>{width}}" for cell, width in zip(cells[1:], widths[1:], strict=True)
                )
                return "  ".join([first, *rest]).rstrip()

            lines += ["", line(names), "  ".join("─" * width for width in widths)]
            lines += [line(list(cells)) for cells in zip(*self.columns.values(), strict=True)]
        if self.notes:
            lines += ["", *self.notes]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return str(self)


class Result:
    """The base of glassdelta's result objects.

    Every result can be turned into a data frame (`to_dataframe()`), a dictionary or JSON
    (`to_dict()`, `to_json()`), and a formatted summary (`summary()`, `to_gt()`). In a notebook
    a result shows as its summary table; `print()` and `repr()` give the short text form.
    """

    # The frame library of the data the result came from, as narwhals names it, when known.
    _backend: str | None = None

    def _columns(self) -> dict[str, Any]:
        raise NotImplementedError  # pragma: no cover

    def _summary(self, fmt: _Format, back_transform: bool) -> Summary:
        raise NotImplementedError  # pragma: no cover

    def _frame_backend(self) -> str | None:
        """The frame library of the input data, here or in the result this one was built from."""
        if self._backend is not None:
            return self._backend
        for name in ("es", "original"):
            parent = vars(self).get(name)
            if isinstance(parent, Result):
                found = parent._frame_backend()
                if found is not None:
                    return found
        return None

    def _measure(self) -> str | None:
        """The effect-size measure, here or in the result this one was built from."""
        measure = vars(self).get("measure")
        if measure is None and isinstance(vars(self).get("original"), Result):
            return vars(self)["original"]._measure()
        return measure

    def to_dataframe(self, *, backend: str | None = None) -> Any:
        """The result as a data frame, with a row per study, coefficient or group.

        Results with one value per study (effect sizes, leave-one-out, influence, …) have a row
        per study, regression results a row per coefficient, subgroup and multivariate results
        a row per group or outcome, and the others a single row, so that the rows of several
        analyses can be stacked.

        Parameters
        ----------
        backend : str, optional
            The frame library, as narwhals names it (`"pandas"`, `"polars"`, `"pyarrow"`, …).
            Defaults to the library of the data frame the analysis started from (a polars frame
            gives polars), or for array input the first of pandas, polars and pyarrow that is
            installed.

        Returns
        -------
        DataFrame
        """
        return self._frame(self._columns(), backend)

    def _frame(self, columns: dict[str, Any], backend: str | None) -> Any:
        columns = {name: _column(values) for name, values in columns.items()}
        return _native_frame(
            columns, backend=backend, preferred=self._frame_backend(), func="to_dataframe"
        )

    def to_dict(self) -> dict[str, Any]:
        """The result's attributes as a dictionary of plain Python values.

        Arrays become lists and NumPy numbers Python ones. A result held by this one (the
        effect sizes of a `MetaResult`, say) becomes a dictionary in turn, except the
        `original` result an analysis was built from.

        Returns
        -------
        dict
        """
        out = {
            name: _jsonable(value)
            for name, value in vars(self).items()
            if not name.startswith("_") and name != "original"
        }
        for cls in type(self).__mro__:
            for name, attr in vars(cls).items():
                if isinstance(attr, property) and not name.startswith("_") and name not in out:
                    out[name] = _jsonable(getattr(self, name))
        return out

    def to_json(self, *, indent: int | None = None) -> str:
        """The result as a JSON string: `to_dict()`, with NaN and infinite values as `null`.

        Parameters
        ----------
        indent : int, optional
            Indentation of the JSON; `None` (the default) writes it on one line.

        Returns
        -------
        str
        """
        return json.dumps(
            _finite(self.to_dict()), indent=indent, allow_nan=False, ensure_ascii=False
        )

    def summary(self, *, back_transform: bool | None = None, digits: int = 4) -> Summary:
        """A formatted summary of the result.

        Parameters
        ----------
        back_transform : bool, optional
            Show effects back-transformed to the original scale: exponentiated for log-scale
            measures (`OR`, `RR`, `IRR`, `IRLN`, `ROM`, `PETO`, `CVR`, `VR`), through the inverse
            logit for `PLO`, `tanh` for `ZCOR` and the inverse arcsine for `PFT`. Defaults to `True`
            for these measures and `False` otherwise. Results without effect-size estimates ignore
            it.
        digits : int
            Decimal places of the numbers. Default 4 (p-values always have 4).

        Returns
        -------
        Summary
            Prints as aligned text and shows as a table in a notebook; `to_gt()` and
            `to_dataframe()` convert it.
        """
        if back_transform is None:
            back_transform = self._measure() in _BT_MEASURES
        summary = self._summary(_Format(digits), bool(back_transform))
        summary._backend = self._frame_backend()
        return summary

    def to_gt(self, *, back_transform: bool | None = None, digits: int = 4) -> Any:
        """The summary of the result as a great_tables table.

        Parameters
        ----------
        back_transform : bool, optional
            Show estimates back-transformed to the original scale; see `summary()`.
        digits : int
            Decimal places of the numbers. Default 4.

        Returns
        -------
        great_tables.GT

        Raises
        ------
        ImportError
            If none of pandas, polars and pyarrow is installed (great_tables needs one of them).
        """
        return self.summary(back_transform=back_transform, digits=digits).to_gt()

    def _repr_html_(self) -> str | None:
        """The summary table for notebooks, or `None` (text) without a frame library."""
        summary = self.summary()
        if summary.columns is not None and summary.n_rows > _HTML_MAX_ROWS:
            summary = summary._head(_HTML_HEAD)
        return summary._repr_html_()
