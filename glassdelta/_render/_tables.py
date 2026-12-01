"""`summary_table()`: a result's summary as a great_tables table."""

from __future__ import annotations

from typing import Any

from glassdelta._result import Result

__all__ = [
    "summary_table",
]


def summary_table(
    result: Result,
    *,
    back_transform: bool | None = None,
    digits: int = 4,
) -> Any:
    """Produce a formatted summary table of any result.

    The same as `result.to_gt()`, except that without great_tables the table comes as a data
    frame.

    Parameters
    ----------
    result : Result
        Any result: from `meta()`, `metareg()`, `meta3()`, `rve()`, `meta_mh()`, `effect_size()`
        and the other analyses.
    back_transform : bool, optional
        Show estimates back-transformed to the original scale: exponentiated for log-scale
        measures (`OR`, `RR`, `PLO`, `IRR`, `IR`, `ROM`, `PETO`, `CVR`, `VR`), through `tanh` for
        `ZCOR` and the inverse arcsine for `PFT`. Defaults to `True` for these measures and
        `False` otherwise. Results without effect-size estimates ignore it.
    digits : int
        Decimal places for numeric values. Default 4.

    Returns
    -------
    great_tables.GT or DataFrame
        A `GT` object when `great_tables` is installed. Otherwise the table's rows as a data frame
        (in the library of the data the analysis started from, or pandas, polars or pyarrow): for
        a summary of statistics the columns `Section`, `Statistic` and `Value`, for a table its
        columns.

    Raises
    ------
    TypeError
        If `result` isn't a glassdelta result.

    Examples
    --------
    Summarize BCG meta-analysis results as a table:

    ```{python}
    import pandas as pd
    import glassdelta as gd

    bcg = pd.DataFrame({
        "tpos": [4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27],
        "tneg": [119, 300, 228, 13536, 5036, 1361, 2537, 87886, 7470, 1699, 50448, 2493, 16886],
        "cpos": [11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29],
        "cneg": [128, 274, 209, 12619, 5761, 1079, 619, 87892, 7232, 1600, 27197, 2338, 17825],
        "ablat": [44, 55, 42, 52, 13, 44, 19, 13, 27, 42, 18, 33, 33],
    })
    es = gd.effect_size(bcg, measure="OR", ai="tpos", bi="tneg", ci="cpos", di="cneg")
    m = gd.meta(es, method="REML")
    gd.summary_table(m)
    ```

    A meta-regression gives a table of its coefficients:

    ```{python}
    gd.summary_table(m.metareg(bcg[["ablat"]]))
    ```
    """
    if not isinstance(result, Result):
        raise TypeError(f"summary_table() needs a glassdelta result; got {type(result).__name__}.")
    summary = result.summary(back_transform=back_transform, digits=digits)
    try:
        import great_tables  # noqa: F401
    except ImportError:
        return summary.to_dataframe()
    return summary.to_gt()
