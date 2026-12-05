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

    The same as `result.to_gt()`: a great_tables table of `result.summary()`.

    Parameters
    ----------
    result : Result
        Any result: from `meta()`, `metareg()`, `meta3()`, `rve()`, `meta_mh()`, `effect_size()`
        and the other analyses.
    back_transform : bool, optional
        Show effects back-transformed to the original scale: exponentiated for log-scale measures
        (`OR`, `RR`, `IRR`, `IRLN`, `ROM`, `PETO`, `CVR`, `VR`), through the inverse logit for
        `PLO`, `tanh` for `ZCOR` and the inverse arcsine for `PFT`. Defaults to `True` for these
        measures and `False` otherwise. Results without effect-size estimates ignore it.
    digits : int
        Decimal places for numeric values. Default 4.

    Returns
    -------
    great_tables.GT
        The table, which can be styled further or saved.

    Raises
    ------
    TypeError
        If `result` isn't a glassdelta result.
    ImportError
        If none of pandas, polars and pyarrow is installed (great_tables needs one of them).

    Examples
    --------
    Summarize BCG meta-analysis results as a table:

    ```{python}
    import glassdelta as gd

    bcg = gd.dat_bcg()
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
    return result.to_gt(back_transform=back_transform, digits=digits)
