"""Example datasets, as R's metafor has them (from the metadat package)."""

from __future__ import annotations

from typing import Any

from glassdelta._result import _native_frame

__all__ = ["dat_bcg"]

_BCG: dict[str, list[Any]] = {
    "trial": list(range(1, 14)),
    "author": [
        "Aronson",
        "Ferguson & Simes",
        "Rosenthal et al",
        "Hart & Sutherland",
        "Frimodt-Moller et al",
        "Stein & Aronson",
        "Vandiviere et al",
        "TPT Madras",
        "Coetzee & Berjak",
        "Rosenthal et al",
        "Comstock et al",
        "Comstock & Webster",
        "Comstock et al",
    ],
    "year": [1948, 1949, 1960, 1977, 1973, 1953, 1973, 1980, 1968, 1961, 1974, 1969, 1976],
    "tpos": [4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27],
    "tneg": [119, 300, 228, 13536, 5036, 1361, 2537, 87886, 7470, 1699, 50448, 2493, 16886],
    "cpos": [11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29],
    "cneg": [128, 274, 209, 12619, 5761, 1079, 619, 87892, 7232, 1600, 27197, 2338, 17825],
    "ablat": [44, 55, 42, 52, 13, 44, 19, 13, 27, 42, 18, 33, 33],
    "alloc": ["random"] * 4 + ["alternate"] * 2 + ["random"] * 3 + ["systematic"] * 4,
}


def dat_bcg(*, backend: str | None = None) -> Any:
    """Trials of the BCG vaccine against tuberculosis.

    The 13 trials in the meta-analysis of Colditz et al. (1994), as metafor's `dat.bcg`. Each
    trial compared the number of tuberculosis cases among people given the BCG vaccine with the
    number among unvaccinated controls. The trials disagree a lot (I² is about 92%), and much of
    the disagreement follows the latitude of the trial site, which makes them the standard
    example for random effects, meta-regression and subgroup analysis.

    Parameters
    ----------
    backend : str, optional
        The frame library, as narwhals names it (`"pandas"`, `"polars"`, `"pyarrow"`, …).
        Defaults to the first of pandas, polars and pyarrow that is installed.

    Returns
    -------
    DataFrame
        One row per trial, with the columns:

        - `trial`: the trial number, 1 to 13.
        - `author` and `year`: the authors and the year of publication.
        - `tpos` and `tneg`: the tuberculosis cases and non-cases in the vaccinated group.
        - `cpos` and `cneg`: the same in the control group.
        - `ablat`: the absolute latitude of the trial site, in degrees.
        - `alloc`: how people were allocated to the groups: `"random"`, `"alternate"` or
          `"systematic"`.

    Notes
    -----
    Each call returns a new frame, so changing it doesn't change the next one.

    References
    ----------
    Colditz, G. A., Brewer, T. F., Berkey, C. S., Wilson, M. E., Burdick, E., Fineberg, H. V.,
    & Mosteller, F. (1994). Efficacy of BCG vaccine in the prevention of tuberculosis:
    Meta-analysis of the published literature. *JAMA*, 271(9), 698–702.

    Examples
    --------
    ```{python}
    import glassdelta as gd

    bcg = gd.dat_bcg()
    bcg
    ```

    Pool the log risk ratios, as metafor's `rma(measure = "RR", ...)` does:

    ```{python}
    es = gd.effect_size(bcg, measure="RR", ai="tpos", bi="tneg", ci="cpos", di="cneg")
    gd.meta(es)
    ```
    """
    return _native_frame(_BCG, backend=backend, func="dat_bcg")
