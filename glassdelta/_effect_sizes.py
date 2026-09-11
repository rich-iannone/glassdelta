"""Effect-size calculators: raw study data → standardized effect + variance.

All formulas follow Borenstein, Hedges, Higgins & Rothstein (2009) and Viechtbauer (metafor).
Citations are given per function for the audience that cites methods.
"""

from __future__ import annotations

from typing import Any

import narwhals as nw
import numpy as np
from numpy.typing import NDArray

__all__ = ["EffectSizeResult", "effect_size"]

_F64 = np.float64


# ── Helpers ───────────────────────────────────────────────────────────────────


def _arr(x: Any) -> NDArray[_F64]:
    return np.asarray(x, dtype=_F64)


def _hedges_j(df: NDArray[_F64]) -> NDArray[_F64]:
    """Small-sample correction J(m) = 1 − 3 / (4m − 1).

    Hedges (1981); Borenstein et al. (2009).
    """
    return 1.0 - 3.0 / (4.0 * df - 1.0)


# ── Per-measure calculators ───────────────────────────────────────────────────


def _calc_smd(
    m1: NDArray[_F64],
    sd1: NDArray[_F64],
    n1: NDArray[_F64],
    m2: NDArray[_F64],
    sd2: NDArray[_F64],
    n2: NDArray[_F64],
) -> tuple[NDArray[_F64], NDArray[_F64]]:
    """Standardized mean difference (Hedges' g) with LS variance.

    Hedges and Olkin (1985); Viechtbauer (2010), metafor `measure="SMD"`. The pooled-SD denominator
    uses the within-group formula (equal-variance assumption). The LS (large-sample) variance
    approximation is the metafor default.
    """
    df = n1 + n2 - 2.0
    sp = np.sqrt(((n1 - 1.0) * sd1**2 + (n2 - 1.0) * sd2**2) / df)
    d = (m1 - m2) / sp
    j = _hedges_j(df)
    yi = j * d
    vi = j**2 * ((n1 + n2) / (n1 * n2) + yi**2 / (2.0 * (n1 + n2 - 2.0)))
    return yi, vi


def _calc_md(
    m1: NDArray[_F64],
    sd1: NDArray[_F64],
    n1: NDArray[_F64],
    m2: NDArray[_F64],
    sd2: NDArray[_F64],
    n2: NDArray[_F64],
) -> tuple[NDArray[_F64], NDArray[_F64]]:
    """Raw (unstandardized) mean difference.

    From Borenstein et al. (2009).
    """
    yi = m1 - m2
    vi = sd1**2 / n1 + sd2**2 / n2
    return yi, vi


def _calc_or(
    ai: NDArray[_F64],
    bi: NDArray[_F64],
    ci: NDArray[_F64],
    di: NDArray[_F64],
) -> tuple[NDArray[_F64], NDArray[_F64]]:
    """Log odds ratio from a 2x2 table.

    `ai`/`bi` = events/non-events group 1.
    `ci`/`di` = events/non-events group 2.

    Borenstein et al. (2009). Apply a continuity correction via `effect_size(cc=...)` before
    calling this function when any cell may be zero.
    """
    with np.errstate(divide="ignore"):
        yi = np.log(ai * di / (bi * ci))
        vi = 1.0 / ai + 1.0 / bi + 1.0 / ci + 1.0 / di
    return yi, vi


def _calc_rr(
    ai: NDArray[_F64],
    bi: NDArray[_F64],
    ci: NDArray[_F64],
    di: NDArray[_F64],
) -> tuple[NDArray[_F64], NDArray[_F64]]:
    """Log risk ratio from a 2×2 table.

    `ai`/`bi` = events/non-events group 1.
    `ci`/`di` = events/non-events group 2.

    Borenstein et al. (2009). Apply a continuity correction via `effect_size(cc=...)` before
    calling this function when any cell may be zero.
    """
    n1i = ai + bi
    n2i = ci + di
    with np.errstate(divide="ignore"):
        yi = np.log(ai / n1i) - np.log(ci / n2i)
        vi = bi / (ai * n1i) + di / (ci * n2i)
    return yi, vi


def _calc_cor(
    ri: NDArray[_F64],
    ni: NDArray[_F64],
) -> tuple[NDArray[_F64], NDArray[_F64]]:
    """Fisher's z-transformed correlation.

    Fisher (1915, 1921); Borenstein et al. (2009). The variance 1/(n - 3) is the standard
    large-sample approximation.
    """
    yi = np.arctanh(ri)
    vi = 1.0 / (ni - 3.0)
    return yi, vi


def _calc_plo(
    xi: NDArray[_F64],
    ni: NDArray[_F64],
) -> tuple[NDArray[_F64], NDArray[_F64]]:
    """Logit-transformed proportion.

    `xi` = events, `ni` = total. A continuity correction of 0.5 is applied when `xi == 0` (add) or
    `xi == ni` (subtract). Cox (1970); Borenstein et al. (2009).
    """
    xi = xi.copy()
    xi[xi == 0] += 0.5
    xi[xi == ni] -= 0.5
    yi = np.log(xi / (ni - xi))
    vi = 1.0 / xi + 1.0 / (ni - xi)
    return yi, vi


def _calc_irr(
    x1i: NDArray[_F64],
    t1i: NDArray[_F64],
    x2i: NDArray[_F64],
    t2i: NDArray[_F64],
) -> tuple[NDArray[_F64], NDArray[_F64]]:
    """Log incidence rate ratio.

    `x1i`/`t1i` = events/person-time group 1. Analogous for group 2. Rothman, Greenland & Lash
    (2008).
    """
    yi = np.log(x1i / t1i) - np.log(x2i / t2i)
    vi = 1.0 / x1i + 1.0 / x2i
    return yi, vi


def _calc_rd(
    ai: NDArray[_F64],
    bi: NDArray[_F64],
    ci: NDArray[_F64],
    di: NDArray[_F64],
) -> tuple[NDArray[_F64], NDArray[_F64]]:
    """Risk difference (absolute risk difference) from a 2×2 table.

    `ai`/`bi` = events/non-events group 1. `ci`/`di` = events/non-events group 2.
    The group totals are `n1i = ai + bi` and `n2i = ci + di`.

    Borenstein et al. (2009).
    """
    n1i = ai + bi
    n2i = ci + di
    yi = ai / n1i - ci / n2i
    vi = ai * bi / n1i**3 + ci * di / n2i**3
    return yi, vi


def _calc_praw(
    xi: NDArray[_F64],
    ni: NDArray[_F64],
) -> tuple[NDArray[_F64], NDArray[_F64]]:
    """Raw (untransformed) proportion.

    `xi` = event count, `ni` = total. Borenstein et al. (2009).
    """
    yi = xi / ni
    vi = xi * (ni - xi) / ni**3
    return yi, vi


def _calc_ir(
    x1i: NDArray[_F64],
    t1i: NDArray[_F64],
) -> tuple[NDArray[_F64], NDArray[_F64]]:
    """Log incidence rate for a single group.

    `x1i` = event count, `t1i` = person-time at risk. Rothman, Greenland & Lash (2008).
    """
    yi = np.log(x1i / t1i)
    vi = 1.0 / x1i
    return yi, vi


def _calc_zcor(
    ri: NDArray[_F64],
    ni: NDArray[_F64],
) -> tuple[NDArray[_F64], NDArray[_F64]]:
    """Fisher's z-transformed correlation (ZCOR parameterization).

    Fisher (1915, 1921); Borenstein et al. (2009). The variance 1/(n - 3) is the standard
    large-sample approximation. Back-transform via `tanh` recovers the original correlation r.
    """
    yi = np.arctanh(ri)
    vi = 1.0 / (np.asarray(ni, dtype=np.float64) - 3.0)
    return yi, vi


def _calc_rom(
    m1i: NDArray[_F64],
    m2i: NDArray[_F64],
    sd1i: NDArray[_F64],
    sd2i: NDArray[_F64],
    n1i: NDArray[_F64],
    n2i: NDArray[_F64],
) -> tuple[NDArray[_F64], NDArray[_F64]]:
    """Log ratio of means (response ratio).

    `m1i`/`m2i` = group means, `sd1i`/`sd2i` = standard deviations, `n1i`/`n2i` = sample sizes.
    Back-transform via `exp` recovers the ratio m2/m1.

    Lajeunesse (2011); Borenstein et al. (2009).
    """
    m1 = np.asarray(m1i, dtype=np.float64)
    m2 = np.asarray(m2i, dtype=np.float64)
    sd1 = np.asarray(sd1i, dtype=np.float64)
    sd2 = np.asarray(sd2i, dtype=np.float64)
    n1 = np.asarray(n1i, dtype=np.float64)
    n2 = np.asarray(n2i, dtype=np.float64)
    yi = np.log(m2 / m1)
    vi = sd1**2 / (n1 * m1**2) + sd2**2 / (n2 * m2**2)
    return yi, vi


def _calc_peto(
    ai: NDArray[_F64],
    bi: NDArray[_F64],
    ci: NDArray[_F64],
    di: NDArray[_F64],
) -> tuple[NDArray[_F64], NDArray[_F64]]:
    """Peto's log odds ratio for rare binary outcomes in 2×2 tables.

    `ai`/`bi` = events/non-events treatment; `ci`/`di` = events/non-events control.
    Uses observed-minus-expected approach; preferred over `"OR"` for very rare outcomes in
    balanced RCTs. Yusuf et al. (1985); Borenstein et al. (2009).
    """
    ai = np.asarray(ai, dtype=np.float64)
    bi = np.asarray(bi, dtype=np.float64)
    ci = np.asarray(ci, dtype=np.float64)
    di = np.asarray(di, dtype=np.float64)
    n1i = ai + bi
    n2i = ci + di
    Ni = n1i + n2i
    E_i = n1i * (ai + ci) / Ni
    V_i = n1i * n2i * (ai + ci) * (bi + di) / (Ni**2 * (Ni - 1.0))
    yi = (ai - E_i) / V_i
    vi = 1.0 / V_i
    return yi, vi


def _calc_pft(
    xi: NDArray[_F64],
    ni: NDArray[_F64],
) -> tuple[NDArray[_F64], NDArray[_F64]]:
    """Freeman-Tukey double arcsine transformation for a single proportion.

    `xi` = event count, `ni` = sample size. More stable than the raw arcsine near 0 or 1
    and for small samples. Back-transform via `sin(yi / 2)^2` recovers the proportion
    (exact as n → ∞). Freeman & Tukey (1950); Miller (1978).
    """
    xi = np.asarray(xi, dtype=np.float64)
    ni = np.asarray(ni, dtype=np.float64)
    yi = np.arcsin(np.sqrt(xi / (ni + 1.0))) + np.arcsin(np.sqrt((xi + 1.0) / (ni + 1.0)))
    vi = 1.0 / (ni + 0.5)
    return yi, vi


def _calc_mn(
    mi: NDArray[_F64],
    sei: NDArray[_F64],
) -> tuple[NDArray[_F64], NDArray[_F64]]:
    """Raw mean (single group).

    `mi` = group mean, `sei` = standard error of the mean.
    """
    yi = np.asarray(mi, dtype=np.float64).copy()
    vi = np.asarray(sei, dtype=np.float64) ** 2
    return yi, vi.copy()


def _calc_cvr(
    m1i: NDArray[_F64],
    m2i: NDArray[_F64],
    sd1i: NDArray[_F64],
    sd2i: NDArray[_F64],
    n1i: NDArray[_F64],
    n2i: NDArray[_F64],
) -> tuple[NDArray[_F64], NDArray[_F64]]:
    """Log coefficient of variation ratio.

    `m1i`/`m2i` = group means, `sd1i`/`sd2i` = standard deviations, `n1i`/`n2i` = sample sizes.
    Back-transform via `exp` recovers the CV ratio. Nakagawa et al. (2015).
    """
    m1 = np.asarray(m1i, dtype=np.float64)
    m2 = np.asarray(m2i, dtype=np.float64)
    sd1 = np.asarray(sd1i, dtype=np.float64)
    sd2 = np.asarray(sd2i, dtype=np.float64)
    n1 = np.asarray(n1i, dtype=np.float64)
    n2 = np.asarray(n2i, dtype=np.float64)
    yi = np.log(sd2 / m2) - np.log(sd1 / m1)
    vi = (
        sd1**2 / (n1 * m1**2)
        + 1.0 / (2.0 * (n1 - 1.0))
        + sd2**2 / (n2 * m2**2)
        + 1.0 / (2.0 * (n2 - 1.0))
    )
    return yi, vi


def _calc_vr(
    sd1i: NDArray[_F64],
    sd2i: NDArray[_F64],
    n1i: NDArray[_F64],
    n2i: NDArray[_F64],
) -> tuple[NDArray[_F64], NDArray[_F64]]:
    """Log variability ratio.

    `sd1i`/`sd2i` = group standard deviations, `n1i`/`n2i` = sample sizes.
    Back-transform via `exp` recovers the SD ratio (sd2/sd1). Nakagawa et al. (2015).
    """
    sd1 = np.asarray(sd1i, dtype=np.float64)
    sd2 = np.asarray(sd2i, dtype=np.float64)
    n1 = np.asarray(n1i, dtype=np.float64)
    n2 = np.asarray(n2i, dtype=np.float64)
    yi = np.log(sd2 / sd1)
    vi = 1.0 / (2.0 * (n1 - 1.0)) + 1.0 / (2.0 * (n2 - 1.0))
    return yi, vi


def _calc_smcc(
    m1i: NDArray[_F64],
    m2i: NDArray[_F64],
    sd1i: NDArray[_F64],
    ni: NDArray[_F64],
    ri: NDArray[_F64],
) -> tuple[NDArray[_F64], NDArray[_F64]]:
    """Standardized mean change (within-subject pre-post design) with Hedges' bias correction.

    `m1i` = pre-test mean, `m2i` = post-test mean, `sd1i` = pre-test SD, `ni` = sample size,
    `ri` = pre-post correlation. Hedges (1981); Borenstein et al. (2009).
    """
    ni = np.asarray(ni, dtype=np.float64)
    ri = np.asarray(ri, dtype=np.float64)
    d = (np.asarray(m2i, dtype=np.float64) - np.asarray(m1i, dtype=np.float64)) / np.asarray(
        sd1i, dtype=np.float64
    )
    c = 1.0 - 3.0 / (4.0 * (ni - 1.0) - 1.0)
    c = np.where(ni > 2, c, 1.0)
    yi = c * d
    vi = 2.0 * (1.0 - ri) / ni + yi**2 / (2.0 * (ni - 1.0))
    return yi, vi


# ── Registry ─────────────────────────────────────────────────────────────────


_REQUIRED_COLS: dict[str, list[str]] = {
    "SMD": ["m1", "sd1", "n1", "m2", "sd2", "n2"],
    "MD": ["m1", "sd1", "n1", "m2", "sd2", "n2"],
    "OR": ["ai", "bi", "ci", "di"],
    "RR": ["ai", "bi", "ci", "di"],
    "RD": ["ai", "bi", "ci", "di"],
    "PETO": ["ai", "bi", "ci", "di"],
    "COR": ["ri", "ni"],
    "PLO": ["xi", "ni"],
    "PRAW": ["xi", "ni"],
    "PFT": ["xi", "ni"],
    "IRR": ["x1i", "t1i", "x2i", "t2i"],
    "IR": ["x1i", "t1i"],
    "ZCOR": ["ri", "ni"],
    "SMCC": ["m1i", "m2i", "sd1i", "ni", "ri"],
    "ROM": ["m1i", "m2i", "sd1i", "sd2i", "n1i", "n2i"],
    "MN": ["mi", "sei"],
    "CVR": ["m1i", "m2i", "sd1i", "sd2i", "n1i", "n2i"],
    "VR": ["sd1i", "sd2i", "n1i", "n2i"],
}


# ── Result object ─────────────────────────────────────────────────────────────


class EffectSizeResult:
    """Standardized effects and sampling variances for *k* studies.

    Attributes
    ----------
    yi : ndarray, shape (k,)
        Effect-size estimates (e.g. log OR, Hedges' g, Fisher's z).
    vi : ndarray, shape (k,)
        Corresponding sampling variances.
    measure : str
        Effect-size measure code (e.g. `"SMD"`, `"OR"`).
    labels : list[str] or None
        Study labels, if provided.
    """

    def __init__(
        self,
        yi: NDArray[_F64],
        vi: NDArray[_F64],
        measure: str,
        labels: list[str] | None = None,
    ) -> None:
        self.yi = yi
        self.vi = vi
        self.measure = measure
        self.labels = labels

    @property
    def k(self) -> int:
        """Number of studies."""
        return int(len(self.yi))

    @property
    def sei(self) -> NDArray[_F64]:
        """Standard errors (sqrt of sampling variances)."""
        return np.sqrt(self.vi)

    def __repr__(self) -> str:
        return (
            f"EffectSizeResult(measure={self.measure!r}, k={self.k}, "
            f"yi_mean={float(self.yi.mean()):.4f})"
        )


# ── Public API ────────────────────────────────────────────────────────────────


def effect_size(
    data: Any,
    *,
    measure: str,
    cc: float | None = 0.5,
    labels: str | None = None,
    **col_args: str,
) -> EffectSizeResult:
    """Compute standardized effect sizes from study-level data.

    Parameters
    ----------
    data : DataFrame-like
        Study-level data. Accepts pandas, polars, PyArrow, or any Narwhals-compatible frame.
    measure : str
        Effect-size measure. One of:

        * `"SMD"`: Hedges' g (standardized mean difference)
        * `"MD"`: raw (unstandardized) mean difference
        * `"OR"`: log odds ratio (2x2 table)
        * `"RR"`: log risk ratio (2x2 table)
        * `"RD"`: risk difference (absolute risk difference, 2x2 table)
        * `"PETO"`: Peto's log odds ratio for rare events (2x2 table)
        * `"COR"`: Fisher's z-transformed correlation
        * `"PLO"`: logit-transformed proportion
        * `"PRAW"`: raw (untransformed) proportion
        * `"PFT"`: Freeman-Tukey double arcsine transformation for proportions
        * `"IRR"`: log incidence rate ratio (two-group)
        * `"IR"`: log incidence rate (single-group)
        * `"ZCOR"`: Fisher's z (back-transforms to correlation r via tanh)
        * `"SMCC"`: standardized mean change for pre-post (within-subject) designs
        * `"ROM"`: log ratio of means (back-transforms to ratio m2/m1 via exp)

    cc : float or None
        Continuity correction added to all four cells of any 2×2 table study where at least one
        cell is zero. Applies to `"OR"`, `"RR"`, `"RD"`, and `"PETO"`. Default 0.5 (Gart &
        Zweifel, 1967; Woolf, 1955). Set to `None` to disable — use only when you are certain no
        zero cells are present, as log-scale measures are undefined otherwise.
    labels : str, optional
        Column name containing study labels.
    **col_args : str
        Column name mappings.  Required arguments depend on `measure`:

        ============       ======================================
        Measure            Required column arguments
        ============       ======================================
        SMD, MD            m1, sd1, n1, m2, sd2, n2
        OR, RR, RD, PETO   ai, bi, ci, di
        COR, ZCOR          ri, ni
        PLO, PRAW, PFT     xi, ni
        IRR                x1i, t1i, x2i, t2i
        IR                 x1i, t1i
        SMCC               m1i, m2i, sd1i, ni, ri
        ROM                m1i, m2i, sd1i, sd2i, n1i, n2i
        ============       ======================================

    Returns
    -------
    EffectSizeResult

    Examples
    --------
    Compute Hedges' g for two studies from summary statistics:

    ```{python}
    import pandas as pd
    import glassdelta as gd

    df = pd.DataFrame(
        {"mt": [10, 12], "mc": [8, 9],
         "st": [2.0, 2.5], "sc": [2.0, 2.5],
         "nt": [30, 40], "nc": [30, 40]}
    )
    es = gd.effect_size(df, measure="SMD",
                        m1="mt", sd1="st", n1="nt",
                        m2="mc", sd2="sc", n2="nc")
    es
    ```
    """
    measure = measure.upper()
    if measure not in _REQUIRED_COLS:
        valid = ", ".join(f'"{m}"' for m in sorted(_REQUIRED_COLS))
        raise ValueError(f"Unknown measure {measure!r}. Valid measures: {valid}.")

    required = _REQUIRED_COLS[measure]
    missing = [key for key in required if key not in col_args]
    if missing:
        raise ValueError(f"measure={measure!r} requires column argument(s): {', '.join(missing)}.")

    frame = nw.from_native(data, eager_only=True)

    cols: dict[str, NDArray[_F64]] = {key: _arr(frame[col_args[key]]) for key in required}

    if cc is not None and measure in {"OR", "RR", "RD", "PETO"}:
        ai_c = cols["ai"].copy()
        bi_c = cols["bi"].copy()
        ci_c = cols["ci"].copy()
        di_c = cols["di"].copy()
        zero_mask = (ai_c == 0) | (bi_c == 0) | (ci_c == 0) | (di_c == 0)
        if zero_mask.any():
            ai_c[zero_mask] += cc
            bi_c[zero_mask] += cc
            ci_c[zero_mask] += cc
            di_c[zero_mask] += cc
        cols["ai"] = ai_c
        cols["bi"] = bi_c
        cols["ci"] = ci_c
        cols["di"] = di_c

    study_labels: list[str] | None = None
    if labels is not None:
        study_labels = [str(v) for v in frame[labels]]

    if measure == "SMD":
        yi, vi = _calc_smd(
            cols["m1"],
            cols["sd1"],
            cols["n1"],
            cols["m2"],
            cols["sd2"],
            cols["n2"],
        )
    elif measure == "MD":
        yi, vi = _calc_md(
            cols["m1"],
            cols["sd1"],
            cols["n1"],
            cols["m2"],
            cols["sd2"],
            cols["n2"],
        )
    elif measure == "OR":
        yi, vi = _calc_or(cols["ai"], cols["bi"], cols["ci"], cols["di"])
    elif measure == "RR":
        yi, vi = _calc_rr(cols["ai"], cols["bi"], cols["ci"], cols["di"])
    elif measure == "RD":
        yi, vi = _calc_rd(cols["ai"], cols["bi"], cols["ci"], cols["di"])
    elif measure == "PETO":
        yi, vi = _calc_peto(cols["ai"], cols["bi"], cols["ci"], cols["di"])
    elif measure == "COR":
        yi, vi = _calc_cor(cols["ri"], cols["ni"])
    elif measure == "PLO":
        yi, vi = _calc_plo(cols["xi"], cols["ni"])
    elif measure == "PRAW":
        yi, vi = _calc_praw(cols["xi"], cols["ni"])
    elif measure == "PFT":
        yi, vi = _calc_pft(cols["xi"], cols["ni"])
    elif measure == "IRR":
        yi, vi = _calc_irr(cols["x1i"], cols["t1i"], cols["x2i"], cols["t2i"])
    elif measure == "IR":
        yi, vi = _calc_ir(cols["x1i"], cols["t1i"])
    elif measure == "ZCOR":
        yi, vi = _calc_zcor(cols["ri"], cols["ni"])
    elif measure == "SMCC":
        yi, vi = _calc_smcc(
            cols["m1i"],
            cols["m2i"],
            cols["sd1i"],
            cols["ni"],
            cols["ri"],
        )
    elif measure == "ROM":
        yi, vi = _calc_rom(
            cols["m1i"],
            cols["m2i"],
            cols["sd1i"],
            cols["sd2i"],
            cols["n1i"],
            cols["n2i"],
        )
    elif measure == "MN":
        yi, vi = _calc_mn(cols["mi"], cols["sei"])
    elif measure == "CVR":
        yi, vi = _calc_cvr(
            cols["m1i"],
            cols["m2i"],
            cols["sd1i"],
            cols["sd2i"],
            cols["n1i"],
            cols["n2i"],
        )
    elif measure == "VR":
        yi, vi = _calc_vr(cols["sd1i"], cols["sd2i"], cols["n1i"], cols["n2i"])
    else:
        raise RuntimeError(f"Unhandled measure {measure!r}.")  # pragma: no cover

    return EffectSizeResult(yi=yi, vi=vi, measure=measure, labels=study_labels)
