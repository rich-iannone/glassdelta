"""Effect-size calculators: raw study data → standardized effect + variance.

All formulas follow Borenstein, Hedges, Higgins & Rothstein (2009) and Viechtbauer (metafor).
Citations are given per function for the audience that cites methods.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable
from typing import Any

import narwhals as nw
import numpy as np
from numpy.typing import NDArray
from scipy.special import gammaln
from scipy.stats import norm

from glassdelta._result import Result, Summary, _estimate_columns, _Format, _frame_library

__all__ = ["EffectSizeResult", "effect_size"]

_F64 = np.float64


# ── Helpers ───────────────────────────────────────────────────────────────────


def _arr(x: Any) -> NDArray[_F64]:
    return np.asarray(x, dtype=_F64)


def _default_labels(k: int) -> list[str]:
    """The labels of unlabeled studies: `"Study 1"`, `"Study 2"`, …"""
    return [f"Study {i + 1}" for i in range(k)]


def _to_frame(data: Any) -> nw.DataFrame[Any]:
    """`data` as an eager Narwhals frame, collecting a lazy one (a polars LazyFrame, DuckDB, …)."""
    frame = nw.from_native(data)
    if isinstance(frame, nw.LazyFrame):
        return frame.collect()
    return frame


def _hedges_j(df: NDArray[_F64]) -> NDArray[_F64]:
    """Exact small-sample correction J(m) = Γ(m/2) / (√(m/2) Γ((m − 1)/2)).

    Hedges (1981); metafor `cmicalc()`. The familiar 1 − 3 / (4m − 1) is an approximation to this.
    J is undefined (NaN) for m <= 1.
    """
    m = np.asarray(df, dtype=_F64)
    with np.errstate(divide="ignore", invalid="ignore"):
        j = np.exp(gammaln(m / 2.0) - 0.5 * np.log(m / 2.0) - gammaln((m - 1.0) / 2.0))
    return np.where(m > 1.0, j, np.nan)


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
    uses the within-group formula (equal-variance assumption). The bias correction is the exact J
    and the variance is the large-sample 1/n1 + 1/n2 + g² / (2(n1 + n2)), both metafor defaults.
    """
    df = n1 + n2 - 2.0
    sp = np.sqrt(((n1 - 1.0) * sd1**2 + (n2 - 1.0) * sd2**2) / df)
    d = (m1 - m2) / sp
    yi = _hedges_j(df) * d
    vi = 1.0 / n1 + 1.0 / n2 + yi**2 / (2.0 * (n1 + n2))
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
    """Raw (untransformed) correlation coefficient.

    Uses the large-sample variance (1 - r²)² / (n - 1), as in metafor `measure="COR"`. Olkin and
    Pratt (1958); Borenstein et al. (2009). Use `"ZCOR"` for Fisher's z, whose variance does not
    depend on r. As in metafor, the variance is NaN for n <= 3.
    """
    yi = ri.copy()
    vi = np.where(ni > 3.0, (1.0 - ri**2) ** 2 / (ni - 1.0), np.nan)
    return yi, vi


def _calc_plo(
    xi: NDArray[_F64],
    ni: NDArray[_F64],
) -> tuple[NDArray[_F64], NDArray[_F64]]:
    """Logit-transformed proportion.

    `xi` = events, `ni` = total. Cox (1970); Borenstein et al. (2009). Apply a continuity
    correction via `effect_size(cc=...)` before calling this function when `xi` may be 0 or `ni`.
    """
    with np.errstate(divide="ignore"):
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
    (2008). Apply a continuity correction via `effect_size(cc=...)` before calling this function
    when a count may be zero.
    """
    with np.errstate(divide="ignore"):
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


def _calc_pr(
    xi: NDArray[_F64],
    ni: NDArray[_F64],
) -> tuple[NDArray[_F64], NDArray[_F64]]:
    """Raw (untransformed) proportion.

    `xi` = event count, `ni` = total. Borenstein et al. (2009). The variance p(1 - p) / n is zero
    when `xi` is 0 or `ni`, so `effect_size()` applies its continuity correction there too.
    """
    yi = xi / ni
    vi = xi * (ni - xi) / ni**3
    return yi, vi


def _calc_irln(
    xi: NDArray[_F64],
    ti: NDArray[_F64],
) -> tuple[NDArray[_F64], NDArray[_F64]]:
    """Log incidence rate for a single group.

    `xi` = event count, `ti` = person-time at risk. Rothman, Greenland & Lash (2008); metafor
    `measure="IRLN"`. Apply a continuity correction via `effect_size(cc=...)` before calling this
    function when a count may be zero.
    """
    with np.errstate(divide="ignore"):
        yi = np.log(xi / ti)
        vi = 1.0 / xi
    return yi, vi


def _calc_zcor(
    ri: NDArray[_F64],
    ni: NDArray[_F64],
) -> tuple[NDArray[_F64], NDArray[_F64]]:
    """Fisher's z-transformed correlation (ZCOR parameterization).

    Fisher (1915, 1921); Borenstein et al. (2009). The variance 1/(n - 3) is the standard
    large-sample approximation, and is NaN for n <= 3, as in metafor. Back-transform via `tanh`
    recovers the original correlation r.
    """
    yi = np.arctanh(ri)
    n = np.asarray(ni, dtype=np.float64)
    with np.errstate(divide="ignore"):
        vi = np.where(n > 3.0, 1.0 / (n - 3.0), np.nan)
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
    Back-transform via `exp` recovers the ratio m1/m2. Includes the second-order bias correction
    (sd1²/(n1 m1²) - sd2²/(n2 m2²)) / 2, as metafor does by default (`correct=TRUE`).

    Lajeunesse (2011, 2015); Borenstein et al. (2009).
    """
    m1 = np.asarray(m1i, dtype=np.float64)
    m2 = np.asarray(m2i, dtype=np.float64)
    sd1 = np.asarray(sd1i, dtype=np.float64)
    sd2 = np.asarray(sd2i, dtype=np.float64)
    n1 = np.asarray(n1i, dtype=np.float64)
    n2 = np.asarray(n2i, dtype=np.float64)
    cv2_1 = sd1**2 / (n1 * m1**2)
    cv2_2 = sd2**2 / (n2 * m2**2)
    yi = np.log(m1 / m2) + 0.5 * (cv2_1 - cv2_2)
    vi = cv2_1 + cv2_2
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
    and for small samples, and defined at `xi = 0` and `xi = ni` without a continuity correction.
    Uses metafor's scale (half the sum of the two arcsines, variance 1 / (4n + 2)), so
    `sin(yi)^2` recovers the proportion (exact as n → ∞). Freeman & Tukey (1950); Miller (1978).
    """
    xi = np.asarray(xi, dtype=np.float64)
    ni = np.asarray(ni, dtype=np.float64)
    yi = 0.5 * (np.arcsin(np.sqrt(xi / (ni + 1.0))) + np.arcsin(np.sqrt((xi + 1.0) / (ni + 1.0))))
    vi = 1.0 / (4.0 * ni + 2.0)
    return yi, vi


def _calc_mn(
    mi: NDArray[_F64],
    sdi: NDArray[_F64],
    ni: NDArray[_F64],
) -> tuple[NDArray[_F64], NDArray[_F64]]:
    """Raw mean (single group).

    `mi` = group mean, `sdi` = standard deviation, `ni` = sample size; vi = sdi² / ni, as in
    metafor.
    """
    yi = np.asarray(mi, dtype=np.float64).copy()
    vi = np.asarray(sdi, dtype=np.float64) ** 2 / np.asarray(ni, dtype=np.float64)
    return yi, vi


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
    Back-transform via `exp` recovers the CV ratio (CV1/CV2). Includes the bias corrections for the
    log SD and the log mean, as metafor does by default (`correct=TRUE`). Nakagawa et al. (2015).
    """
    m1 = np.asarray(m1i, dtype=np.float64)
    m2 = np.asarray(m2i, dtype=np.float64)
    sd1 = np.asarray(sd1i, dtype=np.float64)
    sd2 = np.asarray(sd2i, dtype=np.float64)
    n1 = np.asarray(n1i, dtype=np.float64)
    n2 = np.asarray(n2i, dtype=np.float64)
    cv2_1 = sd1**2 / (n1 * m1**2)
    cv2_2 = sd2**2 / (n2 * m2**2)
    lsd_1 = 1.0 / (2.0 * (n1 - 1.0))
    lsd_2 = 1.0 / (2.0 * (n2 - 1.0))
    yi = np.log(sd1 / m1) - np.log(sd2 / m2) + lsd_1 - lsd_2 + 0.5 * (cv2_2 - cv2_1)
    vi = cv2_1 + lsd_1 + cv2_2 + lsd_2
    return yi, vi


def _calc_vr(
    sd1i: NDArray[_F64],
    sd2i: NDArray[_F64],
    n1i: NDArray[_F64],
    n2i: NDArray[_F64],
) -> tuple[NDArray[_F64], NDArray[_F64]]:
    """Log variability ratio.

    `sd1i`/`sd2i` = group standard deviations, `n1i`/`n2i` = sample sizes.
    Back-transform via `exp` recovers the SD ratio (sd1/sd2). Includes the bias correction
    1/(2(n1 - 1)) - 1/(2(n2 - 1)), as metafor does by default (`correct=TRUE`). Nakagawa et al.
    (2015).
    """
    sd1 = np.asarray(sd1i, dtype=np.float64)
    sd2 = np.asarray(sd2i, dtype=np.float64)
    n1 = np.asarray(n1i, dtype=np.float64)
    n2 = np.asarray(n2i, dtype=np.float64)
    lsd_1 = 1.0 / (2.0 * (n1 - 1.0))
    lsd_2 = 1.0 / (2.0 * (n2 - 1.0))
    yi = np.log(sd1 / sd2) + lsd_1 - lsd_2
    vi = lsd_1 + lsd_2
    return yi, vi


def _calc_smcr(
    m1i: NDArray[_F64],
    m2i: NDArray[_F64],
    sd1i: NDArray[_F64],
    ni: NDArray[_F64],
    ri: NDArray[_F64],
) -> tuple[NDArray[_F64], NDArray[_F64]]:
    """Standardized mean change using raw-score standardization (pre-post design).

    `m1i`/`m2i` = means at the two measurement occasions, `sd1i` = the standardizing SD (usually
    the pre-test SD), `ni` = sample size, `ri` = correlation between the two occasions. The
    effect is J(n - 1) (m1 - m2) / sd1, so pass the post-test mean as `m1i` for positive values
    to mean an increase. Becker (1988); Morris (2000); metafor `measure="SMCR"`.
    """
    ni = np.asarray(ni, dtype=np.float64)
    ri = np.asarray(ri, dtype=np.float64)
    d = (np.asarray(m1i, dtype=np.float64) - np.asarray(m2i, dtype=np.float64)) / np.asarray(
        sd1i, dtype=np.float64
    )
    yi = _hedges_j(ni - 1.0) * d
    vi = 2.0 * (1.0 - ri) / ni + yi**2 / (2.0 * ni)
    return yi, vi


def _calc_smcc(
    m1i: NDArray[_F64],
    m2i: NDArray[_F64],
    sd1i: NDArray[_F64],
    sd2i: NDArray[_F64],
    ni: NDArray[_F64],
    ri: NDArray[_F64],
) -> tuple[NDArray[_F64], NDArray[_F64]]:
    """Standardized mean change using change-score standardization (pre-post design).

    `m1i`/`m2i` = means at the two measurement occasions, `sd1i`/`sd2i` = the corresponding SDs,
    `ni` = sample size, `ri` = correlation between the two occasions. The effect is
    J(n - 1) (m1 - m2) / sd_diff, where sd_diff = √(sd1² + sd2² - 2 r sd1 sd2) is the SD of the
    change scores. Gibbons et al. (1993); metafor `measure="SMCC"`.
    """
    sd1 = np.asarray(sd1i, dtype=np.float64)
    sd2 = np.asarray(sd2i, dtype=np.float64)
    ni = np.asarray(ni, dtype=np.float64)
    ri = np.asarray(ri, dtype=np.float64)
    sd_diff = np.sqrt(sd1**2 + sd2**2 - 2.0 * ri * sd1 * sd2)
    d = (np.asarray(m1i, dtype=np.float64) - np.asarray(m2i, dtype=np.float64)) / sd_diff
    yi = _hedges_j(ni - 1.0) * d
    vi = 1.0 / ni + yi**2 / (2.0 * ni)
    return yi, vi


# ── Registry ─────────────────────────────────────────────────────────────────


_REQUIRED_COLS: dict[str, list[str]] = {
    "SMD": ["m1i", "sd1i", "n1i", "m2i", "sd2i", "n2i"],
    "MD": ["m1i", "sd1i", "n1i", "m2i", "sd2i", "n2i"],
    "OR": ["ai", "bi", "ci", "di"],
    "RR": ["ai", "bi", "ci", "di"],
    "RD": ["ai", "bi", "ci", "di"],
    "PETO": ["ai", "bi", "ci", "di"],
    "COR": ["ri", "ni"],
    "PLO": ["xi", "ni"],
    "PR": ["xi", "ni"],
    "PFT": ["xi", "ni"],
    "IRR": ["x1i", "t1i", "x2i", "t2i"],
    "IRLN": ["xi", "ti"],
    "ZCOR": ["ri", "ni"],
    "SMCR": ["m1i", "m2i", "sd1i", "ni", "ri"],
    "SMCC": ["m1i", "m2i", "sd1i", "sd2i", "ni", "ri"],
    "ROM": ["m1i", "m2i", "sd1i", "sd2i", "n1i", "n2i"],
    "MN": ["mi", "sdi", "ni"],
    "CVR": ["m1i", "m2i", "sd1i", "sd2i", "n1i", "n2i"],
    "VR": ["sd1i", "sd2i", "n1i", "n2i"],
}


# Codes that mean something else in metafor, or nothing there, with what to use instead.
_MEASURE_HINTS: dict[str, str] = {
    "PRAW": 'The raw proportion is "PR", as in metafor.',
    "IR": (
        "metafor's \"IR\" is the raw incidence rate, which glassdelta doesn't compute; the log "
        'incidence rate is "IRLN".'
    ),
}


def _unknown_measure(measure: str, valid: Iterable[str]) -> ValueError:
    """The error for an unknown `measure`, with a hint if it is a known mistake."""
    if measure in _MEASURE_HINTS:
        return ValueError(f"Unknown measure {measure!r}. {_MEASURE_HINTS[measure]}")
    names = ", ".join(f'"{m}"' for m in sorted(valid))
    return ValueError(f"Unknown measure {measure!r}. Valid measures: {names}.")


# Input checks from metafor's `escalc()`: (column keys, failing condition, message).
_NEGATIVE_COUNT = "One or more counts are negative"
_INPUT_CHECKS: list[tuple[tuple[str, ...], str, str]] = [
    (("ai", "bi", "ci", "di", "xi", "x1i", "x2i"), "negative", _NEGATIVE_COUNT),
    (("sd1i", "sd2i", "sdi"), "negative", "One or more standard deviations are negative"),
    (("ti", "t1i", "t2i"), "nonpositive", "One or more person-times are <= 0"),
    (("n1i", "n2i"), "nonpositive", "One or more group sizes are <= 0"),
    (("ri",), "outside_unit", "One or more correlations are > 1 or < -1"),
]


def _study_names(mask: NDArray[np.bool_], labels: list[str] | None) -> str:
    """The labels of the studies in `mask`, or "Study i" (1-based) without labels."""
    idx = np.flatnonzero(mask)
    return ", ".join(labels[i] if labels is not None else f"Study {i + 1}" for i in idx)


def _check_inputs(measure: str, cols: dict[str, NDArray[_F64]], labels: list[str] | None) -> None:
    """Raise metafor `escalc()`'s errors for impossible inputs. Missing (NaN) values pass."""

    def fail(mask: NDArray[np.bool_], message: str) -> None:
        if mask.any():
            raise ValueError(f"{message}: {_study_names(mask, labels)}.")

    for keys, condition, message in _INPUT_CHECKS:
        bad = np.zeros(len(next(iter(cols.values()))), dtype=bool)
        for x in (cols[key] for key in keys if key in cols):
            if condition == "negative":
                bad |= x < 0
            elif condition == "nonpositive":
                bad |= x <= 0
            else:
                bad |= np.abs(x) > 1
        fail(bad, message)
    if "ni" in cols:
        proportion = measure in ("PLO", "PR", "PFT")
        size = "group sizes" if proportion else "sample sizes"
        fail(cols["ni"] <= 0, f"One or more {size} are <= 0")
        if proportion:
            fail(
                cols["xi"] > cols["ni"],
                "One or more event counts are larger than the corresponding group sizes",
            )


def _sample_sizes(measure: str, cols: dict[str, NDArray[_F64]]) -> NDArray[_F64]:
    """Study sample sizes as metafor's `escalc()` records them, from the uncorrected inputs."""
    if measure in ("SMD", "MD", "ROM", "CVR", "VR"):
        return cols["n1i"] + cols["n2i"]
    if measure in ("OR", "RR", "RD", "PETO"):
        return cols["ai"] + cols["bi"] + cols["ci"] + cols["di"]
    if measure == "IRR":
        return cols["t1i"] + cols["t2i"]
    if measure == "IRLN":
        return cols["ti"].copy()
    return cols["ni"].copy()  # COR, ZCOR, PLO, PR, PFT, SMCR, SMCC, MN


# ── Result object ─────────────────────────────────────────────────────────────


class EffectSizeResult(Result):
    """Standardized effects and sampling variances for *k* studies.

    `to_dataframe()` gives a row per study, with the columns `label`, `yi`, `vi` and `sei` (and
    `ni` when known).

    Attributes
    ----------
    yi : ndarray, shape (k,)
        Effect-size estimates (e.g. log OR, Hedges' g, Fisher's z).
    vi : ndarray, shape (k,)
        Corresponding sampling variances.
    measure : str
        Effect-size measure code (e.g. `"SMD"`, `"OR"`), or `"GEN"` (generic, as in metafor) for
        precomputed effects of no named measure.
    labels : list[str] or None
        Study labels, if provided.
    ni : ndarray, shape (k,), or None
        Study sample sizes, as metafor's `escalc()` records them (its `ni` attribute) for the
        sample-size predictors of `egger_test()`: the total of both groups (or all four cells of
        a 2×2 table), the single-group n, or the total person-time for `"IRLN"` and `"IRR"`.
        Counts are taken before any continuity correction. `None` for precomputed effects
        without `ni`.
    inputs : dict[str, ndarray] or None
        The study data the effects were computed from, keyed by `effect_size()`'s column
        arguments (`ai`, `bi`, `ci` and `di` for a 2×2 table) and taken before any continuity
        correction. `meta_mh()` and `labbe_plot()` use the counts. `None` for precomputed effects.
    cc : float or None
        The continuity correction `effect_size()` was given (its `cc` argument), or `None`.
    """

    def __init__(
        self,
        yi: NDArray[_F64],
        vi: NDArray[_F64],
        measure: str = "GEN",
        labels: list[str] | None = None,
        ni: NDArray[_F64] | None = None,
        *,
        inputs: dict[str, NDArray[_F64]] | None = None,
        cc: float | None = None,
    ) -> None:
        yi = np.asarray(yi, dtype=_F64)
        vi = np.asarray(vi, dtype=_F64)
        if yi.ndim != 1 or yi.shape != vi.shape:
            raise ValueError(
                f"`yi` and `vi` must be 1-D arrays of the same length; got shapes {yi.shape} "
                f"and {vi.shape}."
            )
        if labels is not None and len(labels) != yi.size:
            raise ValueError(
                f"`labels` must have one entry per study ({yi.size}); got {len(labels)}."
            )
        if ni is not None:
            ni = np.asarray(ni, dtype=_F64)
            if ni.shape != yi.shape:
                raise ValueError(
                    f"`ni` must have one value per study ({yi.size}); got shape {ni.shape}."
                )
        if inputs is not None:
            inputs = {key: np.asarray(x, dtype=_F64) for key, x in inputs.items()}
            if any(x.shape != yi.shape for x in inputs.values()):
                raise ValueError(f"Each of `inputs` must have one value per study ({yi.size}).")
        self.yi = yi
        self.vi = vi
        self.measure = measure
        self.labels = labels
        self.ni = ni
        self.inputs = inputs
        self.cc = cc

    @property
    def k(self) -> int:
        """Number of studies."""
        return int(len(self.yi))

    def _subset(self, keep: NDArray[np.bool_]) -> EffectSizeResult:
        """The studies in `keep`, with their labels, sample sizes and inputs."""
        es = EffectSizeResult(
            self.yi[keep],
            self.vi[keep],
            self.measure,
            labels=None if self.labels is None else [self.labels[i] for i in np.flatnonzero(keep)],
            ni=None if self.ni is None else self.ni[keep],
            inputs=None if self.inputs is None else {k: x[keep] for k, x in self.inputs.items()},
            cc=self.cc,
        )
        es._backend = self._backend
        return es

    def _labels(self) -> list[str]:
        """The study labels, or `"Study 1"`, `"Study 2"`, … without them."""
        return list(self.labels) if self.labels is not None else _default_labels(self.k)

    @property
    def sei(self) -> NDArray[_F64]:
        """Standard errors (sqrt of sampling variances)."""
        return np.sqrt(self.vi)

    def _columns(self) -> dict[str, Any]:
        columns: dict[str, Any] = {
            "label": self._labels(),
            "yi": self.yi,
            "vi": self.vi,
            "sei": self.sei,
        }
        if self.ni is not None:
            columns["ni"] = self.ni
        return columns

    def _summary(self, fmt: _Format, back_transform: bool) -> Summary:
        z = float(norm.ppf(0.975))
        columns = {"Study": self._labels()}
        columns |= _estimate_columns(
            fmt,
            self.measure,
            self.yi,
            self.sei,
            self.yi - z * self.sei,
            self.yi + z * self.sei,
            0.95,
            back_transform,
        )
        return Summary(
            "Effect sizes", subtitle=[f"measure = {self.measure}, k = {self.k}"], columns=columns
        )

    def __repr__(self) -> str:
        known = self.yi[~np.isnan(self.yi)]
        mean = float(known.mean()) if known.size else float("nan")
        return f"EffectSizeResult(measure={self.measure!r}, k={self.k}, yi_mean={mean:.4f})"


# ── Public API ────────────────────────────────────────────────────────────────


def effect_size(
    data: Any,
    *,
    measure: str | None = None,
    cc: float | None = 0.5,
    labels: str | None = None,
    **col_args: str,
) -> EffectSizeResult:
    """Compute standardized effect sizes from study-level data, or take precomputed ones.

    Parameters
    ----------
    data : DataFrame-like
        Study-level data. Accepts pandas, polars, PyArrow, or any Narwhals-compatible frame. A
        lazy frame (a polars `LazyFrame`, a DuckDB relation, …) is collected first.
    measure : str, optional
        Effect-size measure. One of:

        * `"SMD"`: Hedges' g (standardized mean difference)
        * `"MD"`: raw (unstandardized) mean difference
        * `"OR"`: log odds ratio (2x2 table)
        * `"RR"`: log risk ratio (2x2 table)
        * `"RD"`: risk difference (absolute risk difference, 2x2 table)
        * `"PETO"`: Peto's log odds ratio for rare events (2x2 table)
        * `"COR"`: raw correlation coefficient r
        * `"PLO"`: logit-transformed proportion
        * `"PR"`: raw (untransformed) proportion
        * `"PFT"`: Freeman-Tukey double arcsine transformation for proportions
        * `"IRR"`: log incidence rate ratio (two-group)
        * `"IRLN"`: log incidence rate (single-group)
        * `"ZCOR"`: Fisher's z (back-transforms to correlation r via tanh)
        * `"SMCR"`: standardized mean change for pre-post designs, standardized by `sd1i`
        * `"SMCC"`: standardized mean change for pre-post designs, standardized by the SD of the
          change scores
        * `"ROM"`: log ratio of means (back-transforms to ratio m1/m2 via exp)
        * `"MN"`: raw mean (single group)
        * `"CVR"`: log coefficient of variation ratio (CV1/CV2)
        * `"VR"`: log variability ratio (sd1/sd2)

        Two-group measures compare group 1 with group 2 (e.g. m1 - m2 or log(m1/m2)), and
        change-score measures compare occasion 1 with occasion 2, as in metafor. Required unless
        the effects are precomputed (`yi`), where it defaults to `"GEN"` (generic) and naming a
        measure only records what the effects are, so that plots can back-transform them.
    cc : float or None
        Continuity correction for zero counts, applied study by study as metafor's `escalc()` does
        by default (`add=1/2, to="only0"`): to all four cells of a 2×2 table with a zero cell
        (`"OR"`, `"RR"`, `"RD"`, `"PETO"`); to `xi` and `ni - xi` when `xi` is 0 or `ni`
        (`"PLO"`, `"PR"`); to both counts when either is zero (`"IRR"`); and to a zero count
        (`"IRLN"`). `"PFT"` needs no correction. Default 0.5 (Gart & Zweifel, 1967; Woolf, 1955).
        Set to `None` to disable — use only when you are certain no zero counts are present, as
        log-scale measures are undefined otherwise. Not used for precomputed effects.
    labels : str, optional
        Column name containing study labels.
    **col_args : str
        Column name mappings, named as metafor's `escalc()` names its arguments. Each measure
        takes these, and no others:

        * `"SMD"`, `"MD"`: `m1i`, `sd1i`, `n1i`, `m2i`, `sd2i`, `n2i`
        * `"OR"`, `"RR"`, `"RD"`, `"PETO"`: `ai`, `bi`, `ci`, `di`
        * `"COR"`, `"ZCOR"`: `ri`, `ni`
        * `"PLO"`, `"PR"`, `"PFT"`: `xi`, `ni`
        * `"IRR"`: `x1i`, `t1i`, `x2i`, `t2i`
        * `"IRLN"`: `xi`, `ti`
        * `"SMCR"`: `m1i`, `m2i`, `sd1i`, `ni`, `ri`
        * `"SMCC"`: `m1i`, `m2i`, `sd1i`, `sd2i`, `ni`, `ri`
        * `"ROM"`, `"CVR"`: `m1i`, `m2i`, `sd1i`, `sd2i`, `n1i`, `n2i`
        * `"VR"`: `sd1i`, `sd2i`, `n1i`, `n2i`
        * `"MN"`: `mi`, `sdi`, `ni`
        * precomputed effects: `yi`, and `vi` or `sei` (optionally `ni`)

        For precomputed effects, as metafor's `escalc(yi=, vi=)`, `yi` holds the effects, `vi`
        their sampling variances or `sei` their standard errors, and the optional `ni` the
        sample sizes (for `egger_test(predictor="ni")` and the like).

    Returns
    -------
    EffectSizeResult

    Notes
    -----
    Inputs are checked as metafor's `escalc()` checks them: negative counts or standard
    deviations, sample sizes or person-times <= 0, event counts above the group size,
    correlations outside [-1, 1] and missing study labels raise a `ValueError`. A missing (NaN)
    input gives a NaN effect and variance. A study whose inputs are complete but whose effect or
    variance is undefined (for example a log ratio of a negative mean, or a correlation with n <= 3)
    gets NaN with a warning, as does an infinite value. `meta()` and the other models omit the
    studies with a NaN `yi` or `vi`, as metafor does. Zero or negative variances and 2×2 tables
    with an empty group, whose effect comes only from the continuity correction, also warn.

    Precomputed effects are taken as they are, except that an infinite `yi` or `vi` and a
    negative `vi` or `sei` become NaN with a warning (metafor recodes these to `NA`).

    References
    ----------
    Becker, B. J. (1988). Synthesizing standardized mean-change measures. *British Journal of
    Mathematical and Statistical Psychology*, 41(2), 257–278.

    Freeman, M. F., & Tukey, J. W. (1950). Transformations related to the angular and the square
    root. *Annals of Mathematical Statistics*, 21(4), 607–611.

    Hedges, L. V. (1981). Distribution theory for Glass's estimator of effect size and related
    estimators. *Journal of Educational Statistics*, 6(2), 107–128.

    Hedges, L. V., Gurevitch, J., & Curtis, P. S. (1999). The meta-analysis of response ratios in
    experimental ecology. *Ecology*, 80(4), 1150–1156.

    Nakagawa, S., Poulin, R., Mengersen, K., Reinhold, K., Engqvist, L., Lagisz, M., & Senior, A. M.
    (2015). Meta-analysis of variation: Ecological and evolutionary applications and beyond.
    *Methods in Ecology and Evolution*, 6(2), 143–152.

    Viechtbauer, W. (2010). Conducting meta-analyses in R with the metafor package. *Journal of
    Statistical Software*, 36(3), 1–48.

    Yusuf, S., Peto, R., Lewis, J., Collins, R., & Sleight, P. (1985). Beta blockade during and
    after myocardial infarction: An overview of the randomized trials. *Progress in Cardiovascular
    Diseases*, 27(5), 335–371.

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
                        m1i="mt", sd1i="st", n1i="nt",
                        m2i="mc", sd2i="sc", n2i="nc")
    es
    ```

    Effects computed elsewhere (here log odds ratios with their standard errors) go in as they
    are:

    ```{python}
    df = pd.DataFrame({"study": ["A", "B", "C"], "logor": [-0.89, -1.59, -1.35],
                       "se": [0.57, 0.44, 0.64]})
    gd.effect_size(df, yi="logor", sei="se", measure="OR", labels="study")
    ```
    """
    if "yi" in col_args:
        frame = _to_frame(data)
        es = _precomputed(frame, measure, _frame_labels(frame, labels), col_args)
        es._backend = _frame_library(frame)
        return es
    if measure is None:
        raise ValueError(
            "effect_size() needs a `measure`, or `yi` with `vi` or `sei` for precomputed effects."
        )
    measure = measure.upper()
    if measure == "GEN":
        raise ValueError('measure="GEN" is for precomputed effects: pass `yi` and `vi` or `sei`.')
    if measure not in _REQUIRED_COLS:
        raise _unknown_measure(measure, _REQUIRED_COLS)

    required = _REQUIRED_COLS[measure]
    missing = [key for key in required if key not in col_args]
    if missing:
        raise ValueError(f"measure={measure!r} requires column argument(s): {', '.join(missing)}.")
    unexpected = sorted(set(col_args) - set(required))
    if unexpected:
        raise ValueError(
            f"measure={measure!r} takes the column arguments {', '.join(required)}; got "
            f"{', '.join(unexpected)}."
        )

    frame = _to_frame(data)
    cols: dict[str, NDArray[_F64]] = {key: _arr(frame[col_args[key]]) for key in required}
    es = _compute(measure, cols, _frame_labels(frame, labels), cc, stacklevel=3)
    es._backend = _frame_library(frame)
    return es


def _frame_labels(frame: Any, labels: str | None) -> list[str] | None:
    """The study labels in column `labels` of `frame`, raising if one is missing."""
    if labels is None:
        return None
    if frame[labels].is_null().any():
        raise ValueError(f"The `labels` column {labels!r} has missing values.")
    return [str(v) for v in frame[labels]]


def _warn_nonpositive(vi: NDArray[_F64], labels: list[str] | None, stacklevel: int) -> None:
    nonpositive = vi <= 0
    if nonpositive.any():
        warnings.warn(
            f"Zero or negative sampling variances, which meta() can't use: "
            f"{_study_names(nonpositive, labels)}.",
            stacklevel=stacklevel + 1,
        )


def _precomputed(
    frame: Any, measure: str | None, labels: list[str] | None, col_args: dict[str, str]
) -> EffectSizeResult:
    """Precomputed effects and variances, as metafor's `escalc(yi=, vi=)`."""
    unexpected = sorted(set(col_args) - {"yi", "vi", "sei", "ni"})
    if unexpected:
        raise ValueError(
            "Precomputed effects take the column arguments `yi`, `vi` or `sei`, and `ni`; got "
            f"{', '.join(unexpected)}."
        )
    if ("vi" in col_args) == ("sei" in col_args):
        raise ValueError("Precomputed effects need one of `vi` and `sei` (not both).")
    if measure is None:
        measure = "GEN"
    else:
        measure = measure.upper()
        if measure != "GEN" and measure not in _REQUIRED_COLS:
            raise _unknown_measure(measure, [*_REQUIRED_COLS, "GEN"])

    yi = _arr(frame[col_args["yi"]])
    if "vi" in col_args:
        vi = _arr(frame[col_args["vi"]])
        negative = vi < 0
    else:
        sei = _arr(frame[col_args["sei"]])
        negative = sei < 0
        vi = sei**2
    if negative.any():
        warnings.warn(
            f"Negative sampling variances or standard errors, set to NaN (meta() omits these "
            f"studies): {_study_names(negative, labels)}.",
            stacklevel=3,
        )
        vi = np.where(negative, np.nan, vi)
    infinite = np.isinf(yi) | np.isinf(vi)
    if infinite.any():
        warnings.warn(
            f"Infinite yi or vi, set to NaN (meta() omits these studies): "
            f"{_study_names(infinite, labels)}.",
            stacklevel=3,
        )
        yi = np.where(infinite, np.nan, yi)
        vi = np.where(infinite, np.nan, vi)
    _warn_nonpositive(vi, labels, stacklevel=3)
    ni = _arr(frame[col_args["ni"]]) if "ni" in col_args else None
    return EffectSizeResult(yi=yi, vi=vi, measure=measure, labels=labels, ni=ni)


def _compute(
    measure: str,
    cols: dict[str, NDArray[_F64]],
    study_labels: list[str] | None,
    cc: float | None,
    *,
    stacklevel: int,
) -> EffectSizeResult:
    """Effects of `measure` from the study data in `cols`: the body of `effect_size()`.

    `stacklevel` is that of the warnings for the caller of the public function.
    """
    _check_inputs(measure, cols, study_labels)
    inputs = dict(cols)
    missing = np.zeros(len(next(iter(cols.values()))), dtype=bool)
    for x in cols.values():
        missing |= np.isnan(x)
    ni = _sample_sizes(measure, cols)
    if measure in {"OR", "RR", "RD", "PETO"} and cc is not None:
        empty = (cols["ai"] + cols["bi"] == 0) | (cols["ci"] + cols["di"] == 0)
        if empty.any():
            warnings.warn(
                f"Empty groups (ai + bi = 0 or ci + di = 0), whose effects come only from the "
                f"continuity correction: {_study_names(empty, study_labels)}.",
                stacklevel=stacklevel,
            )

    if cc is not None and measure in {"OR", "RR", "RD", "PETO"}:
        zero_mask = (cols["ai"] == 0) | (cols["bi"] == 0) | (cols["ci"] == 0) | (cols["di"] == 0)
        for key in ("ai", "bi", "ci", "di"):
            cols[key] = np.where(zero_mask, cols[key] + cc, cols[key])
    elif cc is not None and measure in {"PLO", "PR"}:
        zero_mask = (cols["xi"] == 0) | (cols["xi"] == cols["ni"])
        cols["xi"] = np.where(zero_mask, cols["xi"] + cc, cols["xi"])
        cols["ni"] = np.where(zero_mask, cols["ni"] + 2.0 * cc, cols["ni"])
    elif cc is not None and measure == "IRR":
        zero_mask = (cols["x1i"] == 0) | (cols["x2i"] == 0)
        cols["x1i"] = np.where(zero_mask, cols["x1i"] + cc, cols["x1i"])
        cols["x2i"] = np.where(zero_mask, cols["x2i"] + cc, cols["x2i"])
    elif cc is not None and measure == "IRLN":
        cols["xi"] = np.where(cols["xi"] == 0, cols["xi"] + cc, cols["xi"])

    with np.errstate(all="ignore"):
        yi, vi = _dispatch(measure, cols)
    infinite = np.isinf(yi) | np.isinf(vi)  # escalc() recodes both to NA
    yi = np.where(infinite, np.nan, yi)
    vi = np.where(infinite, np.nan, vi)

    undefined = ~missing & (np.isnan(yi) | np.isnan(vi))
    if measure in {"COR", "ZCOR"}:
        few = ~missing & (cols["ni"] <= 3)
        if few.any():
            warnings.warn(
                f"Cannot estimate the sampling variance when ni <= 3, so vi is NaN: "
                f"{_study_names(few, study_labels)}.",
                stacklevel=stacklevel,
            )
        undefined &= ~few
    if undefined.any():
        warnings.warn(
            f"Undefined or infinite yi or vi, set to NaN (meta() omits these studies): "
            f"{_study_names(undefined, study_labels)}.",
            stacklevel=stacklevel,
        )
    _warn_nonpositive(vi, study_labels, stacklevel=stacklevel)

    return EffectSizeResult(
        yi=yi, vi=vi, measure=measure, labels=study_labels, ni=ni, inputs=inputs, cc=cc
    )


def _dispatch(measure: str, cols: dict[str, NDArray[_F64]]) -> tuple[NDArray[_F64], NDArray[_F64]]:
    """Compute `yi` and `vi` with the calculator for `measure`."""
    if measure == "SMD":
        yi, vi = _calc_smd(
            cols["m1i"],
            cols["sd1i"],
            cols["n1i"],
            cols["m2i"],
            cols["sd2i"],
            cols["n2i"],
        )
    elif measure == "MD":
        yi, vi = _calc_md(
            cols["m1i"],
            cols["sd1i"],
            cols["n1i"],
            cols["m2i"],
            cols["sd2i"],
            cols["n2i"],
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
    elif measure == "PR":
        yi, vi = _calc_pr(cols["xi"], cols["ni"])
    elif measure == "PFT":
        yi, vi = _calc_pft(cols["xi"], cols["ni"])
    elif measure == "IRR":
        yi, vi = _calc_irr(cols["x1i"], cols["t1i"], cols["x2i"], cols["t2i"])
    elif measure == "IRLN":
        yi, vi = _calc_irln(cols["xi"], cols["ti"])
    elif measure == "ZCOR":
        yi, vi = _calc_zcor(cols["ri"], cols["ni"])
    elif measure == "SMCR":
        yi, vi = _calc_smcr(
            cols["m1i"],
            cols["m2i"],
            cols["sd1i"],
            cols["ni"],
            cols["ri"],
        )
    elif measure == "SMCC":
        yi, vi = _calc_smcc(
            cols["m1i"],
            cols["m2i"],
            cols["sd1i"],
            cols["sd2i"],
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
        yi, vi = _calc_mn(cols["mi"], cols["sdi"], cols["ni"])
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
    return yi, vi
