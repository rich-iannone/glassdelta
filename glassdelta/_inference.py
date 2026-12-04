"""Further inference: power analysis, Mantel-Haenszel pooling, equivalence tests and
profile-likelihood CIs.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize_scalar
from scipy.stats import chi2, nct, norm
from scipy.stats import t as t_dist

from glassdelta._effect_sizes import EffectSizeResult, _to_frame
from glassdelta._effect_sizes import _compute as _compute_effects
from glassdelta._heterogeneity import _F64, _METHODS_FE, _brentq, _tau2
from glassdelta._models import (
    MetaResult,
    _check_choice,
    _check_conf_level,
    _check_meta_result,
    _with_backend,
)
from glassdelta._result import (
    _BT_MEASURES,
    Result,
    Summary,
    _back_transform,
    _estimate_rows,
    _Format,
    _measure_labels,
    _row,
)

__all__ = [
    "EquivResult",
    "MetaMHResult",
    "MetaPowerResult",
    "ProfileCIResult",
    "equiv_test",
    "meta_mh",
    "meta_power",
    "profile_ci",
]


# ── Power analysis ────────────────────────────────────────────────────────────


class MetaPowerResult(Result):
    """Results of a meta-analytic power analysis.

    Attributes
    ----------
    power : float
        Expected power of the pooled test at the given k (or the power
        achieved at the minimum k that meets `target_power`).
    k : int
        Number of studies (input or solved).
    avg_vi : float
        Average sampling variance per study.
    mu : float
        Hypothesized true effect size.
    tau2 : float
        Between-study variance.
    alpha : float
        Significance level.
    two_tailed : bool
        Whether a two-tailed test was used.
    hartung_knapp : bool
        Whether the power is for the Hartung-Knapp test.
    ncp : float
        Noncentrality parameter μ/√((`avg_vi` + τ²)/k).
    target_power : float or None
        The target power that was solved for, if applicable.
    """

    def __init__(
        self,
        *,
        power: float,
        k: int,
        avg_vi: float,
        mu: float,
        tau2: float,
        alpha: float,
        two_tailed: bool,
        hartung_knapp: bool,
        ncp: float,
        target_power: float | None,
    ) -> None:
        self.power = power
        self.k = k
        self.avg_vi = avg_vi
        self.mu = mu
        self.tau2 = tau2
        self.alpha = alpha
        self.two_tailed = two_tailed
        self.hartung_knapp = hartung_knapp
        self.ncp = ncp
        self.target_power = target_power

    def _columns(self) -> dict[str, Any]:
        return _row(
            power=self.power,
            k=self.k,
            avg_vi=self.avg_vi,
            mu=self.mu,
            tau2=self.tau2,
            alpha=self.alpha,
            two_tailed=self.two_tailed,
            hartung_knapp=self.hartung_knapp,
            ncp=self.ncp,
            target_power=self.target_power,
        )

    def _summary(self, fmt: _Format, back_transform: bool) -> Summary:
        test = "two-tailed" if self.two_tailed else "one-tailed"
        if self.hartung_knapp:
            test += ", Hartung-Knapp"
        design = [
            ("k (studies)", str(self.k)),
            ("μ (true effect)", fmt.num(self.mu)),
            ("τ²", fmt.num(self.tau2)),
            ("Average vᵢ", fmt.num(self.avg_vi)),
            ("α", f"{self.alpha:g}"),
            ("Test", test),
        ]
        notes = []
        if self.target_power is not None:
            design.append(("Target power", fmt.pct(100 * self.target_power)))
            notes.append("k is the smallest number of studies that reaches the target power.")
        power = [
            ("Noncentrality", fmt.num(self.ncp)),
            ("Power", f"{fmt.num(self.power)} ({fmt.pct(100 * self.power)})"),
        ]
        return Summary(
            "Power analysis", sections=[("Design", design), ("Power", power)], notes=notes
        )

    def __repr__(self) -> str:
        tail_str = "two-tailed" if self.two_tailed else "one-tailed"
        hk_str = ", HK" if self.hartung_knapp else ""
        solved = ""
        if self.target_power is not None:
            solved = f"  (minimum k for target power {self.target_power:.0%})\n"
        return (
            f"MetaPowerResult(k={self.k}, μ={self.mu:.4f}, "
            f"τ²={self.tau2:.4f}, α={self.alpha}, {tail_str}{hk_str})\n"
            f"{solved}"
            f"  power = {self.power:.4f} ({self.power:.1%})"
        )


def meta_power(
    *,
    avg_vi: float,
    mu: float,
    tau2: float = 0.0,
    alpha: float = 0.05,
    two_tailed: bool = True,
    hartung_knapp: bool = False,
    k: int | None = None,
    target_power: float | None = None,
    k_max: int = 5000,
) -> MetaPowerResult:
    """Compute power for a meta-analysis, or find the k required for target power.

    Calculates the expected power of the pooled test under a hypothesized true
    effect `mu` and between-study variance `tau2`, given `k` studies each with
    average sampling variance `avg_vi` (Hedges & Pigott, 2001). The pooled
    estimate has standard error √((`avg_vi` + τ²)/k), so the test statistic has
    noncentrality λ = μ/√((`avg_vi` + τ²)/k). The z test has power
    1 − Φ(c − λ) + Φ(−c − λ) (two-tailed) or 1 − Φ(c − λ) (one-tailed, testing
    μ > 0), as metapower's `mpower()` computes its fixed-effects power. τ² is
    treated as known.

    Parameters
    ----------
    avg_vi : float
        Average sampling variance per study (e.g. the mean of `es.vi`).
    mu : float
        Hypothesized true effect size under the alternative hypothesis.
    tau2 : float
        Between-study variance. Use 0.0 for fixed-effect power. Default 0.0.
    alpha : float
        Significance level. Default 0.05.
    two_tailed : bool
        Use a two-tailed test. Default `True`. The one-tailed test is of μ > 0.
    hartung_knapp : bool
        Power of the Hartung-Knapp test, as `meta(hartung_knapp=True)` runs it:
        the statistic follows a noncentral t with k − 1 df and noncentrality λ,
        which is exact for studies with equal variances and known τ². Needs
        k ≥ 2. Default `False`.
    k : int, optional
        Number of studies. Provide either `k` or `target_power`, not both.
    target_power : float, optional
        Desired power (e.g. 0.80). The function returns the minimum integer
        k in [1, `k_max`] (in [2, `k_max`] under Hartung-Knapp) that achieves
        at least this power.
    k_max : int
        Maximum k to search when solving for `target_power`. Default 5000.

    Returns
    -------
    MetaPowerResult

    Raises
    ------
    ValueError
        If neither or both of `k` and `target_power` are provided, or if an
        argument is out of range (including k < 2 under Hartung-Knapp).
    ValueError
        If `target_power` is not achievable within `k_max` studies.

    References
    ----------
    Hedges, L. V., & Pigott, T. D. (2001). The power of statistical tests in meta-analysis.
    *Psychological Methods*, 6(3), 203–217.

    Examples
    --------
    ```{python}
    import glassdelta as gd

    # Power for k=20 studies, avg SE²=0.05, true OR of exp(0.5) ≈ 1.65
    result = gd.meta_power(k=20, avg_vi=0.05, mu=0.5, tau2=0.02)
    result
    ```

    ```{python}
    # Minimum k for 80% power
    result = gd.meta_power(avg_vi=0.05, mu=0.5, tau2=0.02, target_power=0.80)
    result
    ```
    """
    if k is None and target_power is None:
        raise ValueError("Provide either `k` or `target_power`.")
    if k is not None and target_power is not None:
        raise ValueError("Provide either `k` or `target_power`, not both.")
    if not avg_vi > 0:
        raise ValueError(f"`avg_vi` must be positive; got {avg_vi}.")
    if not tau2 >= 0:
        raise ValueError(f"`tau2` must be non-negative; got {tau2}.")
    if not 0 < alpha < 1:
        raise ValueError(f"`alpha` must be in (0, 1); got {alpha}.")
    k_min = 2 if hartung_knapp else 1
    if k is not None and k < k_min:
        hk_note = " under Hartung-Knapp (it needs k − 1 ≥ 1 df)" if hartung_knapp else ""
        raise ValueError(f"`k` must be at least {k_min}{hk_note}; got {k}.")
    if target_power is not None and not 0 < target_power < 1:
        raise ValueError(f"`target_power` must be in (0, 1); got {target_power}.")

    def _ncp(k_val: int) -> float:
        return float(mu / np.sqrt((avg_vi + tau2) / k_val))

    def _power_for_k(k_val: int) -> float:
        ncp = _ncp(k_val)
        if hartung_knapp:
            df = k_val - 1
            if two_tailed:
                crit = float(t_dist.ppf(1.0 - alpha / 2.0, df=df))
                return float(nct.sf(crit, df, ncp) + nct.cdf(-crit, df, ncp))
            crit = float(t_dist.ppf(1.0 - alpha, df=df))
            return float(nct.sf(crit, df, ncp))
        if two_tailed:
            crit = float(norm.ppf(1.0 - alpha / 2.0))
            return float(norm.sf(crit - ncp) + norm.cdf(-crit - ncp))
        crit = float(norm.ppf(1.0 - alpha))
        return float(norm.sf(crit - ncp))

    def _result(k_val: int, pwr: float) -> MetaPowerResult:
        return MetaPowerResult(
            power=pwr,
            k=k_val,
            avg_vi=avg_vi,
            mu=mu,
            tau2=tau2,
            alpha=alpha,
            two_tailed=two_tailed,
            hartung_knapp=hartung_knapp,
            ncp=_ncp(k_val),
            target_power=target_power,
        )

    if k is not None:
        return _result(k, _power_for_k(k))

    target = float(target_power)  # type: ignore[arg-type]  # set when k is not
    for k_try in range(k_min, k_max + 1):
        pwr = _power_for_k(k_try)
        if pwr >= target:
            return _result(k_try, pwr)
    raise ValueError(
        f"Target power {target_power:.0%} not achievable within k_max={k_max} studies."
    )


# ── Mantel-Haenszel pooling ───────────────────────────────────────────────────


class MetaMHResult(Result):
    """Results of a Mantel-Haenszel meta-analysis for 2×2 table data.

    Attributes
    ----------
    estimate : float
        MH pooled estimate on the analysis scale: the log odds ratio or log risk ratio, or the
        risk difference, as metafor's `rma.mh()` reports it (and as `MetaResult` does). Use
        `np.exp()` for the OR or RR. nan when it is undefined (no events in one group across
        all studies, for OR and RR), as in metafor.
    ci_low : float
        Lower CI bound, on the same scale.
    ci_high : float
        Upper CI bound, on the same scale.
    se : float
        Standard error of `estimate`.
    zval : float
        z-statistic.
    pval : float
        Two-tailed p-value.
    q : float
        Cochran's Q test for heterogeneity: the per-study estimates around the MH estimate, with
        inverse-variance weights.
    q_df : int
        Degrees of freedom for Q: the number of studies with a per-study estimate, minus 1.
    q_pval : float
        p-value for Q.
    i2 : float
        I² heterogeneity statistic (%).
    h2 : float
        H² heterogeneity statistic, Q / q_df.
    cmh : float
        Cochran-Mantel-Haenszel test statistic of no association, on 1 df (`"OR"` only; nan
        otherwise).
    cmh_pval : float
        p-value for the CMH test.
    tarone : float
        Tarone's test for heterogeneity of the odds ratios (`"OR"` only; nan otherwise).
    tarone_df : int
        Degrees of freedom for Tarone's test: the number of informative tables, minus 1.
    tarone_pval : float
        p-value for Tarone's test (nan with fewer than two informative tables).
    k : int
        Number of studies.
    measure : str
        Effect-size measure: `'OR'`, `'RR'`, or `'RD'`.
    conf_level : float
        Confidence level.
    es : EffectSizeResult
        The per-study effects behind Q, with the counts (`es.inputs`) and labels of the k
        studies. As metafor's, `yi` and `vi` are NaN for a study left out of Q: one whose effect
        is undefined, or that has no events (or only events) in both groups, with `drop00`.
    """

    def __init__(
        self,
        *,
        es: EffectSizeResult,
        estimate: float,
        ci_low: float,
        ci_high: float,
        se: float,
        zval: float,
        pval: float,
        q: float,
        q_df: int,
        q_pval: float,
        i2: float,
        h2: float,
        cmh: float,
        cmh_pval: float,
        tarone: float,
        tarone_df: int,
        tarone_pval: float,
        k: int,
        measure: str,
        conf_level: float,
    ) -> None:
        self.es = es
        self.estimate = estimate
        self.ci_low = ci_low
        self.ci_high = ci_high
        self.se = se
        self.zval = zval
        self.pval = pval
        self.q = q
        self.q_df = q_df
        self.q_pval = q_pval
        self.i2 = i2
        self.h2 = h2
        self.cmh = cmh
        self.cmh_pval = cmh_pval
        self.tarone = tarone
        self.tarone_df = tarone_df
        self.tarone_pval = tarone_pval
        self.k = k
        self.measure = measure
        self.conf_level = conf_level

    def _columns(self) -> dict[str, Any]:
        return _row(
            estimate=self.estimate,
            se=self.se,
            zval=self.zval,
            pval=self.pval,
            ci_low=self.ci_low,
            ci_high=self.ci_high,
            q=self.q,
            q_df=self.q_df,
            q_pval=self.q_pval,
            i2=self.i2,
            h2=self.h2,
            cmh=self.cmh,
            cmh_pval=self.cmh_pval,
            tarone=self.tarone,
            tarone_df=self.tarone_df,
            tarone_pval=self.tarone_pval,
            k=self.k,
            measure=self.measure,
            conf_level=self.conf_level,
        )

    def _summary(self, fmt: _Format, back_transform: bool) -> Summary:
        pooled = [("Method", "Mantel-Haenszel"), ("k (studies)", str(self.k))]
        pooled += _estimate_rows(
            fmt,
            self.measure,
            self.estimate,
            self.ci_low,
            self.ci_high,
            self.conf_level,
            back_transform,
        )
        pooled += [
            ("SE", fmt.num(self.se)),
            ("z", fmt.num(self.zval)),
            ("p-value", fmt.p(self.pval)),
        ]
        heterogeneity = [
            ("Q", fmt.num(self.q)),
            ("df", str(self.q_df)),
            ("p(Q)", fmt.p(self.q_pval)),
            ("I²", fmt.pct(self.i2)),
            ("H²", fmt.num(self.h2)),
        ]
        sections = [("Pooled estimate", pooled), ("Heterogeneity", heterogeneity)]
        if self.measure == "OR":
            tests = [
                ("Cochran-Mantel-Haenszel", fmt.num(self.cmh)),
                ("p (CMH)", fmt.p(self.cmh_pval)),
                (f"Tarone, df = {self.tarone_df}", fmt.num(self.tarone)),
                ("p (Tarone)", fmt.p(self.tarone_pval)),
            ]
            sections.append(("Odds-ratio tests", tests))
        return Summary(
            "Mantel-Haenszel meta-analysis",
            subtitle=[f"measure = {self.measure}"],
            sections=sections,
        )

    def __repr__(self) -> str:
        def fmt_p(p: float) -> str:
            return "< 0.0001" if p < 0.0001 else f"{p:.4f}"

        pct = int(self.conf_level * 100)
        scale = "" if self.measure == "RD" else f" (log {self.measure})"
        lines = [
            f"MetaMHResult(measure={self.measure!r}, k={self.k})",
            f"  MH estimate{scale} = {self.estimate:.4f}  SE = {self.se:.4f}  "
            f"{pct}% CI [{self.ci_low:.4f}, {self.ci_high:.4f}]",
        ]
        if self.measure != "RD":
            lines.append(
                f"  {self.measure} = {np.exp(self.estimate):.4f}  "
                f"{pct}% CI [{np.exp(self.ci_low):.4f}, {np.exp(self.ci_high):.4f}]"
            )
        lines += [
            f"  z = {self.zval:.4f}  p = {fmt_p(self.pval)}",
            f"  Q({self.q_df}) = {self.q:.4f}  p(Q) = {fmt_p(self.q_pval)}  "
            f"I² = {self.i2:.1f}%  H² = {self.h2:.4f}",
        ]
        if self.measure == "OR":
            lines.append(f"  CMH = {self.cmh:.4f}  p = {fmt_p(self.cmh_pval)}")
            lines.append(
                f"  Tarone({self.tarone_df}) = {self.tarone:.4f}  p = {fmt_p(self.tarone_pval)}"
            )
        return "\n".join(lines)

    def labbe(
        self,
        *,
        back_transform: bool = False,
        ci: bool = False,
        pi: bool = False,
        width: int = 400,
        height: int = 400,
    ) -> Any:
        """Render a L'Abbé plot of this model.

        See `labbe_plot()`.

        Parameters
        ----------
        back_transform : bool
            Show probabilities or risks instead of the log scale. Default `False`.
        ci : bool
            Shade the confidence band of the effect line. Default `False`.
        pi : bool
            Shade the prediction band of the effect line, which for this fixed-effects model is
            the confidence band. Default `False`.
        width : int
            Chart width in pixels. Default 400.
        height : int
            Chart height in pixels. Default 400.

        Returns
        -------
        altair.Chart
        """
        from glassdelta._render import labbe_plot

        return labbe_plot(
            self, back_transform=back_transform, ci=ci, pi=pi, width=width, height=height
        )


def meta_mh(
    data: Any,
    *,
    ai: str | None = None,
    bi: str | None = None,
    ci: str | None = None,
    di: str | None = None,
    measure: str | None = None,
    cc: float | None = 0.5,
    drop00: bool = True,
    correct: bool = True,
    conf_level: float = 0.95,
    labels: str | list[str] | None = None,
) -> MetaMHResult:
    """Pool 2×2 table studies using the Mantel-Haenszel method.

    The MH estimator is more stable than inverse-variance pooling for sparse data and rare events.
    It pools the raw cell counts directly, without first computing per-study log-odds ratios or
    risk ratios, so it needs no continuity correction. This follows metafor's `rma.mh()`: the
    variance is Robins, Breslow and Greenland's for OR, Greenland and Robins's for RR, and Sato,
    Greenland and Robins's for RD. For OR, the result also has the Cochran-Mantel-Haenszel test and
    Tarone's test for heterogeneity.

    The per-study estimates are used only for Cochran's Q (and I², H²), which is taken around the
    MH estimate. The estimate and its CI are on the analysis scale (the log OR or log RR, or the
    RD), as in `meta()` and metafor.

    Parameters
    ----------
    data : DataFrame-like or EffectSizeResult
        Study-level data with one row per study. Accepts pandas, polars, PyArrow, or any
        Narwhals-compatible frame, lazy frames included. Or the effect sizes `effect_size()`
        computed from 2×2 tables, whose counts, labels and measure are used (and then `ai`, `bi`,
        `ci`, `di` and `labels` are not given). Studies with a missing (NaN) count are omitted
        with a warning, as in metafor.
    ai : str
        Column name for events in group 1 (e.g. treatment). Required with a data frame.
    bi : str
        Column name for non-events in group 1. Required with a data frame.
    ci : str
        Column name for events in group 2 (e.g. control). Required with a data frame.
    di : str
        Column name for non-events in group 2. Required with a data frame.
    measure : str, optional
        Effect-size measure: `'OR'`, `'RR'`, or `'RD'`. Defaults to `'OR'` with a data frame, and
        to the measure of an `EffectSizeResult`.
    cc : float or None
        Continuity correction added to all four cells of a study with a zero cell, for the
        per-study estimates behind Q only (metafor's `add=1/2, to="only0"`). The MH estimate
        always uses the raw counts. Default 0.5. With `None`, studies with a zero cell have no
        per-study estimate and drop out of Q.
    drop00 : bool
        Leave studies with no events (or only events) in both groups out of Q. Default `True`,
        as in metafor. They still count in the MH estimate, to which they add nothing for OR and
        RR.
    correct : bool
        Apply the continuity correction of 1/2 in the CMH test. Default `True`.
    conf_level : float
        Confidence level. Default 0.95.
    labels : str or list of str, optional
        Study labels: a column name in `data`, or one label per row.

    Returns
    -------
    MetaMHResult

    References
    ----------
    Greenland, S., & Robins, J. M. (1985). Estimation of a common effect parameter from sparse
    follow-up data. *Biometrics*, 41(1), 55–68.

    Mantel, N., & Haenszel, W. (1959). Statistical aspects of the analysis of data from
    retrospective studies of disease. *Journal of the National Cancer Institute*, 22(4), 719–748.

    Robins, J., Breslow, N., & Greenland, S. (1986). Estimators of the Mantel-Haenszel variance
    consistent in both sparse data and large-strata limiting models. *Biometrics*, 42(2), 311–323.

    Examples
    --------
    ```{python}
    import glassdelta as gd

    bcg = gd.dat_bcg()
    gd.meta_mh(bcg, ai="tpos", bi="tneg", ci="cpos", di="cneg", measure="OR")
    ```

    The effect sizes of the same tables give the same result:

    ```{python}
    es = gd.effect_size(bcg, measure="OR", ai="tpos", bi="tneg", ci="cpos", di="cneg")
    gd.meta_mh(es)
    ```
    """
    columns = {"ai": ai, "bi": bi, "ci": ci, "di": di}
    names: list[str] | None
    frame = None
    if isinstance(data, EffectSizeResult):
        if any(col is not None for col in columns.values()) or labels is not None:
            raise ValueError(
                "meta_mh() takes the counts and labels of an EffectSizeResult from it; don't "
                "pass `ai`, `bi`, `ci`, `di` or `labels` as well."
            )
        if data.inputs is None or any(key not in data.inputs for key in columns):
            raise ValueError(
                f"meta_mh() needs 2×2 counts, which this EffectSizeResult (measure "
                f"{data.measure!r}) doesn't have; compute it with effect_size() from ai, bi, ci "
                "and di."
            )
        if measure is None:
            measure = data.measure
        a, b, c, d = (data.inputs[key] for key in columns)
        names = data.labels
    else:
        absent = [key for key, col in columns.items() if col is None]
        if absent:
            raise ValueError(
                f"meta_mh() needs the column argument(s) {', '.join(absent)} with a data frame "
                "(or an EffectSizeResult with the counts)."
            )
        if measure is None:
            measure = "OR"
        frame = _to_frame(data)
        a, b, c, d = (
            np.asarray(frame[col].to_numpy(), dtype=np.float64)
            for col in columns.values()
            if col is not None
        )
        if labels is None:
            names = None
        else:
            names = [str(v) for v in (frame[labels] if isinstance(labels, str) else labels)]
            if len(names) != len(a):
                raise ValueError(
                    f"`labels` must have one entry per study ({len(a)}); got {len(names)}."
                )
    measure = _check_choice("measure", measure, ("OR", "RR", "RD"))
    _check_conf_level(conf_level)

    missing = np.isnan(a) | np.isnan(b) | np.isnan(c) | np.isnan(d)
    if missing.any():  # metafor omits these studies, with a warning
        shown = names if names is not None else [f"Study {i + 1}" for i in range(len(a))]
        dropped = np.flatnonzero(missing)
        n_dropped = len(dropped)
        warnings.warn(
            f"{n_dropped} {'study' if n_dropped == 1 else 'studies'} with NaN counts omitted "
            f"from meta_mh(): {', '.join(shown[i] for i in dropped)}.",
            stacklevel=2,
        )
        if n_dropped == len(a):
            raise ValueError("meta_mh() needs at least one study without NaN counts.")
        a, b, c, d = a[~missing], b[~missing], c[~missing], d[~missing]
        names = [shown[i] for i in np.flatnonzero(~missing)]

    # The per-study estimates behind Q (escalc's, with `drop00` and Inf/NaN as NA).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # undefined estimates are left out of Q below
        es = _compute_effects(
            measure, {"ai": a, "bi": b, "ci": c, "di": d}, names, cc, stacklevel=2
        )
    _with_backend(es, data if isinstance(data, EffectSizeResult) else frame)
    keep = np.isfinite(es.yi) & np.isfinite(es.vi)
    if drop00:
        keep &= ~(((a == 0) & (c == 0)) | ((b == 0) & (d == 0)))
    es.yi = np.where(keep, es.yi, np.nan)
    es.vi = np.where(keep, es.vi, np.nan)
    k = len(a)
    n1 = a + b
    n2 = c + d
    n = n1 + n2
    z_crit = float(norm.ppf((1.0 + conf_level) / 2.0))
    nan = float("nan")
    cmh = cmh_p = tarone = tarone_p = nan
    tarone_df = 0

    with np.errstate(divide="ignore", invalid="ignore"):
        if measure == "OR":
            r = a * d / n
            s = b * c / n
            r_sum, s_sum = float(r.sum()), float(s.sum())
            if r_sum == 0 or s_sum == 0:
                beta = se = nan
            else:
                beta = float(np.log(r_sum / s_sum))
                p_i = (a + d) / n
                q_i = (b + c) / n
                se = float(
                    np.sqrt(
                        0.5
                        * (
                            np.sum(p_i * r) / r_sum**2
                            + np.sum(p_i * s + q_i * r) / (r_sum * s_sum)
                            + np.sum(q_i * s) / s_sum**2
                        )
                    )
                )
            # Cochran-Mantel-Haenszel test, from the margins.
            xt = a + c
            yt = b + d
            if xt.sum() > 0 and yt.sum() > 0:
                dev = abs(float(np.sum(a - n1 / n * xt))) - (0.5 if correct else 0.0)
                cmh = dev**2 / float(np.sum(n1 / n * (n2 / n) * (xt * (yt / (n - 1)))))
                cmh_p = float(chi2.sf(cmh, 1))
            # Tarone's test, from the cell counts expected under the MH odds ratio.
            if np.isfinite(beta):
                psi = r_sum / s_sum
                if psi == 1:
                    n11 = n1 / n * xt
                else:
                    big_a = psi * (n1 + xt) + (n2 - xt)
                    big_b = np.sqrt(big_a**2 - 4.0 * n1 * xt * psi * (psi - 1.0))
                    n11 = (big_a - big_b) / (2.0 * (psi - 1.0))
                pos = (n11 > 0) & (xt > 0) & (yt > 0)
                e11 = n11[pos]
                e12 = n1[pos] - e11
                e21 = xt[pos] - e11
                e22 = e11 - n1[pos] - xt[pos] + n[pos]
                v = 1.0 / (1.0 / e11 + 1.0 / e12 + 1.0 / e21 + 1.0 / e22)
                resid = a[pos] - e11
                breslow_day = max(0.0, float(np.sum(resid**2 / v)))
                tarone = max(0.0, breslow_day - float(np.sum(resid)) ** 2 / float(np.sum(v)))
                tarone_df = int(pos.sum()) - 1
                if tarone_df > 0:
                    tarone_p = float(chi2.sf(tarone, tarone_df))
        elif measure == "RR":
            r_sum = float(np.sum(a * (n2 / n)))
            s_sum = float(np.sum(c * (n1 / n)))
            if a.sum() == 0 or c.sum() == 0:
                beta = se = nan
            else:
                beta = float(np.log(r_sum / s_sum))
                se = float(
                    np.sqrt(np.sum(n1 / n * (n2 / n) * (a + c) - a / n * c) / (r_sum * s_sum))
                )
        else:  # RD
            w_sum = float(np.sum(n1 * (n2 / n)))
            beta = float(np.sum(a * (n2 / n) - c * (n1 / n))) / w_sum
            se = float(
                np.sqrt(
                    (
                        beta
                        * float(
                            np.sum(
                                c * (n1 / n) ** 2
                                - a * (n2 / n) ** 2
                                + n1 / n * (n2 / n) * (n2 - n1) / 2
                            )
                        )
                        + float(np.sum(a * (n2 - c) / n + c * (n1 - a) / n)) / 2
                    )
                    / w_sum**2
                )
            )

    if not np.isfinite(beta):
        z_stat = nan
    elif se == 0.0:  # e.g. an RD with no events in any study: z = 0/0 = NaN, as in metafor
        z_stat = float(np.sign(beta) * np.inf) if beta != 0.0 else nan
    else:
        z_stat = beta / se
    p_val = float(2.0 * norm.sf(abs(z_stat))) if not np.isnan(z_stat) else nan

    # Heterogeneity, around the MH estimate.
    yi, vi = es.yi[keep], es.vi[keep]
    k_yi = len(yi)
    if k_yi > 1:
        q_stat = max(0.0, float(np.sum((yi - beta) ** 2 / vi))) if np.isfinite(beta) else nan
        q_df = k_yi - 1
        q_pval = float(chi2.sf(q_stat, df=q_df)) if np.isfinite(q_stat) else nan
        i2 = max(0.0, 100.0 * (q_stat - q_df) / q_stat) if np.isfinite(q_stat) else nan
        h2 = q_stat / q_df
    else:
        q_stat, q_df, q_pval, i2, h2 = 0.0, 0, 1.0, 0.0, 1.0

    return MetaMHResult(
        es=es,
        estimate=beta,
        ci_low=beta - z_crit * se,
        ci_high=beta + z_crit * se,
        se=se,
        zval=z_stat,
        pval=p_val,
        q=q_stat,
        q_df=q_df,
        q_pval=q_pval,
        i2=i2,
        h2=h2,
        cmh=cmh,
        cmh_pval=cmh_p,
        tarone=tarone,
        tarone_df=tarone_df,
        tarone_pval=tarone_p,
        k=k,
        measure=measure,
        conf_level=conf_level,
    )


# ── Equivalence testing (TOST) ────────────────────────────────────────────────


class EquivResult(Result):
    """Results of a TOST (Two One-Sided Tests) equivalence analysis.

    Attributes
    ----------
    estimate : float
        Pooled estimate.
    se : float
        Standard error of the pooled estimate (Hartung-Knapp adjusted, if the result is).
    df : int or None
        Degrees of freedom of the t reference distribution, k − 1, when the result uses the
        Hartung-Knapp adjustment. `None` for the standard normal.
    lower : float
        Lower equivalence bound.
    upper : float
        Upper equivalence bound.
    stat_lower : float
        Test statistic (estimate − lower) / se for H₀: θ ≤ lower.
    stat_upper : float
        Test statistic (estimate − upper) / se for H₀: θ ≥ upper.
    pval_lower : float
        One-sided p-value for the lower bound test.
    pval_upper : float
        One-sided p-value for the upper bound test.
    pval : float
        Combined TOST p-value: max(pval_lower, pval_upper).
    alpha : float
        Significance level of each one-sided test.
    equivalent : bool
        `True` when `pval < alpha` (equivalence established).
    ci_low : float
        Lower bound of the `(1 − 2*alpha)*100%` CI used for the CI-based
        equivalence decision.
    ci_high : float
        Upper bound of the `(1 − 2*alpha)*100%` CI.
    conf_level : float
        Confidence level of the interval used (= 1 − 2*alpha).
    original : MetaResult
        The underlying pooled result.
    """

    def __init__(
        self,
        *,
        estimate: float,
        se: float,
        df: int | None,
        lower: float,
        upper: float,
        stat_lower: float,
        stat_upper: float,
        pval_lower: float,
        pval_upper: float,
        pval: float,
        alpha: float,
        equivalent: bool,
        ci_low: float,
        ci_high: float,
        conf_level: float,
        original: MetaResult,
    ) -> None:
        self.estimate = estimate
        self.se = se
        self.df = df
        self.lower = lower
        self.upper = upper
        self.stat_lower = stat_lower
        self.stat_upper = stat_upper
        self.pval_lower = pval_lower
        self.pval_upper = pval_upper
        self.pval = pval
        self.alpha = alpha
        self.equivalent = equivalent
        self.ci_low = ci_low
        self.ci_high = ci_high
        self.conf_level = conf_level
        self.original = original

    def _columns(self) -> dict[str, Any]:
        return _row(
            estimate=self.estimate,
            se=self.se,
            df=self.df,
            lower=self.lower,
            upper=self.upper,
            stat_lower=self.stat_lower,
            stat_upper=self.stat_upper,
            pval_lower=self.pval_lower,
            pval_upper=self.pval_upper,
            pval=self.pval,
            alpha=self.alpha,
            equivalent=self.equivalent,
            ci_low=self.ci_low,
            ci_high=self.ci_high,
            conf_level=self.conf_level,
        )

    def _summary(self, fmt: _Format, back_transform: bool) -> Summary:
        level = fmt.level(self.conf_level)
        estimate = [
            ("Estimate", fmt.num(self.estimate)),
            ("SE", fmt.num(self.se)),
            (f"{level} CI", fmt.ci(self.ci_low, self.ci_high)),
            ("Reference distribution", "normal" if self.df is None else f"t({self.df})"),
        ]
        tests = [
            ("Statistic (lower bound)", fmt.num(self.stat_lower)),
            ("p (lower bound)", fmt.p(self.pval_lower)),
            ("Statistic (upper bound)", fmt.num(self.stat_upper)),
            ("p (upper bound)", fmt.p(self.pval_upper)),
            ("p (TOST)", fmt.p(self.pval)),
            ("Conclusion", "equivalent" if self.equivalent else "equivalence not established"),
        ]
        bounds = fmt.ci(self.lower, self.upper)
        return Summary(
            "Equivalence test (TOST)",
            subtitle=[f"bounds = {bounds}, α = {self.alpha:g}"],
            sections=[("Estimate", estimate), ("Two one-sided tests", tests)],
        )

    def __repr__(self) -> str:
        verdict = "EQUIVALENT" if self.equivalent else "not established"
        p_str = "< 0.0001" if self.pval < 0.0001 else f"{self.pval:.4f}"
        ref = "z" if self.df is None else f"t, df = {self.df}"
        bounds = f"[{self.lower:.4f}, {self.upper:.4f}]"
        return (
            f"EquivResult(bounds={bounds}, α={self.alpha})\n"
            f"  estimate = {self.estimate:.4f}  SE = {self.se:.4f}  ({ref})\n"
            f"  p (lower) = {self.pval_lower:.4f}  p (upper) = {self.pval_upper:.4f}\n"
            f"  p (TOST)  = {p_str}  →  {verdict}\n"
            f"  {100 * self.conf_level:g}% CI [{self.ci_low:.4f}, {self.ci_high:.4f}]  "
            f"bounds {bounds}"
        )


def equiv_test(
    result: MetaResult,
    *,
    lower: float,
    upper: float,
    alpha: float = 0.05,
) -> EquivResult:
    """Test whether the pooled effect falls within an equivalence region.

    Uses the Two One-Sided Tests (TOST) procedure: equivalence is established
    when both one-sided tests of H₀₁: θ ≤ lower and H₀₂: θ ≥ upper are
    rejected at level `alpha`. Equivalently, when the `(1 − 2*alpha)*100%`
    confidence interval lies entirely within [lower, upper].

    Parameters
    ----------
    result : MetaResult
        Pooled result from `meta()`. The tests use its pooled estimate and SE.
    lower : float
        Lower equivalence bound. Must be less than `upper`.
    upper : float
        Upper equivalence bound.
    alpha : float
        One-sided significance level for each TOST component, in (0, 0.5). Default 0.05,
        giving a 90% CI for the CI-based decision rule.

    Returns
    -------
    EquivResult

    Raises
    ------
    ValueError
        If `lower` or `upper` is not finite, `lower >= upper`, or `alpha` is not in (0, 0.5).

    Notes
    -----
    The tests use the reference distribution of `result`: the standard normal, or t with
    k − 1 degrees of freedom when `result` uses the Hartung-Knapp adjustment (as metafor's
    `rma(test="knha")` does), for fixed- and random-effects models alike. The CI is then the
    one `meta()` would report at level
    1 − 2·alpha, and matches metafor's `rma(level=100*(1-2*alpha))`.

    For log-scale measures (OR, RR, etc.) the bounds should be provided on
    the *log* scale (e.g., lower=log(0.8), upper=log(1.25) for a ±25%
    margin). Back-transform the estimate yourself before specifying bounds if
    you prefer working on the natural scale.

    References
    ----------
    Lakens, D. (2017). Equivalence tests: A practical primer for t tests, correlations, and
    meta-analyses. *Social Psychological and Personality Science*, 8(4), 355–362.

    Schuirmann, D. J. (1987). A comparison of the two one-sided tests procedure and the power
    approach for assessing the equivalence of average bioavailability. *Journal of Pharmacokinetics
    and Biopharmaceutics*, 15(6), 657–680.

    Examples
    --------
    ```{python}
    import numpy as np
    import glassdelta as gd

    bcg = gd.dat_bcg()
    es = gd.effect_size(bcg, measure="OR", ai="tpos", bi="tneg", ci="cpos", di="cneg")
    m = gd.meta(es)
    # Test equivalence on log scale with ±log(2) bounds
    gd.equiv_test(m, lower=-np.log(2), upper=np.log(2))
    ```
    """
    _check_meta_result(result, "equiv_test")
    if not (np.isfinite(lower) and np.isfinite(upper)):
        raise ValueError("`lower` and `upper` must be finite.")
    if not lower < upper:
        raise ValueError(f"`lower` must be less than `upper`; got lower={lower}, upper={upper}.")
    if not 0.0 < alpha < 0.5:
        raise ValueError("`alpha` must be in (0, 0.5).")

    mu = float(result.estimate)
    se = float(result.se)
    stat_lo = (mu - lower) / se
    stat_hi = (mu - upper) / se

    df: int | None = None
    if result.hartung_knapp:
        df = result.k - 1
        p_lo = float(t_dist.sf(stat_lo, df))
        p_hi = float(t_dist.cdf(stat_hi, df))
        crit = float(t_dist.isf(alpha, df))
    else:
        p_lo = float(norm.sf(stat_lo))
        p_hi = float(norm.cdf(stat_hi))
        crit = float(norm.isf(alpha))
    pval = max(p_lo, p_hi)

    return EquivResult(
        estimate=mu,
        se=se,
        df=df,
        lower=float(lower),
        upper=float(upper),
        stat_lower=stat_lo,
        stat_upper=stat_hi,
        pval_lower=p_lo,
        pval_upper=p_hi,
        pval=pval,
        alpha=alpha,
        equivalent=pval < alpha,
        ci_low=mu - crit * se,
        ci_high=mu + crit * se,
        conf_level=1.0 - 2.0 * alpha,
        original=result,
    )


# ── Profile likelihood CI ─────────────────────────────────────────────────────


def _ml_profile_loglik(mu: float, yi: NDArray[_F64], vi: NDArray[_F64]) -> float:
    """The random-effects ML log-likelihood at a fixed μ, maximized over τ².

    The maximum lies in [0, max (yᵢ − μ)²], since the score in τ² is negative beyond it. The
    likelihood in τ² can be multimodal, so a grid uniform in τ finds the global maximum, and
    bounded Brent refines it.
    """
    r2 = (yi - mu) ** 2

    def ll(tau2: NDArray[_F64]) -> NDArray[_F64]:
        v = vi + tau2[:, None]
        return -0.5 * np.sum(np.log(2.0 * np.pi * v) + r2 / v, axis=1)

    r2_max = float(r2.max())
    grid = r2_max * np.linspace(0.0, 1.0, 101) ** 2
    vals = ll(grid)
    i = int(np.argmax(vals))
    best = float(vals[i])
    if r2_max == 0.0:
        return best

    def neg_ll(t: float) -> float:
        return -float(ll(np.array([t]))[0])

    res = minimize_scalar(
        neg_ll,
        bounds=(float(grid[max(i - 1, 0)]), float(grid[min(i + 1, 100)])),
        method="bounded",
        options={"xatol": 1e-14 * r2_max},
    )
    return max(best, -float(res.fun))


def _profile_limit(f: Any, start: float, direction: float, step: float) -> float:
    """The root of `f` (positive at `start`) in `direction` from `start`, bracketed by doubling."""
    h = step
    for _ in range(100):
        edge = start + direction * h
        if f(edge) < 0.0:
            a, b = sorted((start, edge))
            return _brentq(f, a, b, xtol=1e-13 * step, maxiter=1000)
        h *= 2.0
    raise RuntimeError("profile_ci() could not bracket a confidence limit.")


class ProfileCIResult(Result):
    """Results of a profile likelihood confidence interval for μ.

    Attributes
    ----------
    ci_low : float
        Lower profile likelihood CI bound.
    ci_high : float
        Upper profile likelihood CI bound.
    wald_ci_low : float
        Wald CI lower bound of the profiled model, estimate − z·se (for comparison).
    wald_ci_high : float
        Wald CI upper bound of the profiled model.
    estimate : float
        Maximum likelihood estimate of μ: the maximum of the profile.
    se : float
        Standard error of `estimate`, 1 / √Σwᵢ with wᵢ = 1 / (vᵢ + τ²).
    tau2 : float
        Maximum likelihood estimate of τ² (0 for FE/CE results).
    loglik : float
        Maximized log-likelihood, including the constant, as metafor's `logLik()` reports it.
    conf_level : float
        Confidence level.
    method : str
        The model whose likelihood is profiled: `"ML"` (random effects) or `"FE"`.
    k : int
        Number of studies.
    symmetric : bool
        `True` when the profile CI is within 0.001·se of the Wald CI (always for FE/CE).
    original : MetaResult
        The result passed to `profile_ci()`.
    """

    def __init__(
        self,
        *,
        ci_low: float,
        ci_high: float,
        wald_ci_low: float,
        wald_ci_high: float,
        estimate: float,
        se: float,
        tau2: float,
        loglik: float,
        conf_level: float,
        method: str,
        k: int,
        symmetric: bool,
        original: MetaResult,
    ) -> None:
        self.ci_low = ci_low
        self.ci_high = ci_high
        self.wald_ci_low = wald_ci_low
        self.wald_ci_high = wald_ci_high
        self.estimate = estimate
        self.se = se
        self.tau2 = tau2
        self.loglik = loglik
        self.conf_level = conf_level
        self.method = method
        self.k = k
        self.symmetric = symmetric
        self.original = original

    def _columns(self) -> dict[str, Any]:
        return _row(
            estimate=self.estimate,
            se=self.se,
            tau2=self.tau2,
            ci_low=self.ci_low,
            ci_high=self.ci_high,
            wald_ci_low=self.wald_ci_low,
            wald_ci_high=self.wald_ci_high,
            loglik=self.loglik,
            method=self.method,
            k=self.k,
            symmetric=self.symmetric,
            conf_level=self.conf_level,
        )

    def _summary(self, fmt: _Format, back_transform: bool) -> Summary:
        level = fmt.level(self.conf_level)
        measure = self._measure()
        bt_label, raw_label = _measure_labels(measure)
        rows = [
            (f"Estimate ({raw_label})", fmt.num(self.estimate)),
            (f"{level} profile CI", fmt.ci(self.ci_low, self.ci_high)),
            (f"{level} Wald CI", fmt.ci(self.wald_ci_low, self.wald_ci_high)),
        ]
        if back_transform and measure in _BT_MEASURES:
            est, low, high = (
                float(_back_transform(x, measure))
                for x in (self.estimate, self.ci_low, self.ci_high)
            )
            rows += [
                (f"Estimate ({bt_label})", fmt.num(est)),
                (f"{level} profile CI (back-transformed)", fmt.ci(low, high)),
            ]
        rows += [
            ("SE", fmt.num(self.se)),
            ("τ²", fmt.num(self.tau2)),
            ("Log-likelihood", fmt.num(self.loglik)),
        ]
        notes = []
        if self.method == "ML" and self.original.method != "ML":
            notes.append(
                f"The profile is of the ML likelihood; the {self.original.method} estimate is "
                f"{fmt.num(self.original.estimate)}."
            )
        return Summary(
            "Profile likelihood CI",
            subtitle=[f"method = {self.method}, k = {self.k}"],
            sections=[("Estimate", rows)],
            notes=notes,
        )

    def __repr__(self) -> str:
        sym = " (≈ Wald)" if self.symmetric else ""
        lines = [
            f"ProfileCIResult(method={self.method!r}, k={self.k}){sym}",
            f"  estimate   = {self.estimate:.4f}  (τ² = {self.tau2:.4f})",
            f"  profile CI = [{self.ci_low:.4f}, {self.ci_high:.4f}]  ({100 * self.conf_level:g}%)",
            f"  Wald CI    = [{self.wald_ci_low:.4f}, {self.wald_ci_high:.4f}]",
        ]
        if self.method == "ML" and self.original.method != "ML":
            lines.append(
                f"  (ML profile; the {self.original.method} estimate is "
                f"{self.original.estimate:.4f})"
            )
        return "\n".join(lines)


def profile_ci(
    result: MetaResult,
    *,
    conf_level: float | None = None,
) -> ProfileCIResult:
    """Compute a profile likelihood confidence interval for the pooled effect.

    Unlike the Wald CI (μ̂ ± z·SE), the profile CI re-estimates τ² at each
    candidate μ value, producing more accurate and potentially asymmetric
    intervals. This is especially useful for small k or high heterogeneity.

    The profile is that of the random-effects maximum likelihood (Hardy & Thompson, 1996),
    whatever τ² estimator `result` used: the restricted likelihood of REML does not involve
    μ, and DL, PM, EB and SJ have no likelihood. The interval is therefore centred on the ML
    estimate, which can differ from `result.estimate`. For FE/CE results the profile is that
    of the fixed-effect model, which gives the Wald CI exactly.

    Parameters
    ----------
    result : MetaResult
        Pooled result from `meta()`. It provides the studies, and sets the model (random or
        fixed effects) and the default confidence level; the Hartung-Knapp adjustment does not
        apply.
    conf_level : float, optional
        Confidence level, in (0, 1). Defaults to `result.conf_level`.

    Returns
    -------
    ProfileCIResult

    Raises
    ------
    ValueError
        If `conf_level` is not in (0, 1).
    RuntimeError
        If a confidence limit can't be bracketed.

    Notes
    -----
    The profile log-likelihood is ℓ_p(μ) = max over τ² ≥ 0 of the ML log-likelihood
    ℓ(μ, τ²). The CI holds the μ values where ℓ_p(μ) is within χ²₁(conf_level)/2 of its
    maximum, ℓ_p at the ML estimate of μ. metafor has no profile CI for μ. The results match
    an independent R implementation anchored at metafor's `rma(method="ML")` fit.

    References
    ----------
    Hardy, R. J., & Thompson, S. G. (1996). A likelihood approach to meta-analysis with random
    effects. *Statistics in Medicine*, 15(6), 619–629.

    Examples
    --------
    ```{python}
    import glassdelta as gd

    bcg = gd.dat_bcg()
    es = gd.effect_size(bcg, measure="OR", ai="tpos", bi="tneg", ci="cpos", di="cneg")
    m = gd.meta(es, method="ML")
    gd.profile_ci(m)
    ```
    """
    es = _check_meta_result(result, "profile_ci").es
    if conf_level is None:
        conf_level = result.conf_level
    _check_conf_level(conf_level)
    yi = np.asarray(es.yi, dtype=float)
    vi = np.asarray(es.vi, dtype=float)

    is_fe = result.method in _METHODS_FE
    tau2 = 0.0 if is_fe else _tau2(yi, vi, "ML")
    wi = 1.0 / (vi + tau2)
    mu_hat = float(np.sum(wi * yi) / np.sum(wi))
    se = float(np.sqrt(1.0 / np.sum(wi)))
    z = float(norm.isf((1.0 - conf_level) / 2.0))
    wald_lo = mu_hat - z * se
    wald_hi = mu_hat + z * se

    if is_fe:
        # With τ² fixed at 0 the log-likelihood is quadratic in μ, so the profile CI is Wald.
        loglik = -0.5 * float(np.sum(np.log(2.0 * np.pi * vi) + (yi - mu_hat) ** 2 / vi))
        ci_lo, ci_hi = wald_lo, wald_hi
    else:
        loglik = _ml_profile_loglik(mu_hat, yi, vi)
        target = loglik - float(chi2.ppf(conf_level, df=1)) / 2.0

        def _f(mu: float) -> float:
            return _ml_profile_loglik(mu, yi, vi) - target

        ci_lo = _profile_limit(_f, mu_hat, -1.0, z * se)
        ci_hi = _profile_limit(_f, mu_hat, 1.0, z * se)

    sym_tol = 1e-3 * se
    symmetric = abs(ci_lo - wald_lo) < sym_tol and abs(ci_hi - wald_hi) < sym_tol

    return ProfileCIResult(
        ci_low=ci_lo,
        ci_high=ci_hi,
        wald_ci_low=wald_lo,
        wald_ci_high=wald_hi,
        estimate=mu_hat,
        se=se,
        tau2=tau2,
        loglik=loglik,
        conf_level=conf_level,
        method="FE" if is_fe else "ML",
        k=es.k,
        symmetric=symmetric,
        original=result,
    )
