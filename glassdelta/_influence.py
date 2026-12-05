"""Sensitivity analyses: leave-one-out, cumulative meta-analysis, the Baujat plot,
influence diagnostics and GOSH.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.stats import binom, chi2

from glassdelta._effect_sizes import EffectSizeResult
from glassdelta._heterogeneity import _F64, _METHODS_FE, _tau2, _tr_p1
from glassdelta._models import MetaResult, _check_meta_result, _pool, _pooled_note, meta
from glassdelta._result import Result, Summary, _estimate_columns, _Format

__all__ = [
    "BaujatResult",
    "CumulativeResult",
    "GoshResult",
    "InfluenceResult",
    "LooResult",
    "baujat",
    "cumulative",
    "gosh",
    "influence",
    "loo",
]


# ── Leave-one-out sensitivity ─────────────────────────────────────────────────


class LooResult(Result):
    """Results of a leave-one-out sensitivity analysis.

    Each row corresponds to one study being excluded and the model re-fitted
    on the remaining k − 1 studies using the same settings as the original.

    Attributes
    ----------
    labels : list of str
        Label of the excluded study for each row.
    estimates : ndarray, shape (k,)
        Pooled estimates with each study excluded.
    ci_lows : ndarray, shape (k,)
        Lower confidence-interval bounds.
    ci_highs : ndarray, shape (k,)
        Upper confidence-interval bounds.
    ses : ndarray, shape (k,)
        Standard errors of the leave-one-out pooled estimates.
    pvals : ndarray, shape (k,)
        Two-sided p-values of the test of μ = 0 with each study excluded.
    tau2s : ndarray, shape (k,)
        τ² estimates with each study excluded (0 for fixed effects).
    i2s : ndarray, shape (k,)
        I² values with each study excluded.
    h2s : ndarray, shape (k,)
        H² values with each study excluded.
    qs : ndarray, shape (k,)
        Cochran's Q of the remaining studies.
    original : MetaResult
        The pooled result for the full dataset (all k studies).
    k : int
        Number of studies (and rows in the result).
    method : str
        Pooling method used.
    conf_level : float
        Confidence level.
    hartung_knapp : bool
        Whether the Hartung-Knapp adjustment was applied.
    measure : str
        Effect-size measure.
    """

    def __init__(
        self,
        *,
        labels: list[str],
        estimates: NDArray[_F64],
        ci_lows: NDArray[_F64],
        ci_highs: NDArray[_F64],
        ses: NDArray[_F64],
        pvals: NDArray[_F64],
        tau2s: NDArray[_F64],
        i2s: NDArray[_F64],
        h2s: NDArray[_F64],
        qs: NDArray[_F64],
        original: MetaResult,
        k: int,
        method: str,
        conf_level: float,
        hartung_knapp: bool,
        measure: str,
    ) -> None:
        self.labels = labels
        self.estimates = estimates
        self.ci_lows = ci_lows
        self.ci_highs = ci_highs
        self.ses = ses
        self.pvals = pvals
        self.tau2s = tau2s
        self.i2s = i2s
        self.h2s = h2s
        self.qs = qs
        self.original = original
        self.k = k
        self.method = method
        self.conf_level = conf_level
        self.hartung_knapp = hartung_knapp
        self.measure = measure

    def plot(
        self,
        *,
        x_label: str | None = None,
        back_transform: bool | None = None,
        width: int = 600,
    ) -> Any:
        """Render a leave-one-out sensitivity plot. See `loo_plot()`.

        The compact summary chart: one row per omitted study, with the leave-one-out estimate and
        CI. For the forest-plot layout with a header row and a Δ column, use `forest()`.

        Parameters
        ----------
        x_label : str, optional
            X-axis label. Inferred from the measure when omitted.
        back_transform : bool, optional
            Show effects back-transformed to the original scale: exponentiated for log-scale
            measures (`OR`, `RR`, `IRR`, `IRLN`, `ROM`, `PETO`, `CVR`, `VR`), through the inverse
            logit for `PLO`, `tanh` for `ZCOR` and the inverse arcsine for `PFT`. Defaults to `True`
            for these measures and `False` otherwise.
        width : int
            Chart width in pixels. Default 600.

        Returns
        -------
        altair.Chart
        """
        from glassdelta._render import loo_plot

        return loo_plot(
            self,
            x_label=x_label,
            back_transform=back_transform,
            width=width,
        )

    def forest(
        self,
        *,
        x_label: str | None = None,
        back_transform: bool | None = None,
        width: int = 700,
    ) -> Any:
        """Render a leave-one-out sensitivity analysis as a forest plot. See `loo_forest_plot()`.

        The forest-plot layout of `plot()`: it adds a header row and a Δ column showing the signed
        change in each LOO estimate relative to the full-data pooled estimate.

        Parameters
        ----------
        x_label : str, optional
            X-axis label. Inferred from the measure when omitted.
        back_transform : bool, optional
            Show effects back-transformed to the original scale: exponentiated for log-scale
            measures (`OR`, `RR`, `IRR`, `IRLN`, `ROM`, `PETO`, `CVR`, `VR`), through the inverse
            logit for `PLO`, `tanh` for `ZCOR` and the inverse arcsine for `PFT`. Defaults to `True`
            for these measures and `False` otherwise.
        width : int
            Total chart width in pixels. Default 700.

        Returns
        -------
        altair.Chart
        """
        from glassdelta._render import loo_forest_plot

        return loo_forest_plot(
            self,
            x_label=x_label,
            back_transform=back_transform,
            width=width,
        )

    def _columns(self) -> dict[str, Any]:
        return {
            "label": list(self.labels),
            "estimate": self.estimates,
            "se": self.ses,
            "pval": self.pvals,
            "ci_low": self.ci_lows,
            "ci_high": self.ci_highs,
            "tau2": self.tau2s,
            "i2": self.i2s,
            "h2": self.h2s,
            "q": self.qs,
        }

    def _summary(self, fmt: _Format, back_transform: bool) -> Summary:
        columns: dict[str, list[str]] = {"Omitted": [str(label) for label in self.labels]}
        columns |= _estimate_columns(
            fmt,
            self.measure,
            self.estimates,
            self.ses,
            self.ci_lows,
            self.ci_highs,
            self.conf_level,
            back_transform,
        )
        columns |= {
            "p-value": [fmt.p(p) for p in self.pvals],
            "τ²": [fmt.num(t) for t in self.tau2s],
            "I²": [fmt.pct(i) for i in self.i2s],
            "Q": [fmt.num(q) for q in self.qs],
        }
        method = f"{self.method}, Hartung-Knapp" if self.hartung_knapp else self.method
        return Summary(
            "Leave-one-out analysis",
            subtitle=[f"method = {method}, k = {self.k}"],
            columns=columns,
            notes=[_pooled_note(fmt, self.original, back_transform, "All studies")],
        )

    def __repr__(self) -> str:
        level_pct = int(self.conf_level * 100)
        header = f"LooResult(method={self.method!r}, k={self.k}, {level_pct}% CI)\n"
        rows = []
        for i, lbl in enumerate(self.labels):
            rows.append(
                f"  -{lbl:<30s}  est={self.estimates[i]:.4f} "
                f"[{self.ci_lows[i]:.4f}, {self.ci_highs[i]:.4f}]  "
                f"tau2={self.tau2s[i]:.4f}  I2={self.i2s[i]:.1f}%"
            )
        return header + "\n".join(rows)


def loo(result: MetaResult) -> LooResult:
    """Run leave-one-out sensitivity analysis.

    Re-fits the meta-analytic model k times, excluding one study at a time, using the same
    settings (method, conf_level, hartung_knapp) as `result`, as metafor's `leave1out()` does.
    Requires k ≥ 2. With k = 2 each fit has one study, so τ² is 0 and the z test is used even
    under the Hartung-Knapp adjustment (as `meta()` does for a single study).

    Parameters
    ----------
    result : MetaResult
        Original pooled result from `meta()`. Provides the studies and the method, conf_level,
        hartung_knapp and pi_type settings, and is stored as the reference on `LooResult`.

    Returns
    -------
    LooResult

    References
    ----------
    Viechtbauer, W., & Cheung, M. W.-L. (2010). Outlier and influence diagnostics for meta-analysis.
    *Research Synthesis Methods*, 1(2), 112–125.

    Examples
    --------
    Assess sensitivity by dropping each BCG trial in turn:

    ```{python}
    import glassdelta as gd

    bcg = gd.dat_bcg()
    es = gd.effect_size(bcg, measure="OR", ai="tpos", bi="tneg", ci="cpos", di="cneg")
    m = gd.meta(es, method="REML")
    loo = gd.loo(m)
    loo
    ```
    """
    es = _check_meta_result(result, "loo").es
    k = es.k
    if k < 2:
        raise ValueError(f"loo requires k ≥ 2 studies; got k={k}.")

    default_labels = [f"Study {i + 1}" for i in range(k)]
    all_labels = es.labels if es.labels is not None else default_labels

    estimates_out: list[float] = []
    ci_lows_out: list[float] = []
    ci_highs_out: list[float] = []
    ses_out: list[float] = []
    pvals_out: list[float] = []
    tau2s_out: list[float] = []
    i2s_out: list[float] = []
    h2s_out: list[float] = []
    qs_out: list[float] = []

    idx = np.arange(k)
    for i in range(k):
        mask = idx != i
        yi_i = es.yi[mask]
        vi_i = es.vi[mask]
        labels_i = [all_labels[j] for j in range(k) if j != i]
        es_i = EffectSizeResult(
            yi=yi_i,
            vi=vi_i,
            measure=es.measure,
            labels=labels_i,
        )
        m_i = meta(
            es_i,
            method=result.method,
            conf_level=result.conf_level,
            hartung_knapp=result.hartung_knapp and k > 2,  # z for one study, as metafor
            pi_type=result.pi_type,
        )
        estimates_out.append(m_i.estimate)
        ci_lows_out.append(m_i.ci_low)
        ci_highs_out.append(m_i.ci_high)
        ses_out.append(m_i.se)
        pvals_out.append(m_i.pval)
        tau2s_out.append(m_i.tau2)
        i2s_out.append(m_i.i2)
        h2s_out.append(m_i.h2)
        qs_out.append(m_i.q)

    return LooResult(
        labels=list(all_labels),
        estimates=np.array(estimates_out),
        ci_lows=np.array(ci_lows_out),
        ci_highs=np.array(ci_highs_out),
        ses=np.array(ses_out),
        pvals=np.array(pvals_out),
        tau2s=np.array(tau2s_out),
        i2s=np.array(i2s_out),
        h2s=np.array(h2s_out),
        qs=np.array(qs_out),
        original=result,
        k=k,
        method=result.method,
        conf_level=result.conf_level,
        hartung_knapp=result.hartung_knapp,
        measure=es.measure,
    )


# ── Cumulative meta-analysis ──────────────────────────────────────────────────


class CumulativeResult(Result):
    """Results of a cumulative meta-analysis.

    Each step adds one study in the specified accumulation order and re-fits the model on the
    growing evidence base. The first step is the first study alone (τ² = 0, z test).

    Attributes
    ----------
    labels : list[str]
        Label of the study added at each step. Length k.
    estimates : ndarray, shape (k,)
        Pooled estimates after adding each study.
    ci_lows : ndarray, shape (k,)
        Lower CI bounds.
    ci_highs : ndarray, shape (k,)
        Upper CI bounds.
    ses : ndarray, shape (k,)
        Standard errors.
    pvals : ndarray, shape (k,)
        Two-sided p-values of the test of μ = 0 at each step.
    tau2s : ndarray, shape (k,)
        τ² estimates at each step.
    i2s : ndarray, shape (k,)
        I² values at each step.
    h2s : ndarray, shape (k,)
        H² values at each step.
    qs : ndarray, shape (k,)
        Cochran's Q at each step.
    order : list[int]
        Study indices in accumulation order.
    original : MetaResult
        Full-data pooled result.
    k : int
        Total number of studies.
    method : str
        Pooling method.
    conf_level : float
        Confidence level.
    hartung_knapp : bool
        Whether the Hartung-Knapp adjustment was applied.
    measure : str
        Effect-size measure.
    """

    def __init__(
        self,
        *,
        labels: list[str],
        estimates: NDArray[_F64],
        ci_lows: NDArray[_F64],
        ci_highs: NDArray[_F64],
        ses: NDArray[_F64],
        pvals: NDArray[_F64],
        tau2s: NDArray[_F64],
        i2s: NDArray[_F64],
        h2s: NDArray[_F64],
        qs: NDArray[_F64],
        order: list[int],
        original: MetaResult,
        k: int,
        method: str,
        conf_level: float,
        hartung_knapp: bool,
        measure: str,
    ) -> None:
        self.labels = labels
        self.estimates = estimates
        self.ci_lows = ci_lows
        self.ci_highs = ci_highs
        self.ses = ses
        self.pvals = pvals
        self.tau2s = tau2s
        self.i2s = i2s
        self.h2s = h2s
        self.qs = qs
        self.order = order
        self.original = original
        self.k = k
        self.method = method
        self.conf_level = conf_level
        self.hartung_knapp = hartung_knapp
        self.measure = measure

    def plot(
        self,
        *,
        x_label: str | None = None,
        back_transform: bool | None = None,
        width: int = 650,
    ) -> Any:
        """Render a cumulative meta-analysis plot. See `cumulative_plot()`.

        The compact summary chart: its 3 panels show the pooled estimate trend, τ², and I² as
        studies are added. For the forest-plot layout with per-step CI bars, use `forest()`.

        Parameters
        ----------
        x_label : str, optional
            X-axis label. Inferred from the measure when omitted.
        back_transform : bool, optional
            Show effects back-transformed to the original scale: exponentiated for log-scale
            measures (`OR`, `RR`, `IRR`, `IRLN`, `ROM`, `PETO`, `CVR`, `VR`), through the inverse
            logit for `PLO`, `tanh` for `ZCOR` and the inverse arcsine for `PFT`. Defaults to `True`
            for these measures and `False` otherwise.
        width : int
            Chart width in pixels. Default 650.

        Returns
        -------
        altair.Chart
        """
        from glassdelta._render import cumulative_plot

        return cumulative_plot(
            self,
            x_label=x_label,
            back_transform=back_transform,
            width=width,
        )

    def forest(
        self,
        *,
        x_label: str | None = None,
        back_transform: bool | None = None,
        width: int = 700,
    ) -> Any:
        """Render a forest-style cumulative meta-analysis plot. See `cumulative_forest_plot()`.

        Each row shows the pooled estimate after adding the study named in that
        row, with CI bars and diamonds in a 4-panel layout (label | forest |
        statistics | k). For the 3-panel trend view (CI trend + τ² + I²), use
        `plot()` instead.

        Parameters
        ----------
        x_label : str, optional
            X-axis label. Inferred from the measure when omitted.
        back_transform : bool, optional
            Show effects back-transformed to the original scale: exponentiated for log-scale
            measures (`OR`, `RR`, `IRR`, `IRLN`, `ROM`, `PETO`, `CVR`, `VR`), through the inverse
            logit for `PLO`, `tanh` for `ZCOR` and the inverse arcsine for `PFT`. Defaults to `True`
            for these measures and `False` otherwise.
        width : int
            Total chart width in pixels. Default 700.

        Returns
        -------
        altair.HConcatChart
        """
        from glassdelta._render import cumulative_forest_plot

        return cumulative_forest_plot(
            self,
            x_label=x_label,
            back_transform=back_transform,
            width=width,
        )

    def _columns(self) -> dict[str, Any]:
        return {
            "label": list(self.labels),
            "k": list(range(1, len(self.labels) + 1)),
            "estimate": self.estimates,
            "se": self.ses,
            "pval": self.pvals,
            "ci_low": self.ci_lows,
            "ci_high": self.ci_highs,
            "tau2": self.tau2s,
            "i2": self.i2s,
            "h2": self.h2s,
            "q": self.qs,
        }

    def _summary(self, fmt: _Format, back_transform: bool) -> Summary:
        columns: dict[str, list[str]] = {"Added": [str(label) for label in self.labels]}
        columns["k"] = [str(i) for i in range(1, len(self.labels) + 1)]
        columns |= _estimate_columns(
            fmt,
            self.measure,
            self.estimates,
            self.ses,
            self.ci_lows,
            self.ci_highs,
            self.conf_level,
            back_transform,
        )
        columns |= {
            "p-value": [fmt.p(p) for p in self.pvals],
            "τ²": [fmt.num(t) for t in self.tau2s],
            "I²": [fmt.pct(i) for i in self.i2s],
            "Q": [fmt.num(q) for q in self.qs],
        }
        method = f"{self.method}, Hartung-Knapp" if self.hartung_knapp else self.method
        return Summary(
            "Cumulative meta-analysis",
            subtitle=[f"method = {method}, k = {self.k}"],
            columns=columns,
        )

    def __repr__(self) -> str:
        level_pct = int(self.conf_level * 100)
        lines = [f"CumulativeResult(method={self.method!r}, k={self.k}, {level_pct}% CI)"]
        for i, lbl in enumerate(self.labels):
            est = self.estimates[i]
            lo = self.ci_lows[i]
            hi = self.ci_highs[i]
            lines.append(
                f"  +{lbl:<30s}  est={est:.4f} [{lo:.4f}, {hi:.4f}]  "
                f"tau2={self.tau2s[i]:.4f}  I2={self.i2s[i]:.1f}%"
            )
        return "\n".join(lines)


def cumulative(
    result: MetaResult,
    *,
    order: Any = None,
) -> CumulativeResult:
    """Run a cumulative meta-analysis.

    Re-fits the model on a growing evidence base, adding one study at a time in the specified order,
    as metafor's `cumul()` does. Each step shows the pooled estimate and CI for all studies
    accumulated so far. The first step is the first study alone: τ² is 0 and the z test is used
    even under the Hartung-Knapp adjustment (as `meta()` does for a single study).

    Parameters
    ----------
    result : MetaResult
        Original pooled result from `meta()`; provides the studies and the method, conf_level,
        hartung_knapp and pi_type settings.
    order : array-like of int, optional
        Indices defining the accumulation order. Must be a permutation of range(k). Defaults to the
        original study order (0, 1, …, k - 1). If `meta()` omitted studies, it may instead be a
        permutation of the indices of all the studies given to `meta()`; the omitted ones are
        skipped.

    Returns
    -------
    CumulativeResult

    References
    ----------
    Lau, J., Antman, E. M., Jimenez-Silva, J., Kupelnick, B., Mosteller, F., & Chalmers, T. C.
    (1992). Cumulative meta-analysis of therapeutic trials for myocardial infarction. *New England
    Journal of Medicine*, 327(4), 248–254.

    Examples
    --------
    Accumulate BCG vaccine trials in their original order:

    ```{python}
    import glassdelta as gd

    bcg = gd.dat_bcg()
    es = gd.effect_size(bcg, measure="OR", ai="tpos", bi="tneg", ci="cpos", di="cneg")
    m = gd.meta(es, method="REML")
    gd.cumulative(m)
    ```
    """
    es = _check_meta_result(result, "cumulative").es
    keep = result._keep
    k = es.k
    if order is None:
        order_list: list[int] = list(range(k))
    else:
        order_list = [int(i) for i in order]
        if keep is not None and sorted(order_list) == list(range(keep.size)):
            # An order of all the studies given to meta(): renumber the complete ones.
            position = np.cumsum(keep) - 1
            order_list = [int(position[i]) for i in order_list if keep[i]]
        elif sorted(order_list) != list(range(k)):
            also = "" if keep is None else f", or of range({keep.size}) for all studies"
            raise ValueError(f"`order` must be a permutation of range({k}){also}.")
    yi = es.yi
    vi = es.vi

    default_labels = [f"Study {i + 1}" for i in range(k)]
    all_labels = es.labels if es.labels is not None else default_labels

    estimates_out: list[float] = []
    ci_lows_out: list[float] = []
    ci_highs_out: list[float] = []
    ses_out: list[float] = []
    pvals_out: list[float] = []
    tau2s_out: list[float] = []
    i2s_out: list[float] = []
    h2s_out: list[float] = []
    qs_out: list[float] = []

    for step in range(1, k + 1):
        idx = order_list[:step]
        labels_s = [all_labels[i] for i in idx]
        es_s = EffectSizeResult(yi=yi[idx], vi=vi[idx], measure=es.measure, labels=labels_s)
        m_s = meta(
            es_s,
            method=result.method,
            conf_level=result.conf_level,
            hartung_knapp=result.hartung_knapp and step > 1,  # z for one study, as metafor
            pi_type=result.pi_type,
        )
        estimates_out.append(m_s.estimate)
        ci_lows_out.append(m_s.ci_low)
        ci_highs_out.append(m_s.ci_high)
        ses_out.append(m_s.se)
        pvals_out.append(m_s.pval)
        tau2s_out.append(m_s.tau2)
        i2s_out.append(m_s.i2)
        h2s_out.append(m_s.h2)
        qs_out.append(m_s.q)

    step_labels = [all_labels[i] for i in order_list]

    return CumulativeResult(
        labels=step_labels,
        estimates=np.array(estimates_out),
        ci_lows=np.array(ci_lows_out),
        ci_highs=np.array(ci_highs_out),
        ses=np.array(ses_out),
        pvals=np.array(pvals_out),
        tau2s=np.array(tau2s_out),
        i2s=np.array(i2s_out),
        h2s=np.array(h2s_out),
        qs=np.array(qs_out),
        order=order_list,
        original=result,
        k=k,
        method=result.method,
        conf_level=result.conf_level,
        hartung_knapp=result.hartung_knapp,
        measure=es.measure,
    )


# ── Baujat plot ───────────────────────────────────────────────────────────────


class BaujatResult(Result):
    """Results for a Baujat diagnostic plot.

    Each study is characterised by two quantities, as in metafor's `baujat()`:

    - `heterogeneity`: its squared Pearson residual (y_i − μ̂)² / (v_i + τ²) under the fitted
    model. For fixed effects this is the study's contribution to Cochran's Q.
    - `influence`: the squared shift in the pooled estimate when the study is removed,
    standardized by the variance of the leave-one-out estimate, (μ̂_{(−i)} − μ̂)² / Var(μ̂_{(−i)}).

    Studies with large values on both axes exert a disproportionate effect on both the heterogeneity
    and the pooled estimate.

    Attributes
    ----------
    heterogeneity : ndarray, shape (k,)
        Squared Pearson residuals, (y_i − μ̂)² / (v_i + τ²), with the estimate and τ² of the
        original fit. They sum to Cochran's Q for fixed effects.
    influence : ndarray, shape (k,)
        Standardized squared leave-one-out shifts, (μ̂_{(−i)} − μ̂)² / SE(μ̂_{(−i)})². Each
        leave-one-out fit uses the method and settings of the original fit, so SE(μ̂_{(−i)}) is
        Hartung-Knapp adjusted when the original fit is.
    labels : list[str]
        Study labels.
    k : int
        Number of studies.
    method : str
        Pooling method.
    conf_level : float
        Confidence level.
    original : MetaResult
        Full-data pooled result.
    """

    def __init__(
        self,
        *,
        heterogeneity: NDArray[_F64],
        influence: NDArray[_F64],
        labels: list[str],
        k: int,
        method: str,
        conf_level: float,
        original: MetaResult,
    ) -> None:
        self.heterogeneity = heterogeneity
        self.influence = influence
        self.labels = labels
        self.k = k
        self.method = method
        self.conf_level = conf_level
        self.original = original

    def plot(self, *, width: int = 500, height: int = 400) -> Any:
        """Render the Baujat scatter plot.

        Parameters
        ----------
        width : int
            Chart width in pixels. Default 500.
        height : int
            Chart height in pixels. Default 400.

        Returns
        -------
        altair.Chart
        """
        from glassdelta._render import baujat_plot

        return baujat_plot(self, width=width, height=height)

    def _columns(self) -> dict[str, Any]:
        return {
            "label": list(self.labels),
            "heterogeneity": self.heterogeneity,
            "influence": self.influence,
        }

    def _summary(self, fmt: _Format, back_transform: bool) -> Summary:
        columns = {
            "Study": [str(label) for label in self.labels],
            "Heterogeneity": [fmt.num(x) for x in self.heterogeneity],
            "Influence": [fmt.num(x) for x in self.influence],
        }
        max_het = int(np.argmax(self.heterogeneity))
        max_inf = int(np.argmax(self.influence))
        highest = (
            f"Highest heterogeneity: {self.labels[max_het]} "
            f"({fmt.num(self.heterogeneity[max_het])}). Highest influence: "
            f"{self.labels[max_inf]} ({fmt.num(self.influence[max_inf])})."
        )
        note = (
            "Heterogeneity: the study's contribution to Cochran's Q. Influence: the standardized "
            "squared change in the pooled estimate when the study is left out."
        )
        return Summary(
            "Baujat diagnostics",
            subtitle=[f"method = {self.method}, k = {self.k}"],
            columns=columns,
            notes=[highest, note],
        )

    def __repr__(self) -> str:
        lines = [f"BaujatResult(method={self.method!r}, k={self.k})"]
        max_het = int(np.argmax(self.heterogeneity))
        max_inf = int(np.argmax(self.influence))
        lines.append(
            f"  Highest heterogeneity: {self.labels[max_het]} ({self.heterogeneity[max_het]:.4f})"
        )
        lines.append(
            f"  Highest influence:     {self.labels[max_inf]} ({self.influence[max_inf]:.4f})"
        )
        return "\n".join(lines)


def baujat(result: MetaResult) -> BaujatResult:
    """Compute Baujat statistics for a diagnostic scatter plot.

    For each study, computes the two coordinates of metafor's `baujat()`:

    - its squared Pearson residual under the fitted model, (y_i − μ̂)² / (v_i + τ²). For fixed
    effects this is the study's contribution to Cochran's Q, as in Baujat et al. (2002).
    - the standardized squared shift in the pooled estimate when the study is removed,
    (μ̂_{(−i)} − μ̂)² / SE(μ̂_{(−i)})², with the leave-one-out fits using the same method and
    settings as `result`

    Requires k ≥ 3.

    Parameters
    ----------
    result : MetaResult
        Original pooled result from `meta()`; provides the studies and the method, conf_level,
        and hartung_knapp settings.

    Returns
    -------
    BaujatResult

    References
    ----------
    Baujat, B., Mahé, C., Pignon, J.-P., & Hill, C. (2002). A graphical method for exploring
    heterogeneity in meta-analyses: Application to a meta-analysis of 65 trials. *Statistics in
    Medicine*, 21(18), 2641–2652.

    Examples
    --------
    ```{python}
    import glassdelta as gd

    bcg = gd.dat_bcg()
    es = gd.effect_size(bcg, measure="OR", ai="tpos", bi="tneg", ci="cpos", di="cneg")
    m = gd.meta(es, method="REML")
    gd.baujat(m)
    ```
    """
    es = _check_meta_result(result, "baujat").es
    k = es.k
    if k < 3:
        raise ValueError("baujat requires k >= 3 studies.")

    heterogeneity = (es.yi - result.estimate) ** 2 / (es.vi + result.tau2)

    loo_res = loo(result)
    # A Hartung-Knapp SE of 0 (a leave-one-out fit with no residual variation) gives inf or NaN.
    with np.errstate(divide="ignore", invalid="ignore"):
        influence = (loo_res.estimates - result.estimate) ** 2 / loo_res.ses**2

    default_labels = [f"Study {i + 1}" for i in range(k)]
    labels = es.labels if es.labels is not None else default_labels

    return BaujatResult(
        heterogeneity=heterogeneity,
        influence=influence,
        labels=labels,
        k=k,
        method=result.method,
        conf_level=result.conf_level,
        original=result,
    )


# ── Influence diagnostics ─────────────────────────────────────────────────────


class InfluenceResult(Result):
    """Per-study influence diagnostics for a meta-analysis.

    The diagnostics are those of metafor's `influence()`. Each study i is deleted in turn and the
    model refitted with the same method and settings; quantities subscripted (−i) come from that
    refit. Under the Hartung-Knapp adjustment, s²_{(−i)} is the refit's scale factor (the
    weighted residual sum of squares over k − 2); otherwise it is 1.

    Attributes
    ----------
    hat : ndarray, shape (k,)
        Leverage values: w_i / Σw_j, with the weights of the full fit.
    weight : ndarray, shape (k,)
        Weights of the full fit, in percent (100 × `hat`).
    rstudent : ndarray, shape (k,)
        Externally studentized residuals, (y_i − μ̂_{(−i)}) /
        sqrt(s²_{(−i)}(v_i + τ²_{(−i)}) + SE(μ̂_{(−i)})²). Values beyond ±1.96 suggest outliers.
    dffits : ndarray, shape (k,)
        DFFITS: (μ̂ − μ̂_{(−i)}) / sqrt(s²_{(−i)} h_i (τ²_{(−i)} + v_i)).
    cook_d : ndarray, shape (k,)
        Cook's distance: (μ̂ − μ̂_{(−i)})² / SE(μ̂)².
    cov_r : ndarray, shape (k,)
        Covariance ratio: SE(μ̂_{(−i)})² / SE(μ̂)². Values below 1 mean that deleting the study
        makes the estimate more precise.
    dfbetas : ndarray, shape (k,)
        DFBETAS: (μ̂ − μ̂_{(−i)}) / sqrt(s²_{(−i)} / Σ_j 1/(v_j + τ²_{(−i)})), the sum over all
        k studies.
    tau2_del : ndarray, shape (k,)
        τ² estimated after deleting each study.
    q_del : ndarray, shape (k,)
        Cochran's Q after deleting each study.
    is_influential : ndarray of bool, shape (k,)
        metafor's flag for an influential study: |DFFITS| > 3 sqrt(1/(k − 1)), the χ²(1) CDF of
        Cook's distance > 0.5, hat > 3/k, or |DFBETAS| > 1.
    labels : list[str]
        Study labels.
    k : int
        Number of studies.
    method : str
        Pooling method.
    conf_level : float
        Confidence level.
    original : MetaResult
        Full-data pooled result.
    """

    def __init__(
        self,
        *,
        hat: NDArray[_F64],
        weight: NDArray[_F64],
        rstudent: NDArray[_F64],
        dffits: NDArray[_F64],
        cook_d: NDArray[_F64],
        cov_r: NDArray[_F64],
        dfbetas: NDArray[_F64],
        tau2_del: NDArray[_F64],
        q_del: NDArray[_F64],
        is_influential: NDArray[np.bool_],
        labels: list[str],
        k: int,
        method: str,
        conf_level: float,
        original: MetaResult,
    ) -> None:
        self.hat = hat
        self.weight = weight
        self.rstudent = rstudent
        self.dffits = dffits
        self.cook_d = cook_d
        self.cov_r = cov_r
        self.dfbetas = dfbetas
        self.tau2_del = tau2_del
        self.q_del = q_del
        self.is_influential = is_influential
        self.labels = labels
        self.k = k
        self.method = method
        self.conf_level = conf_level
        self.original = original

    def plot(
        self,
        *,
        stat: str | None = None,
        width: int = 650,
        height: int = 40,
        threshold: float | None = None,
    ) -> Any:
        """Render the influence diagnostics. See `influence_plot()`.

        Parameters
        ----------
        stat : str, optional
            Statistic to plot on its own, such as `'cook_d'` or `'dffits'`. When `None`
            (default), a four-panel overview (hat, Cook's D, DFFITS, |rstudent|) is shown.
        width : int
            Total chart width in pixels. Default 650.
        height : int
            Per-study row height in pixels when `stat` is given. Default 40.
        threshold : float, optional
            Reference line when `stat` is given. Defaults to metafor's cutoff for the statistic.

        Returns
        -------
        altair.HConcatChart or altair.LayerChart
        """
        from glassdelta._render import influence_plot

        return influence_plot(self, stat=stat, width=width, height=height, threshold=threshold)

    def _columns(self) -> dict[str, Any]:
        return {
            "label": list(self.labels),
            "rstudent": self.rstudent,
            "dffits": self.dffits,
            "cook_d": self.cook_d,
            "cov_r": self.cov_r,
            "tau2_del": self.tau2_del,
            "q_del": self.q_del,
            "hat": self.hat,
            "weight": self.weight,
            "dfbetas": self.dfbetas,
            "is_influential": [bool(x) for x in self.is_influential],
        }

    def _summary(self, fmt: _Format, back_transform: bool) -> Summary:
        columns = {
            "Study": [str(label) for label in self.labels],
            "rstudent": [fmt.num(x) for x in self.rstudent],
            "DFFITS": [fmt.num(x) for x in self.dffits],
            "Cook's D": [fmt.num(x) for x in self.cook_d],
            "COVRATIO": [fmt.num(x) for x in self.cov_r],
            "τ²(−i)": [fmt.num(x) for x in self.tau2_del],
            "Q(−i)": [fmt.num(x) for x in self.q_del],
            "hat": [fmt.num(x) for x in self.hat],
            "weight (%)": [fmt.num(x) for x in self.weight],
            "DFBETAS": [fmt.num(x) for x in self.dfbetas],
            "Influential": ["*" if x else "" for x in self.is_influential],
        }
        note = (
            "* Influential by metafor's criteria: |DFFITS| > 3√(1/(k − 1)), the χ²(1) CDF of "
            "Cook's D > 0.5, hat > 3/k, or |DFBETAS| > 1."
        )
        return Summary(
            "Influence diagnostics",
            subtitle=[f"method = {self.method}, k = {self.k}"],
            columns=columns,
            notes=[note],
        )

    def __repr__(self) -> str:
        k = self.k
        hat_cut, cook_cut, dffits_cut = _influence_cutoffs(k)

        rows = [
            ("Influential", self.is_influential),
            (f"High leverage (hat > {hat_cut:.3f})", self.hat > hat_cut),
            (f"High Cook's D (D > {cook_cut:.3f})", self.cook_d > cook_cut),
            (f"|DFFITS| > {dffits_cut:.3f}", np.abs(self.dffits) > dffits_cut),
            ("|DFBETAS| > 1", np.abs(self.dfbetas) > 1.0),
            ("|rstudent| > 1.96", np.abs(self.rstudent) > 1.96),
        ]
        width = max(len(name) for name, _ in rows) + 1
        lines = [f"InfluenceResult(method={self.method!r}, k={k})"]
        for name, mask in rows:
            studies = [self.labels[i] for i in range(k) if mask[i]] or "none"
            lines.append(f"  {name + ':':<{width}}  {studies}")
        return "\n".join(lines)


def _influence_cutoffs(k: int) -> tuple[float, float, float]:
    """metafor's cutoffs for an intercept-only model: hat, Cook's distance and |DFFITS|."""
    return 3.0 / k, float(chi2.ppf(0.5, df=1)), 3.0 * float(np.sqrt(1.0 / (k - 1)))


def influence(
    result: MetaResult,
) -> InfluenceResult:
    """Compute per-study influence diagnostics.

    For each study, computes the case-deletion diagnostics of metafor's `influence()`: leverage,
    weight, externally studentized residuals, DFFITS, Cook's distance, the covariance ratio,
    DFBETAS, and the τ² and Q values after that study is deleted. Each deletion refits the model
    with the same method and settings as `result`, including the Hartung-Knapp adjustment. A study
    is flagged as influential by metafor's criteria (see `InfluenceResult.is_influential`).
    Requires k ≥ 3.

    Parameters
    ----------
    result : MetaResult
        Original pooled result from `meta()`; provides the studies and the method, conf_level,
        and hartung_knapp settings.

    Returns
    -------
    InfluenceResult

    References
    ----------
    Viechtbauer, W., & Cheung, M. W.-L. (2010). Outlier and influence diagnostics for meta-analysis.
    *Research Synthesis Methods*, 1(2), 112–125.

    Examples
    --------
    ```{python}
    import glassdelta as gd

    bcg = gd.dat_bcg()
    es = gd.effect_size(bcg, measure="OR", ai="tpos", bi="tneg", ci="cpos", di="cneg")
    m = gd.meta(es, method="REML")
    gd.influence(m)
    ```
    """
    es = _check_meta_result(result, "influence").es
    k = es.k
    if k < 3:
        raise ValueError("influence requires k >= 3 studies.")

    yi = es.yi
    vi = es.vi

    # Leverage from the weights of the full fit
    wi = 1.0 / (vi + result.tau2)
    hat = wi / wi.sum()

    loo_res = loo(result)
    mu_del = loo_res.estimates
    var_del = loo_res.ses**2
    tau2_del = loo_res.tau2s

    # Cochran's Q (fixed-effects weights) and the Hartung-Knapp scale of each deletion fit. The
    # scale is recovered from Var(μ̂_{(−i)}) = s² / Σ_{j≠i} w_j.
    q_del = np.empty(k, dtype=float)
    s2w_del = np.ones(k, dtype=float)
    for i in range(k):
        mask = np.arange(k) != i
        _, _, q_del[i] = _pool(yi[mask], 1.0 / vi[mask])
        if result.hartung_knapp:
            s2w_del[i] = var_del[i] * np.sum(1.0 / (vi[mask] + tau2_del[i]))

    delta = result.estimate - mu_del
    resid = yi - mu_del
    resid[np.abs(resid) < 100.0 * np.finfo(float).eps] = 0.0
    # Var(μ̂) with all k studies but the τ² of each deletion fit, for DFBETAS
    vb_del = 1.0 / np.sum(1.0 / (vi[None, :] + tau2_del[:, None]), axis=1)
    # Hartung-Knapp scales of 0 (no residual variation) give inf or NaN, as in metafor.
    with np.errstate(divide="ignore", invalid="ignore"):
        rstudent = resid / np.sqrt(s2w_del * (vi + tau2_del) + var_del)
        dffits = delta / np.sqrt(s2w_del * hat * (tau2_del + vi))
        dfbetas = delta / np.sqrt(s2w_del * vb_del)
        cook_d = delta**2 / result.se**2
        cov_r = var_del / result.se**2

    hat_cut, cook_cut, dffits_cut = _influence_cutoffs(k)
    with np.errstate(invalid="ignore"):
        is_influential = (
            (np.abs(dffits) > dffits_cut)
            | (cook_d > cook_cut)
            | (hat > hat_cut)
            | (np.abs(dfbetas) > 1.0)
        )

    default_labels = [f"Study {i + 1}" for i in range(k)]
    labels = es.labels if es.labels is not None else default_labels

    return InfluenceResult(
        hat=hat,
        weight=100.0 * hat,
        rstudent=rstudent,
        dffits=dffits,
        cook_d=cook_d,
        cov_r=cov_r,
        dfbetas=dfbetas,
        tau2_del=tau2_del,
        q_del=q_del,
        is_influential=is_influential,
        labels=labels,
        k=k,
        method=result.method,
        conf_level=result.conf_level,
        original=result,
    )


# ── GOSH plot ─────────────────────────────────────────────────────────────────


def _compute_gosh_subset(
    yi: NDArray[_F64],
    vi: NDArray[_F64],
    idx: list[int],
    method: str,
) -> tuple[float, float, int]:
    """Compute (estimate, I², subset_size) for one subset of studies, with I² defined as in
    `meta()`."""
    yi_s = yi[idx]
    vi_s = vi[idx]
    k_s = len(idx)

    if k_s == 1:
        return float(yi_s[0]), 0.0, 1

    wi_fe = 1.0 / vi_s
    mu_fe = float((wi_fe * yi_s).sum() / wi_fe.sum())

    if method in _METHODS_FE:
        q = float((wi_fe * (yi_s - mu_fe) ** 2).sum())
        i2 = max(0.0, 100.0 * (q - (k_s - 1)) / q) if q > 0 else 0.0
        return mu_fe, i2, k_s

    # Per-subset estimator warnings are suppressed, as in metafor's `gosh()`.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        tau2 = _tau2(yi_s, vi_s, method)
    wi = 1.0 / (vi_s + tau2)
    mu = float((wi * yi_s).sum() / wi.sum())
    vt = (k_s - 1) / _tr_p1(wi_fe)
    return mu, float(100.0 * tau2 / (vt + tau2)), k_s


class GoshResult(Result):
    """Results of a GOSH (Generating Optimal Subsets Homogeneity) analysis.

    Attributes
    ----------
    estimates : ndarray, shape (n_subsets,)
        Pooled estimate for each subset (on the raw/log scale).
    i2s : ndarray, shape (n_subsets,)
        I² (%) for each subset, defined as in `meta()`: τ²-based for random-effects methods and
        Q-based for fixed effects. Single-study subsets have I² = 0.
    subset_sizes : ndarray, shape (n_subsets,)
        Number of studies in each subset.
    n_subsets : int
        Number of subsets actually computed.
    n_possible : int
        Total possible non-empty subsets (2^k − 1).
    sampled : bool
        `True` if subsets were randomly sampled (n_possible > max_subsets).
    k : int
        Number of studies.
    method : str
        Pooling method used.
    measure : str
        Effect-size measure code.
    original : MetaResult
        Full-data pooled result.
    """

    def __init__(
        self,
        *,
        estimates: NDArray[_F64],
        i2s: NDArray[_F64],
        subset_sizes: NDArray[_F64],
        n_subsets: int,
        n_possible: int,
        sampled: bool,
        k: int,
        method: str,
        measure: str,
        original: MetaResult,
    ) -> None:
        self.estimates = estimates
        self.i2s = i2s
        self.subset_sizes = subset_sizes
        self.n_subsets = n_subsets
        self.n_possible = n_possible
        self.sampled = sampled
        self.k = k
        self.method = method
        self.measure = measure
        self.original = original

    def plot(
        self,
        *,
        back_transform: bool | None = None,
        width: int = 500,
        height: int = 400,
    ) -> Any:
        """Render the GOSH scatter plot.

        Parameters
        ----------
        back_transform : bool, optional
            Show effects back-transformed to the original scale: exponentiated for log-scale
            measures (`OR`, `RR`, `IRR`, `IRLN`, `ROM`, `PETO`, `CVR`, `VR`), through the inverse
            logit for `PLO`, `tanh` for `ZCOR` and the inverse arcsine for `PFT`. Defaults to `True`
            for these measures and `False` otherwise.
        width : int
            Chart width in pixels. Default 500.
        height : int
            Chart height in pixels. Default 400.

        Returns
        -------
        altair.Chart
        """
        from glassdelta._render import gosh_plot

        return gosh_plot(self, back_transform=back_transform, width=width, height=height)

    def _columns(self) -> dict[str, Any]:
        return {"estimate": self.estimates, "i2": self.i2s, "k": self.subset_sizes}

    def _summary(self, fmt: _Format, back_transform: bool) -> Summary:
        subsets = [
            ("Fitted", fmt.count(self.n_subsets)),
            ("Possible", fmt.count(self.n_possible)),
            ("Selection", "random sample" if self.sampled else "all"),
        ]
        estimates = [
            ("Mean", fmt.num(self.estimates.mean())),
            ("Minimum", fmt.num(self.estimates.min())),
            ("Maximum", fmt.num(self.estimates.max())),
        ]
        i2s = [
            ("Mean", fmt.pct(self.i2s.mean())),
            ("Minimum", fmt.pct(self.i2s.min())),
            ("Maximum", fmt.pct(self.i2s.max())),
        ]
        return Summary(
            "GOSH analysis",
            subtitle=[f"method = {self.method}, k = {self.k}"],
            sections=[("Subsets", subsets), ("Estimate", estimates), ("I²", i2s)],
        )

    def __repr__(self) -> str:
        subset_note = "exhaustive" if not self.sampled else "sampled"
        return (
            f"GoshResult(method={self.method!r}, k={self.k}, "
            f"subsets={self.n_subsets}/{self.n_possible} [{subset_note}])\n"
            f"  estimate: mean={float(self.estimates.mean()):.4f}, "
            f"range=[{float(self.estimates.min()):.4f}, {float(self.estimates.max()):.4f}]\n"
            f"  I²: mean={float(self.i2s.mean()):.1f}%, "
            f"range=[{float(self.i2s.min()):.1f}%, {float(self.i2s.max()):.1f}%]"
        )


def gosh(
    result: MetaResult,
    *,
    max_subsets: int = 10_000,
    seed: int = 23,
) -> GoshResult:
    """Run a GOSH (Generating Optimal Subsets Homogeneity) analysis.

    Fits the pooled model on every possible non-empty subset of the k studies
    (or a random sample of `max_subsets` subsets when 2^k − 1 > `max_subsets`)
    and returns the distribution of pooled estimates and I² values. The
    resulting scatter reveals whether the overall estimate is stable across
    different study combinations and flags subsets that drive heterogeneity.

    Parameters
    ----------
    result : MetaResult
        Pooled result from `meta()`; provides the studies and the pooling method (a GOSH
        analysis has no test or CI, so `conf_level` and `hartung_knapp` play
        no part).
    max_subsets : int
        Maximum number of subsets to evaluate (at least 2). When 2^k − 1 ≤
        `max_subsets` all subsets are used; otherwise `max_subsets` random
        subsets are drawn as metafor's `gosh()` draws them: each study is
        included with probability 1/2, conditional on the subset not being
        empty. Default 10 000 (metafor's is 10^6, more points than an
        interactive plot can draw).
    seed : int
        Random seed for reproducible sampling. Default 23.

    Returns
    -------
    GoshResult

    Raises
    ------
    ValueError
        If k < 2 or `max_subsets` < 2.

    Notes
    -----
    Random-effects estimators (REML, ML, PM, EB, SJ) require a numerical
    optimisation per subset and can be slow for large `max_subsets` or large
    k. DL and FE methods are fast (closed-form).

    References
    ----------
    Olkin, I., Dahabreh, I. J., & Trikalinos, T. A. (2012). GOSH – a graphical display of study
    heterogeneity. *Research Synthesis Methods*, 3(3), 214–223.

    Examples
    --------
    ```{python}
    import glassdelta as gd

    bcg = gd.dat_bcg()
    es = gd.effect_size(bcg, measure="OR", ai="tpos", bi="tneg", ci="cpos", di="cneg")
    m = gd.meta(es, method="DL")
    gr = gd.gosh(m)
    gr
    ```
    """
    es = _check_meta_result(result, "gosh").es
    k = es.k
    yi = es.yi
    vi = es.vi
    method = result.method
    if k < 2:
        raise ValueError(f"gosh() needs at least 2 studies; got {k}.")
    if max_subsets < 2:
        raise ValueError(f"`max_subsets` must be at least 2; got {max_subsets}.")

    n_possible = (1 << k) - 1

    if n_possible <= max_subsets:
        subsets = [[i for i in range(k) if mask & (1 << i)] for mask in range(1, 1 << k)]
        sampled = False
    else:
        # As metafor: the subset size is Binomial(k, 1/2) truncated to ≥ 1, and the studies are a
        # random subset of that size, so each study is in with probability 1/2.
        rng = np.random.default_rng(seed)
        sizes = np.arange(1, k + 1)
        probs = binom.pmf(sizes, k, 0.5)
        drawn = rng.choice(sizes, size=max_subsets, p=probs / probs.sum())
        subsets = [sorted(rng.choice(k, size=int(m), replace=False).tolist()) for m in drawn]
        sampled = True

    estimates_list: list[float] = []
    i2s_list: list[float] = []
    sizes_list: list[int] = []

    for idx in subsets:
        mu_s, i2_s, k_s = _compute_gosh_subset(yi, vi, idx, method)
        estimates_list.append(mu_s)
        i2s_list.append(i2_s)
        sizes_list.append(k_s)

    return GoshResult(
        estimates=np.array(estimates_list, dtype=np.float64),
        i2s=np.array(i2s_list, dtype=np.float64),
        subset_sizes=np.array(sizes_list, dtype=np.float64),
        n_subsets=len(subsets),
        n_possible=n_possible,
        sampled=sampled,
        k=k,
        method=method,
        measure=es.measure,
        original=result,
    )
