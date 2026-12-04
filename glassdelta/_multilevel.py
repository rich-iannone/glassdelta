"""Dependent effect sizes: the three-level model, multivariate meta-analysis and robust
variance estimation.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any

import narwhals as nw
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.stats import chi2, norm
from scipy.stats import t as t_dist

from glassdelta._effect_sizes import EffectSizeResult, _to_frame
from glassdelta._heterogeneity import _F64, _tr_p1
from glassdelta._models import (
    _check_choice,
    _check_conf_level,
    _keep_rows,
    _omit_missing,
    _with_backend,
)
from glassdelta._result import Result, Summary, _estimate_rows, _Format, _row

__all__ = [
    "Meta3Result",
    "MvmetaResult",
    "RveResult",
    "meta3",
    "mvmeta",
    "rve",
]


# ── 3-level meta-analysis ─────────────────────────────────────────────────────


def _meta3_blocks(
    yi: NDArray[_F64],
    vi: NDArray[_F64],
    groups: list[NDArray[np.intp]],
    tau2_b: float,
    tau2_w: float,
) -> tuple[list[NDArray[_F64]], float, float, list[NDArray[_F64]], float]:
    """Per-cluster inverses of M = diag(vᵢ + τ²_w) + τ²_b·J and the GLS fit of μ.

    Returns the inverse blocks, Σ 1ᵀM⁻¹1, μ̂, the blocks of M⁻¹(y − μ̂) and log det M.
    """
    m_inv: list[NDArray[_F64]] = []
    log_det = 0.0
    sw = 0.0
    swy = 0.0
    for idx in groups:
        block = np.diag(vi[idx] + tau2_w) + tau2_b
        inv = np.linalg.inv(block)
        log_det += float(np.linalg.slogdet(block)[1])
        u = inv.sum(axis=1)
        sw += float(u.sum())
        swy += float(u @ yi[idx])
        m_inv.append(inv)
    mu = swy / sw
    resid = [inv @ (yi[idx] - mu) for inv, idx in zip(m_inv, groups, strict=True)]
    return m_inv, sw, mu, resid, log_det


def _meta3_loglik(
    yi: NDArray[_F64],
    vi: NDArray[_F64],
    groups: list[NDArray[np.intp]],
    theta: NDArray[_F64],
    reml: bool,
) -> float:
    """(Restricted) log-likelihood of the 3-level model at θ = (τ²_b, τ²_w), up to a constant."""
    _, sw, mu, resid, log_det = _meta3_blocks(yi, vi, groups, float(theta[0]), float(theta[1]))
    rss = sum(float((yi[idx] - mu) @ q) for idx, q in zip(groups, resid, strict=True))
    ll = -0.5 * (log_det + rss)
    return ll - 0.5 * float(np.log(sw)) if reml else ll


def _meta3_fit(
    yi: NDArray[_F64],
    vi: NDArray[_F64],
    groups: list[NDArray[np.intp]],
    reml: bool,
    fixed: tuple[bool, bool],
    maxiter: int = 1000,
) -> tuple[NDArray[_F64], bool]:
    """REML/ML estimates of θ = (τ²_b, τ²_w) by Fisher scoring, projected onto θ ≥ 0.

    A component at 0 whose score points below 0 is held there. `fixed` holds a component at 0
    when it is not identified (one cluster, or one effect size per cluster).
    """
    start = max(float(np.var(yi, ddof=1)) - float(np.mean(vi)), 0.1 * float(np.var(yi, ddof=1)))
    theta = np.array([0.0 if fixed[0] else start / 2, 0.0 if fixed[1] else start / 2])
    ll = _meta3_loglik(yi, vi, groups, theta, reml)
    for _ in range(maxiter):
        m_inv, sw, _, resid, _ = _meta3_blocks(yi, vi, groups, float(theta[0]), float(theta[1]))
        s = np.array([float(b.sum()) for b in m_inv])  # 1ᵀM_j⁻¹1
        u = [b.sum(axis=1) for b in m_inv]  # M_j⁻¹1
        uu = np.array([float(x @ x) for x in u])
        # tr(M⁻¹D), u'Du and the information terms for D_b = J (block ones) and D_w = I.
        tr_b, tr_w = float(s.sum()), float(sum(np.trace(b) for b in m_inv))
        info = 0.5 * np.array(
            [
                [float(np.sum(s**2)), float(uu.sum())],
                [float(uu.sum()), float(sum(np.sum(b * b) for b in m_inv))],
            ]
        )
        if reml:
            ud = np.array([float(np.sum(s**2)), float(uu.sum())])  # u'D_b u, u'D_w u
            cross = np.array(
                [
                    [float(np.sum(s**3)), float(np.sum(s * uu))],
                    [
                        float(np.sum(s * uu)),
                        float(sum(float(x @ b @ x) for x, b in zip(u, m_inv, strict=True))),
                    ],
                ]
            )
            info += 0.5 * (-2.0 * cross / sw + np.outer(ud, ud) / sw**2)
            tr_b -= ud[0] / sw
            tr_w -= ud[1] / sw
        score = np.array(
            [
                -0.5 * tr_b + 0.5 * sum(float(q.sum()) ** 2 for q in resid),
                -0.5 * tr_w + 0.5 * sum(float(q @ q) for q in resid),
            ]
        )
        free = np.array([not fixed[j] and (theta[j] > 0.0 or score[j] > 0.0) for j in range(2)])
        if not free.any():
            return theta, True
        step = np.zeros(2)
        step[free] = np.linalg.solve(info[np.ix_(free, free)], score[free])
        new = np.maximum(theta + step, 0.0)
        new_ll = _meta3_loglik(yi, vi, groups, new, reml)
        halvings = 0
        while new_ll < ll - 1e-12 * abs(ll) and halvings < 50:
            step /= 2.0
            new = np.maximum(theta + step, 0.0)
            new_ll = _meta3_loglik(yi, vi, groups, new, reml)
            halvings += 1
        change = float(np.max(np.abs(new - theta)))
        theta, ll = new, new_ll
        if change <= 1e-12 * max(1.0, float(np.max(theta))):
            return theta, True
    return theta, False


class Meta3Result(Result):
    """Results of a 3-level (multilevel) meta-analysis.

    Attributes
    ----------
    estimate : float
        Pooled estimate (μ̂) on the effect-size scale.
    se : float
        Standard error of the pooled estimate (scaled under Hartung-Knapp).
    ci_low : float
        Lower confidence-interval bound.
    ci_high : float
        Upper confidence-interval bound.
    zval : float
        Test statistic for μ = 0: z, or t on k − 1 df under Hartung-Knapp.
    pval : float
        Two-sided p-value of `zval`.
    tau2_within : float
        Within-cluster variance (τ²_w).
    tau2_between : float
        Between-cluster variance (τ²_b).
    i2_within : float
        Share of the total variance due to within-cluster heterogeneity (%).
    i2_between : float
        Share of the total variance due to between-cluster heterogeneity (%).
    q : float
        Cochran's Q test for heterogeneity (fixed-effects weights), as in metafor.
    q_df : int
        Degrees of freedom for Q (k − 1).
    q_pval : float
        p-value for Q.
    k : int
        Total number of effect sizes.
    n_clusters : int
        Number of clusters.
    method : str
        Estimation method (`'REML'` or `'ML'`).
    hartung_knapp : bool
        Whether the Hartung-Knapp adjustment was applied.
    measure : str
        Effect-size measure code.
    conf_level : float
        Confidence level used.
    converged : bool
        Whether the variance components converged.
    """

    def __init__(
        self,
        *,
        estimate: float,
        se: float,
        ci_low: float,
        ci_high: float,
        zval: float,
        pval: float,
        tau2_within: float,
        tau2_between: float,
        i2_within: float,
        i2_between: float,
        q: float,
        q_df: int,
        q_pval: float,
        k: int,
        n_clusters: int,
        method: str,
        hartung_knapp: bool,
        measure: str,
        conf_level: float,
        converged: bool,
    ) -> None:
        self.estimate = estimate
        self.se = se
        self.ci_low = ci_low
        self.ci_high = ci_high
        self.zval = zval
        self.pval = pval
        self.tau2_within = tau2_within
        self.tau2_between = tau2_between
        self.i2_within = i2_within
        self.i2_between = i2_between
        self.q = q
        self.q_df = q_df
        self.q_pval = q_pval
        self.k = k
        self.n_clusters = n_clusters
        self.method = method
        self.hartung_knapp = hartung_knapp
        self.measure = measure
        self.conf_level = conf_level
        self.converged = converged

    def _columns(self) -> dict[str, Any]:
        return _row(
            estimate=self.estimate,
            se=self.se,
            zval=self.zval,
            pval=self.pval,
            ci_low=self.ci_low,
            ci_high=self.ci_high,
            tau2_within=self.tau2_within,
            tau2_between=self.tau2_between,
            i2_within=self.i2_within,
            i2_between=self.i2_between,
            q=self.q,
            q_df=self.q_df,
            q_pval=self.q_pval,
            k=self.k,
            n_clusters=self.n_clusters,
            method=self.method,
            measure=self.measure,
            conf_level=self.conf_level,
            hartung_knapp=self.hartung_knapp,
            converged=self.converged,
        )

    def _summary(self, fmt: _Format, back_transform: bool) -> Summary:
        method = f"{self.method} (Hartung-Knapp)" if self.hartung_knapp else self.method
        pooled = [
            ("Method", method),
            ("k (effect sizes)", str(self.k)),
            ("Clusters", str(self.n_clusters)),
        ]
        pooled += _estimate_rows(
            fmt,
            self.measure,
            self.estimate,
            self.ci_low,
            self.ci_high,
            self.conf_level,
            back_transform,
        )
        stat = f"t({self.k - 1})" if self.hartung_knapp else "z"
        pooled += [
            ("SE", fmt.num(self.se)),
            (stat, fmt.num(self.zval)),
            ("p-value", fmt.p(self.pval)),
        ]
        heterogeneity = [
            ("Q", fmt.num(self.q)),
            ("df", str(self.q_df)),
            ("p(Q)", fmt.p(self.q_pval)),
            ("τ² (within clusters)", fmt.num(self.tau2_within)),
            ("τ² (between clusters)", fmt.num(self.tau2_between)),
            ("I² (within clusters)", fmt.pct(self.i2_within)),
            ("I² (between clusters)", fmt.pct(self.i2_between)),
        ]
        notes = [] if self.converged else ["The optimizer did not converge."]
        return Summary(
            "Three-level meta-analysis",
            subtitle=[f"measure = {self.measure}"],
            sections=[("Pooled estimate", pooled), ("Heterogeneity", heterogeneity)],
            notes=notes,
        )

    def __repr__(self) -> str:
        pct = int(self.conf_level * 100)
        conv = "" if self.converged else " [did not converge]"
        hk = ", HK" if self.hartung_knapp else ""
        stat = f"t({self.k - 1})" if self.hartung_knapp else "z"
        p_str = "< 0.0001" if self.pval < 0.0001 else f"{self.pval:.4f}"
        q_p_str = "< 0.0001" if self.q_pval < 0.0001 else f"{self.q_pval:.4f}"
        return (
            f"Meta3Result(method={self.method!r}{hk}, k={self.k}, "
            f"clusters={self.n_clusters}){conv}\n"
            f"  estimate = {self.estimate:.4f}  "
            f"{pct}% CI [{self.ci_low:.4f}, {self.ci_high:.4f}]\n"
            f"  {stat} = {self.zval:.4f}  p = {p_str}\n"
            f"  τ²_within = {self.tau2_within:.4f}  "
            f"τ²_between = {self.tau2_between:.4f}\n"
            f"  I²_within = {self.i2_within:.1f}%  "
            f"I²_between = {self.i2_between:.1f}%\n"
            f"  Q({self.q_df}) = {self.q:.4f}  p(Q) = {q_p_str}"
        )


def meta3(
    es: EffectSizeResult,
    cluster: Any,
    *,
    method: str = "REML",
    conf_level: float = 0.95,
    hartung_knapp: bool = False,
) -> Meta3Result:
    """Fit a 3-level (multilevel) meta-analysis model.

    The 3-level model extends standard random-effects meta-analysis to handle
    clustered data, such as multiple outcomes reported per study or studies
    nested within research groups. It partitions heterogeneity into
    within-cluster (τ²_w) and between-cluster (τ²_b) components. It is the
    model of metafor's `rma.mv(yi, vi, random = ~ 1 | cluster/effect)`.

    Parameters
    ----------
    es : EffectSizeResult
        Effect sizes and sampling variances from `effect_size()`.
    cluster : array-like
        Cluster membership labels, one per effect size (same order as `es`).
        Can be strings or integers.
    method : str
        Estimation method. `'REML'` (default) or `'ML'`.
    conf_level : float
        Confidence level for the pooled estimate CI. Default 0.95.
    hartung_knapp : bool
        Apply the Hartung-Knapp adjustment, as metafor's `test="knha"`: the standard error is
        scaled by √(RSS/(k − 1)), where RSS is the weighted residual sum of squares of the fitted
        model, and the test and CI use t on k − 1 df. Default `False`.

    Returns
    -------
    Meta3Result

    Notes
    -----
    The variance components are estimated by Fisher scoring on the (restricted)
    log-likelihood, constrained to be ≥ 0, so a component can be exactly zero.
    With a single cluster τ²_b is not identified and is set to 0; with one
    effect size per cluster τ²_w is set to 0. The I² values are Viechtbauer's
    multilevel I²: each component's share of the components plus the typical
    sampling variance (k − 1)/tr(P), where P = W − W1(1ᵀW1)⁻¹1ᵀW and W = diag(1/vᵢ).

    References
    ----------
    Cheung, M. W.-L. (2014). Modeling dependent effect sizes with three-level meta-analyses: A
    structural equation modeling approach. *Psychological Methods*, 19(2), 211–229.

    Konstantopoulos, S. (2011). Fixed effects and variance components estimation in three-level
    meta-analysis. *Research Synthesis Methods*, 2(1), 61–76.

    Examples
    --------
    ```{python}
    import pandas as pd
    import glassdelta as gd

    dat = pd.DataFrame({
        "yi":      [-0.33, -0.55, 0.40, -0.60, -0.12, -0.60, -0.25,
                    -0.76, -0.17, -0.22, -0.30, -0.14, -0.45],
        "vi":      [ 0.05,  0.08, 0.09,  0.07,  0.10,  0.09,  0.12,
                     0.08,  0.06,  0.05,  0.07,  0.09,  0.10],
        "cluster": [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 5, 5],
    })
    es = gd.EffectSizeResult(
        yi=dat["yi"].to_numpy(),
        vi=dat["vi"].to_numpy(),
        measure="SMD",
    )
    gd.meta3(es, cluster=dat["cluster"])
    ```
    """
    method = _check_choice("method", method, ("REML", "ML"))
    _check_conf_level(conf_level)
    cluster_arr = np.asarray(cluster)
    if len(cluster_arr) != es.k:
        raise ValueError(
            f"`cluster` needs one label per effect size ({es.k}); got {len(cluster_arr)}."
        )
    es, keep = _omit_missing(es, "meta3")
    cluster_arr = _keep_rows(cluster_arr, keep)
    yi = np.asarray(es.yi, dtype=np.float64)
    vi = np.asarray(es.vi, dtype=np.float64)
    k = es.k
    if k < 2:
        raise ValueError(f"meta3() needs at least 2 effect sizes; got {k}.")

    _, cluster_ids = np.unique(cluster_arr, return_inverse=True)
    groups = [np.flatnonzero(cluster_ids == j) for j in range(int(cluster_ids.max()) + 1)]
    n_clusters = len(groups)

    theta, converged = _meta3_fit(
        yi, vi, groups, method == "REML", fixed=(n_clusters == 1, n_clusters == k)
    )
    if not converged:
        warnings.warn(
            f"Fisher scoring for the {method} variance components did not converge; treat the "
            "results with caution.",
            RuntimeWarning,
            stacklevel=2,
        )
    tau2_b, tau2_w = float(theta[0]), float(theta[1])
    _, sw, mu, resid, _ = _meta3_blocks(yi, vi, groups, tau2_b, tau2_w)
    se = 1.0 / np.sqrt(sw)

    if hartung_knapp:
        rss = sum(float((yi[idx] - mu) @ q) for idx, q in zip(groups, resid, strict=True))
        s2w = 0.0 if rss <= np.finfo(float).eps else rss / (k - 1)
        se = se * np.sqrt(s2w)
        crit = float(t_dist.ppf((1.0 + conf_level) / 2.0, df=k - 1))
    else:
        crit = float(norm.ppf((1.0 + conf_level) / 2.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        zval = float(mu / se)
    if hartung_knapp:
        pval = float(2.0 * t_dist.sf(abs(zval), df=k - 1))
    else:
        pval = float(2.0 * norm.sf(abs(zval)))

    wi_fe = 1.0 / vi
    mu_fe = float(np.sum(wi_fe * yi) / np.sum(wi_fe))
    q_stat = float(np.sum(wi_fe * (yi - mu_fe) ** 2))
    q_df = k - 1
    q_pval = float(chi2.sf(q_stat, df=q_df)) if q_df > 0 else 1.0
    # Viechtbauer's multilevel I²: the typical sampling variance is (k − 1)/tr(P).
    tr_p = _tr_p1(wi_fe)
    denom = tau2_w + tau2_b + (k - 1) / tr_p
    i2_within = 100.0 * tau2_w / denom
    i2_between = 100.0 * tau2_b / denom

    result = Meta3Result(
        estimate=float(mu),
        se=float(se),
        ci_low=float(mu - crit * se),
        ci_high=float(mu + crit * se),
        zval=zval,
        pval=pval,
        tau2_within=tau2_w,
        tau2_between=tau2_b,
        i2_within=float(i2_within),
        i2_between=float(i2_between),
        q=q_stat,
        q_df=q_df,
        q_pval=q_pval,
        k=k,
        n_clusters=n_clusters,
        method=method,
        hartung_knapp=hartung_knapp,
        measure=es.measure,
        conf_level=conf_level,
        converged=converged,
    )
    return _with_backend(result, es)


# ── Multivariate meta-analysis ────────────────────────────────────────────────


def _mvmeta_negll(
    theta: NDArray[_F64], yi: NDArray[_F64], S: NDArray[_F64], reml: bool
) -> tuple[float, NDArray[_F64]]:
    """Negative (restricted) log-likelihood of `mvmeta` and its gradient, up to a constant.

    `theta` is the lower triangle of a Cholesky factor L of T = LLᵀ with an unconstrained
    diagonal, so T can be singular: a boundary solution (a τ² of 0, or ρ = ±1) is an interior
    optimum in L.
    """
    _, p = yi.shape
    lower = np.tril_indices(p)
    L = np.zeros((p, p))
    L[lower] = theta
    V = S + L @ L.T
    sign, logdet = np.linalg.slogdet(V)
    if np.any(sign <= 0):
        return 1e15, np.zeros_like(theta)
    V_inv = np.linalg.inv(V)
    W = V_inv.sum(axis=0)
    mu = np.linalg.solve(W, np.einsum("kab,kb->a", V_inv, yi))
    Vr = np.einsum("kab,kb->ka", V_inv, yi - mu)
    ll = -0.5 * float(logdet.sum()) - 0.5 * float(np.einsum("ka,ka->", yi - mu, Vr))
    # dℓ/dT, with μ̂ profiled out (its own derivative is zero at μ̂).
    grad_T = -0.5 * (W - Vr.T @ Vr)
    if reml:
        ll -= 0.5 * float(np.linalg.slogdet(W)[1])
        grad_T += 0.5 * np.einsum("kab,bc,kcd->ad", V_inv, np.linalg.inv(W), V_inv)
    return -ll, -(2.0 * grad_T @ L)[lower]


class MvmetaResult(Result):
    """Results of a multivariate (multi-outcome) meta-analysis.

    Attributes
    ----------
    estimates : ndarray, shape (p,)
        Pooled effects for each outcome.
    se : ndarray, shape (p,)
        Standard errors of the pooled estimates.
    ci_low : ndarray, shape (p,)
        Lower confidence-interval bounds.
    ci_high : ndarray, shape (p,)
        Upper confidence-interval bounds.
    zval : ndarray, shape (p,)
        z statistics for each pooled effect being 0.
    pval : ndarray, shape (p,)
        Two-sided p-values of `zval`.
    T : ndarray, shape (p, p)
        Estimated between-study covariance matrix.
    tau2 : ndarray, shape (p,)
        Between-study variances for each outcome (the diagonal of `T`).
    rho : ndarray, shape (p, p)
        Between-study correlations implied by `T`, with ones on the diagonal. An entry is NaN
        when either outcome's τ² is 0.
    cov_mu : ndarray, shape (p, p)
        Covariance matrix of the pooled estimates.
    q : float
        Test for residual heterogeneity: the weighted residual sum of squares of the
        fixed-effects fit (T = 0), as metafor's QE.
    q_df : int
        Degrees of freedom for `q` (kp − p).
    q_pval : float
        p-value for `q`.
    qm : float
        Omnibus Wald test that all p pooled effects are 0, as metafor's QM.
    qm_df : int
        Degrees of freedom for `qm` (p).
    qm_pval : float
        p-value for `qm`.
    loglik : float
        Log-likelihood (restricted for REML), on metafor's scale.
    p : int
        Number of outcomes.
    k : int
        Number of studies.
    method : str
        Estimation method (`'REML'` or `'ML'`).
    conf_level : float
        Confidence level.
    converged : bool
        Whether the optimizer converged.
    outcomes : list[str]
        Outcome names, in the order of `estimates`: the `yi` columns of a data frame, or
        `"outcome 1"`, `"outcome 2"`, … by default.
    labels : list[str] or None
        Study labels, if given.
    """

    def __init__(
        self,
        *,
        estimates: NDArray[_F64],
        se: NDArray[_F64],
        ci_low: NDArray[_F64],
        ci_high: NDArray[_F64],
        zval: NDArray[_F64],
        pval: NDArray[_F64],
        T: NDArray[_F64],
        tau2: NDArray[_F64],
        rho: NDArray[_F64],
        cov_mu: NDArray[_F64],
        q: float,
        q_df: int,
        q_pval: float,
        qm: float,
        qm_df: int,
        qm_pval: float,
        loglik: float,
        p: int,
        k: int,
        method: str,
        conf_level: float,
        converged: bool,
        outcomes: list[str],
        labels: list[str] | None = None,
    ) -> None:
        self.estimates = estimates
        self.se = se
        self.ci_low = ci_low
        self.ci_high = ci_high
        self.zval = zval
        self.pval = pval
        self.T = T
        self.tau2 = tau2
        self.rho = rho
        self.cov_mu = cov_mu
        self.q = q
        self.q_df = q_df
        self.q_pval = q_pval
        self.qm = qm
        self.qm_df = qm_df
        self.qm_pval = qm_pval
        self.loglik = loglik
        self.p = p
        self.k = k
        self.method = method
        self.conf_level = conf_level
        self.converged = converged
        self.outcomes = outcomes
        self.labels = labels

    def _columns(self) -> dict[str, Any]:
        return {
            "outcome": [str(o) for o in self.outcomes],
            "estimate": self.estimates,
            "se": self.se,
            "zval": self.zval,
            "pval": self.pval,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "tau2": self.tau2,
        }

    def _summary(self, fmt: _Format, back_transform: bool) -> Summary:
        level = fmt.level(self.conf_level)
        columns = {
            "Outcome": [str(o) for o in self.outcomes],
            "Estimate": [fmt.num(x) for x in self.estimates],
            "SE": [fmt.num(x) for x in self.se],
            "z": [fmt.num(x) for x in self.zval],
            "p-value": [fmt.p(x) for x in self.pval],
            f"{level} CI": [fmt.ci(a, b) for a, b in zip(self.ci_low, self.ci_high, strict=True)],
            "τ²": [fmt.num(x) for x in self.tau2],
        }
        notes = []
        if self.p > 1:
            pairs = [
                f"{self.outcomes[i]}–{self.outcomes[j]} {self.rho[i, j]:.3f}"
                for i in range(self.p)
                for j in range(i + 1, self.p)
            ]
            notes.append("Between-study correlations ρ: " + "; ".join(pairs) + ".")
        notes += [
            f"Residual heterogeneity: Q({self.q_df}) = {fmt.num(self.q)}, {fmt.p_eq(self.q_pval)}.",
            f"Test of all effects: QM({self.qm_df}) = {fmt.num(self.qm)}, "
            f"{fmt.p_eq(self.qm_pval)}.",
        ]
        if not self.converged:
            notes.append("The optimizer did not converge.")
        return Summary(
            "Multivariate meta-analysis",
            subtitle=[f"method = {self.method}, k = {self.k}, outcomes = {self.p}"],
            columns=columns,
            notes=notes,
        )

    def __repr__(self) -> str:
        def fmt_p(pv: float) -> str:
            return "< 0.0001" if pv < 0.0001 else f"= {pv:.4f}"

        pct = int(self.conf_level * 100)
        conv = "" if self.converged else " [did not converge]"
        lines = [f"MvmetaResult(method={self.method!r}, k={self.k}, p={self.p}){conv}"]
        for j in range(self.p):
            lines.append(
                f"  {self.outcomes[j]}: est={self.estimates[j]:.4f}  "
                f"{pct}% CI [{self.ci_low[j]:.4f}, {self.ci_high[j]:.4f}]  "
                f"SE={self.se[j]:.4f}  z={self.zval[j]:.4f}  p {fmt_p(float(self.pval[j]))}"
            )
        lines.append("  τ² (per outcome): " + "  ".join(f"{v:.4f}" for v in self.tau2))
        if self.p > 1:
            rho = self.rho[np.tril_indices(self.p, -1)]
            lines.append("  ρ (between-study): " + "  ".join(f"{v:.3f}" for v in rho))
        lines.append(f"  Q({self.q_df}) = {self.q:.4f}  p {fmt_p(self.q_pval)}")
        lines.append(f"  QM({self.qm_df}) = {self.qm:.4f}  p {fmt_p(self.qm_pval)}")
        return "\n".join(lines)


def mvmeta(
    data: Any,
    S: Any = None,
    *,
    yi: Sequence[str] | None = None,
    vi: Sequence[str] | None = None,
    cov: Sequence[str] | None = None,
    rho: float | str | Sequence[float | str] | None = None,
    labels: str | Sequence[str] | None = None,
    outcomes: Sequence[str] | None = None,
    method: str = "REML",
    conf_level: float = 0.95,
) -> MvmetaResult:
    """Fit a multivariate (multi-outcome) meta-analysis model.

    Jointly pools p correlated outcomes across k studies, accounting for
    within-study correlations via user-supplied covariance matrices and
    estimating the between-study covariance matrix T. It is the model of metafor's
    `rma.mv(yi, V, mods = ~ outcome - 1, random = ~ outcome | study, struct = "UN")`.

    The effects are given either as arrays, `mvmeta(yi, S)`, or as columns of a data frame with
    one row per study, `mvmeta(df, yi=[...], vi=[...], rho=...)`, from which the within-study
    covariance matrices are built.

    Parameters
    ----------
    data : array-like, shape (k, p), or DataFrame-like
        Observed effect sizes, k studies by p outcomes, with `S`. Or a data frame (pandas,
        polars, PyArrow, or any Narwhals-compatible frame, lazy frames included) with the columns
        named by `yi`, `vi` and `cov` or `rho`.
    S : array-like, shape (k, p, p) or list of k arrays (p, p)
        Within-study covariance matrices (symmetric and positive definite), with an array of
        effects. If you only have standard errors (not correlations), pass diagonal matrices:
        `[np.diag(vi[i]) for i in range(k)]`.
    yi : list of str
        With a data frame: the columns of the p effects, which name the outcomes.
    vi : list of str
        With a data frame: the columns of their sampling variances, in the same order.
    cov : list of str
        With a data frame: the columns of the within-study covariances of each pair of outcomes,
        in the order (1, 2), (1, 3), …, (1, p), (2, 3), …, (p − 1, p). Give this or `rho` when
        p > 1.
    rho : float, str, or list of float or str
        With a data frame: the within-study correlations, from which the covariances are
        ρ √(v₁ v₂). One value for every pair and study, or a column name, or one of either per
        pair in the order of `cov`.
    labels : str or list of str, optional
        Study labels: a column name of the data frame, or one label per study.
    outcomes : list of str, optional
        Outcome names. Default: the `yi` columns, or `"outcome 1"`, `"outcome 2"`, … with an
        array of effects.
    method : str
        `'REML'` (default) or `'ML'`.
    conf_level : float
        Confidence level for CIs. Default 0.95.

    Returns
    -------
    MvmetaResult

    Notes
    -----
    All k ≥ 2 studies must report all p outcomes (complete data). T is unstructured and is
    estimated by maximizing the (restricted) log-likelihood over its Cholesky factor, with an
    analytic gradient. The factor's diagonal is unconstrained, so T can be singular: a τ² of 0
    or a between-study correlation of ±1 is reached when that is the optimum (metafor gets within
    its optimizer's tolerance of such boundaries). A τ² below 1e-10 times the median sampling
    variance is set to 0, and its correlations are NaN. The pooled effects are the GLS
    estimates given T, with z tests and CIs, as metafor's default `test="z"`.

    References
    ----------
    Berkey, C. S., Hoaglin, D. C., Antczak-Bouckoms, A., Mosteller, F., & Colditz, G. A. (1998).
    Meta-analysis of multiple outcomes by regression with random effects. *Statistics in Medicine*,
    17(22), 2537–2550.

    Jackson, D., Riley, R., & White, I. R. (2011). Multivariate meta-analysis: Potential and
    promise. *Statistics in Medicine*, 30(20), 2481–2498.

    Examples
    --------
    ```{python}
    import numpy as np
    import glassdelta as gd

    # 8 studies, 2 outcomes each
    yi = np.array([
        [ 0.10,  0.25], [-0.15,  0.05], [ 0.30,  0.45], [ 0.00,  0.20],
        [ 0.25,  0.35], [-0.05,  0.10], [ 0.40,  0.55], [ 0.15,  0.30],
    ])
    # Within-study covariance matrices (diagonal for independent outcomes)
    vi = np.array([
        [0.02, 0.03], [0.04, 0.05], [0.03, 0.04], [0.05, 0.06],
        [0.02, 0.03], [0.04, 0.05], [0.03, 0.04], [0.02, 0.03],
    ])
    S = [np.diag(vi[i]) for i in range(len(vi))]
    gd.mvmeta(yi, S)
    ```

    The same studies as a data frame, here with a within-study correlation of 0.5 between the
    two outcomes:

    ```{python}
    import pandas as pd

    df = pd.DataFrame({"y1": yi[:, 0], "y2": yi[:, 1], "v1": vi[:, 0], "v2": vi[:, 1]})
    gd.mvmeta(df, yi=["y1", "y2"], vi=["v1", "v2"], rho=0.5)
    ```
    """
    method = _check_choice("method", method, ("REML", "ML"))
    _check_conf_level(conf_level)
    frame = None
    if yi is not None:
        frame = _to_frame(data)
        if S is not None:
            raise ValueError("mvmeta() takes `S` with an array of effects, not with `yi` columns.")
        yi_mat, S = _mvmeta_frame(frame, yi, vi, cov, rho)
    else:
        if vi is not None or cov is not None or rho is not None:
            raise ValueError(
                "`vi`, `cov` and `rho` name columns of a data frame, which needs `yi` as well."
            )
        if S is None:
            raise ValueError(
                "mvmeta() needs `S` with an array of effects, or `yi` and `vi` columns of a data "
                "frame."
            )
        yi_mat = np.asarray(data, dtype=np.float64)
    if yi_mat.ndim != 2:
        raise ValueError("`yi` must be 2-D (k studies × p outcomes).")
    k, p = yi_mat.shape
    if k < 2 or p < 1:
        raise ValueError(f"mvmeta() needs at least 2 studies and 1 outcome; got k={k}, p={p}.")
    if not np.all(np.isfinite(yi_mat)):
        raise ValueError("`yi` must be finite; mvmeta() needs complete data.")
    if outcomes is None:
        outcomes = list(yi) if yi is not None else [f"outcome {j + 1}" for j in range(p)]
    outcomes = [str(name) for name in outcomes]
    if len(outcomes) != p:
        raise ValueError(f"`outcomes` must name each of the {p} outcomes; got {len(outcomes)}.")
    study_labels: list[str] | None = None
    if isinstance(labels, str):
        if frame is None:
            raise ValueError("`labels` names a column only with a data frame; pass a list.")
        study_labels = [str(v) for v in frame[labels]]
    elif labels is not None:
        study_labels = [str(v) for v in labels]
        if len(study_labels) != k:
            raise ValueError(
                f"`labels` must have one entry per study ({k}); got {len(study_labels)}."
            )
    S_arr = np.asarray(S, dtype=np.float64)
    if S_arr.shape != (k, p, p):
        raise ValueError(
            f"`S` must hold one {p} × {p} covariance matrix per study, shape ({k}, {p}, {p}); "
            f"got shape {S_arr.shape}."
        )
    if not np.all(np.isfinite(S_arr)):
        raise ValueError("`S` must be finite.")
    if not np.allclose(S_arr, S_arr.transpose(0, 2, 1), rtol=1e-10, atol=0.0):
        raise ValueError("Each within-study covariance matrix in `S` must be symmetric.")
    try:
        np.linalg.cholesky(S_arr)
    except np.linalg.LinAlgError:
        raise ValueError(
            "Each within-study covariance matrix in `S` must be positive definite."
        ) from None

    # Fit on a unit scale, so the optimizer's tolerances do not depend on the data's units.
    scale = float(np.sqrt(np.median(np.diagonal(S_arr, axis1=1, axis2=2))))
    y_s = yi_mat / scale
    S_s = S_arr / scale**2
    reml = method == "REML"
    lower = np.tril_indices(p)
    start = np.diag(np.maximum(y_s.var(axis=0, ddof=1), 0.1 * S_s.diagonal(0, 1, 2).mean(0)))
    res = minimize(
        _mvmeta_negll,
        np.linalg.cholesky(start)[lower],
        args=(y_s, S_s, reml),
        jac=True,
        method="BFGS",
        options={"gtol": 1e-10, "maxiter": 10_000},
    )
    # BFGS often stops with a precision-loss message at the optimum; judge by the gradient.
    _, grad = _mvmeta_negll(res.x, y_s, S_s, reml)
    converged = bool(np.isfinite(res.fun) and np.max(np.abs(grad)) <= 1e-6)
    if not converged:
        warnings.warn(
            f"The {method} optimization for mvmeta() did not converge; treat the results with "
            "caution.",
            RuntimeWarning,
            stacklevel=2,
        )
    L = np.zeros((p, p))
    L[lower] = res.x
    # The optimizer approaches a τ² of 0 only to ~1e-18; set such an outcome's row of T to 0.
    T_s = L @ L.T
    L[np.diag(T_s) < 1e-10] = 0.0
    T = (L @ L.T) * scale**2

    V_inv = np.linalg.inv(S_arr + T)
    W = V_inv.sum(axis=0)
    cov_mu = np.linalg.inv(W)
    mu = cov_mu @ np.einsum("kab,kb->a", V_inv, yi_mat)
    se = np.sqrt(np.diag(cov_mu))
    zval = mu / se
    z_crit = float(norm.ppf((1.0 + conf_level) / 2.0))

    tau2 = np.diag(T).copy()
    tau = np.sqrt(tau2)
    with np.errstate(divide="ignore", invalid="ignore"):
        rho_mat = np.where(np.outer(tau, tau) > 0.0, T / np.outer(tau, tau), np.nan)
    np.fill_diagonal(rho_mat, 1.0)

    # Log-likelihood with metafor's constants (for REML, metafor adds ½ log|XᵀX| = ½ p log k).
    r = yi_mat - mu
    n_obs = k * p
    loglik = -0.5 * float(np.linalg.slogdet(S_arr + T)[1].sum()) - 0.5 * float(
        np.einsum("ka,kab,kb->", r, V_inv, r)
    )
    if reml:
        loglik += -0.5 * (n_obs - p) * np.log(2.0 * np.pi) + 0.5 * p * np.log(k)
        loglik -= 0.5 * float(np.linalg.slogdet(W)[1])
    else:
        loglik -= 0.5 * n_obs * np.log(2.0 * np.pi)

    # Heterogeneity test: the fixed-effects (T = 0) fit.
    S_inv = np.linalg.inv(S_arr)
    mu_fe = np.linalg.solve(S_inv.sum(axis=0), np.einsum("kab,kb->a", S_inv, yi_mat))
    r_fe = yi_mat - mu_fe
    q = float(np.einsum("ka,kab,kb->", r_fe, S_inv, r_fe))
    q_df = n_obs - p
    qm = float(mu @ W @ mu)

    result = MvmetaResult(
        estimates=mu,
        se=se,
        ci_low=mu - z_crit * se,
        ci_high=mu + z_crit * se,
        zval=zval,
        pval=2.0 * norm.sf(np.abs(zval)),
        T=T,
        tau2=tau2,
        rho=rho_mat,
        cov_mu=cov_mu,
        q=q,
        q_df=q_df,
        q_pval=float(chi2.sf(q, df=q_df)) if q_df > 0 else float("nan"),
        qm=qm,
        qm_df=p,
        qm_pval=float(chi2.sf(qm, df=p)),
        loglik=float(loglik),
        p=p,
        k=k,
        method=method,
        conf_level=conf_level,
        converged=converged,
        outcomes=outcomes,
        labels=study_labels,
    )
    return _with_backend(result, frame)


def _mvmeta_frame(
    frame: Any,
    yi: Sequence[str],
    vi: Sequence[str] | None,
    cov: Sequence[str] | None,
    rho: float | str | Sequence[float | str] | None,
) -> tuple[NDArray[_F64], NDArray[_F64]]:
    """The effects (k, p) and within-study covariance matrices (k, p, p) in `frame`'s columns."""
    if isinstance(yi, str) or isinstance(vi, str):
        raise ValueError("`yi` and `vi` take a list of column names, one per outcome.")
    if vi is None or len(vi) != len(yi):
        raise ValueError("mvmeta() needs a `vi` column for each `yi` column.")
    p = len(yi)
    y = np.column_stack([np.asarray(frame[col], dtype=_F64) for col in yi])
    v = np.column_stack([np.asarray(frame[col], dtype=_F64) for col in vi])
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(v))):
        raise ValueError("The `yi` and `vi` columns must be finite; mvmeta() needs complete data.")
    if np.any(v <= 0):
        raise ValueError("The `vi` columns must be positive.")
    k = len(y)
    S = np.zeros((k, p, p))
    S[:, range(p), range(p)] = v
    pairs = [(i, j) for i in range(p) for j in range(i + 1, p)]
    if cov is not None and rho is not None:
        raise ValueError("Give the within-study covariances `cov` or correlations `rho`, not both.")
    if pairs and cov is None and rho is None:
        raise ValueError(
            f"With {p} outcomes, mvmeta() needs the within-study covariances `cov` or "
            "correlations `rho`."
        )
    if cov is not None:
        if isinstance(cov, str) or len(cov) != len(pairs):
            raise ValueError(
                f"`cov` must name {len(pairs)} column(s), one per pair of outcomes; got {cov!r}."
            )
        for (i, j), col in zip(pairs, cov, strict=True):
            S[:, i, j] = S[:, j, i] = np.asarray(frame[col], dtype=_F64)
    elif rho is not None:
        rhos: list[float | str] = (
            [rho] * len(pairs) if isinstance(rho, (str, int, float)) else list(rho)
        )
        if len(rhos) != len(pairs):
            raise ValueError(
                f"`rho` must have one value or column per pair of outcomes ({len(pairs)}); got "
                f"{len(rhos)}."
            )
        for (i, j), r in zip(pairs, rhos, strict=True):
            r_ij = np.asarray(frame[r], dtype=_F64) if isinstance(r, str) else float(r)
            if np.any(np.abs(r_ij) > 1):
                raise ValueError("Within-study correlations `rho` must be in [-1, 1].")
            S[:, i, j] = S[:, j, i] = r_ij * np.sqrt(v[:, i] * v[:, j])
    return y, S


# ── Robust variance estimation ────────────────────────────────────────────────

_RVE_MODELS = ("CORR", "HIER")


def _rve_moments_corr(
    X: NDArray[_F64],
    e: NDArray[_F64],
    w: NDArray[_F64],
    codes: NDArray[np.intp],
    n_clusters: int,
    k_obs: NDArray[_F64],
    rho: float,
) -> tuple[float, float]:
    """robumeta's moment estimator of τ² for correlated effects, and its I² (%).

    `w` are the initial weights 1/(k_j · mean(v_j)), and `e` the residuals of the fit with them.
    """
    Q = np.linalg.inv(X.T @ (w[:, None] * X))
    s = np.zeros((n_clusters, X.shape[1]))
    np.add.at(s, codes, w[:, None] * X)  # Σ_i w_i x_i per cluster
    t = np.zeros((n_clusters, X.shape[1]))
    np.add.at(t, codes, X)  # Σ_i x_i per cluster
    c = w / k_obs  # constant within a cluster
    c_j = np.zeros(n_clusters)
    c_j[codes] = c
    q_e = float(np.sum(w * e**2))
    denom = float(np.sum(w)) - float(np.trace(Q @ (s.T @ s)))
    term_a = float(np.trace(Q @ (X.T @ (c[:, None] * X))))
    term_b = float(np.trace(Q @ ((c_j[:, None] * t).T @ t - X.T @ (c[:, None] * X))))
    tau2 = max(0.0, (q_e - n_clusters + term_a) / denom + rho * term_b / denom)
    df = n_clusters - term_a - rho * term_b
    # robumeta's (Q_E − df)/Q_E is −Inf for identical effects (Q_E = 0), which it truncates to 0.
    i2 = max(0.0, (q_e - df) / q_e * 100.0) if q_e > 0.0 else 0.0
    return tau2, i2


def _rve_moments_hier(
    X: NDArray[_F64],
    e: NDArray[_F64],
    vi: NDArray[_F64],
    codes: NDArray[np.intp],
    n_clusters: int,
    k_obs: NDArray[_F64],
) -> tuple[float, float]:
    """robumeta's moment estimators of τ² (between studies) and ω² (between effects within a
    study) for hierarchical effects, from the fit with weights 1/v."""
    w = 1.0 / vi
    m, p = X.shape
    Q = np.linalg.inv(X.T @ (w[:, None] * X))
    s = np.zeros((n_clusters, p))
    np.add.at(s, codes, w[:, None] * X)
    t = np.zeros((n_clusters, p))
    np.add.at(t, codes, X)
    k_j = np.bincount(codes, minlength=n_clusters).astype(float)
    xjx = t.T @ t
    xwjx = s.T @ t  # Σ X_j' W_j J X_j
    xwjwx = s.T @ s
    xwwx = X.T @ ((w**2)[:, None] * X)
    xwjjx = (k_j[:, None] * s).T @ t  # J J = k_j J

    def tr(a: NDArray[_F64]) -> float:
        return float(np.trace(Q @ a))

    q_e = float(np.sum(w * e**2))
    q_a = float(np.sum(np.bincount(codes, weights=e, minlength=n_clusters) ** 2))
    sum_w = float(np.sum(w))
    a1 = float(np.sum(k_j**2)) - tr(xwjjx.T) - tr(xwjjx) + float(np.trace(Q @ xjx @ Q @ xwjwx))
    b1 = m - tr(xwjx) - tr(xwjx.T) + float(np.trace(Q @ xjx @ Q @ xwwx))
    c1 = float(np.sum(vi)) - tr(xjx)
    a2 = sum_w - tr(xwjwx)
    b2 = sum_w - tr(xwwx)
    c2 = m - p
    omega2 = max(0.0, ((q_a - c1) * a2 - (q_e - c2) * a1) / (b1 * a2 - b2 * a1))
    tau2 = max(0.0, (q_e - c2) / a2 - omega2 * b2 / a2)
    return tau2, omega2


class RveResult(Result):
    """Results of a robust variance estimation (RVE) analysis.

    Attributes
    ----------
    coef : ndarray, shape (p,)
        Regression coefficients, in the order of the columns of `X`.
    se : ndarray, shape (p,)
        Robust standard errors.
    ci_low : ndarray, shape (p,)
        Lower CI bounds.
    ci_high : ndarray, shape (p,)
        Upper CI bounds.
    stat : ndarray, shape (p,)
        t-statistics (coef / se).
    pval : ndarray, shape (p,)
        Two-sided p-values from t(df).
    df : ndarray, shape (p,)
        Degrees of freedom of each coefficient's t test: Satterthwaite with the small-sample
        correction, otherwise `n_clusters - p`.
    V_robust : ndarray, shape (p, p)
        Robust variance-covariance matrix of the coefficients.
    weights : ndarray, shape (k,)
        Weights of the final fit.
    tau2 : float
        Between-study variance in the weights (estimated, unless it was given).
    omega2 : float
        Variance between effects within a study (`"HIER"` only; `nan` otherwise).
    i2 : float
        I² (%) of the correlated-effects model (`"CORR"` only; `nan` otherwise).
    k : int
        Total number of effect sizes.
    n_clusters : int
        Number of clusters.
    model : str
        Working model for the weights: `"CORR"` or `"HIER"`.
    rho : float
        Assumed within-cluster correlation (used for τ² under `"CORR"`).
    small_sample : bool
        Whether the CR2 small-sample correction and Satterthwaite df were used.
    conf_level : float
        Confidence level.
    predictor_names : list of str
        Names of the coefficients.
    """

    def __init__(
        self,
        *,
        coef: NDArray[_F64],
        se: NDArray[_F64],
        ci_low: NDArray[_F64],
        ci_high: NDArray[_F64],
        stat: NDArray[_F64],
        pval: NDArray[_F64],
        df: NDArray[_F64],
        V_robust: NDArray[_F64],
        weights: NDArray[_F64],
        tau2: float,
        omega2: float,
        i2: float,
        k: int,
        n_clusters: int,
        model: str,
        rho: float,
        small_sample: bool,
        conf_level: float,
        predictor_names: list[str],
    ) -> None:
        self.coef = coef
        self.se = se
        self.ci_low = ci_low
        self.ci_high = ci_high
        self.stat = stat
        self.pval = pval
        self.df = df
        self.V_robust = V_robust
        self.weights = weights
        self.tau2 = tau2
        self.omega2 = omega2
        self.i2 = i2
        self.k = k
        self.n_clusters = n_clusters
        self.model = model
        self.rho = rho
        self.small_sample = small_sample
        self.conf_level = conf_level
        self.predictor_names = predictor_names

    def _columns(self) -> dict[str, Any]:
        return {
            "term": list(self.predictor_names),
            "coef": self.coef,
            "se": self.se,
            "stat": self.stat,
            "df": self.df,
            "pval": self.pval,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
        }

    def _summary(self, fmt: _Format, back_transform: bool) -> Summary:
        level = fmt.level(self.conf_level)
        columns = {
            "Term": list(self.predictor_names),
            "Estimate": [fmt.num(x) for x in self.coef],
            "SE": [fmt.num(x) for x in self.se],
            "t": [fmt.num(x) for x in self.stat],
            "df": [f"{x:.2f}" for x in self.df],
            "p-value": [fmt.p(x) for x in self.pval],
            f"{level} CI": [fmt.ci(a, b) for a, b in zip(self.ci_low, self.ci_high, strict=True)],
        }
        correction = "CR2" if self.small_sample else "CR1p"
        if self.model == "CORR":
            fit = f"τ² = {fmt.num(self.tau2)}, I² = {fmt.pct(self.i2)} (ρ = {self.rho:g})"
        else:
            fit = f"τ² = {fmt.num(self.tau2)}, ω² = {fmt.num(self.omega2)}"
        notes = []
        if self.small_sample and np.any(self.df < 4.0):
            notes.append("df < 4 for some coefficients; their tests are unreliable.")
        return Summary(
            "Robust variance estimation",
            subtitle=[
                f"model = {self.model}, k = {self.k}, clusters = {self.n_clusters}, {correction}",
                fit,
            ],
            columns=columns,
            notes=notes,
        )

    def __repr__(self) -> str:
        pct = int(self.conf_level * 100)
        corr = "CR2" if self.small_sample else "CR1p"
        lines = [f"RveResult(model={self.model!r}, k={self.k}, clusters={self.n_clusters}, {corr})"]
        if self.model == "CORR":
            lines.append(f"  τ²={self.tau2:.4f}  I²={self.i2:.2f}%  (rho={self.rho})")
        else:
            lines.append(f"  τ²={self.tau2:.4f}  ω²={self.omega2:.4f}")
        for j, name in enumerate(self.predictor_names):
            p = self.pval[j]
            p_str = f"{p:.4f}" if p >= 0.0001 else "<0.0001"
            lines.append(
                f"  {name:<20s}  est={self.coef[j]:.4f}  "
                f"SE={self.se[j]:.4f}  df={self.df[j]:.2f}  "
                f"{pct}%CI[{self.ci_low[j]:.4f},{self.ci_high[j]:.4f}]  "
                f"p={p_str}"
            )
        if self.small_sample and np.any(self.df < 4.0):
            lines.append("  Note: df < 4 for some coefficients; their tests are unreliable.")
        return "\n".join(lines)


def rve(
    es: EffectSizeResult,
    cluster: Any,
    *,
    X: Any = None,
    model: str = "CORR",
    rho: float = 0.8,
    tau2: float | None = None,
    small_sample: bool = True,
    conf_level: float = 0.95,
    predictor_names: list[str] | None = None,
) -> RveResult:
    """Apply robust variance estimation (RVE) for dependent effect sizes.

    Fits a pooled estimate or a meta-regression with cluster-robust (sandwich) standard errors,
    for studies (clusters) that contribute several dependent effect sizes whose covariances are
    unknown (Hedges, Tipton & Johnson, 2010). It follows `robu()` in the R package robumeta,
    whose small-sample results agree with clubSandwich's CR2 and Satterthwaite tests.

    Parameters
    ----------
    es : EffectSizeResult
        Effect sizes and sampling variances from `effect_size()`.
    cluster : array-like
        Cluster (study) label of each effect size, in the order of `es`.
    X : array-like, shape (k, p), or DataFrame-like, optional
        Design matrix, including the intercept column: an array or a data frame (pandas, polars,
        PyArrow, or any Narwhals-compatible frame, lazy frames included). If `None`, a column of
        ones (an intercept-only model, the pooled estimate).
    model : str
        Working model for the weights. `"CORR"` (correlated effects, the default, as in
        robumeta) gives effect i in study j the weight 1/(k_j(v̄_j + τ²)), where k_j is the
        study's number of effects and v̄_j their mean variance. `"HIER"` (hierarchical effects)
        uses 1/(v_i + τ² + ω²).
    rho : float
        Assumed correlation between effects in a study, in [0, 1]. Default 0.8. It enters only
        the τ² estimate of the `"CORR"` model.
    tau2 : float, optional
        Fix τ² of the `"CORR"` weights instead of estimating it. By default, the variance
        components are estimated by robumeta's method of moments.
    small_sample : bool
        Use the CR2 bias-reduced sandwich estimator with Satterthwaite degrees of freedom
        (Tipton, 2015). Default `True`. With `False`, the sandwich estimator is scaled by
        N/(N − p) and the t tests use N − p df, where N is the number of clusters. This is
        robumeta's `small = FALSE`, and clubSandwich's CR1p with `test = "naive-tp"`.
    conf_level : float
        Confidence level for the coefficient CIs. Default 0.95.
    predictor_names : list of str, optional
        Names for the coefficients. Defaults to the column names of a data frame `X`, and
        otherwise to `['intercept', 'x1', ...]`.

    Returns
    -------
    RveResult

    Raises
    ------
    ValueError
        If the inputs are not finite or don't match in length, a sampling variance is not
        positive, `X` is not of full column rank, there are no more clusters than
        coefficients, `model="HIER"` has only one effect size per cluster, or `model`, `rho`,
        `tau2` or `conf_level` is invalid.

    Warns
    -----
    RuntimeWarning
        If a cluster's CR2 adjustment needs a generalized inverse. This happens when a
        covariate is nonzero in that cluster only, which leaves the cluster with full leverage.

    Notes
    -----
    The point estimates are weighted least squares with the weights of `model`; only the
    standard errors are robust. They remain valid even if the working model is wrong. Under
    CR2, each coefficient has its own df, and Tipton (2015) advises not to trust a t test with
    df below 4.

    References
    ----------
    Hedges, L. V., Tipton, E., & Johnson, M. C. (2010). Robust variance estimation in
    meta-regression with dependent effect size estimates. *Research Synthesis Methods*, 1(1), 39–65.

    Tipton, E. (2015). Small sample adjustments for robust variance estimation with meta-regression.
    *Psychological Methods*, 20(3), 375–393.

    Examples
    --------
    ```{python}
    import numpy as np
    import glassdelta as gd

    rng = np.random.default_rng(23)
    k = 20
    yi = rng.normal(0.3, 0.4, k)
    vi = rng.uniform(0.02, 0.08, k)
    cluster = np.repeat(np.arange(1, 6), 4)  # 5 clusters of 4
    es = gd.EffectSizeResult(yi=yi, vi=vi, measure="SMD")
    gd.rve(es, cluster)
    ```
    """
    model = _check_choice("model", model, _RVE_MODELS)
    if not 0.0 <= rho <= 1.0:
        raise ValueError("`rho` must be in [0, 1].")
    if tau2 is not None:
        if model != "CORR":
            raise ValueError('`tau2` can only be fixed for model="CORR".')
        if not (np.isfinite(tau2) and tau2 >= 0.0):
            raise ValueError("`tau2` must be non-negative.")
    _check_conf_level(conf_level)

    k = es.k
    cluster_arr = np.asarray(cluster)
    if cluster_arr.shape != (k,):
        raise ValueError(f"`cluster` must have one label per effect size ({k}).")
    frame = None
    if X is None:
        X_mat = np.ones((k, 1))
    else:
        if isinstance(nw.from_native(X, pass_through=True), (nw.DataFrame, nw.LazyFrame)):
            frame = _to_frame(X)
            if predictor_names is None:
                predictor_names = list(frame.columns)
            X = frame.to_numpy()
        X_mat = np.asarray(X, dtype=float)
        if X_mat.ndim == 1:
            X_mat = X_mat.reshape(-1, 1)
        if X_mat.ndim != 2 or X_mat.shape[0] != k:
            raise ValueError(f"`X` must have one row per effect size ({k}).")
        if not np.all(np.isfinite(X_mat)):
            raise ValueError("`X` must be finite.")

    es, keep = _omit_missing(es, "rve")
    cluster_arr = _keep_rows(cluster_arr, keep)
    X_mat = _keep_rows(X_mat, keep)
    yi = np.asarray(es.yi, dtype=float)
    vi = np.asarray(es.vi, dtype=float)
    k = es.k
    p = X_mat.shape[1]
    if np.linalg.matrix_rank(X_mat) < p:
        raise ValueError("`X` is not of full column rank.")
    if predictor_names is None:
        predictor_names = ["intercept"] + [f"x{j}" for j in range(1, p)]
    elif len(predictor_names) != p:
        raise ValueError(f"`predictor_names` must have {p} names.")

    _, codes = np.unique(cluster_arr, return_inverse=True)
    codes = codes.reshape(-1)
    n_clusters = int(codes.max()) + 1
    if n_clusters <= p:
        raise ValueError(f"rve() needs more clusters ({n_clusters}) than coefficients ({p}).")
    counts = np.bincount(codes).astype(float)
    if model == "HIER" and counts.max() == 1.0:
        # ω² is then not identified (robumeta stops with a singular matrix).
        raise ValueError(
            'model="HIER" needs at least one cluster with more than one effect size; '
            "with one effect size per cluster, use meta() instead."
        )
    k_obs = counts[codes]
    vbar = (np.bincount(codes, weights=vi) / counts)[codes]

    def wls(w: NDArray[_F64]) -> tuple[NDArray[_F64], NDArray[_F64], NDArray[_F64]]:
        Q = np.linalg.inv(X_mat.T @ (w[:, None] * X_mat))
        b = Q @ (X_mat.T @ (w * yi))
        return b, Q, yi - X_mat @ b

    # Variance components, from a first fit with the weights at τ² = ω² = 0.
    omega2 = i2 = float("nan")
    if model == "CORR":
        w0 = 1.0 / (k_obs * vbar)
        _, _, e0 = wls(w0)
        tau2_est, i2 = _rve_moments_corr(X_mat, e0, w0, codes, n_clusters, k_obs, rho)
        tau2_val = tau2_est if tau2 is None else float(tau2)
        w = 1.0 / (k_obs * (vbar + tau2_val))
    else:
        _, _, e0 = wls(1.0 / vi)
        tau2_val, omega2 = _rve_moments_hier(X_mat, e0, vi, codes, n_clusters, k_obs)
        w = 1.0 / (vi + tau2_val + omega2)

    beta, Q, resid = wls(w)

    if not small_sample:
        g = np.zeros((n_clusters, p))
        np.add.at(g, codes, (w * resid)[:, None] * X_mat)
        V_robust = Q @ (g.T @ g) @ Q * (n_clusters / (n_clusters - p))
        df_arr = np.full(p, float(n_clusters - p))
    else:
        # CR2: e_j is replaced by A_j e_j, with A_j = Φ^½ [Φ^½ (Φ − X_j Q X_j') Φ^½]^(−½) Φ^½ and
        # the working covariance Φ_j = diag(1 / w_j). Under "CORR", w is constant in a cluster
        # and A_j reduces to (I − H_jj)^(−½).
        meat = np.zeros((p, p))
        P_list = []
        singular = []
        for j in range(n_clusters):
            idx = np.flatnonzero(codes == j)
            X_j = X_mat[idx]
            phi_h = 1.0 / np.sqrt(w[idx])
            inner = phi_h[:, None] * (np.diag(phi_h**2) - X_j @ Q @ X_j.T) * phi_h[None, :]
            lam, U = np.linalg.eigh(inner)
            keep = lam > 1e-10 * float(np.max(phi_h)) ** 4
            if not keep.all():
                singular.append(j)
            inv_sqrt = np.where(keep, 1.0 / np.sqrt(np.where(keep, lam, 1.0)), 0.0)
            A_j = phi_h[:, None] * (U * inv_sqrt) @ U.T * phi_h[None, :]
            g_j = X_j.T @ (w[idx] * (A_j @ resid[idx]))
            meat += np.outer(g_j, g_j)
            P_list.append((idx, A_j @ (w[idx][:, None] * X_j) @ Q))
        V_robust = Q @ meat @ Q

        # Satterthwaite df (Bell & McCaffrey, 2002), with Φ = W⁻¹: for coefficient i,
        # C = diag(a_j' Φ_j a_j) − B Q B', with a_j = A_j W_j X_j Q e_i and b_j = X_j' a_j.
        df_arr = np.empty(p)
        for i in range(p):
            d = np.empty(n_clusters)
            B = np.empty((n_clusters, p))
            for j, (idx, P_j) in enumerate(P_list):
                a_j = P_j[:, i]
                d[j] = float(np.sum(a_j**2 / w[idx]))
                B[j] = X_mat[idx].T @ a_j
            C = np.diag(d) - B @ Q @ B.T
            df_arr[i] = float(np.trace(C) ** 2 / np.sum(C * C))

        if singular:
            labels = np.unique(cluster_arr)[singular]
            warnings.warn(
                f"The CR2 adjustment of cluster(s) {', '.join(map(str, labels))} needs a "
                "generalized inverse: a covariate is nonzero in those clusters only.",
                RuntimeWarning,
                stacklevel=2,
            )

    se_arr = np.sqrt(np.diag(V_robust))
    with np.errstate(divide="ignore", invalid="ignore"):  # se = 0 for identical effects
        stat = beta / se_arr
    t_crit = t_dist.ppf((1.0 + conf_level) / 2.0, df=df_arr)
    pval = 2.0 * t_dist.sf(np.abs(stat), df=df_arr)

    result = RveResult(
        coef=beta,
        se=se_arr,
        ci_low=beta - t_crit * se_arr,
        ci_high=beta + t_crit * se_arr,
        stat=stat,
        pval=pval,
        df=df_arr,
        V_robust=V_robust,
        weights=w,
        tau2=tau2_val,
        omega2=omega2,
        i2=i2,
        k=k,
        n_clusters=n_clusters,
        model=model,
        rho=rho,
        small_sample=small_sample,
        conf_level=conf_level,
        predictor_names=list(predictor_names),
    )
    return _with_backend(result, frame if frame is not None else es)
