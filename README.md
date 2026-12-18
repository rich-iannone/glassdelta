<p align="center">
  <a href="https://rich-iannone.github.io/glassdelta/">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rich-iannone/glassdelta/main/assets/readme/hero.dark.svg">
    <img src="https://raw.githubusercontent.com/rich-iannone/glassdelta/main/assets/readme/hero.light.svg" width="100%" alt="The glassdelta logo, a glass triangle with studies settling in it, drawing itself in over a funnel plot of studies dropping into place. Below: 'Meta-analysis in Python, from effect sizes to publication bias', with 19 effect-size measures, 6 τ² estimators, 19 kinds of plot and 7 publication-bias methods, and pip install glassdelta.">
  </picture>
  </a>
</p>

<p align="center">
<a href="https://pypi.org/project/glassdelta/"><img src="https://img.shields.io/pypi/v/glassdelta?logo=python&logoColor=white&color=orange" alt="PyPI"></a>
<a href="https://pypi.org/project/glassdelta/"><img src="https://img.shields.io/pypi/pyversions/glassdelta.svg" alt="Python versions"></a>
<a href="https://pypistats.org/packages/glassdelta"><img src="https://img.shields.io/pypi/dm/glassdelta" alt="Downloads"></a>
<a href="https://choosealicense.com/licenses/mit/"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT License"></a>
<a href="https://github.com/rich-iannone/glassdelta/actions/workflows/ci.yml"><img src="https://github.com/rich-iannone/glassdelta/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
</p>

<p align="center">
<a href="https://www.repostatus.org/#active"><img src="https://www.repostatus.org/badges/latest/active.svg" alt="Repo Status"></a>
<a href="https://rich-iannone.github.io/glassdelta/"><img src="https://img.shields.io/badge/docs-project_website-blue.svg" alt="Documentation"></a>
<a href="https://github.com/rich-iannone/glassdelta/graphs/contributors"><img src="https://img.shields.io/github/contributors/rich-iannone/glassdelta" alt="Contributors"></a>
<a href="https://www.contributor-covenant.org/version/3/0/"><img src="https://img.shields.io/badge/Contributor%20Covenant-v3.0%20adopted-ff69b4.svg" alt="Contributor Covenant"></a>
</p>

<p align="center">
  <a href="https://rich-iannone.github.io/glassdelta/"><strong>Documentation</strong></a> ·
  <a href="https://rich-iannone.github.io/glassdelta/user-guide/get-started.html">User Guide</a> ·
  <a href="https://rich-iannone.github.io/glassdelta/reference/">API Reference</a> ·
  <a href="https://rich-iannone.github.io/glassdelta/user-guide/quick-start.html">Quick Start</a> ·
  <a href="https://rich-iannone.github.io/glassdelta/user-guide/glossary.html">Glossary</a>
</p>

**glassdelta** is meta-analysis for Python, all the way through. Start from the numbers each study
reports (2×2 tables, means and standard deviations, correlations, counts) and glassdelta computes
the effect sizes, pools them under fixed or random effects, and goes on to heterogeneity,
subgroups and meta-regression, sensitivity analysis and publication bias, with three-level and
multivariate models and robust variance estimation for studies that report more than one effect.

Every result prints a readable summary and converts to a data frame in your own library (pandas,
Polars or PyArrow), a [Great Tables](https://posit-dev.github.io/great-tables/) table or JSON, and
every plot is an [Altair](https://altair-viz.github.io/) chart.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rich-iannone/glassdelta/main/assets/readme/pipeline.dark.svg">
    <img src="https://raw.githubusercontent.com/rich-iannone/glassdelta/main/assets/readme/pipeline.light.svg" width="100%" alt="Thirteen trials of the BCG vaccine, each a row of a 2×2 table from gd.dat_bcg(). One by one, each row's risk ratio travels from the table into a forest plot (gd.effect_size(..., measure='RR')), as a square sized by its weight with its 95% CI, and gd.meta(es) pools them into a diamond with its prediction interval. A card gives the result: a pooled risk ratio of 0.489, 95% CI 0.344 to 0.696, τ² 0.313, I² 92.2%, Q(12) 152.2 and a 95% prediction interval of 0.155 to 1.549, and then the methods to call next: forest(), funnel(), metareg(), trimfill(), loo() and to_gt().">
  </picture>
</p>

## Installation

```bash
pip install glassdelta
```

glassdelta needs Python 3.11 or later. The data-frame libraries are optional extras: `pd`
(pandas), `pl` (Polars) and `pa` (PyArrow). The `save` extra adds PNG, SVG and PDF export for the
plots, and `all` installs all four:

```bash
pip install "glassdelta[all]"
```

The development version installs from GitHub:

```bash
pip install "glassdelta @ git+https://github.com/rich-iannone/glassdelta.git"
```

## Quick Start

Thirteen trials of the BCG vaccine against tuberculosis (Colditz et al., 1994), which glassdelta
bundles as `dat_bcg()`. The columns hold the TB cases (`pos`) and non-cases (`neg`) in the
vaccinated (`t`) and control (`c`) groups:

```python
import glassdelta as gd

bcg = gd.dat_bcg()  # a pandas data frame, if pandas is installed
bcg["study"] = bcg["author"] + ", " + bcg["year"].astype(str)

es = gd.effect_size(bcg, measure="RR", ai="tpos", bi="tneg", ci="cpos", di="cneg", labels="study")
m = gd.meta(es)  # random effects, with τ² by REML
m.forest()
```

![Forest plot of the 13 BCG trials](https://raw.githubusercontent.com/rich-iannone/glassdelta/main/assets/readme-forest.png)

The vaccine about halves the risk of TB: the pooled risk ratio is 0.489 (95% CI 0.344 to 0.696).
But the trials disagree far more than chance allows (I² = 92.2%), and the 95% prediction
interval, where the effect in a new trial is likely to fall, runs from 0.155 to 1.549.
`m.summary()` has the rest:

```python
m.summary()
```

```text
Meta-Analysis Results
measure = RR

Pooled estimate
  Method                                   REML
  k (studies)                                13
  Estimate (Log Risk Ratio)             -0.7145
  95% CI                     [-1.0669, -0.3622]
  Estimate (Risk Ratio)                  0.4894
  95% CI (back-transformed)    [0.3441, 0.6962]
  95% PI                      [-1.8667, 0.4376]
  95% PI (back-transformed)    [0.1546, 1.5490]
  SE                                     0.1798
  z                                     -3.9744
  p-value                              < 0.0001

Heterogeneity
  Q                                    152.2330
  df                                         12
  p(Q)                                 < 0.0001
  I²                                      92.2%
  I² 95% CI                      [81.9%, 97.7%]
  τ²                                     0.3132
  τ² 95% CI                    [0.1197, 1.1115]
  H²                                    12.8558
```

## Effect Sizes

`effect_size()` takes a data frame and the names of its columns, and computes each study's
effect size (`yi`) and its sampling variance (`vi`). It knows 19 measures:

| Data | Measures | Columns |
|---|---|---|
| 2×2 tables | `OR`, `RR`, `RD`, `PETO` (odds ratio, risk ratio, risk difference, Peto's odds ratio) | `ai`, `bi`, `ci`, `di` |
| Two groups' means | `SMD`, `MD`, `ROM` (standardized and raw mean differences, ratio of means) | `m1i`, `sd1i`, `n1i`, `m2i`, `sd2i`, `n2i` |
| Two groups' variability | `CVR`, `VR` (ratios of coefficients of variation and of SDs) | `m1i`, `sd1i`, `n1i`, `m2i`, `sd2i`, `n2i` (`VR` needs no means) |
| Mean changes | `SMCR`, `SMCC` (standardized by the raw-score or change-score SD) | `m1i`, `m2i`, `sd1i`, `ni`, `ri`, and `sd2i` for `SMCC` |
| Correlations | `COR`, `ZCOR` (raw and Fisher-z) | `ri`, `ni` |
| Proportions | `PR`, `PLO`, `PFT` (raw, logit and Freeman-Tukey) | `xi`, `ni` |
| Single means | `MN` | `mi`, `sdi`, `ni` |
| Incidence | `IRR`, `IRLN` (rate ratio and log rate) | `x1i`, `t1i`, `x2i`, `t2i`, or `xi`, `ti` |

Effect sizes you've computed already go in as they are, with `effect_size(df, yi="yi", vi="vi")`.
Zero cells get a continuity correction (`cc=0.5`, or `cc=None` for none), and the
[Effect sizes](https://rich-iannone.github.io/glassdelta/user-guide/effect-sizes.html) guide goes
through each measure.

## Pooling

`meta()` fits a random-effects model by default, with τ² by REML. Five other estimators are a
keyword away, and so are the Hartung-Knapp adjustment and a fixed-effect model:

```python
gd.meta(es, method="DL")                        # DerSimonian-Laird; or ML, PM, EB, SJ
gd.meta(es, method="PM", hartung_knapp=True)    # Hartung-Knapp: CIs from the t distribution
gd.meta(es, method="FE")                        # fixed (common) effect
gd.meta_mh(bcg, measure="RR", ai="tpos", bi="tneg", ci="cpos", di="cneg")  # Mantel-Haenszel
```

Each fit has a prediction interval and confidence intervals for τ² and I² (Q-profile), and
`profile_ci()`, `equiv_test()` and `meta_power()` add profile-likelihood intervals, equivalence
tests and power analysis. The
[Pooling models](https://rich-iannone.github.io/glassdelta/user-guide/pooling.html) guide compares the
estimators.

## Heterogeneity and Moderators

With I² at 92%, the next question is what explains the spread. A subgroup analysis splits the
trials by how they allocated patients to the vaccine:

```python
gd.subgroup(m, bcg["alloc"])
```

```text
SubgroupResult(method='REML', k=13, 95% CI, G=3)
  random                        k=7  est=-0.9710 [-1.5118, -0.4301]  tau2=0.3925  I2=89.9%
  alternate                     k=2  est=-0.5408 [-1.0927, 0.0111]  tau2=0.1326  I2=82.0%
  systematic                    k=4  est=-0.4242 [-1.1293, 0.2809]  tau2=0.4003  I2=86.4%
  Q_between(2) = 1.8614, p = 0.3943
```

That isn't it (p = 0.39), but a meta-regression on each trial's distance from the equator is: it
explains three quarters of τ² (R² = 75.6%), and the vaccine works better the farther from the
equator the trial was run:

```python
gd.metareg(m, bcg[["ablat"]])
```

```text
MetaRegResult(method='REML', k=13, p=2, 95% CI,  τ²=0.0763,  I²=68.4%,  R²=75.6%)
  intercept                     coef=+0.2515  SE=0.2491  z=+1.010  p=0.3127
  ablat                         coef=-0.0291  SE=0.0072  z=-4.045  p=0.0001
  Q_model(1) = 16.358, p = 0.0001;  Q_res(11) = 30.733, p = 0.0012
```

`metareg()` takes any number of moderators, categorical ones included, and its results draw as
bubble, residual and Q-Q plots. See the
[Meta-regression](https://rich-iannone.github.io/glassdelta/user-guide/metareg.html) and
[Subgroup analysis](https://rich-iannone.github.io/glassdelta/user-guide/subgroup.html) guides.

## Sensitivity Analysis

Would the answer change without one of the trials, or if you'd stopped at an earlier one?
`loo()` refits the model without each trial in turn, `influence()` flags trials with outsized
leverage or influence, and `cumulative()` adds the trials one at a time:

```python
import numpy as np

m.loo()
m.cumulative(order=np.argsort(bcg["year"], kind="stable"))  # in the order they were published
m.influence()
```

```text
InfluenceResult(method='REML', k=13)
  Influential:                  none
  High leverage (hat > 0.231):  none
  High Cook's D (D > 0.455):    none
  |DFFITS| > 0.866:             none
  |DFBETAS| > 1:                none
  |rstudent| > 1.96:            none
```

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rich-iannone/glassdelta/main/assets/readme/cumulative.dark.svg">
    <img src="https://raw.githubusercontent.com/rich-iannone/glassdelta/main/assets/readme/cumulative.light.svg" width="100%" alt="A cumulative meta-analysis of the 13 BCG trials, drawn trial by trial in the order they were published, from 1948 to 1980: the pooled risk ratio steps along a line with its 95% CI as a band, while a panel reads out each step. It starts at 0.411 with Aronson, 1948 alone, and ends at 0.489 (95% CI 0.344 to 0.696) with all 13, while I² grows from 0% to 92.2%.">
  </picture>
</p>

No single trial carries the result: leaving any one out keeps the risk ratio between 0.45 and
0.53. Baujat and GOSH plots show where the heterogeneity comes from, and the
[Sensitivity analysis](https://rich-iannone.github.io/glassdelta/user-guide/sensitivity.html)
guide has them all.

## Publication Bias

Small studies with null results are the ones least likely to be published, which leaves a funnel
plot lopsided. glassdelta has seven ways to check, from Egger's regression test to selection
models:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rich-iannone/glassdelta/main/assets/readme/bias.dark.svg">
    <img src="https://raw.githubusercontent.com/rich-iannone/glassdelta/main/assets/readme/bias.light.svg" width="100%" alt="A funnel plot of the 13 BCG trials, each risk ratio against its standard error, drawing itself in. Trim-and-fill imputes one missing study on the right, as a hollow orange circle, and moves the pooled risk ratio from 0.489 to 0.518. Beside it, six checks for publication bias and their results: Egger's test, p = 0.422; Begg's test, p = 0.952; trim-and-fill, 1 imputed; fail-safe N, 598 studies; p-uniform, RR 0.413; and the LFK index, −4.10, major asymmetry.">
  </picture>
</p>

```python
m.funnel()
m.egger_test()
m.trimfill()
```

```text
TrimFillResult(method='REML', k=13, k0=1, side='right', 95% CI)
  Original:  est=-0.7145 [-1.0669, -0.3622]  tau2=0.3132  I2=92.2%
  Adjusted:  est=-0.6571 [-1.0070, -0.3072]  tau2=0.3313  I2=92.1%  (k=13 + 1 imputed)
```

Also there: `begg_test()`, `failsafe()` (Rosenthal's, Orwin's and Rosenberg's N),
`selection_model()`, `puniform()`, and `doi()` for the Doi plot and its LFK index. The
[Publication bias](https://rich-iannone.github.io/glassdelta/user-guide/publication-bias.html)
guide says what each one assumes.

## Plots

Each plot is an Altair chart, so it shows in a notebook, saves as HTML, PNG, SVG or PDF, and
takes Altair's methods for any further change. A result has a method for each plot that fits it
(`m.forest()`, `m.funnel()`, `m.radial()`), and every plot is a function too:

| Of | Plots |
|---|---|
| The studies and the pooled effect | `forest_plot()`, `grouped_forest_plot()`, `radial_plot()`, `labbe_plot()` |
| Heterogeneity and moderators | `subgroup_plot()`, `metareg_plot()`, `bubble_plot()`, `residual_plot()`, `qq_plot()` |
| Sensitivity | `loo_plot()`, `loo_forest_plot()`, `influence_plot()`, `cumulative_plot()`, `cumulative_forest_plot()`, `baujat_plot()`, `gosh_plot()` |
| Publication bias | `funnel_plot()`, `trimfill_plot()`, `doi_plot()` |

## Results as Data

A printed summary is for reading; the rest of the time you want the numbers. Every result
converts:

```python
m.to_dataframe()   # a one-row data frame, in the library you gave effect_size()
m.to_dict()        # plain Python values
m.to_json()        # the same, as JSON
m.to_gt()          # a Great Tables table, ready for a report
```

`gd.summary_table()` makes a publication-ready Great Tables table of any result, with the effects
back-transformed to their natural scale (risk ratios here, rather than log risk ratios). See
[Working with results](https://rich-iannone.github.io/glassdelta/user-guide/results.html).

## More Than One Effect per Study

When a study reports several effects, they aren't independent, and treating them as if they were
makes the CIs too narrow. glassdelta has three ways to account for that:

- **Three-level models**, `meta3()`: effects nested in clusters, such as several outcomes in each
  study, or several studies from each lab ([guide](https://rich-iannone.github.io/glassdelta/user-guide/multilevel-meta.html))
- **Multivariate models**, `mvmeta()`: correlated outcomes pooled together, with an unstructured
  between-study covariance ([guide](https://rich-iannone.github.io/glassdelta/user-guide/multivariate-meta.html))
- **Robust variance estimation**, `rve()`: sandwich standard errors with small-sample corrections,
  for when the correlations aren't known ([guide](https://rich-iannone.github.io/glassdelta/user-guide/rve.html))

## Features

| Feature | Details |
|---|---|
| **Effect sizes** | 19 measures for 2×2 tables, means, mean changes, variability, correlations, proportions and incidence, or your own `yi` and `vi` |
| **Pooling** | Fixed and random effects, with the DL, REML, ML, PM, EB and SJ estimators of τ² |
| **Inference** | Hartung-Knapp adjustment, prediction intervals, CIs for τ² and I², profile-likelihood CIs |
| **Mantel-Haenszel** | Pooled odds ratios, risk ratios and risk differences, straight from the 2×2 tables |
| **Moderators** | Subgroup analysis with a test of subgroup differences, and meta-regression with any number of moderators |
| **Dependent effects** | Three-level and multivariate models, and robust variance estimation |
| **Sensitivity** | Leave-one-out, cumulative analysis, influence diagnostics, Baujat and GOSH plots |
| **Publication bias** | Egger's and Begg's tests, trim-and-fill, fail-safe N, selection models, p-uniform, and the LFK index |
| **Planning** | Power analysis, and the number of studies a target power needs |
| **Equivalence** | Two one-sided tests (TOST) of the pooled effect |
| **Plots** | 19 kinds, as Altair charts |
| **Results as data** | Data frames, dicts, JSON, and Great Tables tables, from every result |
| **Data frames** | pandas, Polars and PyArrow in (through [Narwhals](https://narwhals-dev.github.io/narwhals/)), and the same library out |
| **Light dependencies** | NumPy, SciPy, Altair, Great Tables and Narwhals; no data-frame library is required |

## Why glassdelta?

Python has a few other places to do a meta-analysis. Here's how they compare:

| | **glassdelta** | **[statsmodels](https://www.statsmodels.org/)** | **[PyMARE](https://github.com/neurostuff/PyMARE)** | **[PythonMeta](https://pypi.org/project/PythonMeta/)** |
|---|---|---|---|---|
| Effect-size measures | 19 | SMD, and 4 for two proportions | Means, SMDs and correlations | OR, RR, RD, MD and SMD |
| τ² estimators | DL, REML, ML, PM, EB, SJ | DL, PM | DL, Hedges, ML, REML, and Bayesian | DL |
| Hartung-Knapp | ✓ | ✓ | ✓ | ✗ |
| Prediction intervals | ✓ | ✗ | ✗ | ✗ |
| Mantel-Haenszel | ✓ | ✓ (`StratifiedTable`) | ✗ | ✓ |
| Subgroups | ✓ | ✗ | ✗ | ✓ |
| Meta-regression | ✓ | ✗ | ✓ | ✗ |
| Sensitivity analysis | Leave-one-out, cumulative, influence, GOSH | ✗ | ✗ | ✗ |
| Publication bias | 7 methods | ✗ | ✗ | Egger's test |
| Dependent effects | Three-level, multivariate, RVE | ✗ | Cluster-robust SEs | ✗ |
| Plots | 19 kinds (Altair) | Forest (matplotlib) | ✗ | Forest, funnel (matplotlib) |
| Data frames | pandas, Polars, PyArrow | pandas | pandas | ✗ (text input) |

statsmodels and PyMARE are good at what they do: statsmodels pools effects as one part of a large
statistics library, and PyMARE is an engine for meta-regression. glassdelta covers the whole of a
meta-analysis, from the raw study data to the checks a reviewer asks for, in one package.

## Learn More

- [Documentation](https://rich-iannone.github.io/glassdelta/): the user guide, with a page for
  each method, and the API reference
- [Contributing](https://github.com/rich-iannone/glassdelta/blob/main/CONTRIBUTING.md): the tests
  and the docs build
- [Changelog](https://rich-iannone.github.io/glassdelta/changelog.html): the notes of each release

## License

glassdelta is released under the [MIT license](https://github.com/rich-iannone/glassdelta/blob/main/LICENSE).
