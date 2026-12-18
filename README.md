<p align="center">
<a href="https://rich-iannone.github.io/glassdelta/">
<picture>
<source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rich-iannone/glassdelta/main/assets/logo/wordmark-dark.svg">
<img src="https://raw.githubusercontent.com/rich-iannone/glassdelta/main/assets/logo/wordmark.svg" alt="glassdelta" width="420">
</picture>
</a>
</p>
<p align="center">Meta-analysis in Python, from effect sizes to publication bias.</p>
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

---

glassdelta computes effect sizes from study-level data, pools them under fixed or random effects,
and goes on to heterogeneity, moderators, sensitivity analysis and publication bias. Results come
back as Altair charts, Great Tables tables and data frames in your own library (pandas, Polars or
PyArrow).

## Installation

glassdelta needs Python 3.11 or later. Install it from PyPI:

```bash
pip install glassdelta
```

The data-frame libraries are optional extras: `pd` (pandas), `pl` (Polars) and `pa` (PyArrow).
The `save` extra adds PNG, SVG and PDF export for the plots, and `all` installs all four:

```bash
pip install "glassdelta[all]"
```

The development version installs from GitHub:

```bash
pip install "glassdelta @ git+https://github.com/rich-iannone/glassdelta.git"
```

## Example

Thirteen trials of the BCG vaccine against tuberculosis (Colditz et al., 1994), which glassdelta
bundles as `dat_bcg()`. The columns hold the TB cases (`pos`) and non-cases
(`neg`) in the vaccinated (`t`) and control (`c`) groups:

```python
import glassdelta as gd

bcg = gd.dat_bcg()  # a pandas data frame, if pandas is installed
bcg["study"] = bcg["author"] + ", " + bcg["year"].astype(str)

es = gd.effect_size(bcg, measure="RR", ai="tpos", bi="tneg", ci="cpos", di="cneg", labels="study")
m = gd.meta(es)  # random effects, with τ² by REML
m.forest()
```

![Forest plot of the 13 BCG trials](https://raw.githubusercontent.com/rich-iannone/glassdelta/main/assets/readme-forest.png)

The pooled risk ratio is 0.489 (95% CI 0.344 to 0.696), with τ² = 0.313 and I² = 92.2%.
`m.summary()` prints the rest of the fit, and `m.to_dataframe()` returns it as a data frame.

## Features

- **Effect sizes:** 2×2 tables (odds and risk ratios, risk differences, Peto's odds ratio), raw
  and standardized mean differences and mean changes, ratios of means, variability and CV ratios,
  means, correlations, proportions, incidence rates and rate ratios, or your own `yi` and `vi`.
- **Pooling:** fixed (common) and random effects with the DL, REML, ML, PM, EB and SJ estimators
  of τ², the Hartung-Knapp adjustment, prediction intervals, confidence intervals for τ² and I²,
  Mantel-Haenszel pooling, profile-likelihood intervals, equivalence tests and power analysis.
- **Moderators and structure:** subgroup analysis, meta-regression, three-level and multivariate
  models, and robust variance estimation.
- **Sensitivity:** leave-one-out and cumulative analysis, influence diagnostics, Baujat and GOSH
  plots.
- **Publication bias:** Egger's and Begg's tests, trim-and-fill, fail-safe N, selection models,
  p-uniform, and Doi plots with the LFK index.
- **Plots:** forest, funnel, radial, L'Abbé, bubble, residual and Q-Q plots, among others, as
  Altair charts.
- **Results as data:** every result has a printed summary, an HTML view, a data frame and JSON,
  and the summaries convert to Great Tables tables.

## Learn more

- [Documentation](https://rich-iannone.github.io/glassdelta/): a user guide and the API
  reference.
- [Contributing](https://github.com/rich-iannone/glassdelta/blob/main/CONTRIBUTING.md): the
  tests and the docs build.
- [Changelog](https://rich-iannone.github.io/glassdelta/changelog.html): the notes of each
  release.

glassdelta is released under the [MIT license](https://github.com/rich-iannone/glassdelta/blob/main/LICENSE).
