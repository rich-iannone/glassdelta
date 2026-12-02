# glassdelta

Meta-analysis in Python, checked value by value against R's metafor.

glassdelta computes effect sizes from study-level data, pools them under fixed or random effects,
and goes on to heterogeneity, moderators, sensitivity analysis and publication bias. Its defaults
and warnings follow metafor's, so a glassdelta analysis gives the numbers its R counterpart would.
Results come back as Altair charts, Great Tables tables and data frames in your own library
(pandas, Polars or PyArrow).

## Installation

glassdelta needs Python 3.10 or later. It is not on PyPI yet; until it is, install it from
GitHub:

```bash
pip install "glassdelta @ git+https://github.com/rich-iannone/glassdelta.git"
```

The data-frame libraries are optional extras: `pd` (pandas), `pl` (Polars) and `pa` (PyArrow).
The `save` extra adds PNG, SVG and PDF export for the plots, and `all` installs all four. Once
glassdelta is on PyPI:

```bash
pip install "glassdelta[all]"
```

## Example

Thirteen trials of the BCG vaccine against tuberculosis (Colditz et al., 1994; metafor's
`dat.bcg`), with the TB cases (`pos`) and non-cases (`neg`) in the vaccinated (`t`) and control
(`c`) groups:

```python
import pandas as pd
import glassdelta as gd

bcg = pd.DataFrame({
    "trial": ["Aronson 1948", "Ferguson & Simes 1949", "Rosenthal 1960", "Hart & Sutherland 1977",
              "Frimodt-Moller 1973", "Stein & Aronson 1953", "Vandiviere 1973", "TPT Madras 1980",
              "Coetzee & Berjak 1968", "Rosenthal 1961", "Comstock 1974", "Comstock & Webster 1969",
              "Comstock 1976"],
    "tpos": [4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27],
    "tneg": [119, 300, 228, 13536, 5036, 1361, 2537, 87886, 7470, 1699, 50448, 2493, 16886],
    "cpos": [11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29],
    "cneg": [128, 274, 209, 12619, 5761, 1079, 619, 87892, 7232, 1600, 27197, 2338, 17825],
})

es = gd.effect_size(bcg, measure="RR", ai="tpos", bi="tneg", ci="cpos", di="cneg", labels="trial")
m = gd.meta(es)  # random effects, with τ² by REML
m.forest()
```

![Forest plot of the 13 BCG trials](assets/readme-forest.png)

The pooled risk ratio is 0.489 (95% CI 0.344 to 0.696), with τ² = 0.313 and I² = 92.2%: the
values metafor's `rma(measure = "RR", ...)` gives for these data. `m.summary()` prints the rest
of the fit, and `m.to_dataframe()` returns it as a data frame.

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

## Validation

The tests compare glassdelta with R on about 1,750 fitted cases and 62,000 values, mostly from
metafor 5.2, and from meta, metasens, puniform, robumeta and clubSandwich where metafor has no
equivalent. Closed-form results agree to 1e-10, and iterative fits to between 1e-9 and 1e-6. The
R scripts that make the fixtures are in the repository, so the comparison can be rerun against
newer versions of the R packages.

## Learn more

- [Documentation](https://rich-iannone.github.io/glassdelta/): a user guide and the API
  reference.
- [Contributing](https://github.com/rich-iannone/glassdelta/blob/main/CONTRIBUTING.md): the
  tests, the R fixtures and the docs build.
- [Changelog](https://github.com/rich-iannone/glassdelta/blob/main/CHANGELOG.md).

glassdelta is released under the [MIT license](https://github.com/rich-iannone/glassdelta/blob/main/LICENSE).
