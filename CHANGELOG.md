# Changelog

All notable changes to glassdelta are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Before 1.0, a minor version may
change the API.

## Unreleased

The first release. Defaults, warnings and results follow R's metafor, and the test suite checks
them against metafor (and against meta, metasens, puniform and robumeta where metafor has no
equivalent).

### Added

- **Effect sizes:** `effect_size()` for 2×2 tables (OR, RR, RD and Peto's OR), raw and
  standardized mean differences, standardized mean changes, ratios of means, variability and CV
  ratios, single means, correlations, proportions (including the Freeman-Tukey transform),
  incidence rates and rate ratios, and precomputed `yi`/`vi`. The measure codes (`"PR"`,
  `"IRLN"`, …) and column arguments (`m1i`, `sd1i`, `ai`, `xi`, …) are those of metafor's
  `escalc()`.
- **Pooling:** `meta()` with fixed (common) and random effects, the DL, REML, ML, PM, EB and SJ
  τ² estimators, the Hartung-Knapp adjustment, prediction intervals, and Q-profile CIs for τ²
  and I²; `meta_mh()` (Mantel-Haenszel); `profile_ci()`; `equiv_test()`;
  `meta_power()`.
- **Moderators and structure:** `subgroup()`, `metareg()` (meta-regression with categorical and
  continuous moderators), `meta3()` (three-level models), `mvmeta()` (multivariate models) and
  `rve()` (robust variance estimation).
- **Sensitivity and influence:** `loo()`, `cumulative()`, `influence()`, `baujat()` and `gosh()`.
- **Publication bias:** `egger_test()`, `begg_test()`, `trimfill()`, `failsafe()`,
  `selection_model()`, `puniform()` and `doi()` (with the LFK index). The two tests take effect
  sizes or, as metafor's `regtest()` and `ranktest()` do, a fitted model.
- **Plots** (Altair): forest, grouped and subgroup forest, cumulative, leave-one-out, funnel
  (optionally contour-enhanced), trim-and-fill funnel, radial, L'Abbé, Baujat, influence, GOSH,
  Doi and bubble plots, and residual and Q-Q plots of metafor's standardized residuals (the Q-Q
  plot with a simulated envelope). The forest-type plots draw ratios on a log axis, as metafor's `atransf=exp` does.
  PNG, SVG and PDF export needs the `save` extra.
- **Tables:** every result has `summary()`, `to_dataframe()`, `to_json()` and an HTML repr;
  `summary_table()` and `to_gt()` give a Great Tables table. Summaries and most plots show
  estimates back-transformed by default, as metafor's `transf=` would: exponentiated for the
  log-scale measures, and as proportions (`PLO`, `PFT`) or correlations (`ZCOR`).
- **Data frames:** pandas, Polars and PyArrow input (and lazy frames, which are collected),
  through Narwhals. Tables come back in the input's library. None of the three is required; the
  `pd`, `pl` and `pa` extras install them.
- **Documentation:** a user guide, with a page for readers coming from metafor and a page that
  publishes the comparison with R; an API reference that cites the method behind each function.
- **Datasets:** `dat_bcg()`, metafor's `dat.bcg` (the BCG vaccine trials), as a data frame in
  any of the three libraries.
- Requires Python 3.10 or later, NumPy 1.24, SciPy 1.14, Narwhals 2.0, Altair 6 and Great Tables
  0.23.
