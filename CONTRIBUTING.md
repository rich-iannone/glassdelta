# Contributing to glassdelta

Thanks for helping. Bug reports, questions and pull requests are all welcome on
[GitHub](https://github.com/rich-iannone/glassdelta). For a security problem, follow the
[security policy](https://github.com/rich-iannone/glassdelta/blob/main/SECURITY.md) instead of
opening a public issue. Everyone taking part is expected to follow the
[code of conduct](https://github.com/rich-iannone/glassdelta/blob/main/.github/CODE_OF_CONDUCT.md).

## Reporting a bug

A good report has a short, self-contained example (data included), what you expected and what
you got, and the versions of glassdelta, Python and your data-frame library. If the result
disagrees with another package, include the call that gives the value you expected.

## Setting up

You need Python 3.11 or later and git.

```bash
git clone https://github.com/rich-iannone/glassdelta.git
cd glassdelta
python -m venv .venv
make install   # pip install -e ".[dev]", plus the pre-commit hook
```

The Makefile runs everything with `.venv/bin/python`. Run `make help` to list the targets. The
pre-commit hook runs ruff, pyright and the whitespace checks on each commit.

## Before opening a pull request

```bash
make check   # ruff (with fixes), pyright, and the test suite
```

CI runs the same checks on Python 3.11 to 3.14. It also runs the tests with the oldest dependency
versions that `pyproject.toml` allows, and a smoke test on installs that have only pandas, only
Polars or only PyArrow.

- **Style.** Ruff formats and lints, with a line length of 100 (`make lint`).
- **Types.** Pyright runs in strict mode (`make type-check`). The few relaxed rules are listed,
  with reasons, in `pyrightconfig.json`.
- **Tests.** `make test` runs the suite with a 98% coverage floor. `make test-unit` skips the slow
  and R-parity tests. Add tests for new code and for each bug you fix.
- **Changelog.** Describe user-visible changes in the pull request. The notes of each GitHub
  release are written from them, and the docs site shows those notes as its changelog page.

## Conventions

- **Defaults match metafor.** Where glassdelta has a metafor equivalent, its defaults, warnings and
  results should match metafor's. If they can't, the docstring says how and why they differ.
- **Docstrings** use the numpy style, with single backticks for code. Examples are `{python}`
  cells, which run when the docs are built.
- **Random seeds** in defaults, examples and tests are 23.
- **Data frames.** Functions accept pandas, Polars and PyArrow frames (through Narwhals), and
  return tables in the library of their input. Don't import a frame library at the top level of a
  module: pandas, Polars and PyArrow are all optional.

## Testing against R

R's meta-analysis packages are mature and well checked, so the test suite compares glassdelta
with them: 1,764 cases, and about 68,000 values, against what R gives for the same data and
settings. Most come from metafor 5.2-1. Where metafor has no equivalent, the reference is another
R package (meta, metasens, puniform, robumeta, clubSandwich or metapower), or a short R
computation built on metafor.

### How the comparison works

`tests/rparity/make_fixtures.R` fits each case in R and writes the results to CSV files (the
fixtures) in `tests/fixtures/`. `tests/test_rparity.py` fits the same cases with glassdelta and
compares every value with the fixture, so the tests themselves do not need R.

The R fits use tight convergence settings (a τ² change of 10⁻¹², rather than metafor's default
10⁻⁵), so the fixtures hold the solution itself rather than wherever metafor's default stopping
rule left off. A value passes if it is within the tolerance of R's, as an absolute or a relative
difference. Closed-form results (effect sizes, Mantel-Haenszel pooling, fail-safe N, robust
variance estimation, and others) agree to 10⁻¹⁰, and iterative ones to 10⁻⁹, except where the
R reference itself is less precise than that:

- metafor fits selection models with `optim()`, whose estimates and finite-difference standard
  errors are good to about 10⁻⁸, and which can only approach a boundary (τ² = 0, or a weight of
  0), so these agree to 10⁻⁷, or 10⁻⁶ at a boundary;
- puniform reads the Irwin-Hall quantiles of its CI from a table rounded to 8 digits, where
  glassdelta computes them exactly, so those CIs agree to 10⁻⁷;
- for three-level and multivariate models, metafor's `nlminb()` stops short of the optimum (its
  own optimizers disagree at about 10⁻⁷), so the estimates agree to 10⁻⁶. The tests also check
  that glassdelta's log-likelihood equals metafor's at metafor's estimates (to 10⁻¹⁰), and that
  glassdelta's optimum is at least as high.

### The cases

Each row is a group of cases: datasets (including edge cases such as zero cells and τ² = 0),
estimators, and options such as Hartung-Knapp and the confidence level.

| Analysis | glassdelta | R reference | Cases | Agreement |
|---|---|---|--:|--:|
| Effect sizes | `effect_size()` | `metafor::escalc()` | 35 | 10⁻¹⁰ |
| Bundled data | `dat_bcg()` | `metafor::dat.bcg` | 1 | exact |
| Pooling | `meta()` | `metafor::rma()` | 160 | 10⁻⁹ |
| τ² estimators | `meta()`, `metareg()` | `metafor::rma()`, with and without moderators | 96 | 10⁻⁹ |
| CIs for τ² and I² | `meta()` | `metafor::confint()` | 9 | 10⁻⁹ |
| Missing values | `meta()`, `meta_mh()`, `egger_test()`, `begg_test()` | metafor, which omits incomplete studies with a warning | 12 | 10⁻⁹ |
| Mantel-Haenszel | `meta_mh()` | `metafor::rma.mh()` | 60 | 10⁻¹⁰ |
| L'Abbé plot | `labbe_plot()` | `metafor::labbe()` | 52 | 10⁻⁹ |
| Profile-likelihood CI | `profile_ci()` | an R implementation, anchored at `metafor::rma(method = "ML")` | 32 | 10⁻⁹ |
| Equivalence tests | `equiv_test()` | `metafor::rma()`: the CI at level 1 − 2α, and one-sided tests | 192 | 10⁻⁹ |
| Power | `meta_power()` | `metapower::compute_power()`, and R's `pt()` for Hartung-Knapp | 52 | 10⁻¹⁰ |
| Subgroups | `subgroup()` | `metafor::rma()` of the subgroup estimates, and meta's subgroup analysis | 88 | 10⁻⁹ |
| Meta-regression | `metareg()`, `residual_plot()`, `qq_plot()` | `metafor::rma(mods = )`, `rstandard()` and `qqnorm()` | 190 | 10⁻⁹ |
| Leave-one-out | `loo()` | `metafor::leave1out()` | 80 | 10⁻⁹ |
| GOSH | `gosh()` | `metafor::gosh()` | 12 | 10⁻⁹ |
| Influence diagnostics | `influence()` | `metafor::influence()` | 72 | 10⁻⁹ |
| Cumulative meta-analysis | `cumulative()` | `metafor::cumul()` | 160 | 10⁻⁹ |
| Egger's test | `egger_test()` | `metafor::regtest()` | 105 | 10⁻⁹ |
| Begg's test | `begg_test()` | `metafor::ranktest()` | 11 | 10⁻¹⁰ |
| Trim-and-fill | `trimfill()` | `metafor::trimfill()` | 189 | 10⁻⁹ |
| LFK index | `doi()` | `metasens::lfkindex()` | 10 | 10⁻¹⁰ |
| Fail-safe N | `failsafe()` | `metafor::fsn()` | 72 | 10⁻¹⁰ |
| Selection models | `selection_model()` | `metafor::selmodel(type = "stepfun")` | 16 | 10⁻⁷ |
| p-uniform | `puniform()` | `puniform::puniform()` | 28 | 10⁻⁷ |
| Three-level models | `meta3()` | `metafor::rma.mv()` | 8 | 10⁻⁶ |
| Multivariate models | `mvmeta()` | `metafor::rma.mv(struct = "UN")` | 8 | 10⁻⁶ |
| Robust variance estimation | `rve()` | `robumeta::robu()`, and clubSandwich for small samples | 14 | 10⁻¹⁰ |

The fixtures were made with metafor 5.2-1, meta 7.0-0, metasens 1.5-2, puniform 0.2.7,
robumeta 2.1, clubSandwich 0.5.10 and metapower 0.2.2.

Four references are computed in R rather than read from one function:

- **Equivalence tests.** Two one-sided tests (TOST) reject at level α exactly when the
  1 − 2α CI lies within the bounds. The fixtures hold `rma()`'s CI at level 1 − 2α, and
  one-sided p-values from its z or t statistic, checked against `rma()`'s own test of the
  effects shifted by each bound.
- **Profile-likelihood CI for μ.** metafor has none. The reference is an R implementation of
  Hardy and Thompson's (1996) method, whose maximum reproduces `rma(method = "ML")`'s
  estimate and `logLik()`. For fixed effects the profile CI is the Wald CI of
  `rma(method = "FE")`.
- **Subgroups.** With a separate τ² in each subgroup, metafor's recommended test of subgroup
  differences is the Wald test of a fixed-effects meta-regression of the subgroup estimates on
  the subgroup. It is also meta's default (`tau.common = FALSE`), and the random-effects cases
  are checked against meta too.
- **Power.** metapower's `mpower()` takes an effect size and sample sizes rather than a
  variance, so the fixtures call its `compute_power()`. The Hartung-Knapp power is the
  noncentral t on k − 1 degrees of freedom, from R's `pt()`.

### Running and remaking the comparison

The comparison is part of the test suite, and `python -m pytest -m rparity` runs it on its own.
To add a case or refresh the fixtures, install R with the metafor (5.2-1 or later), meta,
metasens, puniform, robumeta, clubSandwich and metapower packages, then run

```bash
Rscript tests/rparity/make_fixtures.R
```

from the repository root and commit the changed CSVs with the tests that use them.
`tests/test_rparity_table.py` checks that the table above and its totals match the tests, so
when you add or remove cases, update them too. The user guide's "Coming from metafor" page
(`user_guide/89-from-metafor.qmd`) lists where glassdelta and metafor differ by design.

## Plot snapshots

`tests/test_snapshots.py` compares each plot's Vega-Lite spec with a file in
`tests/snapshots/plots/`. When a change to a plot is intended, update the snapshots and review the
diff:

```bash
.venv/bin/python -m pytest tests/test_snapshots.py --snapshot-update
```

## Documentation

The site is built with [Great Docs](https://posit-dev.github.io/great-docs/) and Quarto. The user
guide is in `user_guide/`, and the reference pages come from the docstrings. `great-docs.yml`
sorts the reference into sections and gives the sidebar its icons; a new public name goes in
exactly one section, and a new guide page (or section) needs an icon.
`tests/test_docs_config.py` checks both.

```bash
.venv/bin/python -m pip install -e ".[docs]"   # once
make docs                                      # build the site into great-docs/_site
make docs-preview                              # preview it locally
```

The executed pages are cached in `_freeze/`, which is committed. A page runs again only when its
source changes. If a code change alters a page's output, delete that page's directory under
`_freeze/` (for example, `_freeze/user-guide/subgroup`), rebuild, and commit the new cache.

The site's home page is `index.qmd`, and `tests/test_homepage.py` checks its numbers and links.
`tests/test_readme.py` runs the README's examples and checks the values and outputs it quotes.
The README's animated figures are SVGs drawn by `assets/readme/make_graphics.py` from
glassdelta's own results, and the test checks that they are current: if a change alters what
they show, run `make readme-graphics` to redraw them. If it alters the forest plot, run
`make readme-image` to redraw `assets/readme-forest.png`.
