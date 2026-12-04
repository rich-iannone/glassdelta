# Contributing to glassdelta

Thanks for helping. Bug reports, questions and pull requests are all welcome on
[GitHub](https://github.com/rich-iannone/glassdelta). For a security problem, follow the
[security policy](https://github.com/rich-iannone/glassdelta/blob/main/SECURITY.md) instead of
opening a public issue.

## Reporting a bug

A good report has a short, self-contained example (data included), what you expected and what
you got, and the versions of glassdelta, Python and your data-frame library. If the result
disagrees with R, include the metafor call that gives the value you expected.

## Setting up

You need Python 3.10 or later and git.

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

CI runs the same checks on Python 3.10 to 3.14. It also runs the tests with the oldest dependency
versions that `pyproject.toml` allows, and a smoke test on installs that have only pandas, only
Polars or only PyArrow.

- **Style.** Ruff formats and lints, with a line length of 100 (`make lint`).
- **Types.** Pyright runs in strict mode (`make type-check`). The few relaxed rules are listed,
  with reasons, in `pyrightconfig.json`.
- **Tests.** `make test` runs the suite with a 98% coverage floor. `make test-unit` skips the slow
  and R-parity tests. Add tests for new code and for each bug you fix.
- **Changelog.** Add a line for user-visible changes under "Unreleased" in `CHANGELOG.md`.

## Conventions

- **Defaults match metafor.** Where glassdelta has a metafor equivalent, its defaults, warnings and
  results should match metafor's. If they can't, the docstring says how and why they differ.
- **Docstrings** use the numpy style, with single backticks for code. Examples are `{python}`
  cells, which run when the docs are built.
- **Random seeds** in defaults, examples and tests are 23.
- **Data frames.** Functions accept pandas, Polars and PyArrow frames (through Narwhals), and
  return tables in the library of their input. Don't import a frame library at the top level of a
  module: pandas, Polars and PyArrow are all optional.

## R parity

`tests/test_rparity.py` compares results with R. The fixtures in `tests/fixtures/` are made by
`tests/rparity/make_fixtures.R`, so the tests themselves do not need R. To add a case or refresh
the fixtures, install R with the metafor (5.2-1 or later), meta, metasens, puniform, robumeta,
clubSandwich and metapower packages, then run

```bash
Rscript tests/rparity/make_fixtures.R
```

from the repository root and commit the changed CSVs with the tests that use them.

The user guide's
[Validation against metafor](https://rich-iannone.github.io/glassdelta/user-guide/validation.html)
page (`user_guide/45-validation.qmd`) tabulates the cases, and `tests/test_validation_page.py`
checks that its table, and the totals there and in the README, match the tests. When you add or
remove cases, update the table and the totals.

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

The README is also the site's home page. `tests/test_readme.py` runs its example and checks the
values it quotes. If a change alters the forest plot, run `make readme-image` to redraw
`assets/readme-forest.png`.
