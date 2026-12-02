# Security policy

## Supported versions

Security fixes go into the latest release only. glassdelta has not had a release yet; until it
does, fixes go into the `main` branch.

## Reporting a vulnerability

Please don't report a vulnerability in a public issue. Report it privately, either through
GitHub's private vulnerability reporting (the **Report a vulnerability** button under the
repository's **Security** tab) or by email to riannone@me.com.

Include a description of the problem, the steps or code that reproduce it, the versions of
glassdelta and Python you used, and what an attacker could do with it.

You should get a reply within a week. Once the problem is confirmed, a fix is released as soon as
it is ready, and the advisory credits you unless you'd rather it didn't.

## Scope

glassdelta computes on the data it is given and makes no network requests of its own. Reports
about its dependencies (NumPy, SciPy, Narwhals, Altair, Great Tables and the data-frame libraries)
should go to those projects, unless glassdelta uses them in a way that makes the problem worse.
