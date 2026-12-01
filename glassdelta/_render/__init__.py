"""Altair renderers for the plots, and `summary_table()`."""

from __future__ import annotations

from glassdelta._render._diagnostics import baujat_plot, gosh_plot, influence_plot, labbe_plot
from glassdelta._render._forest import (
    cumulative_forest_plot,
    cumulative_plot,
    forest_plot,
    grouped_forest_plot,
    loo_forest_plot,
    loo_plot,
    subgroup_plot,
)
from glassdelta._render._funnel import doi_plot, funnel_plot, radial_plot, trimfill_plot
from glassdelta._render._metareg import bubble_plot, metareg_plot, qq_plot, residual_plot
from glassdelta._render._tables import summary_table

__all__ = [
    "baujat_plot",
    "bubble_plot",
    "cumulative_forest_plot",
    "cumulative_plot",
    "doi_plot",
    "forest_plot",
    "funnel_plot",
    "gosh_plot",
    "grouped_forest_plot",
    "influence_plot",
    "labbe_plot",
    "loo_forest_plot",
    "loo_plot",
    "metareg_plot",
    "qq_plot",
    "radial_plot",
    "residual_plot",
    "subgroup_plot",
    "summary_table",
    "trimfill_plot",
]
