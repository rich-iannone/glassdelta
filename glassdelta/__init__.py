"""GlassDelta: meta-analysis in Python."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from glassdelta._effect_sizes import EffectSizeResult, effect_size
from glassdelta._models import (
    BaujatResult,
    BeggResult,
    CumulativeResult,
    DoiResult,
    EggerResult,
    GoshResult,
    InfluenceResult,
    LooResult,
    MetaRegResult,
    MetaResult,
    SubgroupResult,
    TrimFillResult,
    baujat,
    begg_test,
    cumulative,
    doi,
    egger_test,
    gosh,
    influence,
    loo,
    meta,
    metareg,
    subgroup,
    trimfill,
)
from glassdelta._render_gt import (
    cumulative_forest_plot,
    doi_plot,
    gosh_plot,
    grouped_forest_plot,
    labbe_plot,
    loo_forest_plot,
    radial_plot,
)

try:
    __version__ = version("glassdelta")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.0.0"

__all__ = [
    "BaujatResult",
    "BeggResult",
    "CumulativeResult",
    "DoiResult",
    "EggerResult",
    "EffectSizeResult",
    "GoshResult",
    "InfluenceResult",
    "LooResult",
    "MetaRegResult",
    "MetaResult",
    "SubgroupResult",
    "TrimFillResult",
    "baujat",
    "begg_test",
    "cumulative",
    "cumulative_forest_plot",
    "doi",
    "doi_plot",
    "effect_size",
    "egger_test",
    "gosh",
    "gosh_plot",
    "grouped_forest_plot",
    "labbe_plot",
    "loo_forest_plot",
    "radial_plot",
    "influence",
    "loo",
    "meta",
    "metareg",
    "subgroup",
    "trimfill",
    "__version__",
]
