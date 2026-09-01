"""GlassDelta: meta-analysis in Python."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from glassdelta._effect_sizes import EffectSizeResult, effect_size
from glassdelta._render_gt import grouped_forest_plot
from glassdelta._models import (
    BaujatResult,
    BeggResult,
    CumulativeResult,
    EggerResult,
    InfluenceResult,
    LooResult,
    MetaRegResult,
    MetaResult,
    SubgroupResult,
    TrimFillResult,
    baujat,
    begg_test,
    cumulative,
    egger_test,
    influence,
    loo,
    meta,
    metareg,
    subgroup,
    trimfill,
)

try:
    __version__ = version("glassdelta")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.0.0"

__all__ = [
    "BaujatResult",
    "BeggResult",
    "CumulativeResult",
    "EggerResult",
    "EffectSizeResult",
    "InfluenceResult",
    "LooResult",
    "MetaRegResult",
    "MetaResult",
    "SubgroupResult",
    "TrimFillResult",
    "baujat",
    "begg_test",
    "cumulative",
    "effect_size",
    "egger_test",
    "grouped_forest_plot",
    "influence",
    "loo",
    "meta",
    "metareg",
    "subgroup",
    "trimfill",
    "__version__",
]
