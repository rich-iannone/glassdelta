"""GlassDelta: meta-analysis in Python."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from glassdelta._effect_sizes import EffectSizeResult, effect_size
from glassdelta._models import (
    BaujatResult,
    CumulativeResult,
    EggerResult,
    InfluenceResult,
    LooResult,
    MetaRegResult,
    MetaResult,
    SubgroupResult,
    TrimFillResult,
    baujat,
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
    "cumulative",
    "effect_size",
    "egger_test",
    "influence",
    "loo",
    "meta",
    "metareg",
    "subgroup",
    "trimfill",
    "__version__",
]
