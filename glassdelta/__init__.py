"""GlassDelta: meta-analysis in Python."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from glassdelta._effect_sizes import EffectSizeResult, effect_size
from glassdelta._models import (
    CumulativeResult,
    EggerResult,
    LooResult,
    MetaRegResult,
    MetaResult,
    SubgroupResult,
    cumulative,
    egger_test,
    loo,
    meta,
    metareg,
    subgroup,
)

try:
    __version__ = version("glassdelta")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.0.0"

__all__ = [
    "CumulativeResult",
    "EggerResult",
    "EffectSizeResult",
    "LooResult",
    "MetaRegResult",
    "MetaResult",
    "SubgroupResult",
    "cumulative",
    "effect_size",
    "egger_test",
    "loo",
    "meta",
    "metareg",
    "subgroup",
    "__version__",
]
