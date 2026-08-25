"""GlassDelta: meta-analysis in Python."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from glassdelta._effect_sizes import EffectSizeResult, effect_size
from glassdelta._models import EggerResult, MetaResult, egger_test, meta

try:
    __version__ = version("glassdelta")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.0.0"

__all__ = [
    "EggerResult",
    "EffectSizeResult",
    "MetaResult",
    "effect_size",
    "egger_test",
    "meta",
    "__version__",
]
