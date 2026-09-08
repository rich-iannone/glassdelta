import pandas as pd
import numpy as np
import pytest
from glassdelta._effect_sizes import EffectSizeResult, effect_size
from glassdelta._models import meta, puniform, PuniformResult
import glassdelta as gd

_BCG = pd.DataFrame(
    {
        "tpos": [4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27],
        "tneg": [119, 300, 228, 13536, 5036, 1361, 2537, 87886, 7470, 1699, 50448, 2493, 16886],
        "cpos": [11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29],
        "cneg": [128, 274, 209, 12619, 5761, 1079, 619, 87892, 7232, 1600, 27197, 2338, 17825],
    }
)


@pytest.fixture(scope="module")
def bcg_es():
    # Swap treatment/control so log OR is positive (OR_new = 1/OR_bcg > 1),
    # giving z_i > 0 and several studies exceeding the significance threshold.
    return effect_size(_BCG, measure="OR", ai="cpos", bi="cneg", ci="tpos", di="tneg")


@pytest.fixture(scope="module")
def bcg_meta(bcg_es):
    return meta(bcg_es)


class TestPuniform:
    def test_returns_puniform_result(self, bcg_es, bcg_meta):
        result = puniform(bcg_es, bcg_meta)
        assert isinstance(result, PuniformResult)

    def test_estimate_finite(self, bcg_es, bcg_meta):
        result = puniform(bcg_es, bcg_meta)
        assert np.isfinite(result.estimate)

    def test_ci_ordered(self, bcg_es, bcg_meta):
        result = puniform(bcg_es, bcg_meta)
        assert result.ci_low < result.estimate < result.ci_high

    def test_k_sig_positive(self, bcg_es, bcg_meta):
        result = puniform(bcg_es, bcg_meta)
        assert result.k_sig >= 1

    def test_k_sig_le_k(self, bcg_es, bcg_meta):
        result = puniform(bcg_es, bcg_meta)
        assert result.k_sig <= result.k

    def test_p_bias_in_unit_interval(self, bcg_es, bcg_meta):
        result = puniform(bcg_es, bcg_meta)
        assert 0.0 <= result.p_bias <= 1.0

    def test_alpha_stored(self, bcg_es, bcg_meta):
        result = puniform(bcg_es, bcg_meta, alpha=0.05)
        assert result.alpha == 0.05

    def test_repr_contains_adjusted(self, bcg_es, bcg_meta):
        result = puniform(bcg_es, bcg_meta)
        assert "adjusted" in repr(result)

    def test_repr_contains_p_bias(self, bcg_es, bcg_meta):
        result = puniform(bcg_es, bcg_meta)
        assert "bias" in repr(result)

    def test_repr_contains_unadjusted(self, bcg_es, bcg_meta):
        result = puniform(bcg_es, bcg_meta)
        assert "unadjusted" in repr(result)

    def test_method_on_meta_result(self, bcg_es, bcg_meta):
        result = bcg_meta.puniform(bcg_es)
        assert isinstance(result, PuniformResult)

    def test_raises_when_too_few_sig(self):
        yi = np.array([-2.0, -1.5, -1.0])
        vi = np.array([0.1, 0.1, 0.1])
        es = EffectSizeResult(yi=yi, vi=vi, measure="SMD")
        m = meta(es, method="FE")
        with pytest.raises(ValueError, match="significant studies"):
            puniform(es, m)

    def test_accessible_from_top_level(self, bcg_es, bcg_meta):
        result = gd.puniform(bcg_es, bcg_meta)
        assert isinstance(result, gd.PuniformResult)
