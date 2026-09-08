"""Tests for the Vevea-Hedges step-function selection model."""

from __future__ import annotations

import pandas as pd
import pytest

import glassdelta as gd


@pytest.fixture(scope="module")
def bcg_es():
    bcg = pd.DataFrame(
        {
            "tpos": [4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27],
            "tneg": [119, 300, 228, 13536, 5036, 1361, 2537, 87886, 7470, 1699, 50448, 2493, 16886],
            "cpos": [11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29],
            "cneg": [128, 274, 209, 12619, 5761, 1079, 619, 87892, 7232, 1600, 27197, 2338, 17825],
        }
    )
    return gd.effect_size(bcg, measure="OR", ai="tpos", bi="tneg", ci="cpos", di="cneg")


@pytest.fixture(scope="module")
def bcg_meta(bcg_es):
    return gd.meta(bcg_es)


@pytest.fixture(scope="module")
def sel_result(bcg_es, bcg_meta):
    return gd.selection_model(bcg_es, bcg_meta)


class TestSelectionModel:
    def test_returns_selection_result(self, sel_result):
        assert isinstance(sel_result, gd.SelectionResult)

    def test_k_correct(self, sel_result, bcg_es):
        assert sel_result.k == bcg_es.k

    def test_weights_length_matches_cuts(self, sel_result):
        assert len(sel_result.weights) == len(sel_result.cuts)

    def test_first_weight_is_one(self, sel_result):
        assert sel_result.weights[0] == pytest.approx(1.0)

    def test_estimate_finite(self, sel_result):
        import math

        assert math.isfinite(sel_result.estimate)

    def test_ci_ordered(self, sel_result):
        assert sel_result.ci_low < sel_result.estimate < sel_result.ci_high

    def test_tau2_nonneg(self, sel_result):
        assert sel_result.tau2 >= 0.0

    def test_cuts_stored(self, sel_result):
        assert sel_result.cuts == (0.005, 0.01, 0.05, 0.10, 0.25, 0.50, 1.00)

    def test_repr_contains_adjusted(self, sel_result):
        assert "adjusted" in repr(sel_result)

    def test_repr_contains_weights(self, sel_result):
        assert "weights" in repr(sel_result)

    def test_method_on_meta_result(self, bcg_es, bcg_meta):
        result = bcg_meta.selection_model(bcg_es)
        assert isinstance(result, gd.SelectionResult)

    def test_accessible_from_top_level(self):
        assert hasattr(gd, "selection_model")
        assert hasattr(gd, "SelectionResult")
