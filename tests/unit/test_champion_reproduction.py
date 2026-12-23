"""Verification gates; no training occurs in these tests."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location('reproduce_champion_a',
    Path(__file__).resolve().parents[2]/'scripts/reproduce_champion_a.py')
reproduction = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reproduction)


def test_prediction_gate_accepts_exact_and_roundoff():
    cached = pd.DataFrame({'case_id': [1, 2], 'y_true': [0, 1], 'y_score': [.1, .8]})
    report = reproduction.compare_predictions(np.array([1, 2]), np.array([0, 1]), np.array([.1, .8]), cached)
    assert report['exact_equal'] and report['max_absolute_error'] == 0
    assert reproduction.compare_predictions(np.array([1, 2]), np.array([0, 1]), np.array([.1+1e-13, .8]), cached)['max_absolute_error'] < 1e-12


@pytest.mark.parametrize('ids,targets,scores', [([2, 1], [0, 1], [.1, .8]),
    ([1, 2], [1, 0], [.1, .8]), ([1, 2], [0, 1], [.1, .81]),
    ([1, 2], [0, 1], [.1, np.nan])])
def test_prediction_gate_rejects_mismatch(ids, targets, scores):
    cached = pd.DataFrame({'case_id': [1, 2], 'y_true': [0, 1], 'y_score': [.1, .8]})
    with pytest.raises(ValueError):
        reproduction.compare_predictions(np.array(ids), np.array(targets), np.array(scores), cached)
