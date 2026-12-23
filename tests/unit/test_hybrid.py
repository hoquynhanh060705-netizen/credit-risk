"""Hybrid boundary checks independent of the full research data."""
import ast
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from credit_risk.experiments.hybrid import (
    check_ids, check_isolation, combine, extract_embeddings, require_development_split,
)
from credit_risk.experiments.previous_set_model import PreviousDeepSets
from credit_risk.experiments.previous_set_data import NUMERIC, CATEGORICAL, BOOLEAN


def test_alignment_preserves_a_and_embedding_columns():
    a = np.array([[1, np.nan], [3, 4]], dtype=np.float32)
    embedding = np.arange(132, dtype=np.float32).reshape(2, 66)
    joined = combine(a, [10, 20], embedding, [10, 20])
    np.testing.assert_equal(joined[:, :2], a)
    np.testing.assert_array_equal(joined[:, 2:], embedding)


def test_shuffled_alignment_fails():
    with pytest.raises(ValueError, match='order'):
        combine(np.ones((2, 2)), [1, 2], np.zeros((2, 66)), [2, 1])


@pytest.mark.parametrize('ids', [[1, 1], [1, None], [1, np.nan]])
def test_invalid_keys_fail(ids):
    with pytest.raises(ValueError, match='case_id'):
        check_ids(ids)


@pytest.mark.parametrize('dimension', [65, 67])
def test_embedding_dimensions_fail(dimension):
    with pytest.raises(ValueError, match='dimensions'):
        combine(np.ones((2, 3)), [1, 2], np.zeros((2, dimension)), [1, 2])


@pytest.mark.parametrize('groups', [([1], [1], [3]), ([1], [2], [1]), ([1], [2], [2])])
def test_label_partition_overlap_fails(groups):
    with pytest.raises(ValueError, match='overlap'):
        check_isolation(*groups)


def test_disjoint_partitions_pass():
    check_isolation([1, 2], [3, 4], [5, 6])


def test_empty_partition_fails():
    with pytest.raises(ValueError, match='Empty'):
        check_isolation([], [1], [2])


def test_fixed_checkpoint_embedding_inference_is_deterministic(tmp_path):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    model = PreviousDeepSets([3]*(len(CATEGORICAL)+len(BOOLEAN)), dropout=0.1)
    data = dict(numeric=np.ones((3, len(NUMERIC)*2), dtype=np.float32),
                categorical=np.full((3, len(CATEGORICAL)+len(BOOLEAN)), 2, dtype=np.int32),
                counts=np.array([0, 1, 2]), offsets=np.array([0, 0, 1, 3]))
    expected = extract_embeddings(model, data, [0, 1, 2])
    torch.save(model.state_dict(), tmp_path/'encoder.pt')
    restored = PreviousDeepSets([3]*(len(CATEGORICAL)+len(BOOLEAN)), dropout=0.1)
    restored.load_state_dict(torch.load(tmp_path/'encoder.pt', weights_only=True))
    actual = extract_embeddings(restored, data, [0, 1, 2])
    np.testing.assert_array_equal(expected, actual)
    assert actual.shape == (3, 66)
    np.testing.assert_array_equal(actual[0], np.zeros(66))
    assert np.isfinite(actual).all()


@pytest.mark.parametrize('split', ['test', 'TEST', 'unknown'])
def test_development_rejects_test_and_unknown_splits(split):
    with pytest.raises(ValueError, match='TRAIN/VALIDATION'):
        require_development_split(split)


def test_driver_does_not_import_or_call_test_evaluator():
    root = Path(__file__).resolve().parents[2]
    tree = ast.parse((root/'scripts/nb17_hybrid_experiment.py').read_text())
    imports = [alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) for alias in node.names]
    assert 'evaluate_test_once' not in imports
    literals = [node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, str)]
    assert not any('test.parquet' in s or 'predictions_test' in s for s in literals)


def test_nb16_snapshot_interpretation_is_consistent():
    root = Path(__file__).resolve().parents[2]
    audit = json.loads((root/'artifacts/nb16_pit_audit.json').read_text(encoding='utf-8'))
    text = (root/'artifacts/nb16_pit_audit.md').read_text(encoding='utf-8')
    assert audit['decision'] == 'PROVIDER_AS_OF_SNAPSHOT_SUPPORTED'
    assert audit['chronology_status'] == 'EVENT_TIME_CHRONOLOGY_NOT_INDEPENDENTLY_RECONSTRUCTABLE'
    assert audit['diagnostic_classification'] == 'TRANSFORMED_DATE_ORDER_DIAGNOSTIC_ONLY'
    assert sum(x['records'] for x in audit['diagnostics'] if x['relation']=='STORED_AFTER') == 114076
    assert audit['temporal_rule_applied'] is None
    assert len(audit['mapping_24_aggregates']) == 24
    assert 'NOT evidence of look-ahead leakage' in text
