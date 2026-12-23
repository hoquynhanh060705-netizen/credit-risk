"""Adversarial copies use only independent temporary fixtures, never project payloads."""
import json
from pathlib import Path

import pytest

from credit_risk.common.migration import MigrationEngine, compute_sha256


def fixture(tmp_path):
    source = tmp_path / 'source'
    source.write_bytes(b'first')
    root = tmp_path / 'destination'
    root.mkdir()
    dest = root / 'payload'
    mapping = {'one': dict(source_abs=str(source), dest_abs=str(dest), size=5, sha256=compute_sha256(source))}
    return root, source, dest, mapping


def test_duplicate_destinations_fail_before_copy(tmp_path):
    root, source, dest, mapping = fixture(tmp_path)
    second = tmp_path / 'second'; second.write_bytes(b'second')
    mapping['two'] = dict(source_abs=str(second), dest_abs=str(dest), size=6, sha256=compute_sha256(second))
    with pytest.raises(ValueError, match='Duplicate'):
        MigrationEngine(mapping, root).execute()
    assert not dest.exists()
    assert not list(root.rglob('_SUCCESS'))
    assert json.loads(next(root.rglob('journal.json')).read_text())['status'] == 'FAILED'


def test_destination_appearing_after_preflight_is_never_overwritten(tmp_path):
    root, source, dest, mapping = fixture(tmp_path)
    class LateDestination(MigrationEngine):
        def preflight_check(self):
            plan = super().preflight_check()
            dest.write_bytes(b'concurrent')
            return plan
    with pytest.raises(FileExistsError):
        LateDestination(mapping, root).execute()
    assert dest.read_bytes() == b'concurrent'
    assert not list(root.rglob('_SUCCESS'))
    assert not list(root.glob('*.tmp.*'))


@pytest.mark.parametrize('scenario', ['missing_hash', 'source_changed', 'outside_root', 'same_path'])
def test_invalid_mapping_never_publishes(tmp_path, scenario):
    root, source, dest, mapping = fixture(tmp_path)
    if scenario == 'missing_hash': mapping['one'].pop('sha256')
    elif scenario == 'source_changed': source.write_bytes(b'other')
    elif scenario == 'outside_root': mapping['one']['dest_abs'] = str(tmp_path / 'outside')
    else: mapping['one']['dest_abs'] = str(source)
    with pytest.raises(ValueError):
        MigrationEngine(mapping, root).execute()
    assert not dest.exists() and not (tmp_path / 'outside').exists()
    assert not list(root.rglob('_SUCCESS'))


def test_failed_rerun_cannot_reuse_prior_success_and_preserves_payload(tmp_path):
    root, source, dest, mapping = fixture(tmp_path)
    first = MigrationEngine(mapping, root).execute()
    marker = Path(first['success_marker']); locked = marker.read_bytes()
    source.write_bytes(b'other')
    with pytest.raises(ValueError, match='Source'):
        MigrationEngine(mapping, root).execute()
    assert marker.read_bytes() == locked and dest.read_bytes() == b'first'
    journals = [json.loads(p.read_text()) for p in root.rglob('journal.json')]
    assert sorted(j['status'] for j in journals) == ['FAILED', 'SUCCESS']
    assert len(list(root.rglob('_SUCCESS'))) == 1
    successful = next(j for j in journals if j['status'] == 'SUCCESS')
    assert successful['entries'][0]['status'] == 'COPIED_VERIFIED'


def test_dry_run_creates_no_files(tmp_path):
    root, source, dest, mapping = fixture(tmp_path)
    result = MigrationEngine(mapping, root, dry_run=True).execute()
    assert result['pending_copy_count'] == 1 and list(root.iterdir()) == []


def test_existing_lock_blocks_second_writer(tmp_path):
    root, source, dest, mapping = fixture(tmp_path)
    lock = root / '.migration.lock'; lock.write_text('owner')
    with pytest.raises(FileExistsError):
        MigrationEngine(mapping, root).execute()
    assert lock.read_text() == 'owner' and not dest.exists()
