"""Independent Bronze acceptance contract, frozen 2026-10-31.

Only synthetic TRAIN fixtures; no real landing/Bronze/Champion access.
Scopes expressed through the existing ingest_batch(table_filter=...) API:
SINGLE_TABLE: logical table string, all expected TRAIN partitions of that table.
EXPLICIT_BATCH: list of exact destination filenames, every declared file required;
                unrelated files must not be ingested and need not be present.
FULL_DATASET: no filter, all 32 TRAIN partitions across 17 tables required here.
The source split of this fixture dataset is TRAIN, not an internal temporal split.
This suite does not authorize real TEST ingestion or certify TEST completeness.
Missing requested inventory must reject publication, never SUCCESS or _SUCCESS.
Implementation may return FAILED/PARTIAL or raise IngestionError/ValueError.
No xfail: failing assertions are the frozen acceptance gate.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from credit_risk.common.storage import StorageResolver
from credit_risk.ingestion.pipeline import BronzeIngestionPipeline, IngestionError
from credit_risk.ingestion.validation import compute_file_sha256
from credit_risk.ingestion.verification import CommitState, verify_bronze_commit


# Independent expected inventory: do not import the implementation's catalog.
TRAIN = {
    'base': ['train_base.parquet'],
    'static_0': ['train_static_0_0.parquet', 'train_static_0_1.parquet'],
    'static_cb_0': ['train_static_cb_0.parquet'],
    'applprev_1': ['train_applprev_1_0.parquet', 'train_applprev_1_1.parquet'],
    'applprev_2': ['train_applprev_2.parquet'],
    'credit_bureau_a_1': [f'train_credit_bureau_a_1_{i}.parquet' for i in range(4)],
    'credit_bureau_a_2': [f'train_credit_bureau_a_2_{i}.parquet' for i in range(11)],
    'credit_bureau_b_1': ['train_credit_bureau_b_1.parquet'],
    'credit_bureau_b_2': ['train_credit_bureau_b_2.parquet'],
    'deposit_1': ['train_deposit_1.parquet'],
    'debitcard_1': ['train_debitcard_1.parquet'],
    'other_1': ['train_other_1.parquet'],
    'person_1': ['train_person_1.parquet'],
    'person_2': ['train_person_2.parquet'],
    'tax_registry_a_1': ['train_tax_registry_a_1.parquet'],
    'tax_registry_b_1': ['train_tax_registry_b_1.parquet'],
    'tax_registry_c_1': ['train_tax_registry_c_1.parquet'],
}
ALL_TRAIN = [name for names in TRAIN.values() for name in names]


@pytest.fixture
def pipeline(tmp_path):
    root = tmp_path / 'isolated_storage'
    root.mkdir()
    # Independent config prevents global resolver/config overrides from routing writes.
    config = tmp_path / 'storage.json'
    config.write_text(json.dumps({'storage': {}, 'layers': {
        'landing': '00_landing/home_credit_2024',
        'bronze': '01_bronze/home_credit_2024',
        'metadata_manifests': '06_metadata/manifests',
        'runtime_temp': '07_runtime/temp',
    }}), encoding='utf-8')
    p = BronzeIngestionPipeline(resolver=StorageResolver(config, root))
    p.landing_dir.mkdir(parents=True)
    for path in (p.landing_dir, p.bronze_dir, p.metadata_dir, p.temp_dir):
        assert path.resolve().is_relative_to(root.resolve())
    return p


def write_source(pipeline, name='train_base.parquet', data=None):
    if data is None:
        table = next(table for table, names in TRAIN.items() if name in names)
        data = {'case_id': [1]}
        if table == 'base':
            data.update(target=[0], date_decision=['2019-01-01'])
        if table.endswith(('_1', '_2')):
            data['num_group1'] = [0]
        if table.endswith('_2'):
            data['num_group2'] = [0]
    path = pipeline.landing_dir / name
    pq.write_table(pa.table(data), path)
    return path


def commit_base(pipeline):
    write_source(pipeline)
    result = pipeline.ingest_batch('frozen', table_filter=['train_base.parquet'])
    assert result.status == 'SUCCESS'
    return Path(result.manifest_path)


def state(pipeline):
    return verify_bronze_commit(pipeline.metadata_dir / 'frozen',
                                bronze_dir=pipeline.bronze_dir).state


def expect_rejection(pipeline, action):
    try:
        result = action()
    except (IngestionError, ValueError):
        pass
    else:
        assert result.status in ('FAILED', 'PARTIAL'), 'Invalid batch must be rejected'
    assert not (pipeline.metadata_dir / 'frozen' / '_SUCCESS').exists()


def test_h01_list_does_not_certify_corrupt_payload(pipeline):
    commit_base(pipeline)
    (pipeline.bronze_dir / 'train_base.parquet').write_bytes(b'corrupt fixture')
    assert state(pipeline) == CommitState.CORRUPTED
    listed = pipeline.list_batches()[0]
    assert listed['is_committed'] is False, 'Listing must not certify unverified payload'
    assert listed['commit_state'] in ('CORRUPTED', 'NOT_VERIFIED')


def test_h01_retry_rejects_tampered_manifest_without_resealing(pipeline):
    manifest = commit_base(pipeline)
    data = json.loads(manifest.read_text(encoding='utf-8'))
    record = data['files']['train_base.parquet']
    record['row_count'] = 999
    record['schema_fingerprint'] = 'wrong-fingerprint'
    manifest.write_text(json.dumps(data), encoding='utf-8')
    marker = manifest.parent / '_SUCCESS'
    before = (manifest.read_bytes(), marker.read_bytes())
    assert state(pipeline) == CommitState.CORRUPTED
    try:
        result = pipeline.retry_batch('frozen')
    except (IngestionError, ValueError):
        pass
    else:
        assert result.status not in ('SUCCESS', 'DRY_RUN'), 'Do not trust corrupted lineage'
    assert (manifest.read_bytes(), marker.read_bytes()) == before
    assert state(pipeline) == CommitState.CORRUPTED


def test_h01_verifier_checks_metadata_against_payload(pipeline):
    """A matching JSON hash alone cannot certify wrong row count/schema/identity."""
    manifest = commit_base(pipeline)
    data = json.loads(manifest.read_text(encoding='utf-8'))
    data['files']['train_base.parquet']['row_count'] = 999
    data['files']['train_base.parquet']['schema_fingerprint'] = 'wrong'
    manifest.write_text(json.dumps(data), encoding='utf-8')
    marker = manifest.parent / '_SUCCESS'
    marker_data = json.loads(marker.read_text(encoding='utf-8'))
    marker_data['manifest_sha256'] = compute_file_sha256(manifest)
    marker.write_text(json.dumps(marker_data), encoding='utf-8')
    assert state(pipeline) == CommitState.CORRUPTED


def test_h02_racing_writer_cannot_be_overwritten(pipeline, monkeypatch):
    """Deterministic interleaving: another writer wins after existence check."""
    import credit_risk.ingestion.pipeline as module
    write_source(pipeline)
    canonical = pipeline.bronze_dir / 'train_base.parquet'
    other = pipeline.landing_dir / 'other_writer.bin'
    pq.write_table(pa.table({'case_id': [999], 'target': [1],
                            'date_decision': ['2019-01-02']}), other)
    other_bytes = other.read_bytes()
    original_copy = module.shutil.copy2
    injected = []

    def interleave(src, dst, *args, **kwargs):
        if Path(src).name == canonical.name and Path(dst).parent == canonical.parent:
            assert not canonical.exists()
            canonical.write_bytes(other_bytes)
            injected.append(True)
        return original_copy(src, dst, *args, **kwargs)

    monkeypatch.setattr(module.shutil, 'copy2', interleave)
    try:
        result = pipeline.ingest_batch('frozen', table_filter=[canonical.name])
    except (IngestionError, ValueError, FileExistsError):
        result = None
    assert injected, 'Race injection must execute; adapt hook if publication changes'
    assert canonical.read_bytes() == other_bytes, 'Concurrent canonical bytes must survive'
    assert result is None or result.status in ('FAILED', 'PARTIAL')
    assert not (pipeline.metadata_dir / 'frozen' / '_SUCCESS').exists()


SCOPE_CASES = [
    ('SINGLE_TABLE', 'static_0', TRAIN['static_0']),
    ('EXPLICIT_BATCH', ['train_base.parquet', 'train_person_2.parquet'],
     ['train_base.parquet', 'train_person_2.parquet']),
    ('FULL_DATASET', None, ALL_TRAIN),
]


@pytest.mark.parametrize('scope,selector,expected', SCOPE_CASES,
                         ids=[case[0] for case in SCOPE_CASES])
def test_h05_missing_requested_partition_rejects_commit(pipeline, scope, selector, expected):
    for name in expected[:-1]:
        write_source(pipeline, name)
    expect_rejection(pipeline, lambda: pipeline.ingest_batch('frozen', table_filter=selector))


@pytest.mark.parametrize('scope,selector,expected', SCOPE_CASES,
                         ids=[case[0] for case in SCOPE_CASES])
def test_h05_complete_scope_accepts_exact_inventory(pipeline, scope, selector, expected):
    for name in expected:
        write_source(pipeline, name)
    if scope != 'FULL_DATASET':
        # An unrelated corrupt input must not contaminate explicitly scoped ingestion.
        (pipeline.landing_dir / 'train_deposit_1.parquet').write_bytes(b'unrelated')
    result = pipeline.ingest_batch('frozen', table_filter=selector)
    assert result.status == 'SUCCESS'
    assert {Path(rec['bronze_path']).name for rec in result.files.values()} == set(expected)
    assert result.total_files == len(expected)
    assert result.total_rows == len(expected)
    assert state(pipeline) == CommitState.COMMITTED


def test_h05_explicit_missing_only_file_is_not_success(pipeline):
    expect_rejection(pipeline, lambda: pipeline.ingest_batch(
        'frozen', table_filter=['train_base.parquet']))


@pytest.mark.parametrize('identical', [False, True], ids=['conflicting', 'identical'])
def test_duplicate_logical_destination_requires_matching_checksum(pipeline, identical):
    source = write_source(pipeline)
    if identical:
        payload = source.read_bytes()
    else:
        import io
        stream = io.BytesIO()
        pq.write_table(pa.table({'case_id': [999], 'target': [1],
                                'date_decision': ['2019-01-02']}), stream)
        payload = stream.getvalue()
        assert payload != source.read_bytes()
    with zipfile.ZipFile(pipeline.landing_dir / (source.name + '.zip'), 'w') as archive:
        archive.writestr(source.name, payload)
    action = lambda: pipeline.ingest_batch('frozen', table_filter='base')
    if not identical:
        expect_rejection(pipeline, action)
        assert not (pipeline.bronze_dir / source.name).exists()
    else:
        result = action()
        assert result.status == 'SUCCESS'
        assert result.total_files == result.total_rows == 1
        assert state(pipeline) == CommitState.COMMITTED


@pytest.mark.parametrize('fault', ['case_id_type', 'target_type', 'missing_date',
                                  'missing_target', 'missing_case_id'])
def test_schema_contract_is_enforced_by_ingestion(pipeline, fault):
    # Frozen minimal base contract: integer case_id/target, required date_decision.
    data = {'case_id': [1], 'target': [0], 'date_decision': ['2019-01-01']}
    if fault == 'case_id_type':
        data['case_id'] = ['one']
    elif fault == 'target_type':
        data['target'] = ['zero']
    else:
        data.pop({'missing_date': 'date_decision', 'missing_target': 'target',
                  'missing_case_id': 'case_id'}[fault])
    write_source(pipeline, data=data)
    expect_rejection(pipeline, lambda: pipeline.ingest_batch(
        'frozen', table_filter=['train_base.parquet']))
    assert not (pipeline.bronze_dir / 'train_base.parquet').exists()


def test_retry_dry_run_preserves_success_marker_and_all_bytes(pipeline):
    manifest = commit_base(pipeline)
    data = json.loads(manifest.read_text(encoding='utf-8'))
    data['total_rows'] = 999
    manifest.write_text(json.dumps(data), encoding='utf-8')
    root = pipeline.resolver.data_root

    def snapshot():
        return {p.relative_to(root).as_posix(): (p.read_bytes(), p.stat().st_mtime_ns)
                for p in root.rglob('*') if p.is_file()}

    before = snapshot()
    try:
        pipeline.retry_batch('frozen', dry_run=True)
    except (IngestionError, ValueError):
        pass
    assert snapshot() == before, 'Dry-run must preserve marker, manifests and payloads'
