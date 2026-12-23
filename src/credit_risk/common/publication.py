"""Copy verified candidate bundles; one immutable commit manifest controls visibility.

Readers must use read_publication, never directory existence or newest-folder order.
Partial files survive failure for inspection/rollback, but are not committed runs.
"""
import json
import os
from pathlib import Path
import uuid

from credit_risk.common.migration import MigrationEngine, compute_sha256
from credit_risk.common.storage import get_resolver


def read_publication(kind, run_id, resolver=None):
    resolver = resolver or get_resolver()
    locations = resolver.publication_paths(kind, run_id)
    record = json.loads(locations['commit'].read_text(encoding='utf-8'))
    if record.get('kind') != kind or record.get('run_id') != run_id or record.get('status') != 'COMMITTED':
        raise ValueError('Publication identity/status mismatch')
    if not record.get('files'):
        raise ValueError('Empty publication')
    for name, entry in record['files'].items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Invalid publication member')
        expected = locations['datasets' if relative.suffix == '.parquet' else 'metadata'] / relative
        if entry['path'] != expected.relative_to(resolver.data_root).as_posix():
            raise ValueError('Publication routing mismatch')
        path = (resolver.data_root / entry['path']).resolve()
        if not path.is_relative_to(resolver.data_root) or path.stat().st_size != entry['size'] or compute_sha256(path) != entry['sha256']:
            raise ValueError('Publication payload mismatch: ' + name)
    return record


def publish_bundle(stage, kind, run_id, *, lineage, resolver=None):
    resolver = resolver or get_resolver()
    stage = Path(stage).resolve()
    locations = resolver.publication_paths(kind, run_id)
    required = ({'train.parquet', 'validation.parquet', 'test.parquet', 'run_manifest.json', 'quality_report.json', 'selection_manifest.json', 'temporal_capability_matrix.json'}
                if kind == 'v2' else {'master_features.parquet', 'model_dataset.parquet', 'master_feature_audit/master_summary.json'})
    files = {p.relative_to(stage).as_posix(): p for p in stage.rglob('*') if p.is_file()}
    if not required <= files.keys():
        raise ValueError('Incomplete publication bundle')
    summary = json.loads(files['run_manifest.json' if kind == 'v2' else 'master_feature_audit/master_summary.json'].read_text(encoding='utf-8'))
    if kind == 'v2' and (summary.get('status') != 'SUCCESS' or summary.get('run_id') != run_id or summary.get('quality_status') != 'PASS'):
        raise ValueError('V2 quality/identity not publishable')
    if kind == 'v2':
        if json.loads(files['quality_report.json'].read_text(encoding='utf-8')).get('status') != 'PASS':
            raise ValueError('V2 quality report failed')
        for entry in summary['artifacts'].values():
            if entry['path'] not in files or compute_sha256(files[entry['path']]) != entry['sha256']:
                raise ValueError('Staged V2 manifest hash mismatch')
    elif summary.get('notebook_end_to_end') != 'PASS':
        raise ValueError('Master quality not publishable')
    entries, mapping = {}, {}
    for name, source in sorted(files.items()):
        if source.is_symlink():
            raise ValueError('Symlink publication member')
        dest = locations['datasets' if source.suffix == '.parquet' else 'metadata'] / name
        size, checksum = source.stat().st_size, compute_sha256(source)
        entries[name] = {'path': dest.relative_to(resolver.data_root).as_posix(), 'sha256': checksum, 'size': size}
        mapping[name] = {'source_abs': str(source), 'dest_abs': str(dest), 'sha256': checksum, 'size': size}
    record = {'status': 'COMMITTED', 'kind': kind, 'run_id': run_id, 'files': entries, 'lineage': lineage}
    commit = locations['commit']
    if commit.exists():
        if read_publication(kind, run_id, resolver) != record:
            raise FileExistsError('Run identity already committed with different content/lineage')
        return record
    MigrationEngine(mapping, resolver.data_root).execute()
    for entry in entries.values():
        path = resolver.data_root / entry['path']
        if path.stat().st_size != entry['size'] or compute_sha256(path) != entry['sha256']:
            raise ValueError('Payload changed before commit')
    commit.parent.mkdir(parents=True, exist_ok=True)
    staging = commit.with_name(commit.name + '.tmp.' + uuid.uuid4().hex)
    try:
        with staging.open('x', encoding='utf-8') as stream:
            json.dump(record, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        # Per-file copies were verified; visibility changes atomically and cannot clobber.
        try:
            os.link(staging, commit)
        except FileExistsError:
            if read_publication(kind, run_id, resolver) != record:
                raise
    finally:
        if staging.exists():
            staging.unlink()
    return read_publication(kind, run_id, resolver)
