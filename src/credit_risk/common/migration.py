"""Verified, no-clobber copies with immutable per-run publication receipts."""
from __future__ import annotations
import hashlib
import json
import os
import re
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path


def compute_sha256(path, chunk_size=4 * 1024 * 1024):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b''):
            digest.update(chunk)
    return digest.hexdigest()


class MigrationEngine:
    def __init__(self, mapping, data_root, journal_path=None, dry_run=False):
        self.mapping = mapping
        self.data_root = Path(data_root).resolve()
        self.journal_path = Path(journal_path).resolve() if journal_path else None
        self.dry_run = dry_run

    def preflight_check(self):
        result = dict(pending_copy=[], skipped_identical=[], collision_mismatch=[], source_missing=[])
        seen = set()
        for key, item in self.mapping.items():
            src, dst = Path(item['source_abs']).resolve(), Path(item['dest_abs']).resolve()
            expected, size = item.get('sha256', ''), item.get('size')
            if not re.fullmatch('[0-9a-f]{64}', expected) or type(size) is not int or size < 0:
                raise ValueError('Every mapping requires SHA256 and byte size')
            if not dst.is_relative_to(self.data_root) or dst == self.data_root:
                raise ValueError('Destination outside data_root')
            control = self.data_root / '06_metadata/manifests/migrations'
            if dst.is_relative_to(control) or dst.name == '.migration.lock':
                raise ValueError('Destination collides with migration control files')
            identity = str(dst).casefold()
            if identity in seen or src == dst:
                raise ValueError('Duplicate destination or source/destination alias')
            seen.add(identity)
            if not src.is_file():
                result['source_missing'].append(dict(key=key, source=str(src)))
                continue
            if src.stat().st_size != size or compute_sha256(src) != expected:
                raise ValueError('Source checksum or size mismatch: ' + str(src))
            entry = dict(key=key, source=str(src), dest=str(dst), sha256=expected, size=size)
            if dst.exists():
                category = 'skipped_identical' if dst.is_file() and dst.stat().st_size == size and compute_sha256(dst) == expected else 'collision_mismatch'
            else:
                category = 'pending_copy'
            result[category].append(entry)
        return result

    def execute(self):
        if self.dry_run:
            plan = self.preflight_check()
            self._require_valid(plan)
            return dict(status='DRY_RUN_COMPLETED', dry_run=True, total_mapped_files=len(self.mapping), pending_copy_count=len(plan['pending_copy']), skipped_identical_count=len(plan['skipped_identical']))
        self.data_root.mkdir(parents=True, exist_ok=True)
        lock = self.data_root / '.migration.lock'
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(descriptor)
        run = uuid.uuid4().hex
        directory = self.data_root / '06_metadata/manifests/migrations' / run
        journal = self.journal_path or directory / 'journal.json'
        entries = []
        report = dict(run_id=run, started_at=datetime.now(timezone.utc).isoformat(), mapping_sha256=hashlib.sha256(json.dumps(self.mapping, sort_keys=True).encode()).hexdigest(), total_mapped_files=len(self.mapping), data_root=str(self.data_root), status='FAILED')
        try:
            if not journal.is_relative_to(self.data_root) or journal.exists():
                raise FileExistsError('Journal must be new and inside data_root')
            plan = self.preflight_check()
            self._require_valid(plan)
            for item in plan['skipped_identical']:
                entries.append(dict(item, status='SKIPPED_IDENTICAL'))
            for item in plan['pending_copy']:
                src, dst = Path(item['source']), Path(item['dest'])
                dst.parent.mkdir(parents=True, exist_ok=True)
                # Re-check containment after creating parents (including symlinks).
                if not dst.resolve().is_relative_to(self.data_root):
                    raise ValueError('Destination escaped data_root')
                staging = dst.with_name(dst.name + '.tmp.' + run)
                try:
                    with staging.open('xb') as target, src.open('rb') as source:
                        shutil.copyfileobj(source, target, 4 * 1024 * 1024)
                        target.flush()
                        os.fsync(target.fileno())
                    self._verify(staging, item)
                    # Same-filesystem hard link is atomic and fails if dst exists; never replace.
                    os.link(staging, dst)
                    entries.append(dict(item, status='COPIED_VERIFIED'))
                finally:
                    if staging.exists():
                        staging.unlink()
            for item in [*plan['pending_copy'], *plan['skipped_identical']]:
                self._verify(Path(item['source']), item)
                self._verify(Path(item['dest']), item)
            report.update(status='SUCCESS', copied_count=len(plan['pending_copy']), copied_bytes=sum(i['size'] for i in plan['pending_copy']), skipped_identical_count=len(plan['skipped_identical']), verified_count=len(self.mapping))
        except Exception as exc:
            report['error'] = type(exc).__name__ + ': ' + str(exc)
            raise
        finally:
            report.update(finished_at=datetime.now(timezone.utc).isoformat(), entries=entries)
            try:
                directory.mkdir(parents=True, exist_ok=False)
                # Never replace an existing journal, even after a failed run.
                if journal.exists() or not journal.is_relative_to(self.data_root):
                    journal = directory / 'journal.json'
                journal.parent.mkdir(parents=True, exist_ok=True)
                with journal.open('x', encoding='utf-8') as stream:
                    json.dump(report, stream, indent=2)
                if report['status'] == 'SUCCESS':
                    marker = directory / '_SUCCESS'
                    with marker.open('x', encoding='utf-8') as stream:
                        json.dump(dict(run_id=run, mapping_sha256=report['mapping_sha256'], journal_sha256=compute_sha256(journal), status='SUCCESS'), stream)
            finally:
                lock.unlink()
        return dict(report, journal_path=str(journal), success_marker=str(directory / '_SUCCESS'))

    @staticmethod
    def _require_valid(plan):
        if plan['source_missing']:
            raise FileNotFoundError('Preflight source files missing')
        if plan['collision_mismatch']:
            raise FileExistsError('Preflight destination collisions detected')

    @staticmethod
    def _verify(path, item):
        if path.stat().st_size != item['size'] or compute_sha256(path) != item['sha256']:
            raise ValueError('Checksum verification failed: ' + str(path))
