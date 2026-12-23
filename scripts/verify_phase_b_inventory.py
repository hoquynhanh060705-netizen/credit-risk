"""Read-only source/rollback/canonical inventory verification; never repairs data."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def main():
    from credit_risk.common.storage import get_resolver
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    resolver = get_resolver()
    cache = {}
    def check(path, expected, size):
        path = Path(path).resolve()
        if path not in cache:
            with path.open('rb') as stream:
                cache[path] = (hashlib.file_digest(stream, 'sha256').hexdigest(), path.stat().st_size)
        assert cache[path] == (expected, size), str(path)
    mapping_path = ROOT / 'scratch/migration_plan_mapping.json'
    mapping = json.loads(mapping_path.read_text(encoding='utf-8'))
    changes, total = [], 0
    for relative, entry in mapping.items():
        source = ROOT / relative
        rollback = resolver.data_root / entry['dest_rel']
        canonical = resolver.external_path(relative, must_exist=True)
        for path in (source, rollback, canonical):
            check(path, entry['sha256'], entry['size'])
        total += entry['size']
        if canonical != rollback.resolve():
            changes.append(relative)
    lineage = json.loads((ROOT / 'configs/storage_relocations.json').read_text(encoding='utf-8'))
    assert set(changes) == {e['legacy_path'] for e in lineage['files']}
    landing = resolver.data_root / '00_landing/home_credit_2024'
    archive = json.loads((landing / 'landing_manifest.json').read_text(encoding='utf-8'))['full_competition_archive']
    for path in (Path(archive['source_origin']), landing / archive['filename']):
        check(path, archive['sha256'], archive['size'])
    with zipfile.ZipFile(landing / archive['filename']) as z:
        names = z.namelist()
    members = {split: sum(n.endswith('.parquet') and f'/{split}/' in n for n in names) for split in ('train', 'test')}
    assert members == {'train': 32, 'test': 36}, members
    result = dict(status='PASS', mapped_files=len(mapping), source_bytes=total,
                  source_rollback_canonical_sha256='ALL_MATCH', changed_routes=len(changes),
                  unique_files_hashed=len(cache), archive_sha256=archive['sha256'], archive_bytes=archive['size'],
                  kaggle_parquet_members=members, mapping_sha256=hashlib.sha256(mapping_path.read_bytes()).hexdigest())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
