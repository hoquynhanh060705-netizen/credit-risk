"""Build a canonical relocation plan without touching payloads or historical manifests."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from credit_risk.common.storage import StorageResolver


def plan(resolver, historical):
    mapping, lineage = {}, []
    for legacy, item in historical.items():
        canonical = resolver.map_legacy_to_storage_relative(legacy)
        if canonical is None:
            raise ValueError('Unregistered input: ' + legacy)
        if canonical == item['dest_rel']:
            continue
        mapping[legacy] = dict(source_abs=str(ROOT / legacy), dest_abs=str(resolver.data_root / canonical),
                               size=item['size'], sha256=item['sha256'])
        lineage.append(dict(legacy_path=legacy, retained_rollback_path=item['dest_rel'], canonical_path=canonical,
                            size=item['size'], sha256=item['sha256']))
    return mapping, lineage


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--lineage', required=True, type=Path)
    args = parser.parse_args()
    source = ROOT / 'scratch/migration_plan_mapping.json'
    mapping, lineage = plan(StorageResolver(), json.loads(source.read_text(encoding='utf-8')))
    if args.output.exists() or args.lineage.exists():
        raise FileExistsError('Plan outputs must be new files')
    for path, data in [(args.output, mapping), (args.lineage, dict(version=1,
            historical_mapping_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            rollback_policy='Retain all historical destinations; canonical consumers use new paths. No deletion authorized.',
            files=lineage))]:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x', encoding='utf-8') as stream:
            json.dump(data, stream, indent=2)
    print(f'Planned {len(mapping)} canonical copies; no payload mutations')


if __name__ == '__main__':
    main()
