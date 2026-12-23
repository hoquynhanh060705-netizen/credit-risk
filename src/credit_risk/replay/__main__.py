import argparse
import json
import logging
from pathlib import Path

from credit_risk.replay.pipeline import configure, load_config, release_week, run_week


def main():
    parser = argparse.ArgumentParser(description='Depth 0+1 historical weekly replay; no training')
    parser.add_argument('--config', default='configs/historical_replay.json')
    commands = parser.add_subparsers(dest='command', required=True)
    init = commands.add_parser('configure')
    init.add_argument('--root', type=Path, default=Path.cwd())
    init.add_argument('--raw', type=Path)
    init.add_argument('--output', type=Path)
    init.add_argument('--model', type=Path)
    init.add_argument('--preprocessing', type=Path)
    for name in ('release', 'run'):
        command = commands.add_parser(name)
        command.add_argument('--week', type=int, required=True)
        command.add_argument('--force', action='store_true')
        if name == 'run':
            command.add_argument('--features-only', action='store_true', help='Explicitly defer champion scoring')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    try:
        if args.command == 'configure':
            configure(args.root, args.config, args.model, args.preprocessing, args.raw, args.output)
            print('[CONFIG] saved '+args.config)
        else:
            config = load_config(args.config)
            result = release_week(config, args.week, args.force) if args.command == 'release' else run_week(
                config, args.week, args.force, args.features_only)
            print(json.dumps({k: result[k] for k in ('batch_id', 'week_num', 'status')}, indent=2))
    except Exception as exc:
        parser.exit(1, f'ERROR: {exc}\n')


if __name__ == '__main__':
    main()
