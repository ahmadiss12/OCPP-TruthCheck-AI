"""Run a separate experiment. Ahmad Ismail and Omar Beainy."""
import argparse
import json
from pathlib import Path
from tempfile import mkdtemp
from . import ROOT
from .config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('--workbook', type=Path)
    parser.add_argument('--check', action='store_true', help='Validate settings without training')
    args = parser.parse_args()
    try:
        config = load_config(None, args.config)
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.error('Invalid configuration: ' + str(error))
    name = config['experiment']
    if args.check:
        print('Valid:', config)
        return
    if name == 'mixed':
        if not args.workbook or not args.workbook.is_file():
            parser.error('Use --workbook with a local Excel file for mixed training')
    elif args.workbook:
        parser.error('Only mixed training accepts a workbook')
    folder = ROOT / 'private' / 'runs'
    folder.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix=name+'-', dir=folder))
    print('Run folder:', output, flush=True)
    (output/'config.json').write_text(json.dumps(config, indent=2))
    if name == 'original':
        from .trainer import experiment
        experiment(config, output)
    elif name == 'sliding':
        from .compare import run
        run(config, output)
    else:
        from .mixed import run
        run(args.workbook, config, output)


if __name__ == '__main__':
    main()
