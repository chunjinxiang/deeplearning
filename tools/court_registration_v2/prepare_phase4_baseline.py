"""Prepare/check Phase 4 without training; training requires its own command."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from courtvision.court_registration_v2.phase4 import (
    DEFAULT_REGISTRY, prepare, check_bundle, smoke, run_training, validate_run, summary)
from courtvision.court_registration_v2.core import path, read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--registry', default=str(DEFAULT_REGISTRY))
    prep.add_argument('--output', required=True)
    prep.add_argument('--augmentation-config', help='Phase 4B JSON; omit to disable augmentation')
    for command in ('check', 'smoke', 'train', 'validate'):
        p = sub.add_parser(command)
        p.add_argument('--bundle', required=True)
        if command in ('train', 'validate'):
            p.add_argument('--output', required=True)
        if command == 'validate':
            p.add_argument('--run', required=True)
    args = parser.parse_args()
    if args.mode == 'prepare':
        augmentation = read_json(path(args.augmentation_config)) if args.augmentation_config else None
        result = prepare(args.output, args.registry, augmentation=augmentation)
    elif args.mode == 'check':
        _, records, _ = check_bundle(args.bundle)
        result = dict(integrity='PASS', dataset=summary(records), training_started=False)
    elif args.mode == 'smoke':
        result = smoke(args.bundle)
    elif args.mode == 'validate':
        result = validate_run(args.bundle, args.run, args.output)
    else:
        run_training(args.bundle, args.output)
        result = dict(output=str(path(args.output)))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
