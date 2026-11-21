"""Replay the four demo4 logs with their original frozen package.

No detector inference, training, thresholds or source changes. OFF snapshots must
match every logged frame and finish; ON is a counterfactual for the matching CNN
session. Visual labels live separately in docs/data/room_demo4_review_20261121.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

LOG_NAMES = [
    '20261121T075455Z-58ae7664.jsonl', '20261121T075458Z-fe05407e.jsonl',
    '20261121T075602Z-8497a800.jsonl', '20261121T075632Z-0d923473.jsonl',
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, required=True,
                        help='Extracted CourtVision-dashboard containing frozen live-demo/assets')
    parser.add_argument('--logs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    package = args.package.resolve()
    inputs = []
    for name in LOG_NAMES:
        path = args.logs / name
        rows = [json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]
        header = rows[0]
        assert header['kind'] == 'start' and rows[-1]['kind'] == 'finish'
        assert header['room_recovery'] is False
        for relative, expected in header['sha256'].items():
            source = (package / relative).resolve()
            assert source.is_relative_to(package), relative
            assert hashlib.sha256(source.read_bytes()).hexdigest() == expected, relative
        inputs.append((path, rows))

    # Import the verified exported implementation, not a mutable checkout.
    sys.path.insert(0, str(package))
    spec = importlib.util.spec_from_file_location('demo4_frozen_engine', package/'live-demo/engine.py')
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    from courtvision.core import Detection
    models = engine.Models('cpu')
    summaries, events = [], {}
    for path, rows in inputs:
        header = rows[0]
        frames = [r for r in rows if r['kind'] == 'frame']
        modes = [False, True] if path.name == LOG_NAMES[-1] else [False]
        for mode in modes:
            session = engine.LiveSession(models, 1280, header['model'], room_recovery=mode)
            for index, row in enumerate(frames):
                detections = [Detection(d['label'], d['confidence'], tuple(d['xyxy']))
                              for d in row['accepted_detections']]
                view = session.update_detections(detections, row['seconds'])
                if not mode:
                    assert json.loads(json.dumps(view)) == row['view'], (path.name, index)
            final = session.finish()
            assert final == session.finish(), 'finish must be idempotent'
            if not mode:
                assert json.loads(json.dumps(final)) == rows[-1]['view'], path.name
            selected = sorted(session.recovery.events, key=lambda e: e['anchor_tick'])
            for event in selected:
                start, end = event['start_tick'], event['end_tick']
                xy = np.full((end-start+1, 2), np.nan)
                for tick, x, y in event['positions']:
                    xy[tick-start] = [x, y]
                ticks, _, _ = models.sampler.sample_basket_window(
                    xy, start, end, event['hoop'], 30, .75, 1.25)
                raw = models.sampler.trajectory_features(xy, start, ticks, event['hoop'])
                event['original_input'] = dict(ticks=ticks.tolist(), raw=raw.tolist(),
                                              cnn=models.cnn.predict(raw[None])[0])
            events[path.stem+('::on' if mode else '::off')] = selected
            summaries.append(dict(file=path.name,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(), frames=len(frames),
                hashes_verified=len(header['sha256']), room_recovery=mode,
                counts=final['counts'], exact_logged_views=not mode, final=final))
            print(path.name, 'room', mode, final['counts'], flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, data in [('events.json', events), ('replay.json', summaries)]:
        (args.output/name).write_text(json.dumps(data, indent=2)+'\n', encoding='utf8')


if __name__ == '__main__':
    main()
