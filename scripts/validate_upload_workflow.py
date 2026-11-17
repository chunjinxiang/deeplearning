"""Real upload/API smoke on the supplied, previously reviewed development sample.

Separate from tracking experiments. Uses native sample frames, never dashboard
captures. Writes new uploads/runs and a new validation report; no legacy overwrite.
"""
from pathlib import Path
import time
from fastapi.testclient import TestClient
from app.recorded.server import create_app
from courtvision.uploads.storage import ROOT, Store, read, write, sha


def wait(client, url):
    last = None
    while True:
        response = client.get(url)
        response.raise_for_status()
        item = response.json()
        marker = (item['state'], item.get('stage'), item.get('frames', 0) // 60)
        if marker != last:
            print(item['state'], item.get('stage'), item.get('frames'), item.get('error', ''), flush=True)
            last = marker
        if item['state'] in {'ready', 'completed'}:
            return item
        if item['state'] in {'failed', 'cancelled', 'interrupted'}:
            raise RuntimeError(item)
        time.sleep(.5)


def main():
    source = ROOT / 'live-demo/assets/sample.mp4'
    court = read(ROOT / 'app/live/sample_court.json')
    assert sha(source) == court['sample_sha256'], 'Sample changed; do not reuse setup or labels.'
    report = dict(source=str(source.relative_to(ROOT)), source_sha256=sha(source),
                  scope='20-second development sample; three manually reviewed attempts; not an independent accuracy estimate', runs=[])
    with TestClient(create_app(device='cpu')) as client:
        response = client.post('/api/uploads', content=source.read_bytes(), headers={'X-Filename':source.name})
        response.raise_for_status()
        upload = wait(client, '/api/uploads/' + response.json()['id'])
        report['upload_id'] = upload['id']
        write(ROOT / 'outputs/upload_validation/real_inference.json', report)
        for model, mapping in [('gru', True), ('cnn', False)]:
            options = dict(model=model, setup_frame=0, basket=[410,230,495,290], shooting=[0,0,1280,720],
                pose_enabled=True, court_enabled=mapping, shooter_box=[681,350,775,605],
                hand='left', player='navy', camera_setup='practice-sample-camera-a',
                profile_id='bundled_sample_navy_v1', confirm_compatibility=True,
                corners=court['points'], calibration_confirmed=True)
            start = time.monotonic()
            response = client.post('/api/upload-runs', json=dict(upload_id=upload['id'], settings=options))
            response.raise_for_status()
            finished = wait(client, '/api/upload-runs/' + response.json()['id'])
            result = client.get('/api/upload-runs/' + finished['id'] + '/results')
            result.raise_for_status()
            data = result.json()
            report['runs'].append(dict(run_id=finished['id'], model=model, mapping=mapping,
                elapsed_seconds=time.monotonic()-start, summary=data['summary'],
                outcomes=[r['shooting'] for r in data['records']], records=data['records']))
            write(ROOT / 'outputs/upload_validation/real_inference.json', report)
            print('COMPLETED', model, data['summary'], [r['shooting']['outcome'] for r in data['records']], flush=True)


if __name__ == '__main__':main()
