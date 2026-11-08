"""Offline, inference-only comparison of two publisher-provided court models.

Downloads are intentionally separate. This script never contacts a model service,
trains, fits a homography, changes labels, or chooses a basket using ground truth.
Run from any directory with the project virtual environment. See the output report
for checkpoint provenance, licenses, schema qualifications and sample limitations.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/court_landmark_training/expanded75_20261108'
DEFAULT_OUTPUT = ROOT / 'outputs/pretrained_court_models_20261108'
# Fixed before batch inference: different recordings/views, including missing labels.
SAMPLE_IDS = [
    'img_7e6dd54e9e1526bb877c', 'img_13785d1332f5f327d5c6',
    'img_e7bdfa5eb6f29d810c02', 'img_a3c4b2c58e9237d564c3',
    'img_5baeb70d4f91b994447c', 'img_68cab7a8c73a2b6b9e0b',
    'img_4d60bd4a03d3b5437436', 'img_c446352a3893d48939de',
]
# ZERO-BASED positions, checked against publisher tactical_view_converter.py.
# A/D baseline; B/C free throw; opposite basket reverses transverse orientation.
NOLAN_ABCD = {'left': [2, 8, 9, 3], 'right': [12, 17, 16, 13]}
WEIGHT_HASHES = {
    'nolan_court_keypoints.pt': '168b2604ebd93897984272b6da27db47c03a592378bec2f16c487454caf5cb78',
    'kalicalib_model_test.pth': 'd3718c40a06cbaf6beb14b669755866b2d7766a9258d431f44521a208951752c',
}


def sha256(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf8')


def check_protected():
    p = ROOT / 'outputs/court_landmark_cnn/resnet18_spatial_diagnosis_20261108/protected_inputs.json'
    hashes = json.loads(p.read_text(encoding='utf8'))
    changed = [name for name, expected in hashes.items()
               if not (ROOT / name).is_file() or sha256(ROOT / name) != expected]
    if changed:
        raise RuntimeError(f'Protected input mismatch (not modified by this tool): {changed}')
    return len(hashes)


def select_basket(points, width, height):
    """Require >=2 confident in-frame points, with a confidence margin; no GT."""
    scored = []
    for basket, indices in NOLAN_ABCD.items():
        p = points[indices]
        valid = (p[:, 2] >= .5) & (p[:, 0] >= 0) & (p[:, 0] < width)
        valid &= (p[:, 1] >= 0) & (p[:, 1] < height)
        score = float(np.where(valid, p[:, 2], 0).mean())
        scored.append((score, int(valid.sum()), basket))
    scored.sort(reverse=True)
    if scored[0][1] < 2:
        return None, 'fewer than two confident paint corners', scored
    if scored[0][0] - scored[1][0] < .10:
        return None, 'basket identity ambiguous: confidence margin below 0.10', scored
    return scored[0][2], 'selected by confidence only; no GT-based matching', scored


def load_nolan(out):
    (out / 'ultralytics_config').mkdir(parents=True, exist_ok=True)
    os.environ['YOLO_CONFIG_DIR'] = str(out / 'ultralytics_config')
    os.environ['YOLO_OFFLINE'] = 'true'
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    from ultralytics.models.yolo.pose.predict import PosePredictor
    path = out / 'weights/nolan_court_keypoints.pt'
    names = torch.serialization.get_unsafe_globals_in_checkpoint(path)
    prefixes = ('torch.nn.modules.', 'ultralytics.nn.modules.', 'ultralytics.nn.tasks.')
    if not all(name.startswith(prefixes) for name in names):
        raise RuntimeError(f'Unexpected serialized globals: {names}')
    classes = [getattr(importlib.import_module(n.rsplit('.', 1)[0]), n.rsplit('.', 1)[1])
               for n in names]
    with torch.serialization.safe_globals(classes):
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = checkpoint['model'].float().eval()
    predictor = PosePredictor(overrides=dict(
        imgsz=512, conf=.25, device='cpu', save=False, verbose=False,
        project=str(out / 'scratch'), name='nolan'))
    return model, predictor


def load_kali(out):
    path = out / 'sources/kalicalib/kalicalib/model_resnet.py'
    spec = importlib.util.spec_from_file_location('publisher_kalicalib', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.makeModel()
    model.load_state_dict(torch.load(out / 'weights/kalicalib_model_test.pth',
                                    map_location='cpu', weights_only=True), strict=True)
    return model.eval()


def predict_kali(model, rgb):
    h, w = rgb.shape[:2]
    # Reproduce publisher preprocessing, including stretch (not our CNN letterbox).
    resized = cv2.resize(rgb, (960, 540)).astype(np.float32) / 255
    resized = (resized - np.array([.485, .456, .406], np.float32)) / np.array([.229, .224, .225], np.float32)
    tensor = torch.from_numpy(resized.transpose(2, 0, 1).copy()).unsqueeze(0)
    with torch.inference_mode():
        heatmaps = model(tensor)[0].numpy()
    assert heatmaps.shape == (94, 135, 240)
    # Publisher decoder: centroid of pixels where this class beats all other classes.
    # Ties retained, as in publisher code. No MEAN_H fallback and no fabricated grid.
    winning = heatmaps == heatmaps.max(axis=0, keepdims=True)
    points = []
    for i in range(93):
        yy, xx = np.where(winning[i])
        if len(xx):
            points.append(dict(id=i, kind='plane_grid' if i < 91 else 'elevated_basket',
                               x=float(xx.mean() * 4 * w / 960),
                               y=float(yy.mean() * 4 * h / 540),
                               confidence=float(heatmaps[i].max()), winning_pixels=len(xx)))
    return points


def font(size):
    for p in ['C:/Windows/Fonts/arial.ttf', 'C:/Windows/Fonts/segoeui.ttf']:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default(size=size)


def overlay(rgb, gt, predictions, title):
    image = Image.fromarray(rgb.copy())
    draw = ImageDraw.Draw(image)
    scale = image.width / 960
    f = font(max(12, round(15 * scale)))
    radius = max(3, round(5 * scale))
    for k in gt:
        if k['state'] == 'visible':
            x, y = k['xy']
            draw.line((x-radius*2, y, x+radius*2, y), fill='#00ff66', width=max(2, radius//2))
            draw.line((x, y-radius*2, x, y+radius*2), fill='#00ff66', width=max(2, radius//2))
            draw.text((x+radius, y+radius), 'GT '+k['id'], font=f, fill='#00ff66', stroke_width=2, stroke_fill='black')
    for k in predictions:
        x, y = k['x'], k['y']
        if not (0 <= x < image.width and 0 <= y < image.height):
            continue
        color = '#ff40dc' if k.get('confidence', 0) >= .5 else '#ffaa00'
        draw.ellipse((x-radius, y-radius, x+radius, y+radius), outline=color, width=max(2, radius//2))
        draw.text((x+radius, y-radius*3), f"{k['id']} {k['confidence']:.2f}", font=f,
                  fill=color, stroke_width=2, stroke_fill='black')
    draw.rectangle((0, 0, image.width, 65*scale), fill='#151923')
    draw.text((10*scale, 7*scale), title, font=f, fill='white')
    draw.text((10*scale, 32*scale), 'Green +: reviewed GT | circles: model output, score is not calibrated reliability', font=f, fill='white')
    return image


def summarize(records):
    evaluated = [r for r in records if r['evaluation_eligible']]
    per_keypoint = {}
    for key in 'ABCD':
        items = [x for r in evaluated for x in r['nolan']['errors'] if x['id'] == key]
        detected = [x for x in items if x['error_pixels'] is not None]
        per_keypoint[key] = dict(visible_ground_truth=len(items), matched_predictions=len(detected),
            mean_pixel_error=float(np.mean([x['error_pixels'] for x in detected])) if detected else None,
            nme_diagonal=float(np.mean([x['normalized_error'] for x in detected])) if detected else None,
            pck_5pct_end_to_end=sum(x['correct_5pct'] for x in items) / len(items) if items else None)
    errors = [x for r in evaluated for x in r['nolan']['errors']]
    matched = [x for x in errors if x['error_pixels'] is not None]
    return dict(own_images=len(evaluated),
        detected_courts=sum(r['nolan']['detections'] > 0 for r in evaluated),
        selected_baskets=sum(r['nolan']['basket'] is not None for r in evaluated),
        visible_ground_truth=len(errors), matched_predictions=len(matched),
        mean_pixel_error=float(np.mean([x['error_pixels'] for x in matched])) if matched else None,
        nme_diagonal=float(np.mean([x['normalized_error'] for x in matched])) if matched else None,
        pck_5pct_conditional=sum(x['correct_5pct'] for x in matched)/len(matched) if matched else None,
        pck_5pct_end_to_end=sum(x['correct_5pct'] for x in errors)/len(errors),
        per_keypoint=per_keypoint,
        caveat='No known overlap for personal recordings; unpublished model sources cannot be ruled out. Same physical court only. KaliCalib has no direct A/B/C/D outputs.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    protected_count = check_protected()
    for name, expected in WEIGHT_HASHES.items():
        assert sha256(out / 'weights' / name) == expected, name
    torch.manual_seed(4212)
    np.random.seed(4212)
    torch.set_num_threads(4)
    manifest = json.loads((DATA / 'manifest.json').read_text(encoding='utf8'))
    selected = [next(r for r in manifest['images'] if r['image_id'] == i) for i in SAMPLE_IDS]
    write_json(out / 'evaluation_protocol.json', dict(
        source_dataset=str(DATA.relative_to(ROOT)), samples=selected,
        model_hashes=WEIGHT_HASHES, nolan_input=512, nolan_detection_threshold=.25,
        keypoint_threshold=.5, basket_margin=.10, nolan_abcd_zero_based=NOLAN_ABCD,
        kali_input=[960,540], metric_normalizer='native image diagonal',
        pck_threshold=.05, training=False, online_inference=False,
        selection='fixed sample IDs before batch inference; no GT-based basket choice',
        hidden_and_uncertain='excluded from coordinate error; not synthesized'))
    inputs = []
    for row in selected:
        path = DATA / row['file']
        assert sha256(path) == row['sha256']
        rgb = np.array(Image.open(path).convert('RGB'))
        assert rgb.shape[:2] == (row['height'], row['width'])
        label = json.loads((DATA / 'labels' / (row['image_id']+'.json')).read_text(encoding='utf8'))
        assert label['review_status'] == 'reviewed'
        inputs.append((row['image_id'], rgb, label['landmarks'], row['source'], True))
    # Public sanity controls are NEVER scored as an independent holdout.
    path = out / 'sources/roboflow_public_sample_1.jpg'
    inputs.append(('public_roboflow_thumbnail', np.array(Image.open(path).convert('RGB')), [],
                   {'public_control': str(path.relative_to(ROOT))}, False))
    with zipfile.ZipFile(ROOT / 'data/court_keypoints_external/court-detection.v11i.coco.zip') as archive:
        name = sorted(n for n in archive.namelist() if n.startswith('train/') and n.lower().endswith('.jpg'))[0]
        rgb = cv2.imdecode(np.frombuffer(archive.read(name), dtype=np.uint8), cv2.IMREAD_COLOR)[:,:,::-1].copy()
        inputs.append(('public_archive_sanity', rgb, [], {'archive_member': name, 'overlap_unknown': True}, False))
    nolan_model, predictor = load_nolan(out)
    kali_model = load_kali(out)
    records, tiles = [], []
    (out / 'predictions').mkdir(exist_ok=True)
    for index, (iid, rgb, gt, source, eligible) in enumerate(inputs, 1):
        start = time.perf_counter()
        h, w = rgb.shape[:2]
        result = predictor(source=rgb[:,:,::-1].copy(), model=nolan_model)[0]
        all_points = result.keypoints.data.cpu().numpy()
        boxes = result.boxes.data.cpu().numpy()
        basket, reason, scores, preds, mapped = None, 'no court detection at conf >= 0.25', [], [], {}
        if len(boxes):
            # Use the highest detector confidence, never the smallest GT error.
            best = int(np.argmax(boxes[:,4]))
            points = all_points[best]
            assert points.shape == (18, 3)
            basket, reason, scores = select_basket(points, w, h)
            for i, (x,y,c) in enumerate(points):
                if c >= .5:
                    preds.append(dict(id=str(i), x=float(x), y=float(y), confidence=float(c)))
            if basket:
                for letter, i in zip('ABCD', NOLAN_ABCD[basket]):
                    x,y,c = points[i]
                    if c >= .5 and 0 <= x < w and 0 <= y < h:
                        mapped[letter] = dict(id=letter, source_index=i, x=float(x), y=float(y), confidence=float(c))
                        next(p for p in preds if p['id']==str(i))['id'] = f'{i}/{letter}'
            raw_diagnostic = [dict(id=str(i), x=float(x), y=float(y), confidence=float(c))
                              for i, (x,y,c) in enumerate(points)]
            overlay(rgb, gt, raw_diagnostic,
                    f'Nolan RAW: includes REJECTED low-score points | {iid}').save(
                        out / 'predictions' / f'{iid}_nolan_raw_rejected.png')
        errors = []
        for k in gt:
            if k['state'] != 'visible':
                continue
            p = mapped.get(k['id'])
            error = math.dist(k['xy'], [p['x'],p['y']]) if p else None
            normalized = error / math.hypot(w,h) if error is not None else None
            errors.append(dict(id=k['id'], error_pixels=error, normalized_error=normalized,
                               correct_5pct=normalized is not None and normalized <= .05))
        kali = predict_kali(kali_model, rgb)
        title_source = f"{source.get('video', iid)} | frame {source.get('frame_index','public')}"
        nimage = overlay(rgb, gt, preds, f'Nolan YOLO18 | {title_source} | courts: {len(boxes)}')
        kimage = overlay(rgb, gt, kali, f'KaliCalib grid93 | {title_source} | reported points: {len(kali)}')
        for name, image in [('nolan', nimage), ('kalicalib', kimage)]:
            image.save(out / 'predictions' / f'{iid}_{name}.png')
            # Thumbnail only for the contact sheet; saved PNG stays native size.
            image.thumbnail((960,540))
            tile = Image.new('RGB', (960,540), '#20242b')
            tile.paste(image, (0,(540-image.height)//2))
            tiles.append(tile)
        record = dict(image_id=iid, source=source, width=w, height=h,
            evaluation_eligible=eligible, ground_truth=gt,
            nolan=dict(detections=len(boxes), boxes=boxes.tolist(), raw_keypoints=all_points.tolist(),
                       basket=basket, reason=reason, basket_scores=scores, mapped_abcd=mapped, errors=errors),
            kalicalib=dict(points=kali, confidence_meaning='uncalibrated per-class spatial peak; not visibility',
                           direct_abcd=False, used_homography=False),
            elapsed_seconds=time.perf_counter()-start)
        records.append(record)
        write_json(out / 'predictions.json', records)
        print(f'{index}/{len(inputs)} {iid}: YOLO courts={len(boxes)}, basket={basket}; Kali points={len(kali)}; {record["elapsed_seconds"]:.1f}s', flush=True)
    sheet = Image.new('RGB', (1920,540*len(inputs)), '#20242b')
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i%2)*960, (i//2)*540))
    sheet.save(out / 'prediction_comparison.jpg', quality=92)
    write_json(out / 'metrics.json', summarize(records))
    assert check_protected() == protected_count
    write_json(out / 'integrity_check.json', dict(protected_files_unchanged=protected_count,
                                                weights_sha256=WEIGHT_HASHES))
    print(json.dumps(summarize(records), indent=2))


if __name__ == '__main__':
    main()
