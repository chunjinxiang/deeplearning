"""Explicit real-asset validation, separate from portable unit tests."""
from pathlib import Path
from collections import Counter
import json
import sys

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from courtvision.landmark_annotations import Dataset, digest_file, project_path, read_image, read_json, write_json, write_png
from courtvision.video_paths import resolve_video_path
from tools.prepare_court_landmarks import read_at, validate_dataset


def main():
    dataset = Dataset()
    folder = project_path('outputs/integration/landmark_tool_validation')
    folder.mkdir(parents=True,exist_ok=True)
    validated = validate_dataset(dataset)
    verified, caps = [], {}
    try:
        for entry in dataset.entries:
            source = entry['source']
            if source['kind'] != 'video_frame':
                continue
            name = source['video']
            if name not in caps:
                path = resolve_video_path(source['path'])
                assert digest_file(path) == source['video_sha256']
                caps[name] = cv2.VideoCapture(str(path))
            original = read_at(caps[name],source['frame_index'])
            assert np.array_equal(original,dataset.load_image(entry)), entry['image_id']
            verified.append(dict(video=name,frame=source['frame_index'],native_resolution=[entry['width'],entry['height']]))
    finally:
        for cap in caps.values():
            cap.release()
    baseline = folder/'protected_hashes.json'
    protected = read_json(baseline) if baseline.exists() else {}
    changed = [name for name,sha in protected.items() if digest_file(project_path(name)) != sha]
    assert not changed, changed
    # Inspection contact sheet only. Dataset images remain at their native resolution.
    columns, tw, th = 4, 400, 270
    sheet = np.full((((len(dataset.entries)+columns-1)//columns)*th,columns*tw,3),32,np.uint8)
    for i,entry in enumerate(dataset.entries):
        image = dataset.load_image(entry)
        scale = min(tw/image.shape[1],(th-40)/image.shape[0])
        thumb = cv2.resize(image,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        x,y = (i%columns)*tw,(i//columns)*th
        sheet[y:y+thumb.shape[0],x:x+thumb.shape[1]] = thumb
        source = entry['source']
        label = (f"{source['video']} frame {source['frame_index']}" if source.get('video')
                 else Path(source['path']).name)
        cv2.putText(sheet,label,(x+5,y+th-20),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv2.LINE_AA)
    write_png(folder/'dataset_contact_sheet.png',sheet)
    result = dict(passed=True, counts=validated['counts'], native_video_frames_verified=verified,
        protected_files_checked=len(protected), protected_files_changed=changed,
        court_groups=dict(Counter(e['court_group'] for e in dataset.entries)),
        contact_sheet=str(folder/'dataset_contact_sheet.png'))
    write_json(folder/'real_asset_result.json',result)
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
