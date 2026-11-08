"""Real reviewed pixel-GT demonstration without asserting unknown court dimensions."""
import numpy as np
from .core import read_json,read_image,digest,fit_homography,overlay

def legacy_pixel_example(label_path,image_path):
    doc=read_json(label_path);image=read_image(image_path)
    if doc['review_status']!='reviewed' or digest(image_path)!=doc['image']['sha256']:
        raise ValueError('Only an unchanged, previously reviewed label/image pair is supported.')
    if image.shape[:2]!=(doc['image']['height'],doc['image']['width']):raise ValueError('Resolution mismatch.')
    landmarks={p['id']:p for p in doc['landmarks']}
    if any(landmarks[k]['state']!='visible' for k in 'ABCD'):
        raise ValueError('The non-metric demonstration requires four reviewed visible corners.')
    # These coordinates are a projective unit-square gauge, NOT a metric court.
    unit=[[0.,0.],[0.,1.],[1.,1.],[1.,0.]]
    result=fit_homography(unit,[landmarks[k]['xy'] for k in 'ABCD'],image_size=(image.shape[1],image.shape[0]))
    result.update(mode='legacy_reviewed_pixel_GT_nonmetric_diagnostic',units='dimensionless projective gauge',
        metric_calibration=False,source_label=str(label_path),v2_label_verification=False,
        note='Preserves the original reviewed A/B/C/D order only for this diagnostic. Does not establish v2 physical orientation or court dimensions.')
    t=dict(curves={'unit_paint_perimeter':unit+[unit[0]]})
    return image,overlay(image,t,result),result
