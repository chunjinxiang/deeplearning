"""Attempt matching and outcome metrics are deliberately separate from inference.

Maximum-cardinality interval matching is independent of the outcome labels.
Coverage is not accuracy. Unknown predictions are never definite misses.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment


def evaluate(labels, records):
    weights = np.zeros((len(labels), len(records)))
    bounds = []
    for row in records:
        shooting = row['shooting']
        bounds.append((shooting.get('attempt_start_seconds', row['playback']['start_seconds']),
                       shooting.get('attempt_end_seconds', row['playback']['end_seconds'])))
    for i, label in enumerate(labels):
        for j, (start, end) in enumerate(bounds):
            overlap = max(0., min(label['end_seconds'], end) - max(label['start_seconds'], start))
            if overlap:
                union = max(label['end_seconds'], end) - min(label['start_seconds'], start)
                weights[i, j] = 1 + overlap / union / (min(len(labels), len(records)) + 1)
    matches = []
    if len(labels) and len(records):
        left, right = linear_sum_assignment(-weights)
        for i, j in zip(left, right):
            if weights[i, j] > 0:
                row = records[j]
                matches.append(dict(label_id=labels[i]['id'], shot_id=row['shot_id'],
                                    actual=labels[i]['outcome'], predicted=row['shooting']['outcome']))
    resolved = [r for r in matches if r['predicted'] in {'made','missed'} and r['actual'] in {'made','missed'}]
    correct = sum(r['actual'] == r['predicted'] for r in resolved)
    pose = sum(r['pose']['consistency_score'] is not None for r in records)
    court = sum(r['court']['xy'] is not None for r in records)
    safe = lambda n,d:n/d if d else None
    return dict(labelled_attempts=len(labels), detected_attempts=len(records), matched_attempts=len(matches),
                missed_attempts=len(labels)-len(matches), extra_attempts=len(records)-len(matches),
                detection_precision=safe(len(matches),len(records)), detection_recall=safe(len(matches),len(labels)),
                resolved_classifications=len(resolved), correct_classifications=correct,
                classification_accuracy=safe(correct,len(resolved)), unknown_matched=sum(r['predicted']=='unknown' for r in matches),
                pose_feedback_available=pose, pose_coverage=safe(pose,len(records)),
                court_locations_available=court, court_coverage=safe(court,len(records)), matches=matches,
                matching='one-to-one maximum-cardinality positive interval overlap; outcome-blind',
                interval_basis='detector attempt intervals' if all('attempt_start_seconds' in r['shooting'] for r in records)
                               else 'saved replay intervals including context; manually inspect matches')
