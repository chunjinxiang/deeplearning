"""Upload evaluation metrics: missed, extra and unknown attempts and coverage are reported separately."""
import unittest
from courtvision.uploads.evaluation import evaluate


def record(key, start, end, outcome='unknown', mapped=False, pose=False):
    return dict(shot_id=key, shooting=dict(outcome=outcome,attempt_start_seconds=start,attempt_end_seconds=end),
                playback=dict(start_seconds=start,end_seconds=end), pose=dict(consistency_score=50 if pose else None),
                court=dict(xy=[.5,.5] if mapped else None))


class MetricsTests(unittest.TestCase):
    def test_missed_extra_unknown_and_coverage_are_separate(self):
        labels=[dict(id='a',start_seconds=1,end_seconds=2,outcome='made'),dict(id='b',start_seconds=4,end_seconds=5,outcome='missed')]
        results=[record('one',1,2,pose=True),record('extra',8,9,'made',mapped=True)]
        report=evaluate(labels,results)
        self.assertEqual(report['missed_attempts'],1)
        self.assertEqual(report['extra_attempts'],1)
        self.assertEqual(report['unknown_matched'],1)
        self.assertIsNone(report['classification_accuracy'])
        self.assertEqual(report['detection_recall'],.5)
        self.assertEqual(report['pose_coverage'],.5)
        self.assertEqual(report['court_coverage'],.5)

    def test_two_proposals_cannot_count_one_label_twice(self):
        labels=[dict(id='a',start_seconds=1,end_seconds=2,outcome='made')]
        report=evaluate(labels,[record('a',1,2,'missed'),record('b',.9,2.1,'made')])
        self.assertEqual(report['matched_attempts'],1)
        self.assertEqual(report['classification_accuracy'],0)
        self.assertEqual(report['detection_precision'],.5)

    def test_no_attempts_has_no_invented_accuracy(self):
        report=evaluate([],[])
        self.assertIsNone(report['classification_accuracy'])
        self.assertIsNone(report['court_coverage'])


if __name__=='__main__':unittest.main()
