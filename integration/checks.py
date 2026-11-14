"""Run the relevant suites without mixing the two Python environments."""
import argparse
import json
from pathlib import Path
import unittest


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('suite',choices=['shooting','integration'])
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    patterns=(['test_backend*.py','test_pose*.py','test_integration_recorded.py','test_release_matching.py','test_combined_results.py','test_recorded_app.py','test_recorded_extension.py','test_pre_release_location.py','test_location_without_form.py','test_batch_location_review.py'] if args.suite=='integration' else
              ['test_colab_video.py','test_courtvision.py','test_hoop_recovery.py','test_shooting_workflow.py',
               'test_trajectory_classifier.py','test_video_classifier.py'])
    suite=unittest.TestSuite()
    if args.suite == 'integration':
        patterns.append('test_remaining_location_audit.py')
        patterns.append('test_contact_reference.py')
        patterns.append('test_persistent_contact_recovery.py')
        patterns.append('test_recorded_pose_overlay.py')
    for pattern in patterns:suite.addTests(unittest.defaultTestLoader.discover(str(root/'tests'),pattern=pattern))
    result=unittest.TextTestRunner(verbosity=1).run(suite)
    out=root/'outputs/integration_recorded_v1';out.mkdir(parents=True,exist_ok=True)
    (out/f'{args.suite}_checks.json').write_text(json.dumps(dict(run=result.testsRun,passed=result.testsRun-len(result.failures)-len(result.errors)-len(result.skipped),
        failed=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),success=result.wasSuccessful(),
        skip_reasons=[reason for _,reason in result.skipped]),indent=2)+'\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__=='__main__':main()
