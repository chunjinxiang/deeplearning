"""Portable provenance must not require Git or silently use an enclosing checkout."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from courtvision.uploads import pipeline
from tools.check_dashboard_package import dependencies, pose_import_problem

class PoseDependencyTests(unittest.TestCase):
    def test_live_install_includes_video_helper_imported_by_frozen_pose(self):
        root=Path(__file__).resolve().parents[1]
        self.assertIn(['imageio-ffmpeg','0.6.0'],list(dependencies(root/'requirements'/'requirements-upload.txt')))

    def test_dependency_check_reports_broken_pose_import_before_recording(self):
        with patch('tools.check_dashboard_package.importlib.import_module',side_effect=ModuleNotFoundError("No module named 'imageio_ffmpeg'")):
            self.assertIn('imageio_ffmpeg',pose_import_problem())

    def test_dependency_check_accepts_working_pose_imports(self):
        with patch('tools.check_dashboard_package.importlib.import_module',return_value=object()):
            self.assertIsNone(pose_import_problem())

class PortableProvenanceTests(unittest.TestCase):
    def test_release_without_git_uses_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'release_info.json').write_text(json.dumps(dict(name='test-release',source_commit='abc',source_worktree_dirty=True)))
            (root/'bundle_manifest.json').write_text('{}')
            with patch.object(pipeline,'ROOT',root), patch.object(pipeline.subprocess,'check_output',side_effect=AssertionError('Git must not run')):
                result=pipeline.source_revision()
            self.assertEqual(result['git_commit'],'abc')
            self.assertEqual(result['package_name'],'test-release')
            self.assertTrue(result['source_worktree_dirty'])
            self.assertEqual(result['package_manifest_sha256'],pipeline.sha(root/'bundle_manifest.json'))

    def test_unversioned_copy_stays_explicitly_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(pipeline,'ROOT',Path(tmp)),patch.object(pipeline.subprocess,'check_output',side_effect=AssertionError('Do not identify an enclosing repository')):
                result=pipeline.source_revision()
            self.assertIsNone(result['git_commit'])

    def test_checkout_retains_git_revision_and_missing_git_is_safe(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'.git').mkdir()
            with patch.object(pipeline,'ROOT',root):
                with patch.object(pipeline.subprocess,'check_output',return_value='abc\n'):
                    self.assertEqual(pipeline.source_revision()['git_commit'],'abc')
                with patch.object(pipeline.subprocess,'check_output',side_effect=FileNotFoundError()):
                    self.assertIsNone(pipeline.source_revision()['git_commit'])

if __name__=='__main__':unittest.main()
