"""The app's startup check against the pinned environment (app/pose/environment.py) and the export tools kept out of the lock."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.pose import environment  # noqa: E402


class LockTests(unittest.TestCase):
    def test_parses_pins_and_skips_comments_and_other_platforms(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "lock.txt"
            path.write_text("# comment\nnumpy==2.5.3\nScikit_Learn==1.9.1\nnever==1.0 ; sys_platform == 'no-such-os'\n\n", encoding="utf-8")
            self.assertEqual(environment.pinned(path), {"numpy": "2.5.3", "scikit-learn": "1.9.1"})

    def test_the_committed_lock_has_the_freeze_versions_and_no_export_tools(self):
        pins = environment.pinned()
        self.assertEqual(pins["numpy"], "2.5.3")
        self.assertEqual(pins["torch"], "2.14.1")
        for name in environment.EXPORT_ONLY:
            self.assertNotIn(name, pins)


class DifferenceTests(unittest.TestCase):
    PINS = {"numpy": "2.5.3", "torch": "2.14.1", "scipy": "1.18.1"}

    def check(self, installed):
        return environment.differences(self.PINS, lambda name: installed.get(name))

    def test_the_pinned_environment_has_no_difference(self):
        self.assertEqual(self.check({"numpy": "2.5.3", "torch": "2.14.1+cu130", "scipy": "1.18.1"}), [])
        self.assertIsNone(environment.warning(self.PINS, lambda name: {"numpy": "2.5.3", "torch": "2.14.1+cu130", "scipy": "1.18.1"}.get(name)))

    def test_a_different_version_a_missing_package_and_an_export_tool_are_named(self):
        found = self.check({"numpy": "2.2.6", "torch": "2.14.1+cu130", "nncf": "2.19.0"})
        self.assertIn("numpy 2.2.6 (pinned 2.5.3)", found)
        self.assertIn("scipy missing (pinned 1.18.1)", found)
        self.assertTrue(any(line.startswith("nncf 2.19.0 installed") for line in found))

    def test_another_torch_build_is_named_as_a_build(self):
        self.assertEqual(self.check({"numpy": "2.5.3", "torch": "2.14.1+cpu", "scipy": "1.18.1"}), ["torch build cpu (frozen with cu130)"])

    def test_the_warning_is_one_line(self):
        line = environment.warning(self.PINS, lambda name: {"numpy": "2.2.6", "torch": "2.14.1+cu130", "scipy": "1.18.1"}.get(name))
        self.assertIn("numpy 2.2.6 (pinned 2.5.3)", line)
        self.assertNotIn("\n", line)


if __name__ == "__main__":
    unittest.main()
