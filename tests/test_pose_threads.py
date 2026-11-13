"""Frozen scoring at the freeze's thread count, whatever was imported first (courtvision/pose/threads.py).

Importing Ultralytics first sets OMP_NUM_THREADS=1 before the numeric libraries start their thread pools; without the fix four frozen
fingerprints failed. The import-order test needs a fresh process (Ultralytics must be the first import) and the frozen fits and SPL data,
which aren't committed, so it is skipped where they are missing.
"""
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from courtvision.pose import threads  # noqa: E402


class FreezeThreadsTests(unittest.TestCase):
    def test_the_freeze_count_inside_and_the_previous_count_after(self):
        import threadpoolctl
        import torch
        before_torch = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with threadpoolctl.threadpool_limits(limits=1):
                with threads.freeze_threads():
                    self.assertEqual(torch.get_num_threads(), threads.FREEZE_THREADS)
                    pools = [p for p in threadpoolctl.threadpool_info() if "stubs" not in p["filepath"]]
                    self.assertTrue(all(p["num_threads"] == threads.FREEZE_THREADS for p in pools))
                self.assertEqual(torch.get_num_threads(), 1)
                pools = [p for p in threadpoolctl.threadpool_info() if "stubs" not in p["filepath"]]
                self.assertTrue(all(p["num_threads"] == 1 for p in pools))
        finally:
            torch.set_num_threads(before_torch)

    def test_pin_wraps_score_once_and_keeps_its_result(self):
        class Fit:
            def score(self, queries, references):
                return [q + r for q, r in zip(queries, references)]
        fit = threads.pin(threads.pin(Fit()))
        self.assertEqual(fit.score([1, 2], [3, 4]), [4, 6])
        self.assertTrue(fit.score.freeze_threads)
        self.assertFalse(hasattr(Fit.score, "freeze_threads"))      # the class is untouched


def frozen_data_here():
    import json
    record = json.loads((ROOT / "data/pose/frozen_models.json").read_text(encoding="utf-8"))["scorers"]
    from courtvision.pose import frozen
    return all((frozen.FOLDER / f"{frozen.slug(name)}.pkl").is_file() for name in record) and (ROOT / "outputs/pose/sequences").is_dir()


@unittest.skipUnless(frozen_data_here(), "needs the frozen fits and SPL sequences (not committed)")
class ImportOrderTests(unittest.TestCase):
    def test_frozen_load_passes_for_every_scorer_with_ultralytics_imported_first(self):
        code = ("import os, ultralytics; assert os.environ.get('OMP_NUM_THREADS') == '1'\n"
                "from courtvision.pose import frozen\n"
                "fits = frozen.load()\n"
                "print(len(fits))")
        result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=1800)
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])
        self.assertEqual(result.stdout.strip().splitlines()[-1], "9")


if __name__ == "__main__":
    unittest.main()
