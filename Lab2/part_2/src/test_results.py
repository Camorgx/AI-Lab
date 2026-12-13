"""Check the published tables and continuations without training or loading weights."""

from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import compare_generation


class PublishedResultsTests(unittest.TestCase):
    def test_rebuild_from_evaluations_and_ratings(self):
        reference = Path(__file__).resolve().parents[1] / "output" / "improvement"
        with TemporaryDirectory() as tmp:
            destination = Path(tmp)
            # Preserve the original randomized item IDs when joining the ratings.
            for name in ("blind_key.csv", "blind_ratings.csv"):
                copyfile(reference / name, destination / name)

            with patch.multiple(compare_generation, RESULTS=destination,
                                EVALUATIONS=reference / "evaluations"):
                compare_generation.prepare_blind_reading()
                compare_generation.summarize_ratings()
                compare_generation.export_examples(width=128, step=20000)

            for name in ("metrics.csv", "blind_samples.txt", "blind_summary.csv",
                         "report_samples_width128_20000.txt"):
                with self.subTest(file=name):
                    actual = (destination / name).read_text(encoding="utf-8")
                    expected = (reference / name).read_text(encoding="utf-8")
                    self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
