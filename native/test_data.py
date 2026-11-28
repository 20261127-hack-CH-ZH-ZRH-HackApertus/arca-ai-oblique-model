import tempfile
import unittest
from pathlib import Path

from contract import CLASSES, scored_label
from native.data import evaluate, load_partitions, local_image
import test_training


class NativeReleaseTests(unittest.TestCase):
    def test_arms_share_holdout_and_fit_weights(self):
        fixture = test_training.PairedTrainingTests("test_paired_scores_and_serving_evidence")
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        clean, held = load_partitions(fixture.data, fixture.derived, "original")
        augmented, held_aug = load_partitions(fixture.data, fixture.derived, "augmented")
        self.assertEqual(held, held_aug)
        self.assertEqual({r["product_id"] for r in clean}, {r["product_id"] for r in augmented})
        mirrors = [r for r in augmented if r["transform"] == "horizontal_flip"]
        self.assertEqual(len(mirrors), 2)
        for row in mirrors:
            self.assertEqual(row["weights"], {"perspective": 0.5})
            self.assertEqual(row["perspective_source"], "derived")
            self.assertEqual(row["perspective"], row["targets"]["perspective"])
            self.assertEqual(row["subject_relevant"], "false")
        guesses = {r["image_id"]: {k: r[k] for k in CLASSES} for r in held}
        self.assertEqual(evaluate(held, guesses)["macro_f1"], 1)
        self.assertEqual(evaluate(held, guesses)["scored_cells"], 11)
        self.assertTrue(any(scored_label(r, "text_language") is None for r in held))
        with self.assertRaises(ValueError):
            evaluate(held, {})
        with self.assertRaises(ValueError):
            evaluate(mirrors, {})

    def test_image_must_resolve_inside_dataset(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            scratch = Path(directory)
            dataset = scratch / "data"
            dataset.mkdir()
            other = scratch / "other.png"
            other.touch()
            (dataset / "alias.png").symlink_to(other)
            for path in ("../other.png", "alias.png", str(other)):
                with self.subTest(path=path), self.assertRaises(ValueError):
                    local_image(dataset, path)


if __name__ == "__main__":
    unittest.main()
