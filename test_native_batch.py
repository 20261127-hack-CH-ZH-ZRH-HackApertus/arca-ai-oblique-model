"""Check offline assembly, transactional output and native batching with a tiny staged processor."""

import argparse
import csv
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import batch
import native_batch
from contract import CLASSES


def write_csv(path, headers, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


class AssemblyTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.sample = self.root / "sample.csv"
        self.dev = self.root / "predicted-dev.csv"
        self.final = self.root / "predicted-final.csv"
        self.out = self.root / "submission.csv"
        self.defaults = {key: choices[0] for key, choices in CLASSES.items()}
        self.guesses = {key: choices[-1] for key, choices in CLASSES.items()}
        write_csv(self.sample, batch.FIELDS, [{"image_id": key, **self.defaults} for key in ("f", "d2", "d1")])
        write_csv(self.dev, batch.FIELDS, [{"image_id": key, **self.guesses} for key in ("d1", "d2")])
        write_csv(self.final, batch.FIELDS, [{"image_id": "f", **self.guesses}])
        write_csv(self.root / "dev.csv", ["image_id"], [{"image_id": "d1"}, {"image_id": "d2"}])
        self.args = SimpleNamespace(sample=self.sample, dev_manifest=None, dev_predictions=self.dev,
                                    final_predictions=self.final, output=self.out, dev_only=False)

    def test_final_and_dev_only(self):
        self.assertEqual(native_batch.assemble(self.args)["mode"], "final_predictions")
        self.assertEqual(list(batch.read_predictions(self.out)), ["f", "d2", "d1"])
        self.assertEqual(batch.read_predictions(self.out)["f"], self.guesses)
        self.args.output = self.root / "dev-submission.csv"
        self.args.dev_only = True
        self.assertEqual(native_batch.assemble(self.args)["mode"], "dev_only_final_placeholders")
        self.assertEqual(batch.read_predictions(self.args.output)["f"], self.defaults)

    def test_mislabeled_splits_rejected(self):
        self.args.final_predictions = self.dev
        with self.assertRaisesRegex(ValueError, "final predictions"):
            native_batch.assemble(self.args)
        self.assertFalse(self.out.exists())
        self.args.dev_predictions = self.sample
        with self.assertRaisesRegex(ValueError, "dev predictions"):
            native_batch.assemble(self.args)

    def test_failed_csv_commit_rolls_back_heads_and_preserves_other_writer(self):
        output, heads = self.root / "pred.csv", self.root / "heads.jsonl"
        with self.assertRaises(FileExistsError):
            with native_batch.staged_outputs([output, heads]) as (csv_file, jsonl_file):
                csv_file.write("test")
                jsonl_file.write("test")
                output.write_text("other writer", encoding="utf-8")
        self.assertEqual(output.read_text(), "other writer")
        self.assertFalse(heads.exists())
        self.assertEqual(list(self.root.glob(".oblique-native-*")), [])

    def test_dual_outputs_reject_alias_and_zero_partial_files_after_failure(self):
        path = self.root / "out.csv"
        with self.assertRaisesRegex(ValueError, "distinct"):
            with native_batch.staged_outputs([path, path]):
                self.fail("opened the same file twice")
        with self.assertRaisesRegex(ValueError, "broken inference"):
            with native_batch.staged_outputs([path, self.root / "out.jsonl"]):
                raise ValueError("broken inference")
        self.assertFalse(path.exists())
        self.assertFalse((self.root / "out.jsonl").exists())


class NativeIntegrationTests(unittest.TestCase):
    processor = None
    work = None

    @classmethod
    def setUpClass(cls):
        if not cls.processor or not cls.work:
            raise unittest.SkipTest("pass --processor and --work-dir to run the tiny native fixture")

    def setUp(self):
        import torch
        from native import rows
        from native.predictor import Classifier
        from test_native import write_tiny_checkpoint, PIXELS
        directory = tempfile.TemporaryDirectory(dir=self.work)
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.checkpoint = self.root / "tiny-checkpoint"
        self.adapter = self.root / "rows.safetensors"
        torch.set_num_threads(1)
        write_tiny_checkpoint(self.processor, self.checkpoint)
        model, processor, ids = rows.load_runtime(self.checkpoint, "cpu")
        delta = torch.randn(len(ids), model.lm_head.weight.shape[1]) * 0.005
        rows.save_adapter(self.adapter, delta, ids, self.checkpoint, PIXELS)
        max_pixels = rows.apply_adapter(model, processor, ids, self.checkpoint, self.adapter)
        self.classifier = Classifier(model, processor, ids, max_pixels)

    def predictions(self):
        from PIL import Image
        images = self.root / "dev_images"
        images.mkdir()
        rows = []
        for index, (size, color) in enumerate([((96, 256), "red"), ((128, 128), "black"), ((256, 96), "blue")]):
            path = images / f"synthetic-{index}.png"
            with Image.new("RGB", size, color) as image:
                image.save(path)
            rows.append({"image_id": str(index), "image_path": str(path.relative_to(self.root))})
        manifest = self.root / "dev.csv"
        write_csv(manifest, ["image_id", "image_path"], rows)
        args = native_batch.parser().parse_args(["predict", "--split", "dev", "--manifest", str(manifest),
                  "--checkpoint", str(self.checkpoint), "--adapter", str(self.adapter), "--device", "cpu",
                  "--batch-size", "2", "--out", str(self.root / "pred.csv"), "--heads-out", str(self.root / "heads.jsonl")])
        return args, rows

    def test_batch_matches_individual_prefills_with_full_heads(self):
        import native.protocol
        from PIL import Image

        args, rows = self.predictions()
        with patch("native.protocol.image_states", wraps=native.protocol.image_states) as forwards:
            with patch("native_batch.official_predictor", return_value=self.classifier) as loader:
                report = native_batch.predict(args, loader)
            loader.assert_called_once_with(args)
            self.assertEqual([len(call.args[0]) for call in forwards.call_args_list], [2, 1])
        self.assertEqual(report["image_count"], 3)
        self.assertEqual(report["max_pixels"], self.classifier.max_pixels)
        csv_labels = batch.read_predictions(args.out)
        jsonl = [json.loads(line) for line in args.heads_out.read_text().splitlines()]
        self.assertEqual(list(csv_labels), [row["image_id"] for row in rows])
        for source, decision in zip(rows, jsonl, strict=True):
            with Image.open(self.root / source["image_path"]) as image:
                expected, distributions = self.classifier.with_scores(image)
            self.assertEqual(set(decision), {"image_id", "labels", "heads"})
            self.assertEqual(decision["labels"], expected)
            self.assertEqual(csv_labels[source["image_id"]], expected)
            self.assertEqual(set(decision["heads"]), set(CLASSES))
            for key, choices in CLASSES.items():
                self.assertEqual(set(decision["heads"][key]), set(choices))
                for label in choices:
                    self.assertAlmostEqual(decision["heads"][key][label], distributions[key][label], places=5)
        self.assertTrue(all(os.stat(path).st_mode & 0o777 == 0o600 for path in (args.out, args.heads_out)))

    def test_named_checkpoint_rejection_is_atomic(self):
        args, _ = self.predictions()
        with self.assertRaisesRegex(ValueError, "checkpoint asset|differs from"):
            native_batch.predict(args)
        self.assertFalse(args.out.exists())
        self.assertFalse(args.heads_out.exists())

    def test_canonical_holdout(self):
        from test_training import PairedTrainingTests
        fixture = PairedTrainingTests("test_paired_scores_and_serving_evidence")
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        args = native_batch.parser().parse_args(["predict", "--split", "holdout", "--dataset", str(fixture.data),
               "--derived", str(fixture.derived), "--checkpoint", str(self.checkpoint), "--adapter", str(self.adapter),
               "--max-holdout", "1", "--out", str(self.root / "held.csv"), "--device", "cpu"])
        expected = native_batch.split_images(args)
        self.assertEqual(len(expected), 1)
        self.assertEqual(native_batch.predict(args, lambda _: self.classifier)["image_count"], 1)
        self.assertEqual(set(batch.read_predictions(args.out)), {expected[0][0]})


if __name__ == "__main__":
    details = argparse.ArgumentParser(add_help=False)
    details.add_argument("--processor", type=Path)
    details.add_argument("--work-dir", type=Path)
    args, extras = details.parse_known_args()
    NativeIntegrationTests.processor = args.processor
    NativeIntegrationTests.work = args.work_dir
    unittest.main(argv=[sys.argv[0], *extras])
