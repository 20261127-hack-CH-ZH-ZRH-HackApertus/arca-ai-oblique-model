"""Paired control and augmented probes must see the same held-out products."""

import csv
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from PIL import Image

from features import evidence, load_probe
from train import run


LABELS = {
    "subject": "full_product",
    "background": "white",
    "perspective": "front_angle_left",
    "individuals": "none",
    "text_classification": "none",
    "text_language": "none",
}


def product_ids(holdout):
    index = 0
    while True:
        product = f"fixture-product-{index}"
        fold = int.from_bytes(hashlib.sha256(product.encode()).digest(), "big") % 5
        if (fold == 0) == holdout:
            yield product
        index += 1


def manifest(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class PairedTrainingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(temporary.cleanup)
        self.data = Path(temporary.name)
        self.derived = self.data / "derived" / "oblique-v1"
        self.run_dir = self.data / "output"
        (self.data / "train_images").mkdir()
        (self.derived / "images").mkdir(parents=True)
        self.fit = []
        self.hold = []
        self.augmented = []
        rows = []
        fit_ids, hold_ids = product_ids(False), product_ids(True)
        for index, product in enumerate((next(fit_ids), next(fit_ids), next(hold_ids), next(hold_ids))):
            key = f"source-{index}"
            path = f"train_images/{key}.png"
            image = Image.new("RGB", (24, 18), (index * 51, 89, 37))
            image.paste((17, 135, 56), (index + 1, 2, index + 6, 8))
            image.save(self.data / path)
            labels = dict(LABELS)
            if index % 2:
                labels.update(perspective="front_angle_right", background="color")
            row = dict(image_id=key, product_id=product, image_path=path, product_type="fixture")
            for field, label in labels.items():
                row[field] = label
                row[f"{field}_source"] = "human"
                row[f"{field}_relevant"] = "true"
            if index == 3:
                row["text_language_source"] = "model"
                del labels["text_language"]
            rows.append(row)
            record = {
                "image_id": key, "product_id": product, "product_type": "fixture", "image_path": path,
                "parent_image_id": key, "transform": "identity", "targets": labels,
                "weights": dict.fromkeys(labels, 1.0),
            }
            if index >= 2:
                self.hold.append(record)
                continue
            self.fit.append(record)
            self.augmented.append({**record, "weights": {**record["weights"], "perspective": 0.5}})
            variant_key = key + "-mirror"
            variant_path = self.derived / "images" / (variant_key + ".png")
            image.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(variant_path)
            opposite = "front_angle_right" if index == 0 else "front_angle_left"
            self.augmented.append({
                **record, "image_id": variant_key, "transform": "horizontal_flip",
                "image_path": str(variant_path.relative_to(self.data)), "targets": {"perspective": opposite},
                "weights": {"perspective": 0.5},
            })
        with (self.data / "train.csv").open("w", newline="", encoding="utf-8") as target:
            writer = csv.DictWriter(target, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        manifest(self.derived / "fit-original.jsonl", self.fit)
        manifest(self.derived / "fit-augmented.jsonl", self.augmented)
        manifest(self.derived / "holdout.jsonl", self.hold)

    def train(self):
        run(self.data, self.derived, self.run_dir, device="cpu")

    def test_paired_scores_and_serving_evidence(self):
        self.train()
        report = json.loads((self.run_dir / "report.json").read_text())
        self.assertEqual(report["stage"], "visual_evidence_only")
        self.assertEqual(report["split"]["fit_original_images"], 2)
        self.assertEqual(report["split"]["fit_variant_images"], 2)
        self.assertEqual(report["split"]["holdout_products"], 2)
        before, after = (report["arms"][name] for name in ("original", "augmented"))
        self.assertEqual((before["fit_images"], after["fit_images"]), (2, 4))
        self.assertEqual((before["scored_cells"], after["scored_cells"]), (11, 11))
        for field in LABELS:
            first, second = (arm["by_dimension"][field] for arm in (before, after))
            self.assertEqual(first["support"], 1 if field == "text_language" else 2)
            self.assertEqual(first["support"], second["support"])
            if field != "perspective":
                self.assertAlmostEqual(first["macro_f1"], second["macro_f1"])
        with Image.open(self.data / self.hold[0]["image_path"]) as sample:
            for filename in ("probe.npz", "original.npz"):
                ranked = evidence(load_probe(self.run_dir / filename), sample)
                self.assertEqual(set(ranked), set(LABELS))
                for choices in ranked.values():
                    self.assertGreater(len(choices), 0)
                    self.assertLessEqual(len(choices), 3)
                    scores = [choice["score"] for choice in choices]
                    self.assertEqual(scores, sorted(scores, reverse=True))

    def test_duplicate_bytes_across_products(self):
        shutil.copyfile(self.data / self.fit[0]["image_path"], self.data / self.hold[0]["image_path"])
        with self.assertRaises(ValueError):
            self.train()

    def test_unknown_variant_parent(self):
        self.augmented[1]["parent_image_id"] = "missing-parent"
        manifest(self.derived / "fit-augmented.jsonl", self.augmented)
        with self.assertRaises(ValueError):
            self.train()

    def test_variant_with_original_perspective(self):
        self.augmented[1]["targets"]["perspective"] = self.fit[0]["targets"]["perspective"]
        manifest(self.derived / "fit-augmented.jsonl", self.augmented)
        with self.assertRaises(ValueError):
            self.train()
