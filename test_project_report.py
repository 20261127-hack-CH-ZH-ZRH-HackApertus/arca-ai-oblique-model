"""Offline projection of measured, matched native Apertus holdout receipts."""

import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import unittest

from native.project_report import export


ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evidence" / "native-pilot-384"
MODEL = "swiss-ai/Apertus-v1.5-8B"
BASE_REVISION = "3b9f74b85572c52584f53c8bc56639d4516fcc12"
PREVIOUS = b"previous complete summary\n"


class ProjectReportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.original = self.work / "original.json"
        self.augmented = self.work / "augmented.json"
        self.output = self.work / "summary.json"
        for path in (self.original, self.augmented):
            shutil.copyfile(EVIDENCE / path.name, path)
        self.output.write_bytes(PREVIOUS)

    def project(self, *, original=None, augmented=None, model=MODEL, revision=BASE_REVISION, output=None):
        return export(original or self.original, augmented or self.augmented, model, revision, output or self.output)

    def rejected(self, **kwargs):
        inputs = [self.original.read_bytes(), self.augmented.read_bytes()]
        with self.assertRaises((ValueError, OSError)):
            self.project(**kwargs)
        self.assertEqual([self.original.read_bytes(), self.augmented.read_bytes()], inputs)
        self.assertEqual(self.output.read_bytes(), PREVIOUS)

    def test_checked_in_projection_matches_byte_for_byte(self):
        self.project()
        self.assertEqual(self.output.read_bytes(), (EVIDENCE / "training.json").read_bytes())

    def test_augmented_uses_its_own_identity_fit_count_and_duration_when_it_wins(self):
        original = json.loads(self.original.read_bytes())
        augmented = json.loads(self.augmented.read_bytes())
        original["fitted"], augmented["fitted"] = augmented["fitted"], original["fitted"]
        self.original.write_text(json.dumps(original))
        self.augmented.write_text(json.dumps(augmented))
        self.project()
        summary = json.loads(self.output.read_bytes())
        self.assertEqual(summary["revision"], augmented["adapter_sha256"])
        self.assertEqual(summary["fit_seconds"], augmented["elapsed_seconds"]["fit_and_merge"])
        self.assertEqual(summary["fit_images"], augmented["split"]["fitting_records"])
        self.assertEqual(summary["mean_macro_f1"], augmented["fitted"]["macro_f1"])
        self.assertEqual(summary["per_head_macro_f1"], {
            name: values["macro_f1"] for name, values in augmented["fitted"]["by_dimension"].items()
        })

    def test_model_revision_checkpoint_and_protocol_bind_the_pair(self):
        self.rejected(model="swiss-ai/Apertus-v1.5-70B", revision="d17c94bd367c1a9757eadcda634e560a5a8a77f6")
        self.rejected(revision="0" * 40)
        for key in ("checkpoint_sha256", "protocol_sha256"):
            with self.subTest(key=key):
                for path in (self.original, self.augmented):
                    receipt = json.loads((EVIDENCE / path.name).read_bytes())
                    receipt[key] = "a" * 64
                    path.write_text(json.dumps(receipt))
                self.rejected()

    def test_substitution_of_holdout_baseline_settings_or_scoring(self):
        for change in ("holdout", "baseline", "settings", "scores", "heads", "support", "cells"):
            with self.subTest(change=change):
                receipt = json.loads((EVIDENCE / "augmented.json").read_bytes())
                if change == "holdout":
                    receipt["split"]["holdout_ids_sha256"] = "b" * 64
                elif change == "baseline":
                    receipt["frozen"] = receipt["fitted"]
                elif change == "settings":
                    receipt["settings"]["seed"] += 1
                elif change == "scores":
                    receipt["fitted"]["macro_f1"] += 0.001
                elif change == "heads":
                    del receipt["fitted"]["by_dimension"]["subject"]
                elif change == "support":
                    fitted = receipt["fitted"]
                    fitted["by_dimension"]["subject"]["support"] -= 1
                    fitted["by_dimension"]["background"]["support"] += 1
                    fitted["weighted_f1"] = math.fsum(head["weighted_f1"] * head["support"]
                                                       for head in fitted["by_dimension"].values()) / fitted["scored_cells"]
                else:
                    receipt["fitted"]["scored_cells"] += 1
                self.augmented.write_text(json.dumps(receipt))
                self.rejected()
        shutil.copyfile(EVIDENCE / "augmented.json", self.augmented)
        self.rejected(original=self.augmented, augmented=self.original)

    def test_nonfinite_scores(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                receipt = json.loads((EVIDENCE / "augmented.json").read_bytes())
                receipt["fitted"]["by_dimension"]["subject"]["macro_f1"] = value
                self.augmented.write_text(json.dumps(receipt))
                self.rejected()

    def test_outputs_cannot_alias_an_input(self):
        for arm in (self.original, self.augmented):
            self.rejected(output=arm)
            symlink = self.work / ("symlink-" + arm.name)
            symlink.symlink_to(arm)
            self.rejected(output=symlink)
            self.assertTrue(symlink.is_symlink())
            hardlink = self.work / ("hardlink-" + arm.name)
            os.link(arm, hardlink)
            self.rejected(output=hardlink)
            self.assertTrue(hardlink.samefile(arm))

    def test_inputs_cannot_alias_each_other(self):
        self.rejected(augmented=self.original)
        symlink = self.work / "alias-original"
        symlink.symlink_to(self.original)
        self.rejected(augmented=symlink)
        hardlink = self.work / "duplicate-original"
        os.link(self.original, hardlink)
        self.rejected(augmented=hardlink)

    def test_linked_destination_directory_and_existing_linked_summary_are_preserved(self):
        alias = self.work / "linked-dir"
        alias.symlink_to(self.work, target_is_directory=True)
        self.rejected(output=alias / self.output.name)
        alias.unlink()
        os.link(self.output, self.work / "second-summary")
        self.rejected()
        self.assertTrue((self.work / "second-summary").samefile(self.output))
