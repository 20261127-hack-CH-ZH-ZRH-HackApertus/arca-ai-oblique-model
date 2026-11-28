import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import save_file

from contract import CLASSES
from experiments.contender import compare
from native import protocol, rows
from train import metrics


class PairedComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        products = [str(i) for i in range(100) if int.from_bytes(hashlib.sha256(str(i).encode()).digest(), "big") % 5 == 0]
        self.records = []
        for i, product in enumerate((products[0], products[0], products[0], products[1], products[2])):
            targets = {field: labels[i % 2] for field, labels in CLASSES.items()}
            if i == 2:
                targets.pop("subject")
            self.records.append({"image_id": str(i), "parent_image_id": str(i), "product_id": product,
                                 "transform": "identity", "targets": targets})
        width = sum(map(len, CLASSES.values()))
        self.ids = torch.arange(1, width + 1)
        self.base = torch.zeros(width, 2, dtype=torch.bfloat16)
        self.states = torch.eye(2, dtype=torch.bfloat16)[torch.arange(len(self.records)) % 2]
        checkpoint = self.root / "ckpt"
        checkpoint.mkdir()
        (checkpoint / "config.json").write_text('{"model_type":"apertus1p5"}')
        (checkpoint / "model.safetensors.index.json").write_text('{"weight_map":{"lm_head.weight":"part.safetensors"}}')
        save_file({"lm_head.weight": torch.zeros(width + 1, 2, dtype=torch.bfloat16)}, checkpoint / "part.safetensors")
        self.args = SimpleNamespace(cache=self.make_cache("all", range(len(self.records))), checkpoint=checkpoint,
                                    baseline=self.root / "a.safetensors", candidate=self.root / "b.safetensors",
                                    subset_cache=None, bootstrap=40, seed=2026)
        self.delta = torch.zeros_like(self.base, dtype=torch.float32)
        rows.save_adapter(self.args.baseline, self.delta, self.ids, checkpoint, 65536)
        for span in protocol.OFFSETS.values():
            self.delta[span.start:span.start + 2] = torch.eye(2)
        rows.save_adapter(self.args.candidate, self.delta, self.ids, checkpoint, 65536)

    def make_cache(self, name, indices):
        cache = self.root / name
        cache.mkdir()
        indices = list(indices)
        content = json.dumps([self.records[i] for i in indices]).encode()
        (cache / "holdout.json").write_bytes(content)
        meta = {"manifest_sha256": hashlib.sha256(content).hexdigest(), "max_pixels": "65536",
                "protocol": rows.protocol_fingerprint(self.ids)}
        save_file({"states": self.states[indices], "base": self.base, "token_ids": self.ids},
                  cache / "holdout.safetensors", metadata=meta)
        return cache

    def test_verified_subset_and_adapter_receipts(self):
        self.args.subset_cache = self.make_cache("pilot", [3, 0])
        report = compare.compare(self.args)
        self.assertEqual((report["holdout_images"], report["holdout_products"]), (2, 2))
        self.assertEqual(report["holdout_ids_sha256"], hashlib.sha256(b"0\n3").hexdigest())
        self.assertEqual(report["candidate"]["adapter_sha256"], hashlib.sha256(self.args.candidate.read_bytes()).hexdigest())
        self.assertEqual(report["candidate"]["macro_f1"], 1)
        self.assertGreater(report["candidate_minus_baseline"]["macro_f1"], 0)
        self.assertEqual(report["baseline"]["scored_cells"], 12)
        self.records[3]["targets"]["perspective"] = CLASSES["perspective"][2]
        self.args.subset_cache = self.make_cache("altered", [3])
        with self.assertRaisesRegex(ValueError, "exact record subset"):
            compare.compare(self.args)

    def test_invalid_checkpoint_cache_and_adapter_are_rejected(self):
        self.base[0, 0] = 2
        self.args.cache = self.make_cache("other", range(5))
        with self.assertRaisesRegex(ValueError, "staged checkpoint"):
            compare.compare(self.args)
        self.base[0, 0] = 0
        self.args.cache = self.make_cache("valid", range(5))
        self.args.candidate = self.root / "wrong.safetensors"
        rows.save_adapter(self.args.candidate, self.delta[:, :1], self.ids, self.args.checkpoint, 65536)
        with self.assertRaisesRegex(ValueError, "shape"):
            compare.compare(self.args)
        self.args.candidate = self.root / "area.safetensors"
        rows.save_adapter(self.args.candidate, self.delta, self.ids, self.args.checkpoint, 16384)
        with self.assertRaisesRegex(ValueError, "image area mismatch"):
            compare.compare(self.args)

    def test_paired_product_resampling_matches_repeated_image_scorer(self):
        before = protocol.predictions_from_logits(self.states @ self.base.T)
        after = protocol.predictions_from_logits(self.states @ self.delta.to(torch.bfloat16).T)
        groups = sorted({r["product_id"] for r in self.records})
        rng = np.random.default_rng(38)
        observed = []
        for _ in range(50):
            indexes = [i for g in rng.integers(len(groups), size=len(groups))
                       for i, record in enumerate(self.records) if record["product_id"] == groups[g]]
            held = [self.records[i] for i in indexes]
            scores = [metrics(held, [pred[i] for i in indexes])["macro_f1"] for pred in (before, after)]
            observed.append(scores[1] - scores[0])
        receipt = compare.bootstrap_difference(self.records, before, after, 50, 38)
        np.testing.assert_allclose(receipt["percentile_95_interval"], np.quantile(observed, [.025, .975]))


if __name__ == "__main__":
    unittest.main()
