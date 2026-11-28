import unittest

import torch

from contract import CLASSES
from experiments.contender.fit_head import _grouped_indices, fit_ridge_head, select_ridge_head
from native.protocol import predictions_from_logits


def training_set(count, width):
    generator = torch.Generator().manual_seed(71)
    states = torch.randn(count, width, generator=generator)
    states[:, 0] = 3.0
    bits = torch.arange(count) % 2
    states[:, 1] = bits.float() * 2 - 1
    records = []
    for i, bit in enumerate(bits.tolist()):
        targets = {field: choices[bit] for field, choices in CLASSES.items()}
        records.append({"image_id": f"image{i}", "product_id": f"product{i // 2}",
                        "transform": "identity", "targets": targets, "weights": dict.fromkeys(targets, 1.0)})
    base = torch.randn(sum(map(len, CLASSES.values())), width, generator=generator).to(torch.bfloat16)
    return states, records, base


class RidgeHeadTests(unittest.TestCase):
    def test_delta_round_trip_matches_held_labels_in_primal_and_dual(self):
        for width in (4, 64):
            with self.subTest(width=width):
                states, records, base = training_set(80, width)
                # Supervised signal lies in coordinate 1. The extra columns have no signal.
                states[:, 2:] *= 0.03
                # Test masks and sample weights independently across the six fields.
                for i, row in enumerate(records[:48]):
                    field = list(CLASSES)[i % len(CLASSES)]
                    row["targets"].pop(field)
                    row["weights"].pop(field)
                    if "individuals" in row["weights"]:
                        row["weights"]["individuals"] = 0.5
                delta = fit_ridge_head(states[:48], records[:48], base)
                self.assertEqual(delta.dtype, torch.float32)
                native_rows = (base.float() + delta).to(torch.bfloat16)
                predictions = predictions_from_logits(states[48:].to(torch.bfloat16) @ native_rows.T)
                self.assertEqual(predictions, [row["targets"] for row in records[48:]])

    def test_folded_bias_tracks_weighted_frequency_on_identical_states(self):
        states, rows, base = training_set(20, 3)
        states[:] = torch.tensor([3.0, 0., 0.])
        for row in rows:
            row["weights"]["individuals"] = 3.0 if row["targets"]["individuals"] == "none" else 1.0
        delta = fit_ridge_head(states, rows, base, balance=0.0, logit_scale=1)
        start = sum(len(v) for f, v in list(CLASSES.items())[:3])
        logits = states[0] @ (base.float() + delta).T
        torch.testing.assert_close(logits[start:start + 2], torch.tensor([0.25, 0.75]))

    def test_connected_products_and_mirrors_stay_together(self):
        _, rows, _ = training_set(30, 4)
        rows[0]["image_sha256"] = rows[2]["image_sha256"] = "shared1"
        rows[3]["image_sha256"] = rows[4]["image_sha256"] = "shared2"
        rows[0]["parent_image_id"] = rows[6]["parent_image_id"] = "parent"
        rows[0]["transform"] = "horizontal_flip"
        fit, valid = _grouped_indices(rows, None, None)
        fit_products = {rows[i]["product_id"] for i in fit}
        valid_products = {rows[i]["product_id"] for i in valid}
        linked = {"product0", "product1", "product2", "product3"}
        self.assertTrue(linked.issubset(fit_products) or linked.issubset(valid_products))
        self.assertFalse(fit_products & valid_products)
        self.assertNotIn(0, valid)

    def test_selector_refits_and_records_requested_trials(self):
        states, rows, base = training_set(96, 4)
        delta, report = select_ridge_head(states, rows, base, ridges=(0.03, 0.3), balances=(0., 0.5))
        self.assertEqual(report["refit_rows"], len(rows))
        self.assertEqual(report["winner"]["macro_f1"], 1)
        self.assertEqual(len(report["trials"]), 4)
        winner = report["winner"]
        refit = fit_ridge_head(states, rows, base, ridge=winner["ridge"], balance=winner["balance"])
        torch.testing.assert_close(delta, refit)


if __name__ == "__main__":
    unittest.main()
