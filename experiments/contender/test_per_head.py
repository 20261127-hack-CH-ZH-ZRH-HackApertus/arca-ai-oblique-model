import sys
import unittest
from pathlib import Path

import torch

from experiments.contender.test_fit_head import training_set
from native.protocol import predictions_from_logits

sys.path.insert(0, str(Path(__file__).resolve().parent))
from per_head import logistic_design, macro_f1, native_weight, prior_scale, select_logistic, select_per_head


class PerFieldTests(unittest.TestCase):
    def test_smoothed_prior_ignores_unlabelled_examples(self):
        records = [{"targets": {"field": "a"}, "weights": {"field": 4.0}},
                   {"targets": {}, "weights": {}}]
        result = prior_scale(records, "field", ("a", "b"), 1.0, torch.zeros(1))
        torch.testing.assert_close(result, torch.tensor([[1.], [2.]]))

    def test_macro_f1_uses_classes_present_in_truth_or_prediction(self):
        score = macro_f1(torch.tensor([0, 0, 1]), torch.tensor([0, 1, 1]), 3)
        self.assertAlmostEqual(score, 2 / 3)

    def test_per_field_rows_refit_only_the_supplied_samples(self):
        features, records, original = training_set(112, 8)
        features[:, 2:] *= 0.01
        held = records[80:]
        delta, report = select_per_head(features[:80], records[:80], original)
        self.assertEqual(report["refit_rows"], 80)
        self.assertEqual(report["inner_fit_rows"] + report["inner_validation_rows"], 80)
        self.assertTrue(all(len(field["trials"]) == 12 for field in report["fields"].values()))
        native = (original.float() + delta).to(torch.bfloat16)
        predictions = predictions_from_logits(features[80:].to(torch.bfloat16) @ native.T)
        self.assertEqual(predictions, [row["targets"] for row in held])

    def test_whitening_and_bias_fold_into_native_rows(self):
        features, _, _ = training_set(60, 16)
        design, projection, mean, direction = logistic_design(features, rank=7)
        coef = torch.arange(24, dtype=torch.float32).reshape(3, 8) / 17.
        head = native_weight(coef, projection, mean, direction)
        torch.testing.assert_close(features @ head.T, design @ coef.T, atol=1e-5, rtol=1e-5)

    def test_logistic_decodes_native_rows_on_held_examples(self):
        features, records, original = training_set(80, 8)
        features[:, 2:] *= 0.05
        delta, selection = select_logistic(features[:64], records[:64], original)
        merged = (original.float() + delta).to(original.dtype)
        decisions = predictions_from_logits(features[64:].to(original.dtype) @ merged.T)
        self.assertEqual(decisions, [row["targets"] for row in records[64:]])
        self.assertEqual(len(selection["trials"]), 4)


if __name__ == "__main__":
    unittest.main()
