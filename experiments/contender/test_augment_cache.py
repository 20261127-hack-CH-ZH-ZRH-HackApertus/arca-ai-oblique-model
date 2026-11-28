import unittest

import torch

from experiments.contender.augment_cache import join


def row(image, parent, product, transform, perspective, weight):
    return {"image_id": image, "parent_image_id": parent, "product_id": product, "transform": transform,
            "image_sha256": image + "-hash", "targets": {"perspective": perspective},
            "weights": {"perspective": weight}}


class MirrorJoinTests(unittest.TestCase):
    def setUp(self):
        self.original = [row("a", "a", "p1", "identity", "left_side", 1.0),
                         row("b", "b", "p2", "identity", "front", 1.0)]
        self.holdout = [row("c", "c", "p3", "identity", "front", 1.0)]
        self.flip = row("flip-a", "a", "p1", "horizontal_flip", "right_side", 0.5)
        adjusted = {**self.original[0], "weights": {"perspective": 0.5}}
        self.reference = {"fit": [adjusted, self.flip, self.original[1]], "holdout": self.holdout,
                          "parent_hashes": {"flip-a": "a-hash"}}
        self.states = torch.tensor([[1], [2]])
        self.mirrors = torch.tensor([[3]])

    def test_official_augmented_order_and_weight(self):
        records, states = join(self.reference, self.original, self.holdout, self.states, self.mirrors)
        self.assertEqual(records, self.reference["fit"])
        self.assertEqual(states.tolist(), [[1], [3], [2]])
        self.assertEqual(self.original[0]["weights"], {"perspective": 1.0})

    def test_rejects_stale_parent_or_holdout(self):
        changed = [{**self.holdout[0], "image_sha256": "wrong"}]
        with self.assertRaisesRegex(ValueError, "fit/holdout"):
            join(self.reference, self.original, changed, self.states, self.mirrors)
        self.reference["parent_hashes"]["flip-a"] = "wrong"
        with self.assertRaisesRegex(ValueError, "checksum"):
            join(self.reference, self.original, self.holdout, self.states, self.mirrors)

    def test_subset_requires_opt_in_and_preserves_prefix(self):
        with self.assertRaisesRegex(ValueError, "fit/holdout"):
            join(self.reference, self.original[:1], self.holdout, self.states[:1], self.mirrors)
        records, states = join(self.reference, self.original[:1], self.holdout, self.states[:1],
                               self.mirrors, allow_subset=True)
        self.assertEqual(records, self.reference["fit"][:2])
        self.assertEqual(states.tolist(), [[1], [3]])
        with self.assertRaisesRegex(ValueError, "fit/holdout"):
            join(self.reference, self.original[1:], self.holdout, self.states[1:], self.mirrors, allow_subset=True)


if __name__ == "__main__":
    unittest.main()
