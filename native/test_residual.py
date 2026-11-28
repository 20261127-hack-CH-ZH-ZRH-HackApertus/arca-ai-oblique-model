import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file

import native_batch
from contract import CLASSES
from native import predictor, protocol, residual, rows


class FrozenResidualTests(unittest.TestCase):
    def test_snapshot_validation_and_normal_single_batch_parity(self):
        with tempfile.TemporaryDirectory() as out:
            folder = Path(out)
            path = folder / "residual.safetensors"
            ids = torch.arange(sum(map(len, CLASSES.values())))
            width = 48
            rng = torch.Generator().manual_seed(230)
            head = torch.randn(len(ids), width, generator=rng).bfloat16()
            tensors = {"head": head, "center": torch.randn(width, generator=rng),
                       "projection": torch.randn(width, 384, generator=rng) / width**.5,
                       "scale": torch.ones(384), "down": torch.randn(384, 128, generator=rng) / 384**.5,
                       "up": torch.randn(128, len(ids), generator=rng) / 128**.5,
                       "inverse": torch.linalg.pinv(head.float(), rtol=1e-6)}
            meta = {"format": residual.FORMAT, "anchor_sha256": residual.ANCHOR_SHA256,
                    "max_pixels": str(residual.MAX_PIXELS), "checkpoint": "f" * 64,
                    "protocol": rows.protocol_fingerprint(ids)}
            save_file(tensors, path, metadata=meta)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            states = torch.randn(2, width, generator=rng).bfloat16()
            model = SimpleNamespace(lm_head=SimpleNamespace(weight=torch.zeros_like(head)))
            with (patch.object(predictor, "verify_checkpoint"), patch.object(rows, "checkpoint_fingerprint",
                        return_value=meta["checkpoint"]), patch.object(rows, "load_runtime", return_value=(model, None, ids)),
                  patch.object(residual, "ARTIFACT_SHA256", digest),
                  patch.object(residual, "MERGED_HEAD_SHA256", hashlib.sha256(head.view(torch.uint8).numpy()).hexdigest())):
                loaded = predictor.load_predictor(folder, path, "cpu", model_id="swiss-ai/Apertus-v1.5-8B")
                self.assertEqual(loaded.provenance["adapter_sha256"], digest)
                self.assertEqual(loaded.provenance["anchor_sha256"], residual.ANCHOR_SHA256)
                self.assertEqual(loaded.max_pixels, residual.MAX_PIXELS)
                z = (states.float() - tensors["center"]) @ tensors["projection"] * tensors["scale"]
                r = torch.nn.functional.silu(z @ tensors["down"]) @ tensors["up"]
                expected = (states.float() + r @ tensors["inverse"].T).bfloat16() @ head.T
                torch.testing.assert_close(loaded.logits(states), expected, rtol=0, atol=0)
                with patch.object(protocol, "image_states", return_value=states):
                    batch = native_batch.classify_batch(loaded, [None, None], with_heads=True)
                with patch.object(predictor, "state", return_value=states[:1]):
                    self.assertEqual(loaded(None), batch[0][0])
                    self.assertEqual(loaded.with_scores(None), batch[0])
                with self.assertRaisesRegex(ValueError, "digest"):
                    residual.load(model, ids, folder, path, "0" * 64)
                save_file(tensors, path, metadata={**meta, "anchor_sha256": "0" * 64})
                with self.assertRaisesRegex(ValueError, "checkpoint, anchor"):
                    residual.load(model, ids, folder, path, digest)


if __name__ == "__main__":
    unittest.main()
