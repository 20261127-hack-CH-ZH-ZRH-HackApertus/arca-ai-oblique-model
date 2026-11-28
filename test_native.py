"""CPU smoke tests for native Apertus decision adapters, using synthetic images and random weights.

Stage the processor files from swiss-ai/tiny-processor-apertus1p5 at revision
d47e9654542de60bee98915d7be2bece43c76c1e and run in the training environment:
python -B test_native.py --processor /path/to/tiny-processor --work-dir /private/scratch -v
"""

import argparse
import json
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

try:
    import torch
    from PIL import Image
    from transformers import Apertus1p5Config, Apertus1p5ForConditionalGeneration, AutoProcessor
except ImportError:
    torch = None
else:
    from contract import CLASSES
    from native import lora, protocol, rows as native
    from native.predictor import load_predictor
    from native.train import main as train_main
    import test_training


PIXELS = 32768


def without_grad(fn):
    return torch.no_grad()(fn) if torch is not None else fn


def write_tiny_checkpoint(processor_path, checkpoint):
    processor = AutoProcessor.from_pretrained(processor_path, local_files_only=True, trust_remote_code=False)
    tokenizer = processor.tokenizer
    if (tokenizer.vocab_size, tokenizer.image_token_id, len(tokenizer)) != (520, 524, 656):
        raise ValueError("provide the tiny-processor-apertus1p5 fixture named in this test's docstring")
    config = Apertus1p5Config(
        image_token_id=524, audio_token_id=527, image_token_offset=528, audio_token_offset=592,
        text_config=dict(vocab_size=656, output_vocab_size=520, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         max_position_embeddings=4096, hidden_act="silu",
                         rope_parameters={"rope_type": "default", "rope_theta": 10000.0}),
        vision_config=dict(base_channels=32, channel_multiplier=[1] * 5, num_res_blocks=1,
                           attn_resolutions=[], resolution=128, latent_channels=16, embed_dim=16,
                           codebook_size=64, spatial_scale_factor=16),
        audio_config=dict(model_type="wavtokenizer_encoder", hidden_size=32, codebook_size=64,
                          codebook_dim=32, num_filters=8, upsampling_ratios=[2, 2], num_lstm_layers=1,
                          decoder_hidden_size=32, decoder_intermediate_size=64, decoder_num_layers=1),
    )
    torch.manual_seed(2026)
    Apertus1p5ForConditionalGeneration(config).save_pretrained(checkpoint)
    processor.save_pretrained(checkpoint)


@unittest.skipIf(torch is None, "install the native Apertus dependencies")
class DecisionTests(unittest.TestCase):
    processor_path = None
    work_dir = None

    @classmethod
    def setUpClass(cls):
        if cls.processor_path is None or cls.work_dir is None:
            raise unittest.SkipTest("run test_native.py with --processor and --work-dir")
        temporary = tempfile.TemporaryDirectory(dir=cls.work_dir)
        cls.addClassCleanup(temporary.cleanup)
        cls.folder = Path(temporary.name)
        cls.checkpoint = cls.folder / "tiny"
        torch.set_num_threads(1)
        write_tiny_checkpoint(cls.processor_path, cls.checkpoint)

    def fixture_predictor(self, artifact):
        with patch("native.predictor.verify_checkpoint") as verifier:
            model_id = "swiss-ai/Apertus-v1.5-8B"
            predictor = load_predictor(self.checkpoint, artifact, "cpu", model_id=model_id)
            verifier.assert_called_once_with(self.checkpoint.resolve(), model_id)
            return predictor

    def test_deployment_rejects_random_model(self):
        with patch("native.rows.load_runtime") as loader:
            with self.assertRaisesRegex(ValueError, "checkpoint asset|differs"):
                load_predictor(self.checkpoint, None, "cpu", model_id="swiss-ai/Apertus-v1.5-8B")
            loader.assert_not_called()

    def setUp(self):
        self.model, self.processor, self.ids = native.load_runtime(self.checkpoint, "cpu")
        self.images = [Image.new("RGB", (128, 128), "black"), Image.new("RGB", (256, 96), "red")]
        for photo in self.images:
            self.addCleanup(photo.close)

    def logits(self, model):
        return torch.cat([protocol.decision_logits(model, protocol.state(image, model, self.processor, PIXELS), self.ids)
                          for image in self.images])

    def assert_six_decisions(self, logits):
        self.assertEqual(logits.shape, (len(self.images), len(self.ids)))
        for row in protocol.predictions_from_logits(logits):
            self.assertEqual(set(row), set(CLASSES))
            for field, choices in CLASSES.items():
                self.assertIn(row[field], choices)

    @without_grad
    def test_native_logits(self):
        self.assertEqual(len(set(self.ids.tolist())), 41)
        logits = self.logits(self.model)
        for i, photo in enumerate(self.images):
            inputs = protocol.prepare_image(photo, self.processor, PIXELS)
            full = self.model(**inputs, use_cache=False).logits[0, -1]
            torch.testing.assert_close(logits[i], full[self.ids])
        self.assertFalse(torch.allclose(logits[0], logits[1]))
        self.assert_six_decisions(logits)

    @without_grad
    def test_mixed_image_batch_alignment(self):
        lengths = [protocol.prepare_image(image, self.processor, PIXELS).input_ids.shape[1] for image in self.images]
        self.assertNotEqual(lengths[0], lengths[1])
        singles = self.logits(self.model)
        hidden = protocol.image_states(self.images, self.model, self.processor, PIXELS)
        batched = protocol.decision_logits(self.model, hidden, self.ids)
        torch.testing.assert_close(batched, singles, atol=1e-5, rtol=1e-4)
        self.assertEqual(protocol.predict_images(self.images, self.model, self.processor, self.ids, PIXELS),
                         protocol.predictions_from_logits(singles))

    def test_output_rows_round_trip(self):
        with torch.no_grad():
            features = torch.cat([protocol.state(image, self.model, self.processor, PIXELS) for image in self.images])
            baseline = self.logits(self.model)
            inputs = self.model.get_input_embeddings().weight.detach().clone()
        rows = []
        for i in range(len(self.images)):
            row = {"targets": {field: choices[i] for field, choices in CLASSES.items()},
                   "weights": {field: 1.0 for field in CLASSES}}
            rows.append(row)
        del rows[1]["targets"]["subject"]
        del rows[1]["weights"]["subject"]
        delta = native.fit_rows(self.model, self.ids, features, rows, epochs=2, learning_rate=0.001, l2=0.01)
        self.assertGreater(delta.norm().item(), 0)
        rows[1]["subject"] = CLASSES["subject"][-1]  # masked raw cell cannot change this fit
        masked = native.fit_rows(self.model, self.ids, features, rows, epochs=2, learning_rate=0.001, l2=0.01)
        torch.testing.assert_close(delta, masked, rtol=0, atol=0)
        artifact = self.folder / "rows.safetensors"
        native.save_adapter(artifact, delta, self.ids, self.checkpoint, PIXELS)
        fresh, _, _ = native.load_runtime(self.checkpoint, "cpu")
        self.assertEqual(native.apply_adapter(fresh, self.processor, self.ids, self.checkpoint, artifact), PIXELS)
        adapted = self.logits(fresh)
        torch.testing.assert_close(fresh.get_input_embeddings().weight, inputs)
        torch.testing.assert_close(adapted, baseline + torch.nn.functional.linear(features, delta))
        self.assert_six_decisions(adapted)
        predictor = self.fixture_predictor(artifact)
        labels, heads = predictor.with_scores(self.images[0])
        self.assertEqual(labels, protocol.predictions_from_logits(adapted)[0])
        for field, choices in CLASSES.items():
            self.assertCountEqual(heads[field], choices)
            self.assertAlmostEqual(sum(heads[field].values()), 1.0, places=6)
            self.assertEqual(max(heads[field], key=heads[field].get), labels[field])

    def test_variants_use_shared_native_holdout(self):
        fixture = test_training.PairedTrainingTests("test_paired_scores_and_serving_evidence")
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        arms = []
        for method, arm in (("rows", "original"), ("lora", "augmented")):
            work = self.folder / method
            args = argparse.Namespace(checkpoint=self.checkpoint, dataset=fixture.data, derived=fixture.derived,
                                      arm=arm, method=method, device="cpu", max_pixels=PIXELS,
                                      max_fit=None, max_holdout=None, batch_size=2, epochs=1, learning_rate=.001,
                                      seed=2026, l2=.01, rank=2, alpha=4, layers=1, accumulate=2)
            args.out = work
            with patch("native.train.parse_args", return_value=args):
                train_main()
            report = json.loads((work / "report.json").read_text())
            self.assertEqual(report["fitted"]["scored_cells"], 11)
            self.assertGreater(report["adapter_bytes"], 0)
            arms.append(report)
        first, second = arms
        self.assertEqual(first["split"]["holdout_ids_sha256"], second["split"]["holdout_ids_sha256"])
        self.assertEqual(first["frozen"], second["frozen"])
        self.assertEqual([i["split"]["fitting_records"] for i in arms], [2, 4])

    def test_attention_lora_round_trip(self):
        projections = lora.install(self.model, layers=1, rank=2, alpha=4)
        before = self.logits(self.model)
        optimizer = torch.optim.SGD([p for p in self.model.parameters() if p.requires_grad], lr=0.1)
        before[:, 0].sum().backward()
        optimizer.step()
        updated = self.logits(self.model).detach()
        self.assertFalse(torch.allclose(before.detach(), updated))
        artifact = self.folder / "lora.safetensors"
        lora.save_lora(artifact, projections, 2, 4, self.checkpoint, self.ids, PIXELS)
        fresh, _, _ = native.load_runtime(self.checkpoint, "cpu")
        lora.load_lora(fresh, self.processor, self.ids, artifact, PIXELS, self.checkpoint)
        torch.testing.assert_close(self.logits(fresh), updated, atol=1e-5, rtol=1e-4)
        self.assert_six_decisions(updated)
        self.assertEqual(self.fixture_predictor(artifact)(self.images[0]),
                         protocol.predictions_from_logits(updated)[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processor", required=True, type=Path, help="staged public tiny processor directory")
    parser.add_argument("--work-dir", required=True, type=Path, help="existing private directory for temporary files")
    settings, unittest_args = parser.parse_known_args()
    DecisionTests.processor_path = settings.processor.resolve(strict=True)
    DecisionTests.work_dir = settings.work_dir.resolve(strict=True)
    unittest.main(argv=[sys.argv[0], *unittest_args])
