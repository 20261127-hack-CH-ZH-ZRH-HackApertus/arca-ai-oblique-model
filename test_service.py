import asyncio
import threading
import base64
import io
import hashlib
import json
import os
import tempfile
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import httpx
from fastapi.testclient import TestClient
from PIL import Image

from app import NativeApertus, create_app
from config import Config
from contract import CLASSES
from services import ApertusHTTP, ModelFailure, decode_input, image_message


LABELS = {field: labels[0] for field, labels in CLASSES.items()}


def photo():
    output = io.BytesIO()
    Image.new("RGBA", (8, 5), (0, 0, 0, 0)).save(output, format="PNG")
    return {"image_base64": base64.b64encode(output.getvalue()).decode("ascii")}


class StubModel:
    def __init__(self):
        self.result = LABELS
        self.calls = 0

    async def classify(self, image, metadata, helper):
        self.calls += 1
        assert image.getpixel((0, 0)) == (255, 255, 255)
        return self.result

    async def ready(self):
        return False

    async def close(self):
        pass


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.config = Config("fixture-oblique-token", "fixture-apertus")
        self.model = StubModel()
        self.client = self.enterContext(TestClient(create_app(self.config, self.model)))
        self.headers = {"Authorization": "Bearer " + self.config.api_key}

    def test_production_configuration_accepts_only_named_models(self):
        env = {"OBLIQUE_API_KEY": "fixture-oblique-token", "APERTUS_API_KEY": "fixture-apertus-token",
               "APERTUS_BASE_URL": "http://apertus.invalid/v1", "APERTUS_MODEL": "swiss-ai/Apertus-v1.5-8B"}
        with patch.dict(os.environ, env, clear=True):
            self.assertEqual(Config.from_env().model, env["APERTUS_MODEL"])
            os.environ["APERTUS_MODEL"] = "unrelated"
            with self.assertRaisesRegex(ValueError, "approved Swiss AI"):
                Config.from_env()

    def test_authentication_and_readiness(self):
        self.assertEqual(self.client.get("/healthz").status_code, 200)
        self.assertEqual(self.client.get("/readyz").status_code, 503)
        self.assertEqual(self.client.post("/v1/classify", json=photo()).status_code, 401)
        self.assertEqual(self.model.calls, 0)

    def test_full_classification_and_empty_metadata(self):
        value = self.client.post("/v1/classify", json=photo(), headers=self.headers)
        self.assertEqual(value.status_code, 200)
        self.assertEqual(value.json()["labels"], LABELS)
        self.assertEqual([s["step"] for s in value.json()["trace"]], ["decode_image", "apertus_classify"])
        self.assertNotIn("heads", value.json())
        self.assertNotIn("model_revision", value.json())
        self.assertNotIn("adapter_sha256", value.json())
        digest = hashlib.sha256(base64.b64decode(photo()["image_base64"])).hexdigest()
        self.assertEqual(value.json()["image_sha256"], digest)
        second = self.client.post("/v1/classify", json=photo(), headers=self.headers)
        self.assertNotEqual(value.json()["trace_id"], second.json()["trace_id"])
        self.assertEqual(second.json()["image_sha256"], digest)
        self.assertEqual(self.model.calls, 2)

    def test_native_receipts_include_only_loaded_artifacts(self):
        from native.named_checkpoint import SNAPSHOTS

        revision = SNAPSHOTS["swiss-ai/Apertus-v1.5-8B"][0]
        adapter = hashlib.sha256(b"fixture adapter").hexdigest()
        for provenance in ({"model_revision": revision}, {"model_revision": revision, "adapter_sha256": adapter}):
            with self.subTest(provenance=provenance):
                model = object.__new__(NativeApertus)
                model.lock = asyncio.Lock()
                model.predict = SimpleNamespace(provenance=provenance, with_scores=lambda image: (LABELS, {}))
                with TestClient(create_app(self.config, model)) as client:
                    reply = client.post("/v1/classify", json=photo(), headers=self.headers)
                self.assertEqual(reply.status_code, 200)
                self.assertEqual({k: v for k, v in reply.json().items() if k in {"model_revision", "adapter_sha256"}},
                                 provenance)

    @unittest.skipUnless(find_spec("torch") and find_spec("safetensors"), "native runtime required")
    def test_predictor_reports_bytes_merged_during_adapter_rotation(self):
        import torch
        from safetensors.torch import save_file
        from native.named_checkpoint import SNAPSHOTS
        from native.predictor import load_predictor

        model_id = "swiss-ai/Apertus-v1.5-8B"
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder)
            source = checkpoint / "adapter.safetensors"
            save_file({"delta": torch.ones(1)}, source)
            original = source.read_bytes()

            def merge(model, processor, ids, checkpoint, snapshot):
                source.write_bytes(b"replacement")
                self.assertEqual(snapshot.read_bytes(), original)
                return 65536

            with patch("native.predictor.verify_checkpoint") as verify, \
                    patch("native.rows.load_runtime", return_value=(None, None, None)), \
                    patch("native.rows.apply_adapter", side_effect=merge):
                fitted = load_predictor(checkpoint, source, "cpu", model_id=model_id)
                verify.assert_called_once_with(checkpoint.resolve(), model_id)
                frozen = load_predictor(checkpoint, None, "cpu", model_id=model_id)
            self.assertEqual(frozen.provenance, {"model_revision": SNAPSHOTS[model_id][0]})
            expected_digest = hashlib.sha256(original).hexdigest()
            self.assertEqual(fitted.provenance, {**frozen.provenance, "adapter_sha256": expected_digest})

    def test_authenticated_training_status(self):
        self.assertEqual(self.client.get("/v1/training/status").status_code, 401)
        self.assertEqual(self.client.get("/v1/training/status", headers=self.headers).json()["phase"], "idle")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "progress.json"
            config = replace(self.config, status_file=path)
            with TestClient(create_app(config, self.model)) as client:
                url = "/v1/training/status"
                self.assertEqual(client.get(url, headers=self.headers).json()["phase"], "idle")
                measured = {"phase": "validation_prefill", "step": 16, "total_steps": 160,
                            "elapsed_seconds": 4.2, "updated_at": 1795860000}
                path.write_text(json.dumps(measured))
                self.assertEqual(client.get(url, headers=self.headers).json(), {**measured, "phase": "evaluating"})
                path.write_text('{"private": "sensitive-path"}')
                bad = client.get(url, headers=self.headers)
                self.assertEqual(bad.status_code, 503)
                self.assertNotIn("sensitive-path", bad.text)

    def test_requires_native_answer(self):
        self.model.result = {**LABELS, "subject": "bad-output"}
        value = self.client.post("/v1/classify", json=photo(), headers=self.headers)
        self.assertEqual(value.status_code, 502)
        self.assertNotIn("labels", value.json())

    def test_untrusted_input(self):
        for bad in ({**photo(), "metadata": {"source": "unknown"}}, {"image_base64": "bad"},
                    {**photo(), "image_url": "https://example.invalid"}):
            self.assertEqual(self.client.post("/v1/classify", json=bad, headers=self.headers).status_code, 422)
        self.assertEqual(self.model.calls, 0)

    def test_prompt_preserves_inline_pixels_and_treats_catalogue_as_data(self):
        image, _, _ = decode_input(photo(), self.config)
        label = "untrusted title"
        messages = image_message(image, {"product_title": label}, None)
        self.assertNotIn(label, messages[0]["content"])
        self.assertTrue(messages[1]["content"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
        self.assertEqual(json.loads(messages[1]["content"][1]["text"])["catalogue"]["product_title"], label)


class WireTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancelled_request_keeps_worker_exclusive(self):
        entered, allow_exit = threading.Event(), threading.Event()
        seen = []
        class Predictor:
            def with_scores(self, image):
                seen.append(image)
                if image == "one":
                    entered.set()
                    allow_exit.wait(2)
                return LABELS, {}
        model = object.__new__(NativeApertus)
        model.predict, model.lock = Predictor(), asyncio.Lock()
        first = asyncio.create_task(model.classify("one", {}, None))
        self.assertTrue(await asyncio.to_thread(entered.wait, 1))
        first.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await first
        self.assertTrue(model.lock.locked())
        second = asyncio.create_task(model.classify("two", {}, None))
        await asyncio.sleep(0)
        self.assertEqual(seen, ["one"])
        allow_exit.set()
        await asyncio.wait_for(second, 2)
        self.assertEqual(seen, ["one", "two"])
        self.assertFalse(model.lock.locked())

    async def test_upstream_schema_and_identity(self):
        config = Config("fixture-oblique-token", "fixture-apertus", "http://upstream.invalid/v1", "fixture-apertus-token")
        model = ApertusHTTP(config)
        await model.close()
        output = {"model": config.model, "choices": [{"message": {"content": json.dumps(LABELS)}}]}

        def generate(req):
            self.assertEqual(req.url.path, "/v1/chat/completions")
            self.assertEqual(req.headers["Authorization"], "Bearer " + config.upstream_key)
            self.assertEqual(json.loads(req.content)["model"], config.model)
            return httpx.Response(200, json=output)

        async with httpx.AsyncClient(transport=httpx.MockTransport(generate), base_url=config.upstream + "/",
                                     headers={"Authorization": "Bearer " + config.upstream_key}) as client:
            model.client = client
            img = Image.new("RGB", (2, 2))
            self.assertEqual(await model.classify(img, {}, None), LABELS)
            output["model"] = "mismatched"
            with self.assertRaises(ModelFailure):
                await model.classify(img, {}, None)
            output["model"] = config.model
            output["choices"][0]["message"]["content"] = json.dumps({**LABELS, "unexpected": True})
            with self.assertRaises(ModelFailure):
                await model.classify(img, {}, None)
