"""Synthetic regression checks for private split assembly and inference transport."""

import base64
import csv
import json
import tempfile
import threading
import unittest
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch
from urllib.error import HTTPError

import batch
from contract import CLASSES


class BatchTests(unittest.TestCase):
    def setUp(self):
        repository = Path(__file__).resolve().parent
        folder = tempfile.TemporaryDirectory(dir=repository)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.sample = self.root / "sample.csv"
        self.dev = self.root / "dev.csv"
        self.final = self.root / "final.csv"
        self.output = self.root / "output.csv"
        self.defaults = {key: choices[0] for key, choices in CLASSES.items()}
        self.guesses = {key: choices[-1] for key, choices in CLASSES.items()}
        self.sample_rows = [{"image_id": key, **self.defaults} for key in ("f1", "d2", "d1")]
        self.csv(self.sample, batch.FIELDS, self.sample_rows)
        self.manifest(self.dev, "dev", ["d1", "d2"])
        self.manifest(self.final, "final", ["f1"])
        self.args = SimpleNamespace(sample=self.sample, dev=self.dev, final=self.final, reuse_dev=None,
                                    output=self.output, workers=2)

    def csv(self, file, headers, rows):
        with file.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=headers)
            writer.writeheader()
            writer.writerows(rows)

    def manifest(self, file, split, ids):
        directory = self.root / (split + "_images")
        directory.mkdir(exist_ok=True)
        rows = []
        for key in ids:
            image = directory / (key + ".jpg")
            image.write_bytes(b"synthetic fixture")
            rows.append({"image_id": key, "image_path": str(image.relative_to(self.root)), "brand": "fixture"})
        self.csv(file, ("image_id", "image_path", "brand"), rows)

    def test_final_rows_written_in_sample_order_only_after_success(self):
        predict = Mock(return_value=self.guesses)
        self.assertEqual(batch.run(self.args, predict), (2, 1))
        self.assertEqual(predict.call_count, 3)
        self.assertEqual(list(batch.read_predictions(self.output)), ["f1", "d2", "d1"])
        self.assertEqual(set(batch.read_predictions(self.output)["d2"]), set(CLASSES))
        self.assertEqual(self.output.stat().st_mode & 0o777, 0o600)
        with self.assertRaises(FileExistsError):
            batch.run(self.args, predict)

    def test_dev_only_then_reuse_for_final(self):
        self.args.final = None
        predict_dev = Mock(return_value=self.guesses)
        batch.run(self.args, predict_dev)
        self.assertEqual(predict_dev.call_count, 2)
        rows = batch.read_predictions(self.output)
        self.assertEqual(rows["f1"], self.defaults)
        self.assertEqual(rows["d2"], self.guesses)
        self.args.final, self.args.reuse_dev = self.final, self.output
        self.args.output = self.root / "complete.csv"
        predict_final = Mock(return_value=self.guesses)
        batch.run(self.args, predict_final)
        self.assertEqual(predict_final.call_count, 1)
        self.assertEqual(predict_final.call_args.args[0].image_id, "f1")
        self.assertEqual(batch.read_predictions(self.args.output)["f1"], self.guesses)

    def test_mismatched_final_set_prevents_calls(self):
        self.manifest(self.final, "final", ["d1", "f1"])
        predict = Mock()
        with self.assertRaisesRegex(ValueError, "must match"):
            batch.run(self.args, predict)
        predict.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_duplicate_header_id_and_changed_schema_rejected(self):
        for columns, rows in [
            (batch.FIELDS[::-1], self.sample_rows),
            (batch.FIELDS, self.sample_rows + self.sample_rows[:1]),
            ((*batch.FIELDS, "subject"), self.sample_rows),
        ]:
            with self.subTest(columns=columns):
                self.csv(self.sample, columns, rows)
                with self.assertRaises(ValueError):
                    batch.read_predictions(self.sample)

    def test_bad_labels_or_failure_publish_nothing(self):
        for invalid in ({}, {"extra": "x", **self.guesses}, {**self.guesses, "subject": "INVALID"}):
            with self.assertRaises(ValueError):
                batch.run(self.args, Mock(return_value=invalid))
            self.assertFalse(self.output.exists())
        with self.assertRaises(RuntimeError):
            batch.run(self.args, Mock(side_effect=RuntimeError("test upstream failure")))
        self.assertFalse(self.output.exists())

    def test_symlink_to_sibling_and_parent_traversal_rejected(self):
        symlink = self.root / "dev_images" / "escape.jpg"
        symlink.symlink_to(self.root / "final_images" / "f1.jpg")
        for path in ("dev_images/escape.jpg", "dev_images/../final_images/f1.jpg", str(symlink)):
            with self.subTest(path=path), self.assertRaises(ValueError):
                batch.local_image(self.dev, path, "dev")

    def test_transient_http_failure_retries_while_unauthorized_fails_immediately(self):
        delivered = MagicMock()
        delivered.__enter__.return_value.read.return_value = b"ok"
        opener = Mock()
        opener.open.side_effect = [HTTPError("https://fixture.invalid", 503, "fixture", {}, None), delivered]
        with patch("batch.build_opener", return_value=opener), patch("batch.time.sleep") as sleep:
            self.assertEqual(batch.request_prediction(Mock(), 10), b"ok")
            sleep.assert_called_once_with(1)
            opener.open.side_effect = HTTPError("https://fixture.invalid", 401, "fixture", {}, None)
            with self.assertRaisesRegex(RuntimeError, "401"):
                batch.request_prediction(Mock(), 10)
            self.assertEqual(sleep.call_count, 1)

    def test_private_endpoint_validation(self):
        for endpoint in ("http://example.invalid", "https://user@example.invalid", "ftp://127.0.0.1",
                         "https://example.invalid?key=x"):
            with self.subTest(endpoint=endpoint), self.assertRaises(ValueError):
                batch.classify_endpoint(endpoint)

    def serve_fixture(self, captured):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(server):
                payload = json.loads(server.rfile.read(int(server.headers["Content-Length"])))
                captured.append((server.path, server.headers["Authorization"], payload))
                server.send_response(200 if len(captured) == 1 else 307)
                if len(captured) != 1:
                    server.send_header("Location", "/wrong")
                server.end_headers()
                server.wfile.write(json.dumps({"labels": self.guesses}).encode())

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.addCleanup(httpd.server_close)
        worker = threading.Thread(target=httpd.serve_forever, daemon=True)
        worker.start()
        self.addCleanup(worker.join)
        self.addCleanup(httpd.shutdown)
        return batch.classify_endpoint("http://%s:%d" % httpd.server_address)

    def test_tokens_only_sent_to_private_endpoint_without_redirect(self):
        captured = []
        endpoint = self.serve_fixture(captured)
        photo = batch.read_photos(self.dev, "dev")["d1"]
        classify = partial(batch.classify, photo, endpoint, "fixture-token", 5)
        self.assertEqual(classify(), self.guesses)
        with self.assertRaisesRegex(RuntimeError, "307"):
            classify()
        self.assertEqual(len(captured), 2)
        path, header, body = captured[0]
        self.assertEqual((path, header), ("/v1/classify", "Bearer fixture-token"))
        self.assertEqual(base64.b64decode(body["image_base64"]), b"synthetic fixture")
        self.assertEqual(body["metadata"], {"brand": "fixture"})


if __name__ == "__main__":
    unittest.main()
