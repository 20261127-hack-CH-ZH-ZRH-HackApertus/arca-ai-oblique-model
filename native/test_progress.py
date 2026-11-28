import json
import stat
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from native import train
from native.progress import Progress, read_progress, validate_progress


class TrainingProgressTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.status = self.root / "observation" / "status.json"

    def test_optional_then_private_aggregate_updates(self):
        disabled = Progress(None)
        disabled.update("preparing_data", 0, 1)
        disabled.fail()
        self.assertEqual(list(self.root.iterdir()), [])

        progress = Progress(self.status)
        for phase in ("preparing_data", "loading_model", "validation_prefill", "fit_prefill", "fitting",
                      "saving_adapter", "postfit_prefill", "evaluating", "publishing", "completed"):
            with self.subTest(phase=phase):
                progress.update(phase, 2, 2)
                record = read_progress(self.status)
                self.assertEqual(set(record), {"phase", "step", "total_steps", "elapsed_seconds", "updated_at"})
                self.assertEqual((record["phase"], record["step"], record["total_steps"]), (phase, 2, 2))
                self.assertGreaterEqual(record["elapsed_seconds"], 0)
                self.assertGreater(record["updated_at"], 0)
                self.assertEqual(stat.S_IMODE(self.status.stat().st_mode), 0o600)
                self.assertEqual(stat.S_IMODE(self.status.parent.stat().st_mode), 0o700)

    def test_rejects_invalid_shape_enums_counts_and_json(self):
        progress = Progress(self.status)
        progress.update("fitting", 1, 3)
        valid = read_progress(self.status)
        for proposal in ([], {}, {**valid, "private_detail": "unexpected"}, {**valid, "phase": []},
                         {**valid, "phase": "unknown"}, {**valid, "phase": "completed"}, {**valid, "step": True},
                         {**valid, "total_steps": 2.5}, {**valid, "total_steps": 0}, {**valid, "step": 4},
                         {**valid, "step": -1}, {**valid, "elapsed_seconds": float("inf")},
                         {**valid, "elapsed_seconds": float("nan")}, {**valid, "elapsed_seconds": False},
                         {**valid, "updated_at": 2**53}, {**valid, "updated_at": "now"}):
            with self.subTest(proposal=proposal), self.assertRaises(ValueError):
                validate_progress(proposal)
        with self.assertRaises(ValueError):
            progress.update("fitting", 4, 3)
        self.assertEqual(valid, read_progress(self.status))
        progress.fail()
        failed = read_progress(self.status)
        self.assertEqual((failed["phase"], failed["step"], failed["total_steps"]), ("failed", 1, 3))
        duplicate = json.dumps(valid).replace("{", '{"step":0,', 1).encode()
        for broken in (duplicate, b"{}", b"{", bytes([0xff]), b" " * 1025):
            self.status.write_bytes(broken)
            with self.subTest(broken=broken[:20]), self.assertRaises(ValueError):
                read_progress(self.status)

    def test_publisher_failure_propagates_and_marks_failed(self):
        args = SimpleNamespace(out=self.root / "published", status_file=self.status)
        phases = []
        update = Progress.update

        def observe(progress, phase, step, total):
            phases.append(phase)
            return update(progress, phase, step, total)

        def complete_training(args, work, progress):
            (work / "report.json").write_text("{}")
            progress.update("evaluating", 1, 1)

        with (patch.object(train, "parse_args", return_value=args), patch.object(train, "run", complete_training),
              patch.object(Progress, "update", observe), patch.object(Path, "rename", side_effect=OSError("I/O")),
              self.assertRaisesRegex(OSError, "I/O")):
            train.main()
        self.assertIn("publishing", phases)
        self.assertNotIn("completed", phases)
        self.assertEqual(phases[-1], "failed")
        self.assertEqual(read_progress(self.status)["phase"], "failed")
        self.assertFalse(args.out.exists())
        self.assertEqual(list(self.root.glob(".oblique-fit-*")), [])

    def test_success_is_visible_only_after_publication(self):
        args = SimpleNamespace(out=self.root / "published", status_file=self.status)
        update = Progress.update

        def observe(progress, phase, step, total):
            self.assertEqual((args.out / "report.json").exists(), phase == "completed")
            return update(progress, phase, step, total)

        def finish(args, work, progress):
            (work / "report.json").write_text("{}")

        with (patch.object(train, "parse_args", return_value=args), patch.object(train, "run", finish),
              patch.object(Progress, "update", observe), patch("builtins.print")):
            train.main()
        self.assertEqual(read_progress(self.status)["phase"], "completed")


if __name__ == "__main__":
    unittest.main()
