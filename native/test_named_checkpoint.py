import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from native.named_checkpoint import SNAPSHOTS, git_blob, verify_checkpoint


class NamedCheckpointTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(scratch.cleanup)
        self.checkpoint = Path(scratch.name)
        self.content = b"small-test-shard"
        pointer = b"version https://git-lfs.github.com/spec/v1\noid sha256:" + hashlib.sha256(self.content).hexdigest().encode() + b"\nsize 16\n"
        regular = {"config.json": git_blob(b"small"), "model.safetensors.index.json": git_blob(b"index")}
        lfs = {"part.safetensors": (16, git_blob(pointer))}
        registry = {"small": ("one", regular, lfs),
                    "big": ("two", {**regular, "config.json": git_blob(b"large")}, lfs)}
        registry_patch = patch.dict(SNAPSHOTS, registry)
        registry_patch.start()
        self.addCleanup(registry_patch.stop)
        for name, data in (("config.json", b"small"), ("model.safetensors.index.json", b"index"), ("part.safetensors", self.content)):
            (self.checkpoint / name).write_bytes(data)

    def test_exact_snapshot_and_wrong_declared_size(self):
        verify_checkpoint(self.checkpoint, "small")
        with self.assertRaisesRegex(ValueError, "config.json differs"):
            verify_checkpoint(self.checkpoint, "big")
        with self.assertRaisesRegex(ValueError, "model ID"):
            verify_checkpoint(self.checkpoint, "unknown")

    def test_same_size_weight_corruption(self):
        (self.checkpoint / "part.safetensors").write_bytes(self.content[::-1])
        with self.assertRaisesRegex(ValueError, "part.safetensors differs"):
            verify_checkpoint(self.checkpoint, "small")

    def test_wrong_index_and_shadowing_weights(self):
        extra = self.checkpoint / "model.safetensors"
        extra.touch()
        with self.assertRaisesRegex(ValueError, "unexpected checkpoint asset"):
            verify_checkpoint(self.checkpoint, "small")
        extra.unlink()
        (self.checkpoint / "model.safetensors.index.json").write_bytes(b"x")
        with self.assertRaisesRegex(ValueError, "index.json differs"):
            verify_checkpoint(self.checkpoint, "small")


if __name__ == "__main__":
    unittest.main()
