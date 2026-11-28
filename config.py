"""Runtime settings, supplied by the owner of this private classifier."""
import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from native.named_checkpoint import SNAPSHOTS


def secret(name):
    filename = os.environ.get(name + "_FILE")
    value = Path(filename).read_text().strip() if filename else os.environ.get(name, "").strip()
    if len(value) < 16 or not value.isascii() or any(c.isspace() for c in value) or value.startswith("replace-"):
        raise ValueError(f"configure {name} or {name}_FILE with a private credential")
    return value


def batch_token():
    return secret("OBLIQUE_API_KEY")


def optional_path(name):
    return Path(os.environ[name]).resolve(strict=True) if os.environ.get(name) else None


@dataclass(frozen=True)
class Config:
    api_key: str = field(repr=False)
    model: str
    upstream: str | None = None
    upstream_key: str | None = field(default=None, repr=False)
    probe: Path | None = None
    checkpoint: Path | None = None
    adapter: Path | None = None
    status_file: Path | None = None
    device: str = "cuda"
    request_bytes: int = 16 * 1024 * 1024
    image_pixels: int = 16_000_000
    parallel: int = 4
    timeout: int = 120
    max_edge: int = 1536

    @classmethod
    def from_env(cls):
        key = batch_token()
        model = os.environ["APERTUS_MODEL"].strip()
        if model not in SNAPSHOTS:
            raise ValueError("APERTUS_MODEL must be an approved Swiss AI Apertus v1.5 model ID")
        checkpoint, adapter = optional_path("OBLIQUE_CHECKPOINT"), optional_path("OBLIQUE_ADAPTER")
        if adapter and not checkpoint:
            raise ValueError("an adapter requires its matching native checkpoint")
        url, upstream_key = None, None
        if checkpoint is None:
            url = os.environ["APERTUS_BASE_URL"].rstrip("/")
            parsed = urlsplit(url)
            if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username is not None or parsed.password is not None or parsed.query or parsed.fragment:
                raise ValueError("APERTUS_BASE_URL must be an HTTP(S) model service base URL")
            upstream_key = secret("APERTUS_API_KEY")
        parallel = int(os.environ.get("OBLIQUE_PARALLEL", "4"))
        timeout = int(os.environ.get("OBLIQUE_TIMEOUT_SECONDS", "120"))
        if not 1 <= parallel <= 64 or not 1 <= timeout <= 600:
            raise ValueError("invalid concurrency or timeout")
        device = os.environ.get("OBLIQUE_DEVICE", "cuda")
        if device not in {"cuda", "cpu", "mps"}:
            raise ValueError("unsupported native device")
        return cls(key, model, url, upstream_key, optional_path("OBLIQUE_PROBE"), checkpoint, adapter,
                   status_file=Path(os.environ["OBLIQUE_TRAINING_STATUS_FILE"]) if os.environ.get("OBLIQUE_TRAINING_STATUS_FILE") else None,
                   device=device, parallel=parallel, timeout=timeout)
