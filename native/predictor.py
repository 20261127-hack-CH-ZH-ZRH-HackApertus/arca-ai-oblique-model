"""Load a frozen or fitted multimodal classifier from a staged Apertus v1.5 checkpoint."""

import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from safetensors import safe_open

from . import lora, residual, rows
from .named_checkpoint import SNAPSHOTS, verify_checkpoint
from contract import CLASSES
from .protocol import OFFSETS, decision_logits, predictions_from_logits, state


class Classifier:
    """Infer six allowed-token decisions and, when requested, their conditional scores."""

    def __init__(self, model, processor, ids, max_pixels, *, provenance=None, residual_tensors=None):
        self.model = model
        self.processor = processor
        self.ids = ids
        self.max_pixels = max_pixels
        self.provenance = provenance or {}
        self.residual_tensors = residual_tensors

    def logits(self, hidden):
        if self.residual_tensors is not None:
            return residual.logits(hidden, **self.residual_tensors)
        return decision_logits(self.model, hidden, self.ids)

    def __call__(self, image):
        labels, _ = self.with_scores(image)
        return labels

    @torch.inference_mode()
    def with_scores(self, image):
        hidden = state(image, self.model, self.processor, self.max_pixels)
        logits = self.logits(hidden).float()
        if not torch.isfinite(logits).all():
            raise ValueError("native classifier produced non-finite logits")
        labels = predictions_from_logits(logits)[0]
        heads = {field: dict(zip(classes, logits[0, OFFSETS[field]].softmax(0).tolist(), strict=True))
                 for field, classes in CLASSES.items()}
        return labels, heads


def load_predictor(checkpoint, adapter, device, *, model_id):
    checkpoint = Path(checkpoint).resolve(strict=True)
    verify_checkpoint(checkpoint, model_id)
    model, processor, ids = rows.load_runtime(checkpoint, device)
    provenance = {"model_revision": SNAPSHOTS[model_id][0]}
    max_pixels = 262144
    residual_tensors = None
    if adapter is not None:
        # Both safetensors readers must see the bytes that were hashed, even during a rollout.
        with NamedTemporaryFile(suffix=".safetensors", delete_on_close=False) as snapshot:
            digest = hashlib.sha256()
            with Path(adapter).open("rb") as source:
                while chunk := source.read(1024 * 1024):
                    digest.update(chunk)
                    snapshot.write(chunk)
            snapshot.flush()
            artifact = Path(snapshot.name)
            with safe_open(artifact, framework="pt", device="cpu") as record:
                metadata = record.metadata() or {}
            if metadata.get("format") == lora.FORMAT:
                max_pixels = int(metadata["max_pixels"])
                lora.load_lora(model, processor, ids, artifact, max_pixels, checkpoint)
            elif metadata.get("format") == residual.FORMAT:
                residual_tensors = residual.load(model, ids, checkpoint, artifact, digest.hexdigest())
                max_pixels = residual.MAX_PIXELS
                provenance["anchor_sha256"] = residual.ANCHOR_SHA256
            else:
                max_pixels = rows.apply_adapter(model, processor, ids, checkpoint, artifact)
            provenance["adapter_sha256"] = digest.hexdigest()

    return Classifier(model, processor, ids, max_pixels, provenance=provenance, residual_tensors=residual_tensors)
