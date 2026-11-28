"""Load a frozen or fitted multimodal classifier from a staged Apertus v1.5 checkpoint."""

from pathlib import Path

import torch
from safetensors import safe_open

from . import lora, rows
from .named_checkpoint import verify_checkpoint
from contract import CLASSES
from .protocol import OFFSETS, decision_logits, predictions_from_logits, state


class Classifier:
    """Infer six allowed-token decisions and, when requested, their conditional scores."""

    def __init__(self, model, processor, ids, max_pixels):
        self.model = model
        self.processor = processor
        self.ids = ids
        self.max_pixels = max_pixels

    def __call__(self, image):
        labels, _ = self.with_scores(image)
        return labels

    @torch.inference_mode()
    def with_scores(self, image):
        hidden = state(image, self.model, self.processor, self.max_pixels)
        logits = decision_logits(self.model, hidden, self.ids).float()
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
    max_pixels = 262144
    if adapter is not None:
        artifact = Path(adapter).resolve(strict=True)
        with safe_open(artifact, framework="pt", device="cpu") as record:
            metadata = record.metadata() or {}
        if metadata.get("format") == lora.FORMAT:
            max_pixels = int(metadata["max_pixels"])
            lora.load_lora(model, processor, ids, artifact, max_pixels, checkpoint)
        else:
            max_pixels = rows.apply_adapter(model, processor, ids, checkpoint, artifact)

    return Classifier(model, processor, ids, max_pixels)
