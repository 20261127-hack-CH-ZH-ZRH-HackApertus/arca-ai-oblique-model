"""Fit native Apertus v1.5 answer-token rows on cached multimodal states; predict local images."""

import hashlib
import json
import os
import tempfile
from functools import lru_cache
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch.nn import functional as F
from transformers import Apertus1p5ForConditionalGeneration, AutoProcessor

from contract import CLASSES
from .protocol import CODES, OFFSETS, PROMPT, answer_ids, image_states, read_rgb


def load_runtime(checkpoint: Path, device: str):
    checkpoint = checkpoint.resolve(strict=True)
    config = json.loads((checkpoint / "config.json").read_text())
    if config.get("model_type") != "apertus1p5":
        raise ValueError("expected a native Apertus v1.5 checkpoint")
    model, info = Apertus1p5ForConditionalGeneration.from_pretrained(
        checkpoint, local_files_only=True, use_safetensors=True, dtype="auto", output_loading_info=True)
    for key, problems in info.items():
        if problems and key in {"missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs", "conversion_errors"}:
            raise ValueError(f"incompatible native checkpoint: {key} ({len(problems)} entries)")
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    if processor.tokenizer.image_token_id != model.config.image_token_id:
        raise ValueError("image token IDs differ between model and processor")
    model.eval().requires_grad_(False).to(device)
    return model, processor, answer_ids(processor, model.lm_head.out_features)


@torch.no_grad()
def extract(rows, dataset, model, processor, max_pixels, batch_size=1, progress=None, phase="fit_prefill"):
    chunks = []
    if progress is not None:
        progress.update(phase, 0, len(rows))
    for start in range(0, len(rows), batch_size):
        images = [read_rgb(row, dataset) for row in rows[start:start + batch_size]]
        chunks.append(image_states(images, model, processor, max_pixels).cpu())
        if progress is not None:
            progress.update(phase, start + len(images), len(rows))
    return torch.cat(chunks)


def fit_rows(model, token_ids, features, rows, epochs, learning_rate, l2, progress=None):
    """Fit only selected LM-head rows; each eligible field receives equal objective weight."""
    original = model.lm_head.weight.index_select(0, token_ids.to(model.device)).detach().float()
    states = features.float().to(model.device)
    delta = torch.zeros_like(original, requires_grad=True)
    targets = {}
    for d, labels in CLASSES.items():
        indexes, values, weights = [], [], []
        for i, row in enumerate(rows):
            label = row["targets"].get(d)
            if label is not None:
                indexes.append(i)
                values.append(labels.index(label))
                weights.append(row["weights"][d])
        if not values:
            raise ValueError(f"no human, relevant training labels for {d}")
        targets[d] = (torch.tensor(indexes, device=model.device), torch.tensor(values, device=model.device),
                      torch.tensor(weights, device=model.device))
    optimizer = torch.optim.Adam([delta], lr=learning_rate)
    if progress is not None:
        progress.update("fitting", 0, epochs)
    for epoch in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        logits = F.linear(states, original + delta)
        losses = [(F.cross_entropy(logits[indexes, OFFSETS[d]], values, reduction="none") * weights).sum() / weights.sum()
                  for d, (indexes, values, weights) in targets.items()]
        loss = torch.stack(losses).mean() + 0.5 * l2 * delta.square().sum(dim=1).mean()
        if not torch.isfinite(loss):
            raise ValueError("non-finite training loss")
        loss.backward()
        optimizer.step()
        if progress is not None:
            progress.update("fitting", epoch + 1, epochs)
    return delta.detach().cpu()


@lru_cache(maxsize=4)
def checkpoint_fingerprint(checkpoint):
    """Hash complete native weight shards and processor/configuration for portable adapter identity."""
    checkpoint = checkpoint.resolve(strict=True)
    index = checkpoint / "model.safetensors.index.json"
    shards = set(json.loads(index.read_text())["weight_map"].values()) if index.is_file() else {"model.safetensors"}
    if not shards or any(Path(name).name != name for name in shards):
        raise ValueError("invalid local safetensors shard index")
    names = {"config.json", "tokenizer_config.json", "tokenizer.json", "processor_config.json",
             "special_tokens_map.json", "chat_template.jinja", "preprocessor_config.json",
             "tokenizer.model", "merges.txt", "vocab.json", "model.safetensors.index.json"}
    paths = sorted({checkpoint / name for name in shards} | {checkpoint / n for n in names if (checkpoint / n).is_file()})
    value = hashlib.sha256()
    for p in paths:
        with p.open("rb") as source:
            value.update(p.name.encode() + b"\0" + hashlib.file_digest(source, "sha256").digest())
    return value.hexdigest()


def protocol_fingerprint(token_ids):
    protocol = [PROMPT, list(CLASSES.items()), CODES, token_ids.tolist(), "white-rgb-native-chat-no-thinking-v1"]
    return hashlib.sha256(json.dumps(protocol).encode()).hexdigest()


def publish(output, writer):
    """Expose a complete new artifact; an existing path is never replaced."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    with tempfile.NamedTemporaryFile(dir=output.parent, prefix=".galaxus-", delete=False) as temporary:
        path = Path(temporary.name)
    try:
        writer(path)
        os.link(path, output)
    finally:
        path.unlink(missing_ok=True)


def save_adapter(path, delta, token_ids, checkpoint, max_pixels):
    metadata = {"format": "galaxus-native-token-rows-v1", "checkpoint": checkpoint_fingerprint(checkpoint),
                "protocol": protocol_fingerprint(token_ids), "max_pixels": str(max_pixels)}
    publish(path, lambda target: save_file({"delta": delta.contiguous()}, target, metadata=metadata))


def apply_adapter(model, processor, token_ids, checkpoint, adapter):
    with safe_open(adapter, framework="pt", device="cpu") as source:
        meta = source.metadata() or {}
        if (meta.get("format") != "galaxus-native-token-rows-v1" or meta.get("checkpoint") != checkpoint_fingerprint(checkpoint)
                or meta.get("protocol") != protocol_fingerprint(token_ids)):
            raise ValueError("adapter/checkpoint or answer-token protocol mismatch")
        delta = source.get_tensor("delta")
    pixels = int(meta["max_pixels"])
    if pixels < 16384 or delta.dtype != torch.float32 or getattr(model, "_oblique_rows_merged", False):
        raise ValueError("invalid adapter precision, area or repeated merge")
    head = model.lm_head.weight
    if delta.shape != (len(token_ids), head.shape[1]) or not torch.isfinite(delta).all():
        raise ValueError("invalid answer-token update")
    if head.data_ptr() == model.get_input_embeddings().weight.data_ptr():
        head = model.lm_head.weight = torch.nn.Parameter(head.detach().clone(), requires_grad=False)
    with torch.no_grad():
        ids = token_ids.to(head.device)
        head.index_copy_(0, ids, (head.index_select(0, ids).float() + delta.to(head.device)).to(head.dtype))
    model._oblique_rows_merged = True
    return pixels
