"""Fit/merge attention LoRA for Galaxus using the native Apertus single-prefix decision protocol."""

import math
import random

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from contract import CLASSES
from . import rows as native
from .protocol import OFFSETS, state, decision_logits, read_rgb


FORMAT = "galaxus-apertus-attention-lora-v1"


class LowRankProjection(nn.Module):
    """Keep the pretrained projection fixed and compute its low-rank output correction."""
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.down = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device,
                                             dtype=torch.float32))
        self.up = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device,
                                           dtype=torch.float32))
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))

    def forward(self, inputs):
        features = F.linear(inputs, self.down.to(inputs.dtype))
        residual = F.linear(features, self.up.to(inputs.dtype))
        return self.base(inputs) + self.scale * residual


def targets(model, layers):
    blocks = model.model.language_model.layers
    if not 1 <= layers <= len(blocks):
        raise ValueError(f"--layers must be between 1 and {len(blocks)}")
    return [(f"layer.{i}.{name}", blocks[i].self_attn, name)
            for i in range(len(blocks) - layers, len(blocks)) for name in ("q_proj", "v_proj")]


def valid_shape(base, rank):
    if not isinstance(base, nn.Linear) or not 1 <= rank <= min(base.in_features, base.out_features):
        raise ValueError("expected an unmodified native linear projection with a supported LoRA rank")


def install(model, layers, rank, alpha):
    projections = targets(model, layers)
    for _, module, name in projections:
        valid_shape(getattr(module, name), rank)
    for _, module, name in projections:
        setattr(module, name, LowRankProjection(getattr(module, name), rank, alpha))
    return projections


def save_lora(path, projections, rank, alpha, checkpoint, ids, pixels):
    metadata = {"format": FORMAT, "checkpoint": native.checkpoint_fingerprint(checkpoint),
                "protocol": native.protocol_fingerprint(ids), "max_pixels": str(pixels),
                "rank": str(rank), "layers": str(len(projections) // 2), "alpha": str(alpha)}
    factors = {f"{key}.{factor}": getattr(getattr(module, name), factor).detach().cpu().contiguous()
               for key, module, name in projections for factor in ("down", "up")}
    native.publish(path, lambda out: save_file(factors, out, metadata=metadata))


@torch.no_grad()
def load_lora(model, processor, token_ids, path, max_pixels, checkpoint):
    """Validate against the loaded native runtime, then merge once into base attention weights."""
    if getattr(model, "_galaxus_lora_merged", False):
        raise ValueError("LoRA is already merged; load a fresh base checkpoint before applying another adapter")
    with safe_open(path, framework="pt", device="cpu") as source:
        meta = source.metadata() or {}
        if (meta.get("format") != FORMAT or meta.get("checkpoint") != native.checkpoint_fingerprint(checkpoint)
                or meta.get("protocol") != native.protocol_fingerprint(token_ids)
                or meta.get("max_pixels") != str(max_pixels)):
            raise ValueError("LoRA artifact, base checkpoint, decision protocol or image area mismatch")
        rank, alpha = int(meta["rank"]), float(meta["alpha"])
        if not math.isfinite(alpha) or alpha <= 0 or max_pixels < 16384:
            raise ValueError("invalid LoRA scale or image budget")
        projections = targets(model, int(meta["layers"]))
        expected = {f"{key}.{factor}" for key, _, _ in projections for factor in ("down", "up")}
        if set(source.keys()) != expected:
            raise ValueError("unexpected or missing LoRA factors")
        prepared = []
        for key, module, name in projections:
            base = getattr(module, name)
            valid_shape(base, rank)
            down, up = (source.get_tensor(f"{key}.{factor}") for factor in ("down", "up"))
            if down.shape != (rank, base.in_features) or up.shape != (base.out_features, rank):
                raise ValueError(f"LoRA shape mismatch at {key}")
            if down.dtype != torch.float32 or up.dtype != torch.float32:
                raise ValueError(f"invalid LoRA factor precision at {key}")
            weight = base.weight
            merged = torch.addmm(weight.float(), up.to(weight.device), down.to(weight.device),
                                 alpha=alpha / rank).to(weight.dtype)
            if not torch.isfinite(merged).all():
                raise ValueError(f"non-finite merged LoRA weights at {key}")
            prepared.append((weight, merged.cpu()))
    for weight, merged in prepared:
        weight.copy_(merged)
    model._galaxus_lora_merged = True
    return model


def supervised_rows(rows):
    """Each dimension has equal total loss weight regardless of missing or model-sourced labels."""
    supervised = []
    counts = {field: 0 for field in CLASSES}
    for row in rows:
        truth = {}
        for field, labels in CLASSES.items():
            label = row["targets"].get(field)
            if label is not None:
                truth[field] = labels.index(label)
                counts[field] += row["weights"][field]
        if truth:
            supervised.append((row, truth))
    if not all(counts.values()):
        raise ValueError("each field needs at least one human, relevant fitting label")
    weights = {field: len(supervised) / (len(counts) * count) for field, count in counts.items()}
    return supervised, weights


def train(args, model, processor, token_ids, dataset, fit, progress=None):
    projections = install(model, args.layers, args.rank, args.alpha)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=0.0)
    supervised, weights = supervised_rows(fit)
    order = list(range(len(supervised)))
    rng = random.Random(args.seed)
    updates_per_epoch = math.ceil(len(order) / args.accumulate)
    steps = args.epochs * updates_per_epoch
    if progress is not None:
        progress.update("fitting", 0, steps)
    for epoch in range(args.epochs):
        rng.shuffle(order)
        total = 0.0
        for start in range(0, len(order), args.accumulate):
            batch = order[start:start + args.accumulate]
            optimizer.zero_grad(set_to_none=True)
            for i in batch:
                row, truth = supervised[i]
                hidden = state(read_rgb(row, dataset), model, processor, args.max_pixels)
                logits = decision_logits(model, hidden, token_ids).float().squeeze(0)
                losses = [-logits[OFFSETS[field]].log_softmax(0)[label] * weights[field] * row["weights"][field]
                          for field, label in truth.items()]
                loss = torch.stack(losses).sum()
                if not torch.isfinite(loss):
                    raise ValueError("non-finite native decision training loss")
                (loss / len(batch)).backward()
                total += loss.detach().item()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
            optimizer.step()
            if progress is not None:
                progress.update("fitting", epoch * updates_per_epoch + start // args.accumulate + 1, steps)
        print(f"epoch={epoch + 1} supervised_images={len(order)} masked_loss={total / len(order):.6f}")
    if progress is not None:
        progress.update("saving_adapter", 0, 1)
    save_lora(args.adapter, projections, args.rank, args.alpha, args.checkpoint, token_ids, args.max_pixels)
    for _, module, name in projections:
        setattr(module, name, getattr(module, name).base)
    return sum(p.numel() for p in trainable)
