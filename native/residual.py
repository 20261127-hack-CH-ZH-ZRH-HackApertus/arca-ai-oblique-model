"""Load the measured SiLU residual and apply it before the frozen native answer rows."""

import hashlib

import torch
from safetensors import safe_open
from torch.nn import functional as F

from . import rows


FORMAT = "galaxus-experimental-silu-hidden-residual-v1"
ARTIFACT_SHA256 = "a6fea23d2a7ae27df929cbd2f3f7a3cd86f8fc90e5f02e6be2072c43f97ec07c"
ANCHOR_SHA256 = "a56a50a61fa866eb43fa58d5ca69a952aacc38da2a8c32b161aa4cba8b5c235f"
MERGED_HEAD_SHA256 = "d18fdfccd4e0bec1faeaf5aae0148446f248fe798969b653bf725138cc8a77cb"
MAX_PIXELS = 65536


def load(model, token_ids, checkpoint, artifact, artifact_sha256):
    """Validate this frozen artifact against its single 9,487-image ridge anchor."""
    if artifact_sha256 != ARTIFACT_SHA256:
        raise ValueError("unrecognised frozen residual artifact digest")
    expected = {"format": FORMAT, "anchor_sha256": ANCHOR_SHA256, "max_pixels": str(MAX_PIXELS),
                "checkpoint": rows.checkpoint_fingerprint(checkpoint), "protocol": rows.protocol_fingerprint(token_ids)}
    n = len(token_ids)
    width = model.lm_head.weight.shape[1]
    shapes = {"head": (n, width), "center": (width,), "projection": (width, 384), "scale": (384,),
              "down": (384, 128), "up": (128, n), "inverse": (width, n)}
    with safe_open(artifact, framework="pt", device="cpu") as source:
        if source.metadata() != expected or set(source.keys()) != shapes.keys():
            raise ValueError("residual checkpoint, anchor, protocol, image area or tensor keys differ")
        tensors = {name: source.get_tensor(name) for name in shapes}
    if model.lm_head.weight.dtype != torch.bfloat16:
        raise ValueError("residual requires a native BF16 answer head")
    for name, tensor in tensors.items():
        dtype = torch.bfloat16 if name == "head" else torch.float32
        if tensor.shape != shapes[name] or tensor.dtype != dtype or not torch.isfinite(tensor).all():
            raise ValueError(f"invalid residual tensor {name}")
    head_bytes = tensors["head"].contiguous().view(torch.uint8).numpy().tobytes()
    if hashlib.sha256(head_bytes).hexdigest() != MERGED_HEAD_SHA256:
        raise ValueError("residual answer rows differ from the independently merged native anchor")
    if (tensors["scale"] <= 0).any():
        raise ValueError("residual scale must be positive")
    return tensors


def logits(states, *, head, center, projection, scale, down, up, inverse):
    """Match the CPU scoring order and BF16 round trip used to freeze the adapter."""
    if states.dtype != torch.bfloat16:
        raise ValueError("residual requires native BF16 image states")
    x = states.to(device="cpu", dtype=torch.float32)
    z = ((x - center) @ projection) * scale
    residual = F.silu(z @ down) @ up
    hidden = (x + residual @ inverse.T).to(head.dtype)
    return hidden @ head.T
