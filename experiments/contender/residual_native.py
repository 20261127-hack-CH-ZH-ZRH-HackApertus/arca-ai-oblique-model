"""Fit one fixed nonlinear residual on native Apertus states, applying the native LM rows last."""

import argparse
import hashlib
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch.nn import functional as F

from contract import CLASSES
from native import data, protocol
from native.rows import protocol_fingerprint
from run import load_cache


def correct(states, head, center, projection, scale, down, up, inverse):
    z = ((states.float() - center) @ projection) * scale
    residual = F.silu(z @ down) @ up
    hidden = (states.float() + residual @ inverse.T).to(head.dtype)
    return hidden @ head.T, residual


def run(args):
    torch.manual_seed(2026)
    fit, x, ids, original, pixels = load_cache(args.cache, "fit")
    with safe_open(args.anchor, framework="pt") as source:
        meta = source.metadata() or {}
        if (meta.get("format") != "galaxus-native-token-rows-v1" or set(source.keys()) != {"delta"}
                or meta.get("protocol") != protocol_fingerprint(ids) or meta.get("max_pixels") != str(pixels)):
            raise ValueError("native anchor differs from verified states")
        delta = source.get_tensor("delta")
        if delta.shape != original.shape or delta.dtype != torch.float32 or not torch.isfinite(delta).all():
            raise ValueError("invalid native anchor row update")
        head = (original.float() + delta).to(original.dtype)
    center = x.float().mean(0)
    projection = torch.randn(x.shape[1], 384) / x.shape[1]**0.5
    z = (x.float() - center) @ projection
    scale = z.std(0).clamp_min(1e-5).reciprocal()
    z *= scale
    down = (torch.randn(384, 128) / 384**0.5).requires_grad_()
    up = torch.zeros(128, len(ids), requires_grad=True)
    # Working in score space is equivalent to a native hidden correction through the row pseudoinverse.
    inverse = torch.linalg.pinv(head.float(), rtol=1e-6)
    fit_logits = (x @ head.T).float()
    targets = {}
    for field, labels in CLASSES.items():
        y = torch.tensor([labels.index(r["targets"][field]) if field in r["targets"] else -1 for r in fit])
        counts = torch.bincount(y[y >= 0], minlength=len(labels)).float().clamp_min(1)
        targets[field] = (y, counts.pow(-0.35))
    opt = torch.optim.AdamW([down, up], lr=0.002, weight_decay=0.01)
    for _ in range(12):
        for idx in torch.randperm(len(x)).split(512):
            r = F.silu(z[idx] @ down) @ up
            logits = fit_logits[idx] + r
            losses = []
            for field, (y, w) in targets.items():
                ys = y[idx]
                if (ys >= 0).any():
                    losses.append(F.cross_entropy(logits[:, protocol.OFFSETS[field]], ys, weight=w, ignore_index=-1))
            loss = torch.stack(losses).mean() + 0.025 * r.square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp, torch.no_grad():
        work = Path(tmp) / "completed"
        work.mkdir(mode=0o700)
        artifact = work / "residual.safetensors"
        parts = {"head": head, "center": center, "projection": projection, "scale": scale, "down": down,
                 "up": up, "inverse": inverse}
        anchor_sha = hashlib.sha256(args.anchor.read_bytes()).hexdigest()
        residual_meta = {**meta, "format": "galaxus-experimental-silu-hidden-residual-v1",
                         "anchor_sha256": anchor_sha}
        save_file({k: v.contiguous() for k, v in parts.items()}, artifact, metadata=residual_meta)
        frozen = datetime.now(timezone.utc).isoformat()
        held, hx, hids, hbase, hpx = load_cache(args.cache, "holdout")
        if (not torch.equal(ids, hids) or not torch.equal(original, hbase) or pixels != hpx
                or {r["product_id"] for r in held} & {r["product_id"] for r in fit}):
            raise ValueError("holdout protocol or split mismatch")
        native_logits, r = correct(hx, **parts)
        ideal = hx.float() @ head.float().T + r
        base_logits = hx @ head.T
        dec = protocol.predictions_from_logits
        native_decisions = dec(native_logits)
        agreement = sum(a[k] == b[k] for a, b in zip(dec(ideal), native_decisions, strict=True) for k in CLASSES)
        report = {
            "method": "rank128_silu_native_hidden_residual", "fit_images": len(fit), "holdout_images": len(held),
            "frozen_at_utc": frozen, "anchor_sha256": anchor_sha,
            "residual_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
            "baseline": data.evaluate(held, dec(base_logits)), "fitted": data.evaluate(held, native_decisions),
            "mean_abs_bf16_logit_error": (native_logits.float() - ideal).abs().mean().item(),
            "ideal_to_native_field_agreement": agreement / (len(held) * len(CLASSES)),
        }
        (work / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        if args.out.exists():
            raise FileExistsError(args.out)
        work.rename(args.out)
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("cache", "anchor", "out"):
        parser.add_argument("--" + flag, required=True, type=Path)
    run(parser.parse_args())
